// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/plugin/multi_tensor_variable_state.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include <array>
#include <cstring>
#include <memory>
#include <optional>

namespace ov::intel_gpu {

MultiTensorState::MultiTensorState(const std::vector<VariableStateInfo>& infos,
                                   std::shared_ptr<RemoteContextImpl> context,
                                   ShapePredictor::Ptr shape_predictor) : ov::intel_gpu::VariableStateBase(infos[0].m_id, context) {
    for (const auto& info : infos) {
        m_hidden_states.push_back(std::make_shared<VariableState>(info, context, shape_predictor));
    }
}

VariableStateIndirectKVCache::VariableStateIndirectKVCache(const VariableStateInfo& info,
                                                           RemoteContextImpl::Ptr context,
                                                           std::shared_ptr<cldnn::ShapePredictor> shape_predictor,
                                                           size_t beam_axis,
                                                           size_t concat_axis)
    : MultiTensorState { {info}, context, shape_predictor}
    , m_beam_axis(beam_axis)
    , m_concat_axis(concat_axis) {
    cldnn::layout beam_table_layout(get_beam_table_shape(info.m_layout.get_partial_shape()), ov::element::i32, cldnn::format::bfyx);
    VariableStateInfo beam_table_state_info(info.m_id + "/beam_table", beam_table_layout);
    beam_table_state_info.m_release_variable_inst = info.m_release_variable_inst;
    m_hidden_states.push_back(std::make_shared<VariableState>(beam_table_state_info, context, shape_predictor));
    OPENVINO_ASSERT(m_hidden_states.size() == 2, "[GPU] VariableStateIndirectKVCache expects 2 internal states to be initialized");
}

void VariableStateIndirectKVCache::reset() {
    for (auto& state : m_hidden_states) {
        state->reset();
    }
    m_is_set = false;
}

cldnn::memory::ptr VariableStateIndirectKVCache::get_memory() const {
    return m_hidden_states[0]->get_memory();
}

const cldnn::layout& VariableStateIndirectKVCache::get_layout() const {
    return m_hidden_states[0]->get_layout();
}

void VariableStateIndirectKVCache::set_state(const ov::SoPtr<ov::ITensor>& state) {
    OPENVINO_ASSERT(m_hidden_states.size() == 2, "[GPU] Corrupted VariableStateIndirectKVCache. Expected 2 internal states. Got: ", m_hidden_states.size());
    m_hidden_states[0]->set_state(state); // user can set only KV cache

    // Beam table is reset to cleanup rearranges history
    cldnn::layout bt_layout(get_beam_table_shape(state->get_shape()), ov::element::i32, cldnn::format::bfyx);
    m_hidden_states[1]->reset();
    m_hidden_states[1]->set_layout(bt_layout);
}

template<typename T>
void copy_element(const void* src, void* dst, size_t src_offset, size_t dst_offset) {
    static_cast<T*>(dst)[dst_offset] = static_cast<const T*>(src)[src_offset];
}

static void rearrange_cache(cldnn::memory::ptr kv_in_mem, cldnn::memory::ptr bt_mem, cldnn::memory::ptr kv_out_mem, cldnn::stream& stream, size_t concat_axis) {
    auto kv_layout = kv_in_mem->get_layout();
    auto kv_shape = kv_layout.get_shape();
    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read> kv_in_ptr(kv_in_mem, stream);
    cldnn::mem_lock<int32_t, cldnn::mem_lock_type::read> bt_in_ptr(bt_mem, stream);
    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> kv_out_ptr(kv_out_mem, stream);

    OPENVINO_ASSERT(kv_shape.size() == 4);

    for (size_t b = 0; b < kv_shape[0]; b++) {
        for (size_t f = 0; f < kv_shape[1]; f++) {
            for (size_t y = 0; y < kv_shape[2]; y++) {
                for (size_t x = 0; x < kv_shape[3]; x++) {
                    auto out_idx = std::vector<ov::Dimension::value_type>{static_cast<ov::Dimension::value_type>(b),
                                                                          static_cast<ov::Dimension::value_type>(f),
                                                                          static_cast<ov::Dimension::value_type>(y),
                                                                          static_cast<ov::Dimension::value_type>(x)};

                    size_t b_kv = bt_in_ptr[b * kv_shape[concat_axis] + out_idx[concat_axis]]; // bt_idx = b * total_seq_len + seq_len_idx
                    auto in_idx = std::vector<ov::Dimension::value_type>{static_cast<ov::Dimension::value_type>(b_kv),
                                                                         static_cast<ov::Dimension::value_type>(f),
                                                                         static_cast<ov::Dimension::value_type>(y),
                                                                         static_cast<ov::Dimension::value_type>(x)};

                    cldnn::tensor in(cldnn::format::bfyx, in_idx, static_cast<ov::Dimension::value_type>(0));
                    cldnn::tensor out(cldnn::format::bfyx, out_idx, static_cast<ov::Dimension::value_type>(0));

                    size_t out_offset = kv_out_mem->get_layout().get_linear_offset(out);
                    size_t in_offset = kv_layout.get_linear_offset(in);

                    if (ov::element::Type(kv_layout.data_type).size() == 2) {
                        copy_element<uint16_t>(kv_in_ptr.data(), kv_out_ptr.data(), in_offset, out_offset);
                    } else if (ov::element::Type(kv_layout.data_type).size() == 4) {
                        copy_element<uint32_t>(kv_in_ptr.data(), kv_out_ptr.data(), in_offset, out_offset);
                    }
                }
            }
        }
    }
}

ov::SoPtr<ov::ITensor> VariableStateIndirectKVCache::get_state() const {
    auto kv_layout = m_hidden_states[0]->get_layout();
    auto bt_mem = m_hidden_states[1]->get_memory();
    if (kv_layout.get_partial_shape()[m_beam_axis].get_length() > 1 && bt_mem) {
        auto kv_mem = m_hidden_states[0]->get_memory();
        auto tensor = m_context->create_host_tensor(m_hidden_states[0]->get_user_specified_type(), kv_layout.get_shape());

        auto& engine = m_context->get_engine();
        auto tmp_mem = engine.allocate_memory(kv_layout, engine.get_lockable_preferred_memory_allocation_type(), false);

        rearrange_cache(kv_mem, bt_mem, tmp_mem, m_context->get_engine().get_service_stream(), m_concat_axis);

        convert_and_copy(tmp_mem, tensor._ptr.get(), m_context->get_engine().get_service_stream());

        return tensor;
    }
    return m_hidden_states[0]->get_state();
}

void VariableStateIndirectKVCache::set_memory(const cldnn::memory::ptr& new_mem, const cldnn::layout& actual_layout) {
    m_hidden_states[0]->set_memory(new_mem, actual_layout);
}

void VariableStateIndirectKVCache::set_layout(const cldnn::layout& new_layout) {
    m_hidden_states[0]->set_layout(new_layout);
}

size_t VariableStateIndirectKVCache::get_actual_mem_size() const {
    return m_hidden_states[0]->get_actual_mem_size();
}

ov::PartialShape VariableStateIndirectKVCache::get_beam_table_shape(const ov::PartialShape& kv_cache_shape) {
    auto rank = kv_cache_shape.size();
    ov::PartialShape beam_table_shape(std::vector<size_t>(rank, 1));
    beam_table_shape[m_beam_axis] = kv_cache_shape[m_beam_axis];
    beam_table_shape[m_concat_axis] = kv_cache_shape[m_concat_axis];
    return beam_table_shape;
}

VariableState::Ptr VariableStateIndirectKVCache::get_beam_table_state() const {
    return m_hidden_states[1];
}

namespace {

float read_element_as_float(const uint8_t* base, size_t elem_idx, ov::element::Type type) {
    switch (type) {
    case ov::element::f32: {
        float val = 0.0f;
        std::memcpy(&val, base + elem_idx * sizeof(float), sizeof(float));
        return val;
    }
    case ov::element::f16: {
        ov::float16 val;
        std::memcpy(&val, base + elem_idx * sizeof(ov::float16), sizeof(ov::float16));
        return static_cast<float>(val);
    }
    case ov::element::bf16: {
        ov::bfloat16 val;
        std::memcpy(&val, base + elem_idx * sizeof(ov::bfloat16), sizeof(ov::bfloat16));
        return static_cast<float>(val);
    }
    case ov::element::i8: {
        int8_t val = 0;
        std::memcpy(&val, base + elem_idx * sizeof(int8_t), sizeof(int8_t));
        return static_cast<float>(val);
    }
    case ov::element::u8: {
        uint8_t val = 0;
        std::memcpy(&val, base + elem_idx * sizeof(uint8_t), sizeof(uint8_t));
        return static_cast<float>(val);
    }
    default:
        OPENVINO_THROW("[GPU] Unsupported element type for compressed KV-cache read: ", type);
    }
}

void write_element_from_float(uint8_t* base, size_t elem_idx, ov::element::Type type, float value) {
    switch (type) {
    case ov::element::f32: {
        std::memcpy(base + elem_idx * sizeof(float), &value, sizeof(float));
        break;
    }
    case ov::element::f16: {
        ov::float16 val(value);
        std::memcpy(base + elem_idx * sizeof(ov::float16), &val, sizeof(ov::float16));
        break;
    }
    case ov::element::bf16: {
        ov::bfloat16 val(value);
        std::memcpy(base + elem_idx * sizeof(ov::bfloat16), &val, sizeof(ov::bfloat16));
        break;
    }
    default:
        OPENVINO_THROW("[GPU] Unsupported element type for compressed KV-cache write: ", type);
    }
}

}  // namespace

VariableStateIndirectKVCacheCompressed::VariableStateIndirectKVCacheCompressed(
    const VariableStateInfo& info,
    std::shared_ptr<RemoteContextImpl> context,
    std::shared_ptr<cldnn::ShapePredictor> shape_predictor,
    const std::vector<cldnn::layout>& output_layouts,
    size_t beam_idx,
    size_t concat_idx,
    bool has_zp_state,
    bool is_int4_compressed,
    ov::op::internal::DynamicQuantize::QuantizationType quantization_type,
    std::vector<uint64_t> scales_zp_output_order)
    : VariableStateIndirectKVCache(info, context, shape_predictor, beam_idx, concat_idx),
      m_has_zp_state(has_zp_state),
      m_is_int4_compressed(is_int4_compressed),
      m_quantization_type(quantization_type),
      m_scales_zp_output_order(std::move(scales_zp_output_order)) {
    OPENVINO_ASSERT((has_zp_state && output_layouts.size() == 3) ||
                    (!has_zp_state && output_layouts.size() == 2),
                    "[GPU] Unexpected number of output layouts for VariableStateIndirectKVCacheCompressed");

    const auto compression_scale_layout = output_layouts[1];
    VariableStateInfo compression_scale_state_info(info.m_id + "/comp_scale", compression_scale_layout);
    m_hidden_states.push_back(std::make_shared<VariableState>(compression_scale_state_info, context, shape_predictor));

    if (has_zp_state) {
        const auto compression_zp_layout = output_layouts[2];
        VariableStateInfo compression_zp_state_info(info.m_id + "/comp_zp", compression_zp_layout);
        m_hidden_states.push_back(std::make_shared<VariableState>(compression_zp_state_info, context, shape_predictor));
    }

    OPENVINO_ASSERT((!m_has_zp_state && m_hidden_states.size() == 3) || (m_has_zp_state && m_hidden_states.size() == 4),
                    "[GPU] VariableStateIndirectKVCacheCompressed expects 3 or 4 internal states to be initialized, "
                    "actual number is ", m_hidden_states.size());
}

VariableState::Ptr VariableStateIndirectKVCacheCompressed::get_compression_scale_state() const {
    return m_hidden_states[2];
}

void VariableStateIndirectKVCacheCompressed::set_compression_scale_layout(const cldnn::layout& new_layout) {
    m_hidden_states[2]->set_layout(new_layout);
}

VariableState::Ptr VariableStateIndirectKVCacheCompressed::get_compression_zp_state() const {
    OPENVINO_ASSERT(m_has_zp_state);
    return m_hidden_states[3];
}

void VariableStateIndirectKVCacheCompressed::set_compression_zp_layout(const cldnn::layout& new_layout) {
    OPENVINO_ASSERT(m_has_zp_state);
    m_hidden_states[3]->set_layout(new_layout);
}

bool VariableStateIndirectKVCacheCompressed::has_zp_state() const {
    return m_has_zp_state;
}

void VariableStateIndirectKVCacheCompressed::set_state(const ov::SoPtr<ov::ITensor>& state) {
    OPENVINO_THROW("[GPU] set_state API is supported only when KV-cache compression is disabled");
}

ov::SoPtr<ov::ITensor> VariableStateIndirectKVCacheCompressed::get_state() const {
    const auto& kv_state = m_hidden_states[0];
    const auto& scale_state = get_compression_scale_state();
    const ov::element::Type scale_dt = scale_state->get_layout().data_type;
    const ov::element::Type out_type =
        (scale_dt == ov::element::f16 || scale_dt == ov::element::bf16 || scale_dt == ov::element::f32)
            ? scale_dt
            : kv_state->get_user_specified_type();

    auto kv_mem = kv_state->get_memory();
    if (kv_mem == nullptr) {
        auto shape = get_tensor_shape(kv_state->get_layout().get_partial_shape());
        if (m_is_int4_compressed && !shape.empty()) {
            shape.back() *= 2;
        }
        return m_context->create_host_tensor(out_type, shape);
    }

    const auto& kv_layout = kv_mem->get_layout();
    const auto kv_shape = kv_layout.get_shape();
    OPENVINO_ASSERT(kv_shape.size() == 4, "[GPU] Compressed KV-cache expects 4D tensor, got ", kv_shape.size(), "D");
    OPENVINO_ASSERT(m_beam_axis < 4 && m_concat_axis < 4,
                    "[GPU] Invalid KV-cache axes: beam_axis=", m_beam_axis, ", concat_axis=", m_concat_axis);

    if (!m_scales_zp_output_order.empty()) {
        OPENVINO_ASSERT(m_scales_zp_output_order.size() == 4,
                        "[GPU] Expected 4D scales_zp_output_order, got size ", m_scales_zp_output_order.size());
        for (const auto axis : m_scales_zp_output_order) {
            OPENVINO_ASSERT(axis < 4, "[GPU] Invalid axis in scales_zp_output_order: ", axis);
        }
    }

    auto out_shape = kv_shape;
    if (m_is_int4_compressed) {
        out_shape.back() *= 2;
    }

    auto tensor = m_context->create_host_tensor(out_type, out_shape);
    if (ov::shape_size(out_shape) == 0) {
        return tensor;
    }

    GPU_DEBUG_TRACE_DETAIL << m_name << " : Decompressing KV-cache state (kv_shape=" << kv_shape.to_string()
                           << ", out_shape=" << out_shape.to_string() << ", out_type=" << out_type
                           << ", int4=" << m_is_int4_compressed << ")" << std::endl;

    auto& stream = m_context->get_engine().get_service_stream();
    auto scale_mem = scale_state->get_memory();
    OPENVINO_ASSERT(scale_mem != nullptr, "[GPU] Compression scale memory is null");
    const auto& scale_layout = scale_mem->get_layout();
    const ov::element::Type kv_dt = kv_layout.data_type;
    const ov::element::Type scale_mem_dt = scale_layout.data_type;

    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read> kv_lock(kv_mem, stream);
    cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read> scale_lock(scale_mem, stream);

    std::optional<cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::read>> zp_lock;
    cldnn::layout zp_layout;
    ov::element::Type zp_dt = ov::element::dynamic;
    if (m_has_zp_state) {
        auto zp_mem = get_compression_zp_state()->get_memory();
        OPENVINO_ASSERT(zp_mem != nullptr, "[GPU] Compression zero-point memory is null");
        zp_layout = zp_mem->get_layout();
        zp_dt = zp_layout.data_type;
        zp_lock.emplace(zp_mem, stream);
    }

    auto bt_mem = m_hidden_states[1]->get_memory();
    const bool use_beam_table = kv_shape[m_beam_axis] > 1 && bt_mem != nullptr;
    std::optional<cldnn::mem_lock<int32_t, cldnn::mem_lock_type::read>> bt_lock;
    if (use_beam_table) {
        bt_lock.emplace(bt_mem, stream);
    }

    auto* dst = static_cast<uint8_t*>(tensor->data());

    for (size_t b = 0; b < kv_shape[0]; ++b) {
        for (size_t f = 0; f < kv_shape[1]; ++f) {
            for (size_t y = 0; y < kv_shape[2]; ++y) {
                const std::array<size_t, 4> out_coords = {b, f, y, 0};
                size_t b_kv = out_coords[m_beam_axis];
                if (use_beam_table) {
                    const size_t bt_idx = out_coords[m_beam_axis] * kv_shape[m_concat_axis] + out_coords[m_concat_axis];
                    const int32_t raw_b_kv = (*bt_lock)[bt_idx];
                    OPENVINO_ASSERT(raw_b_kv >= 0 && static_cast<size_t>(raw_b_kv) < kv_shape[m_beam_axis],
                                    "[GPU] Beam table index out of bounds: ", raw_b_kv, " vs beam_size=", kv_shape[m_beam_axis]);
                    b_kv = static_cast<size_t>(raw_b_kv);
                }

                const std::array<size_t, 4> base_scale_coords = {b_kv, f, y, 0};
                std::vector<ov::Dimension::value_type> scale_coords = {
                    static_cast<ov::Dimension::value_type>(base_scale_coords[0]),
                    static_cast<ov::Dimension::value_type>(base_scale_coords[1]),
                    static_cast<ov::Dimension::value_type>(base_scale_coords[2]),
                    static_cast<ov::Dimension::value_type>(base_scale_coords[3])};
                if (!m_scales_zp_output_order.empty()) {
                    for (size_t i = 0; i < 4; ++i) {
                        scale_coords[i] = static_cast<ov::Dimension::value_type>(base_scale_coords[m_scales_zp_output_order[i]]);
                    }
                }

                const cldnn::tensor scale_tensor(cldnn::format::bfyx, scale_coords, static_cast<ov::Dimension::value_type>(0));
                const size_t scale_offset = scale_layout.get_linear_offset(scale_tensor);
                const float scale = read_element_as_float(scale_lock.data(), scale_offset, scale_mem_dt);

                float zp = 0.0f;
                if (m_quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric) {
                    if (m_has_zp_state) {
                        const size_t zp_offset = zp_layout.get_linear_offset(scale_tensor);
                        zp = read_element_as_float(zp_lock->data(), zp_offset, zp_dt);
                    } else {
                        // InterleavedScalesZP stores [scale, zp] pairs contiguously in scale_mem
                        zp = read_element_as_float(scale_lock.data(), scale_offset + 1, scale_mem_dt);
                    }
                }

                std::vector<ov::Dimension::value_type> kv_coords = {
                    static_cast<ov::Dimension::value_type>(b),
                    static_cast<ov::Dimension::value_type>(f),
                    static_cast<ov::Dimension::value_type>(y),
                    0};
                kv_coords[m_beam_axis] = static_cast<ov::Dimension::value_type>(b_kv);

                const size_t out_row_base = ((b * out_shape[1] + f) * out_shape[2] + y) * out_shape[3];

                for (size_t x = 0; x < kv_shape[3]; ++x) {
                    kv_coords[3] = static_cast<ov::Dimension::value_type>(x);
                    const cldnn::tensor kv_tensor(cldnn::format::bfyx, kv_coords, static_cast<ov::Dimension::value_type>(0));
                    const size_t kv_offset = kv_layout.get_linear_offset(kv_tensor);

                    if (m_is_int4_compressed) {
                        const uint8_t packed = kv_lock[kv_offset];
                        const float q_lo = static_cast<float>(packed & 0x0Fu);
                        const float q_hi = static_cast<float>((packed >> 4) & 0x0Fu);
                        write_element_from_float(dst, out_row_base + 2 * x, out_type, (q_lo - zp) * scale);
                        write_element_from_float(dst, out_row_base + 2 * x + 1, out_type, (q_hi - zp) * scale);
                    } else {
                        const float q = read_element_as_float(kv_lock.data(), kv_offset, kv_dt);
                        write_element_from_float(dst, out_row_base + x, out_type, (q - zp) * scale);
                    }
                }
            }
        }
    }

    return tensor;
}

}  // namespace ov::intel_gpu
