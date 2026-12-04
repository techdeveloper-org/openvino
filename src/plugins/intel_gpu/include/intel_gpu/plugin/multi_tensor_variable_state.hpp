// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "intel_gpu/plugin/variable_state.hpp"
#include "openvino/core/partial_shape.hpp"
#include "ov_ops/dynamic_quantize.hpp"

#include <cstdint>
#include <vector>

namespace ov::intel_gpu {

class MultiTensorState : public VariableStateBase {
public:
    MultiTensorState(const std::vector<VariableStateInfo>& infos, std::shared_ptr<RemoteContextImpl> context, ShapePredictor::Ptr shape_predictor);

protected:
    std::vector<std::shared_ptr<VariableState>> m_hidden_states;
};

// This is multi-tensor state for Indirect KV-Cache + Gemm pattern
// Internally it stores KV Cache state + Beam Table state
class VariableStateIndirectKVCache : public MultiTensorState {
public:
    VariableStateIndirectKVCache(const VariableStateInfo& info,
                                 std::shared_ptr<RemoteContextImpl> context,
                                 std::shared_ptr<cldnn::ShapePredictor> shape_predictor,
                                 size_t beam_idx,
                                 size_t concat_idx);
    using Ptr = std::shared_ptr<VariableStateIndirectKVCache>;

    void reset() override;
    void set_state(const ov::SoPtr<ov::ITensor>& state) override;
    ov::SoPtr<ov::ITensor> get_state() const override;

    cldnn::memory::ptr get_memory() const override;
    const cldnn::layout& get_layout() const override;
    void set_layout(const cldnn::layout& new_layout) override;
    void set_memory(const cldnn::memory::ptr& new_mem, const cldnn::layout& actual_layout) override;
    size_t get_actual_mem_size() const override;

    VariableState::Ptr get_beam_table_state() const;
    ov::PartialShape get_beam_table_shape(const ov::PartialShape& kv_cache_shape);

protected:
    size_t m_beam_axis = 0;
    size_t m_concat_axis = 0;
};

/**
 * @brief Multi-tensor variable state for compressed Indirect KV-Cache + Gemm patterns.
 *
 * Stores KV-cache data, beam table, compression scales, and optional compression zero-points.
 */
class VariableStateIndirectKVCacheCompressed : public VariableStateIndirectKVCache {
public:
    /**
     * @brief Constructs a compressed indirect KV-cache variable state.
     * @param info Descriptor for the primary KV-cache state.
     * @param context GPU remote context used for memory allocation and locking.
     * @param shape_predictor Shape predictor for dynamic state resizing.
     * @param output_layouts Output layouts for KV-cache, scales, and optional zero-points.
     * @param beam_idx Axis index corresponding to beam dimension.
     * @param concat_idx Axis index corresponding to sequence concatenation dimension.
     * @param has_zp_state Whether a separate zero-point state is allocated.
     * @param is_int4_compressed Whether KV-cache elements are packed INT4 pairs.
     * @param quantization_type Quantization scheme (Symmetric or Asymmetric).
     * @param scales_zp_output_order Axis permutation for scale/zero-point layout.
     */
    VariableStateIndirectKVCacheCompressed(
        const VariableStateInfo& info,
        std::shared_ptr<RemoteContextImpl> context,
        std::shared_ptr<cldnn::ShapePredictor> shape_predictor,
        const std::vector<cldnn::layout>& output_layouts,
        size_t beam_idx,
        size_t concat_idx,
        bool has_zp_state,
        bool is_int4_compressed = false,
        ov::op::internal::DynamicQuantize::QuantizationType quantization_type =
            ov::op::internal::DynamicQuantize::QuantizationType::Symmetric,
        std::vector<uint64_t> scales_zp_output_order = {});
    using Ptr = std::shared_ptr<VariableStateIndirectKVCacheCompressed>;

    void set_state(const ov::SoPtr<ov::ITensor>& state) override;

    /**
     * @brief Decompresses and optionally beam-rearranges the KV-cache into a host tensor.
     * @return Host tensor containing dequantized KV-cache values.
     */
    ov::SoPtr<ov::ITensor> get_state() const override;

    VariableState::Ptr get_compression_scale_state() const;
    void set_compression_scale_layout(const cldnn::layout& new_layout);

    VariableState::Ptr get_compression_zp_state() const;
    void set_compression_zp_layout(const cldnn::layout& new_layout);
    bool has_zp_state() const;

private:
    bool m_has_zp_state = false;
    bool m_is_int4_compressed = false;
    ov::op::internal::DynamicQuantize::QuantizationType m_quantization_type =
        ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    std::vector<uint64_t> m_scales_zp_output_order = {};
};
}  // namespace ov::intel_gpu
