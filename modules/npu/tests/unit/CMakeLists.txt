# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME "ov_npu_unit_tests")

set(MANDATORY_UNIT_TESTS_LIBS
        "openvino::commonTestUtils"
        "openvino::gmock"
        "openvino::gtest"
        "openvino::gtest_main"
        "openvino::runtime"
        "openvino::reference"
        "openvino::npu_al"
        "openvino::npu_logger_utils"
        "openvino_npu_common"
        "openvino::npu_ops"
        "openvino_npu_vm_utils"
        "openvino_npu_compiler_adapter"
)

ov_add_test_target(
        NAME ${TARGET_NAME}
        ROOT ${CMAKE_CURRENT_SOURCE_DIR}
        ADDITIONAL_SOURCE_DIRS
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/partitioning
            ${NPU_PLUGIN_SOURCE_DIR}/src/backend/src
        DEPENDENCIES
            openvino::runtime
        INCLUDES
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/npuw
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines
            ${NPU_PLUGIN_SOURCE_DIR}/src/utils/include
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/include
            ${NPU_PLUGIN_SOURCE_DIR}/src/al/include
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models
            ${NPU_PLUGIN_SOURCE_DIR}/src/backend/include/
            ${OpenVINO_SOURCE_DIR}/thirdparty/level_zero/level-zero
            ${OpenVINO_SOURCE_DIR}/thirdparty/level_zero/level-zero/include
        OBJECT_FILES
            # plugin/src
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/executor.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/metadata.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/blob_format_importers.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/blob_source.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/compiler_option_support_helper.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/src/transformations.cpp
            # npuw core
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/flux2_compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/gqa_compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pa_compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pa_dispatch.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_compiled_model_utils.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_longrope_kv.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_swa_cache.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_block_kvcache_strategy.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_continuous_kvcache_strategy.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_infer_base_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_eagle3_extension.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/whisper/whisper_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/whisper/prepare_whisper_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/embedding/embedding_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/embedding/encoder_embedding_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/embedding/prepare_embedding_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/embedding/redirect_new_kv_to_output.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/embedding/remove_empty_kv_inputs.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/base_sync_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/just_sync_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/unfold_sync_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/logging.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/llm_prefix_caching.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/infer_request_utils.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/orc.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/serialization.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/util.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/util_xarch.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/v1/elements/accuracy_checked.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/v1/elements/batched.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/v1/elements/failsafe.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/lazy_tensor.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/split_kvcache_into_blocks.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/insert_vocab_sub128.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/duplicate_shared_kv_concat.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/kv_cache_block_manager.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/kv_cache_sliding_window_manager.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/attention.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pyramid_attention.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/host_flash_attention.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/kv_cache_compressed.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/perf.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/spatial.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/weights_bank.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/accuracy/comparator.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/partitioning/patterns/fold_const.cpp
            # moe
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe/moe_executor.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe/moe_subgraph.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe/moe_resources.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe/moe_infer_utils.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/moe_transformation.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/moe_topology.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/moe_unroll_patterns.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/device_routed_moe_transform.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/gather_to_2d_gather.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/moe_transformations/apply_moe_device_routed_transforms.cpp
            # attn
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/attn/attn_subgraph.cpp
            # npuw_transformations
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/add_position_ids_param.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/collapse_unqdq.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/conv_to_matmul.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/convert_kvcache_to_precision.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/cut_lm_head.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/drop_zp_subtract.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/untangle_dq_scale.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/lora_stateful_to_stateless.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/mask_linear_attention_padding.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/optimize_lincache_layout.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/optimize_value_tensors.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/shrink_sliding_window_kv_cache.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/patch_sliding_window_mask.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/sliding_window_mask.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/detect_causal_mask.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/reshape_sliced_head_to_static.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/remove_token_type_ids.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/reshape_to_static.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/reshape_to_static_gqa.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/replace_deepstack_scatter_with_add.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/right_align_mask_slice_for_conv.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/rewrite_gqa_attention_mask.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/propagate_slice.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/npuw_transformations/slice_out_embeds.cpp
            # kokoro pipeline
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines/kokoro/kokoro_compiled_model.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines/kokoro/kokoro_infer_request.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines/kokoro/kokoro_model_transforms.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines/kokoro/kokoro_split.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/src/plugin/npuw/pipelines/kokoro/kokoro_utils.cpp
            # model builder (test utility)
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_attention.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_ffn.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_moe.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_masks.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_norm.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_rope.cpp
            ${NPU_PLUGIN_SOURCE_DIR}/tests/functional/behavior/npuw/test_engine/models/model_builder_weights.cpp
        LINK_LIBRARIES
            ${MANDATORY_UNIT_TESTS_LIBS}
        LABELS
            NPUW
)

if(ENABLE_AVX2)
    ov_avx2_optimization_flags(avx2_flags)
    target_compile_options(${TARGET_NAME} PRIVATE "${avx2_flags}")
    target_compile_definitions(${TARGET_NAME} PRIVATE HAVE_AVX2)
endif()

# The unit test target compiles plugin source files directly without -fvisibility=hidden
# (unlike the plugin itself). On GCC this causes -Wattributes for the visibility attribute
# on static member functions in OpenVINO's rtti.hpp. Suppress the warning here.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${TARGET_NAME} PRIVATE -Wno-attributes)
endif()

install(TARGETS ${TARGET_NAME}
        RUNTIME DESTINATION tests
        COMPONENT tests
        EXCLUDE_FROM_ALL
)

target_sources(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/executor_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/should_use_host_compile_interpreter_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/compiler_option_support_helper_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/device_helpers_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/option_support_cache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/state_tensor_binding_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npu/zero_extension_query_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_compiled_model_graph_options_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_compiled_model_set_property_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/flux2_compiled_model_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/gqa_compiled_model_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/gather_sub128_matcher_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_continuation_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_continued_prefill_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_swa_cache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/batched_element_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/stored_tokens_state_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_infer_request_variant_switch_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_infer_request_port_names_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_infer_request_no_position_ids_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/llm_trim_kvcache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/sliding_window_manager_update_kv_cache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/sliding_window_manager_generate_mask_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/lincache_utils_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/model_builder_lora_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/partitioning_options_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/npuw_options_smoke_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pa_dispatch_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pre_compute_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/resolve_dynamic_quant_storage_types_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/orc.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/compiled_model_orc_import_validation_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/sdpa_pattern_nodes_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/sdpa_pattern_matcher_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/subgraph_pipeline.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/subgraph_behavior_infer_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/preserve_const_matmul_pattern_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/compress_dict_matmul_f32_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/add_position_ids_param_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/mask_linear_attention_padding_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/right_align_mask_slice_for_conv_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/collapse_unqdq_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/conv_to_matmul_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/cut_lm_head_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/patch_sliding_mask_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/detect_causal_mask_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/shrink_sliding_window_kv_cache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/remove_empty_kv_inputs_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/remove_token_type_ids_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/stateful_to_stateless_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pipeline_passes/optimize_lincache_layout_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/pyramid_attention_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/sdpa_pattern_matcher_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/host_flash_attention_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/moe_k_tag_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/moe_executor_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/moe_infer_utils_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/make_tensor_slice_bounds_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/npuw/moe_topology_test.cpp
)
