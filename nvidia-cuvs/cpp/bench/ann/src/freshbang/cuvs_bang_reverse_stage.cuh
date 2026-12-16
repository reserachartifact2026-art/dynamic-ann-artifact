/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace cuvs::bench::detail {

enum class ReverseStageValidation : uint8_t { kDisabled, kBatch, kAllRows };
enum class ReverseStageDeleteRepair : uint8_t { kPosition, kMinOverlap, kMaxOverlap };
enum class ReverseStageDataType : uint8_t { kFloat32, kFloat16, kInt8, kUInt8 };
enum class ReverseStageMetric : uint8_t { kL2, kInnerProduct, kCosine };

ReverseStageDeleteRepair reverse_stage_delete_repair();

struct ReverseStageBuffers {
  uint32_t* base_row_ptr;
  uint32_t* base_counts;
  uint32_t* reciprocal_bitmask;
  const uint32_t* validation_reverse;
  const uint32_t* validation_row_ptr;
};

void reverse_stage_invalidate();

// Device IDs and all graph/workspace pointers refer to device memory. The base
// CSR values and temporary delta buffers are owned by the ReverseStage module.
void reverse_stage_insert(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids,
                          ReverseStageBuffers buffers,
                          bool full_csr = false);

void reverse_stage_delete(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const void* dataset,
                          int64_t dataset_stride,
                          int64_t dataset_dim,
                          ReverseStageDataType dataset_type,
                          ReverseStageMetric metric,
                          const uint64_t* device_ids,
                          size_t num_ids,
                          ReverseStageBuffers buffers,
                          ReverseStageValidation validation = ReverseStageValidation::kDisabled,
                          bool full_csr = false);

}  // namespace cuvs::bench::detail
