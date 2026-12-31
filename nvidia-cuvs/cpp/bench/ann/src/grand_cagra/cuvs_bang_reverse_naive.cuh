/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace cuvs::bench::detail {

void reverse_naive_insert(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids);

void reverse_naive_delete(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids);

}  // namespace cuvs::bench::detail