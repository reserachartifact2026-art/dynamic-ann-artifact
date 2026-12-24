/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../cuvs/cuvs_cagra_wrapper.h"
#include "cuvs_bang_reverse_stage.cuh"
#include "cuvs_bang_reverse_naive.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <raft/util/cudart_utils.hpp>
#include <cub/cub.cuh>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>

#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>



namespace cuvs::bench::detail {

namespace {

const char* delete_reverse_graph_mode_name(DeleteReverseGraphMode mode)
{
  switch (mode) {
    case DeleteReverseGraphMode::kReducedCsrDelta: return "reducedcsr_delta";
    case DeleteReverseGraphMode::kBaseCsrNoDelta: return "basecsr_nodelta";
    case DeleteReverseGraphMode::kBaseCsrWithDelta: return "basecsr_delta";
  }
  return "unknown";
}

void log_delete_reverse_graph_mode(DeleteReverseGraphMode mode)
{
  static std::once_flag logged;
  std::call_once(logged, [mode] {
    std::printf("[GrandCagra] DeleteReverseGraphMode=%s\n",
                delete_reverse_graph_mode_name(mode));
  });
}

}  // namespace

  typedef struct _DeleteKernelParams {
    uint64_t* row_num; // rows to be deleted
    size_t num_ids;
    uint32_t* graph;
    int64_t graph_rows;
    int64_t graph_cols;
    uint8_t* deleted_rows;
    uint32_t* reverse_graph;
    int64_t reverse_graph_cols;
    uint32_t* reverse_row_ptr;
    uint32_t* reverse_counts;
    const uint32_t* bitmask_csr;
  } DeleteKernelParams;

    typedef struct _InsertKernelParams {
    uint64_t* row_num; // rows to be inserted
    size_t num_ids; // number of rows to be inserted i.e size of row_num
    uint32_t* graph;
    int64_t graph_rows;
    int64_t graph_cols;
    uint8_t* deleted_rows;
    float* d_distance_threshold1; // to be used for insertions
    float* d_distance_threshold2; // to be used for insertions
    uint32_t* reverse_graph;
    int64_t reverse_graph_cols;
    uint32_t* reverse_counts;
  } InsertKernelParams;

__device__ __forceinline__ bool is_row_in_insert_batch(const InsertKernelParams& params,
                                                        uint64_t row)
{
  for (size_t i = 0; i < params.num_ids; ++i) {
    if (params.row_num[i] == row) { return true; }
  }
  return false;
}

__device__ __forceinline__ bool is_invalid_or_deleted_neighbor(const InsertKernelParams& params,
                                                               uint32_t neighbor)
{
  if (static_cast<int64_t>(neighbor) >= params.graph_rows) { return true; }
  return params.deleted_rows[neighbor] == 1;
}

__global__ void cuvs_bang_count_reverse_graph_kernel(const uint32_t* graph,
                                                     int64_t graph_rows,
                                                     int64_t graph_cols,
                                                     const uint8_t* deleted_rows,
                                                     uint32_t* reverse_counts,
                                                     uint32_t* skipped_invalid_dst_count,
                                                     uint32_t* skipped_deleted_src_count,
                                                     uint32_t* skipped_deleted_dst_count)
{
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  auto row_idx = static_cast<int64_t>(blockIdx.x);

  // Each block starts from row=blockIdx.x and then processes row+gridDim.x, row+2*gridDim.x, ...
  for (int64_t src_row = row_idx; src_row < graph_rows; src_row += static_cast<int64_t>(gridDim.x)) {
    if (deleted_rows && deleted_rows[src_row] == 1) {
      if (col_idx == 0) { atomicAdd(skipped_deleted_src_count, static_cast<uint32_t>(graph_cols)); }
      continue;
    }

    for (int64_t col = col_idx; col < graph_cols; col += static_cast<int64_t>(blockDim.x)) {
      auto off = static_cast<uint64_t>(src_row) * static_cast<uint64_t>(graph_cols) +
                 static_cast<uint64_t>(col);
      auto dst = graph[off];
      if (static_cast<int64_t>(dst) >= graph_rows) {
        atomicAdd(skipped_invalid_dst_count, 1U);
        continue;
      }
      if (deleted_rows && deleted_rows[dst] == 1) {
        atomicAdd(skipped_deleted_dst_count, 1U);
        continue;
      }

      auto pos = atomicAdd(reverse_counts + dst, 1U);
      (void)pos;
    }
  }
}

__global__ void cuvs_bang_fill_reverse_graph_kernel(const uint32_t* graph,
                                                    int64_t graph_rows,
                                                    int64_t graph_cols,
                                                    const uint8_t* deleted_rows,
                                                    uint32_t* reverse_graph,
                                                    uint32_t* reverse_write_offsets)
{
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  auto row_idx = static_cast<int64_t>(blockIdx.x);

  for (int64_t src_row = row_idx; src_row < graph_rows; src_row += static_cast<int64_t>(gridDim.x)) {
    if (deleted_rows && deleted_rows[src_row] == 1) { continue; }

    for (int64_t col = col_idx; col < graph_cols; col += static_cast<int64_t>(blockDim.x)) {
      auto off = static_cast<uint64_t>(src_row) * static_cast<uint64_t>(graph_cols) +
                 static_cast<uint64_t>(col);
      auto dst = graph[off];
      if (static_cast<int64_t>(dst) >= graph_rows) { continue; }
      if (deleted_rows && deleted_rows[dst] == 1) { continue; }

      auto pos = atomicAdd(reverse_write_offsets + dst, 1U);
      reverse_graph[pos] = static_cast<uint32_t>(src_row);
    }
  }
}

// ---------------------------------------------------------------------------
__global__ void cuvs_bang_verify_no_deleted_neighbors_kernel(const uint32_t* graph,
                                                             int64_t graph_rows,
                                                             int64_t graph_cols,
                                                             const uint8_t* deleted_rows,
                                                             uint64_t* deleted_edge_count,
                                                             uint64_t* sample_src,
                                                             uint64_t* sample_dst,
                                                             uint32_t max_samples)
{
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  auto row_idx = static_cast<int64_t>(blockIdx.x);

  for (int64_t src_row = row_idx; src_row < graph_rows; src_row += static_cast<int64_t>(gridDim.x)) {
    if (deleted_rows && deleted_rows[src_row] == 1) { continue; }

    for (int64_t col = col_idx; col < graph_cols; col += static_cast<int64_t>(blockDim.x)) {
      auto off = static_cast<uint64_t>(src_row) * static_cast<uint64_t>(graph_cols) +
                 static_cast<uint64_t>(col);
      auto dst = graph[off];
      if (static_cast<int64_t>(dst) >= graph_rows) { continue; }
      if (!(deleted_rows && deleted_rows[dst] == 1)) { continue; }

      auto hit_idx = static_cast<uint64_t>(atomicAdd(
        reinterpret_cast<unsigned long long*>(deleted_edge_count),
        static_cast<unsigned long long>(1)));
      if (hit_idx < static_cast<uint64_t>(max_samples)) {
        sample_src[hit_idx] = static_cast<uint64_t>(src_row);
        sample_dst[hit_idx] = static_cast<uint64_t>(dst);
      }
    }
  }
}

__global__ void cuvs_bang_sanitize_deleted_neighbors_kernel(uint32_t* graph,
                                                            int64_t graph_rows,
                                                            int64_t graph_cols,
                                                            const uint8_t* deleted_rows,
                                                            uint64_t* replaced_edge_count,
                                                            uint64_t* no_fallback_row_count)
{
  auto row_idx = static_cast<int64_t>(blockIdx.x);
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  if (row_idx >= graph_rows || col_idx >= graph_cols) { return; }
  if (deleted_rows && deleted_rows[row_idx] == 1) { return; }

  __shared__ uint32_t s_fallback_neighbor;
  if (col_idx == 0) {
    s_fallback_neighbor = UINT32_MAX;
    for (int64_t c = 0; c < graph_cols; ++c) {
      auto nb = graph[static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(graph_cols) +
                      static_cast<uint64_t>(c)];
      if (static_cast<int64_t>(nb) < graph_rows && (!deleted_rows || deleted_rows[nb] != 1)) {
        s_fallback_neighbor = nb;
        break;
      }
    }
    if (s_fallback_neighbor == UINT32_MAX) {
      atomicAdd(reinterpret_cast<unsigned long long*>(no_fallback_row_count),
                static_cast<unsigned long long>(1));
    }
  }
  __syncthreads();

  auto off = static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(graph_cols) +
             static_cast<uint64_t>(col_idx);
  auto dst = graph[off];
  if (static_cast<int64_t>(dst) >= graph_rows) { return; }
  if (!(deleted_rows && deleted_rows[dst] == 1)) { return; }
  if (s_fallback_neighbor == UINT32_MAX) { return; }

  graph[off] = s_fallback_neighbor;
  atomicAdd(reinterpret_cast<unsigned long long*>(replaced_edge_count),
            static_cast<unsigned long long>(1));
}

void cuvs_bang_sanitize_deleted_neighbors(uint32_t* graph,
                                          int64_t graph_rows,
                                          int64_t graph_cols,
                                          const uint8_t* deleted_rows)
{
  if (!graph || !deleted_rows || graph_rows <= 0 || graph_cols <= 0) { return; }

  uint64_t* d_replaced_edge_count = nullptr;
  uint64_t* d_no_fallback_row_count = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_replaced_edge_count), sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_no_fallback_row_count), sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMemset(d_replaced_edge_count, 0, sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMemset(d_no_fallback_row_count, 0, sizeof(uint64_t)));

  uint32_t threads = static_cast<uint32_t>(graph_cols > 1024 ? 1024 : graph_cols);
  if (threads == 0) {
    RAFT_CUDA_TRY(cudaFree(d_replaced_edge_count));
    RAFT_CUDA_TRY(cudaFree(d_no_fallback_row_count));
    return;
  }

  auto blocks = static_cast<uint32_t>(graph_rows);
  cuvs_bang_sanitize_deleted_neighbors_kernel<<<blocks, threads>>>(graph,
                                                                    graph_rows,
                                                                    graph_cols,
                                                                    deleted_rows,
                                                                    d_replaced_edge_count,
                                                                    d_no_fallback_row_count);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());

  uint64_t h_replaced_edge_count = 0;
  uint64_t h_no_fallback_row_count = 0;
  RAFT_CUDA_TRY(cudaMemcpy(&h_replaced_edge_count,
                           d_replaced_edge_count,
                           sizeof(uint64_t),
                           cudaMemcpyDeviceToHost));
  RAFT_CUDA_TRY(cudaMemcpy(&h_no_fallback_row_count,
                           d_no_fallback_row_count,
                           sizeof(uint64_t),
                           cudaMemcpyDeviceToHost));

  if (h_replaced_edge_count > 0 || h_no_fallback_row_count > 0) {
    std::printf("[bang][sanitize_delete] replaced_deleted_edges=%llu rows_without_fallback=%llu\n",
                static_cast<unsigned long long>(h_replaced_edge_count),
                static_cast<unsigned long long>(h_no_fallback_row_count));
  }

  RAFT_CUDA_TRY(cudaFree(d_replaced_edge_count));
  RAFT_CUDA_TRY(cudaFree(d_no_fallback_row_count));
}

void cuvs_bang_verify_no_deleted_neighbors(const uint32_t* graph,
                                           int64_t graph_rows,
                                           int64_t graph_cols,
                                           const uint8_t* deleted_rows)
{
  if (!graph || !deleted_rows || graph_rows <= 0 || graph_cols <= 0) { return; }

  constexpr uint32_t kMaxSamples = 32;
  uint64_t* d_deleted_edge_count = nullptr;
  uint64_t* d_sample_src         = nullptr;
  uint64_t* d_sample_dst         = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_deleted_edge_count), sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_sample_src), kMaxSamples * sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_sample_dst), kMaxSamples * sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMemset(d_deleted_edge_count, 0, sizeof(uint64_t)));

  uint32_t threads = static_cast<uint32_t>(graph_cols > 1024 ? 1024 : graph_cols);
  if (threads == 0) {
    RAFT_CUDA_TRY(cudaFree(d_deleted_edge_count));
    RAFT_CUDA_TRY(cudaFree(d_sample_src));
    RAFT_CUDA_TRY(cudaFree(d_sample_dst));
    return;
  }
  constexpr uint32_t kMaxBlocks = 10000;
  auto blocks = static_cast<uint32_t>(graph_rows < static_cast<int64_t>(kMaxBlocks)
                                        ? graph_rows
                                        : static_cast<int64_t>(kMaxBlocks));
  if (blocks == 0) {
    RAFT_CUDA_TRY(cudaFree(d_deleted_edge_count));
    RAFT_CUDA_TRY(cudaFree(d_sample_src));
    RAFT_CUDA_TRY(cudaFree(d_sample_dst));
    return;
  }

  cuvs_bang_verify_no_deleted_neighbors_kernel<<<blocks, threads>>>(graph,
                                                                     graph_rows,
                                                                     graph_cols,
                                                                     deleted_rows,
                                                                     d_deleted_edge_count,
                                                                     d_sample_src,
                                                                     d_sample_dst,
                                                                     kMaxSamples);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());

  uint64_t h_deleted_edge_count = 0;
  RAFT_CUDA_TRY(cudaMemcpy(&h_deleted_edge_count,
                           d_deleted_edge_count,
                           sizeof(uint64_t),
                           cudaMemcpyDeviceToHost));
  if (h_deleted_edge_count > 0) {
    auto sample_count = static_cast<uint32_t>(h_deleted_edge_count < kMaxSamples
                                                 ? h_deleted_edge_count
                                                 : kMaxSamples);
    std::vector<uint64_t> h_sample_src(sample_count);
    std::vector<uint64_t> h_sample_dst(sample_count);
    RAFT_CUDA_TRY(cudaMemcpy(h_sample_src.data(),
                             d_sample_src,
                             static_cast<size_t>(sample_count) * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost));
    RAFT_CUDA_TRY(cudaMemcpy(h_sample_dst.data(),
                             d_sample_dst,
                             static_cast<size_t>(sample_count) * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost));
    std::printf("[bang][verify_delete] ERROR: live rows still have deleted neighbors; total=%llu (showing %u)\n",
                static_cast<unsigned long long>(h_deleted_edge_count),
                sample_count);
    for (uint32_t i = 0; i < sample_count; ++i) {
      std::printf("[bang][verify_delete] sample %u: %llu -> %llu\n",
                  i,
                  static_cast<unsigned long long>(h_sample_src[i]),
                  static_cast<unsigned long long>(h_sample_dst[i]));
    }
  } else {
    std::printf("[bang][verify_delete] OK: no deleted neighbors found in live rows\n");
  }

  RAFT_CUDA_TRY(cudaFree(d_deleted_edge_count));
  RAFT_CUDA_TRY(cudaFree(d_sample_src));
  RAFT_CUDA_TRY(cudaFree(d_sample_dst));
}

template<typename T>
__global__ void cuvs_bang_insert_kernel1(InsertKernelParams params, 
                                        T* d_insert_vectors,
                                        T* d_dataset_vectors, 
                                        int vector_dim,
                                        int recall_at_k,
                                        const algo_base::index_type* d_search_neighbors,
                                        const float* d_search_distances
                                      )
{
// for debugging, in thread 0/block 0 print the graph dimensions, recall_at_k, search neighbors and search_distances for the first row to be inserted 
#if 0
if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_insert_kernel1] graph_rows=%lld graph_cols=%lld num_ids=%llu recall_at_k=%d first_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids, recall_at_k,
           (unsigned long long)params.row_num[0]);
    printf("[bang_insert_kernel1] search_neighbors for first row: ");
    for (int i = 0; i < recall_at_k; i++) {
        printf("%lld ", (long long)d_search_neighbors[i]);
    }
    printf("\n");
    printf("[bang_insert_kernel1] search_distances for first row: ");
    for (int i = 0; i < recall_at_k; i++) {
        printf("%f ", d_search_distances[i]);
    }
    printf("\n"); 
}
#endif

  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.graph_cols) { return; }

  // identify the current row to be processed by this thread
  auto cur_row = params.row_num[row_idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }
  if (col_idx >= static_cast<uint64_t>(params.graph_cols)) { return; }
  if (params.deleted_rows[cur_row] == 0) {
    if (col_idx == 0) {
      printf("[bang_insert_kernel1] WARNING: row %llu is already live; skipping insertion.\n",
             static_cast<unsigned long long>(cur_row));
    }
    return;
  }

  __shared__ uint32_t s_forward_neighbors[32];
  __shared__ int s_forward_count;

  // First Step: copy d_insert_vectors to the appropriate location in the dataset 
  uint32_t dims_per_thread =  (vector_dim + blockDim.x - 1) / blockDim.x; // ceiling division to cover all dimensions

  // Each thread will copy dims_per_thread dimensions of the vector. Calculate the start and end dimension index for this thread.
  for (uint32_t cur_dim = threadIdx.x * dims_per_thread; cur_dim < vector_dim && cur_dim < (threadIdx.x + 1) * dims_per_thread; cur_dim++) {
    d_dataset_vectors[cur_row * vector_dim + cur_dim] = d_insert_vectors[row_idx * vector_dim + cur_dim];
  }
  __syncthreads();

  if (col_idx == 0) {
    int count = 0;
    auto try_add = [&](uint32_t candidate, bool allow_deleted) {
      if (static_cast<int64_t>(candidate) >= params.graph_rows || candidate == cur_row ||
          (!allow_deleted && params.deleted_rows[candidate] == 1)) { return; }
      for (int previous = 0; previous < count; ++previous) {
        if (s_forward_neighbors[previous] == candidate) { return; }
      }
      s_forward_neighbors[count++] = candidate;
    };

    for (int rank = 0; rank < recall_at_k && count < params.graph_cols; ++rank) {
      auto candidate = d_search_neighbors[row_idx * recall_at_k + rank];
      if (candidate >= 0) { try_add(static_cast<uint32_t>(candidate), true); }
    }
    int direct_count = count;
    for (int direct = 0; direct < direct_count && count < params.graph_cols; ++direct) {
      auto base = static_cast<uint64_t>(s_forward_neighbors[direct]) * params.graph_cols;
      for (int64_t neighbor_col = 0;
           neighbor_col < params.graph_cols && count < params.graph_cols;
           ++neighbor_col) {
        try_add(params.graph[base + neighbor_col], false);
      }
    }
    auto scan_start = (static_cast<uint64_t>(cur_row) + 1) %
                      static_cast<uint64_t>(params.graph_rows);
    for (int64_t offset = 0; offset < params.graph_rows && count < params.graph_cols; ++offset) {
      auto candidate = static_cast<uint32_t>(
        (scan_start + static_cast<uint64_t>(offset)) % static_cast<uint64_t>(params.graph_rows));
      try_add(candidate, false);
    }
    s_forward_count = count;
  }
  __syncthreads();

  if (col_idx < params.graph_cols) {
    if (s_forward_count > 0) {
      params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + col_idx] =
        s_forward_neighbors[col_idx % s_forward_count];
    } else if (col_idx == 0) {
      printf("[bang_insert_kernel1] WARNING: no live candidate for inserted row %llu.\n",
             static_cast<unsigned long long>(cur_row));
    }
  }

  __syncthreads();
}
  
 template<typename T>
__global__ void cuvs_bang_insert_kernel3(InsertKernelParams params)
{
// Compact the reverse graph: remove UINT32_MAX sentinels that were introduced
  // when edges were logically removed (e.g. in kernel2's reverse-edge cleanup).
  // Each block handles one or more rows in a row-stride pattern.
  // Single-thread compaction per row — the array width (reverse_graph_cols) is
  // small enough that sequential work per row is cheaper than a parallel scan.
  auto row_idx = static_cast<int64_t>(blockIdx.x);

  for (int64_t row = row_idx; row < params.graph_rows; row += static_cast<int64_t>(gridDim.x)) {
    if (params.deleted_rows[row] == 1) { continue; }

    // Cap at reverse_graph_cols: reverse_counts can overflow due to atomicAdd past
    // the allocated slot limit (dropped edges during build / incremental updates).
    int64_t count = min(static_cast<int64_t>(params.reverse_counts[row]),
                        params.reverse_graph_cols);
    if (count == 0) { continue; }

    auto* row_ptr = params.reverse_graph +
                    row * static_cast<uint64_t>(params.reverse_graph_cols);

    // In-place compaction: slide valid entries to the front.
    int64_t write_pos = 0;
    for (int64_t read_pos = 0; read_pos < count; ++read_pos) {
      if (row_ptr[read_pos] != UINT32_MAX) {
        row_ptr[write_pos++] = row_ptr[read_pos];
      }
    }
    // Fill the vacated tail with UINT32_MAX to keep the region clean.
    for (int64_t p = write_pos; p < count; ++p) {
      row_ptr[p] = UINT32_MAX;
    }
    // Update reverse_counts to reflect only valid entries.
    params.reverse_counts[row] = static_cast<uint32_t>(write_pos);
  }
}

__global__ void cuvs_bang_merge_insert_neighbors_kernel(
  const uint64_t* ids, size_t num_ids, int degree, int batch_k, int64_t graph_rows,
  const uint8_t* deleted_rows, const int64_t* batch_neighbors, const float* batch_distances,
  algo_base::index_type* neighbors, float* distances, bool inner_product, int min_x1)
{
  auto row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= num_ids) { return; }
  algo_base::index_type candidates[65];
  float scores[65];
  algo_base::index_type selected[32];
  float selected_scores[32];
  int count = 0;
  auto add = [&](algo_base::index_type candidate, float distance) {
    if (candidate < 0 || static_cast<uint64_t>(candidate) >= static_cast<uint64_t>(graph_rows) ||
        static_cast<uint64_t>(candidate) == ids[row]) { return; }
    for (int previous = 0; previous < count; ++previous) {
      if (candidates[previous] == candidate) { return; }
    }
    candidates[count] = candidate;
    scores[count++] = inner_product ? -distance : distance;
  };
  for (int col = 0; col < degree; ++col) {
    auto candidate = neighbors[row * degree + col];
    if (candidate >= 0 && candidate < graph_rows && deleted_rows[candidate] != 1) {
      add(candidate, distances[row * degree + col]);
    }
  }
  int old_count = count;
  for (int col = 0; col < batch_k; ++col) {
    auto local_id = batch_neighbors[row * batch_k + col];
    if (local_id >= 0 && static_cast<size_t>(local_id) < num_ids &&
        static_cast<size_t>(local_id) != row) {
      add(static_cast<algo_base::index_type>(ids[local_id]), batch_distances[row * batch_k + col]);
    }
  }
  int anchors = old_count < min_x1 ? old_count : min_x1;
  if (anchors > degree) { anchors = degree; }
  int selected_count = 0;
  for (int slot = 0; slot < degree; ++slot) {
    int best = -1;
    int limit = slot < anchors ? old_count : count;
    for (int candidate = 0; candidate < limit; ++candidate) {
      if (candidates[candidate] < 0) { continue; }
      if (best < 0 || scores[candidate] < scores[best] ||
          (scores[candidate] == scores[best] && candidates[candidate] < candidates[best])) {
        best = candidate;
      }
    }
    if (best < 0) { break; }
    selected[selected_count] = candidates[best];
    selected_scores[selected_count++] = scores[best];
    candidates[best] = -1;
  }
  for (int slot = 1; slot < selected_count; ++slot) {
    auto candidate = selected[slot];
    auto score = selected_scores[slot];
    int position = slot;
    while (position > 0 && score < selected_scores[position - 1]) {
      selected[position] = selected[position - 1];
      selected_scores[position] = selected_scores[position - 1];
      --position;
    }
    selected[position] = candidate;
    selected_scores[position] = score;
  }
  for (int col = 0; col < degree; ++col) {
    auto offset = row * degree + col;
    neighbors[offset] = col < selected_count ? selected[col] : -1;
    distances[offset] = col < selected_count
                         ? (inner_product ? -selected_scores[col] : selected_scores[col])
                         : CUDART_INF_F;
  }
}

void launch_cuvs_bang_merge_insert_neighbors(
  const uint64_t* ids, size_t num_ids, int degree, int batch_k, int64_t graph_rows,
  const uint8_t* deleted_rows, const int64_t* batch_neighbors, const float* batch_distances,
  algo_base::index_type* neighbors, float* distances, bool inner_product, cudaStream_t stream)
{
  if (!ids || degree <= 0 || degree > 32 || batch_k > degree + 1) {
    throw std::runtime_error("Batch insert merge requires IDs and graph degree in [1, 32]");
  }
  int min_x1 = 4;
  if (const char* value = std::getenv("CUVS_BENCH_INSERT_MIN_X1")) {
    char* end = nullptr;
    auto parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0 || parsed > 32) {
      throw std::runtime_error("CUVS_BENCH_INSERT_MIN_X1 must be an integer in [0, 32]");
    }
    min_x1 = static_cast<int>(parsed);
  }
  rmm::device_uvector<uint64_t> device_ids(num_ids, rmm::cuda_stream_view{stream});
  RAFT_CUDA_TRY(cudaMemcpyAsync(device_ids.data(), ids, num_ids * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream));
  cuvs_bang_merge_insert_neighbors_kernel<<<(num_ids + 127) / 128, 128, 0, stream>>>(
    device_ids.data(), num_ids, degree, batch_k, graph_rows, deleted_rows,
    batch_neighbors, batch_distances, neighbors, distances, inner_product, min_x1);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (grand_cagra_verbose_logging_enabled()) {
    std::printf("[bang][insert_batch_knn] ids=%zu degree=%d batch_k=%d old_anchors=%d\n",
                num_ids, degree, batch_k, min_x1);
  }
}

template<typename T>
void launch_cuvs_bang_insert_kernel(const uint64_t* ids,
                                    size_t num_ids,
                                    const uint32_t* graph_ptr,
                                    int64_t graph_rows,
                                    int64_t graph_cols,
                                    const std::shared_ptr<rmm::device_buffer>& d_deleted_rows,
                                    const std::shared_ptr<rmm::device_buffer>& d_distance_threshold1, // not used explicitly in this kernel
                                    const std::shared_ptr<rmm::device_buffer>& d_distance_threshold2, // not used explicitly in this kernel
                                    const T* h_insert_vectors,
                                    T* d_dataset_vectors,
                                    int vector_dim,
                                    const algo_base::index_type* d_search_neighbors,
                                    const float* d_search_distances, //for debugging purposes
                                    int recall_at_k,
                                    uint32_t* reverse_graph,
                                    int64_t reverse_graph_cols,
                                    uint32_t* reverse_counts,
                                    DeleteReverseGraphMode reverse_graph_mode)
{
  if (num_ids == 0) { return; }
  if (graph_rows <= 0 || graph_cols <= 0) { return; }
  if (reverse_graph_mode != DeleteReverseGraphMode::kReducedCsrDelta &&
      reverse_graph_mode != DeleteReverseGraphMode::kBaseCsrWithDelta &&
      reverse_graph_mode != DeleteReverseGraphMode::kBaseCsrNoDelta) {
    throw std::runtime_error("Unsupported delete reverse graph mode");
  }
  log_delete_reverse_graph_mode(reverse_graph_mode);
  if (graph_cols > 32) {
    throw std::runtime_error("GrAND-CAGRA insert requires graph degree <= 32");
  }
  
  auto* mutable_graph_ptr = const_cast<uint32_t*>(graph_ptr);
  auto* deleted_rows      = static_cast<uint8_t*>(d_deleted_rows->data());
  InsertKernelParams params{nullptr, num_ids, mutable_graph_ptr, graph_rows, graph_cols,
                            deleted_rows,
                            static_cast<float*>(d_distance_threshold1->data()),
                            static_cast<float*>(d_distance_threshold2->data()),
                            reverse_graph,
                            reverse_graph_cols,
                            reverse_counts};

  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&params.row_num), num_ids * sizeof(uint64_t)));
  RAFT_CUDA_TRY(cudaMemcpy(params.row_num, ids, num_ids * sizeof(uint64_t), cudaMemcpyHostToDevice));

  uint32_t threads = static_cast<uint32_t>(graph_cols > 1024 ? 1024 : graph_cols); // The kernel expect this to be graph degree
  auto blocks      = static_cast<uint32_t>(num_ids);

  // copy the h_insert_vectrs to device
  
  T* d_insert_vectors = nullptr;

  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_insert_vectors), num_ids * vector_dim * sizeof(T)));
  RAFT_CUDA_TRY(cudaMemcpy(d_insert_vectors, h_insert_vectors, num_ids * vector_dim * sizeof(T), cudaMemcpyDefault));

  try {
    cuvs_bang_insert_kernel1<<<blocks, threads>>>(params,
                                                  d_insert_vectors,
                                                  d_dataset_vectors,
                                                  vector_dim,
                                                  recall_at_k,
                                                  d_search_neighbors,
                                                  d_search_distances);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    if (reverse_graph_mode == DeleteReverseGraphMode::kBaseCsrNoDelta) {
      reverse_stage_invalidate();
      reverse_naive_insert(mutable_graph_ptr,
                           graph_rows,
                           graph_cols,
                           deleted_rows,
                           params.row_num,
                           num_ids);
      reverse_stage_invalidate();
    } else {
      reverse_stage_insert(mutable_graph_ptr,
                           graph_rows,
                           graph_cols,
                           deleted_rows,
                           params.row_num,
                           num_ids,
                           ReverseStageBuffers{},
                           reverse_graph_mode == DeleteReverseGraphMode::kBaseCsrWithDelta);
    }
  } catch (...) {
    cudaFree(params.row_num);
    cudaFree(d_insert_vectors);
    throw;
  }

  RAFT_CUDA_TRY(cudaFree(params.row_num));
  RAFT_CUDA_TRY(cudaFree(d_insert_vectors));

  if (grand_cagra_verbose_logging_enabled()) {
    std::printf("[bang] insert kernel processed=%zu ids\n", num_ids);
  }
}

__global__ void cuvs_bang_delete_kernel1(DeleteKernelParams params)
{
  // Print graph dimensions once from thread 0 and also first and last row_num to be deleted
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_delete_kernel] graph_rows=%lld graph_cols=%lld num_ids=%llu first_row=%llu last_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids,
           (unsigned long long)params.row_num[0], (unsigned long long)params.row_num[params.num_ids - 1]);
  }

  auto idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx >= params.num_ids) { return; }

  // identify the current row to be processed by this thread
  auto cur_row = params.row_num[idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }

  // mark the current row as deleted 
  params.deleted_rows[cur_row] = 1;
}  

__global__ void cuvs_bang_validate_reduced_in_nodes_kernel(const uint64_t* ids,
                                                          size_t num_ids,
                                                          const uint32_t* graph,
                                                          int64_t graph_rows,
                                                          int64_t graph_cols,
                                                          const uint8_t* deleted_rows,
                                                          const uint32_t* baseline,
                                                          const uint32_t* baseline_row_ptr,
                                                          const uint32_t* reduced,
                                                          const uint32_t* reduced_row_ptr,
                                                          const uint32_t* bitmask_csr,
                                                          uint64_t* error)
{
  auto row_idx = blockIdx.x;
  if (row_idx >= num_ids || threadIdx.x != 0) { return; }
  auto row = ids[row_idx];
  if (row >= static_cast<uint64_t>(graph_rows) || deleted_rows[row] == 1) { return; }

  auto base = static_cast<uint64_t>(row) * graph_cols;
  auto mask = bitmask_csr[row];
  for (uint32_t i = baseline_row_ptr[row]; i < baseline_row_ptr[row + 1]; ++i) {
    auto src = baseline[i];
    if (static_cast<int64_t>(src) >= graph_rows || deleted_rows[src] == 1) { continue; }
    bool found = false;
    for (uint32_t j = reduced_row_ptr[row]; j < reduced_row_ptr[row + 1]; ++j) {
      if (reduced[j] == src) { found = true; break; }
    }
    for (int64_t col = 0; col < graph_cols && !found; ++col) {
      if ((mask & (uint32_t{1} << col)) && graph[base + col] == src) {
        for (int64_t back_col = 0; back_col < graph_cols; ++back_col) {
          if (graph[static_cast<uint64_t>(src) * graph_cols + back_col] == row) {
            found = true;
            break;
          }
        }
      }
    }
    if (!found) {
      if (atomicCAS(reinterpret_cast<unsigned long long*>(error), ~0ULL,
                    static_cast<unsigned long long>(row)) == ~0ULL) {
        error[1] = src;
        error[2] = 1;
      }
      return;
    }
  }
  for (uint32_t j = reduced_row_ptr[row]; j < reduced_row_ptr[row + 1]; ++j) {
    auto src = reduced[j];
    bool found = false;
    for (uint32_t i = baseline_row_ptr[row]; i < baseline_row_ptr[row + 1]; ++i) {
      if (baseline[i] == src) { found = true; break; }
    }
    if (!found) {
      if (atomicCAS(reinterpret_cast<unsigned long long*>(error), ~0ULL,
                    static_cast<unsigned long long>(row)) == ~0ULL) {
        error[1] = src;
        error[2] = 2;
      }
      return;
    }
  }
  for (int64_t col = 0; col < graph_cols; ++col) {
    if (!(mask & (uint32_t{1} << col))) { continue; }
    auto src = graph[base + col];
    bool found = false;
    for (uint32_t i = baseline_row_ptr[row]; i < baseline_row_ptr[row + 1]; ++i) {
      if (baseline[i] == src) { found = true; break; }
    }
    if (!found) {
      if (atomicCAS(reinterpret_cast<unsigned long long*>(error), ~0ULL,
                    static_cast<unsigned long long>(row)) == ~0ULL) {
        error[1] = src;
        error[2] = 3;
      }
      return;
    }
  }
}

__global__ void cuvs_bang_delete_kernel2_reversegraph(DeleteKernelParams params)
{
  // Print graph dimensions once from thread 0 and also first and last row_num to be deleted
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_kernel] graph_rows=%lld graph_cols=%lld num_ids=%llu first_row=%llu last_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids,
           (unsigned long long)params.row_num[0], (unsigned long long)params.row_num[params.num_ids - 1]);
  }

  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.graph_cols) { return; }

  // identify the current row to be deleted by this thread-block
  auto cur_row = params.row_num[row_idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }

  if (params.deleted_rows[cur_row] != 1) { return; } // skip if not marked deleted
  if (!params.reverse_row_ptr) { return; }

  // find a guaranteed non-deleted neighbour of cur_row to replace deleted-row references.
  // Only thread 0 scans the adjacency list; all others wait at __syncthreads().
  // Using uint32_t to match the graph element type; UINT32_MAX is the "not found" sentinel.
  __shared__ uint32_t backup_replacement_neighbor;
  __shared__ uint32_t s_row_start;
  __shared__ int64_t  s_in_count;
  if (col_idx == 0) {
    s_row_start = params.reverse_row_ptr[cur_row];
    auto row_end = params.reverse_row_ptr[cur_row + 1];
    s_in_count = static_cast<int64_t>(row_end) - static_cast<int64_t>(s_row_start);

    backup_replacement_neighbor = UINT32_MAX; // sentinel: no valid backup found yet
    for (int64_t c = 0; c < params.graph_cols; c++) {
      uint32_t nb = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(nb) < params.graph_rows && params.deleted_rows[nb] != 1) {
        backup_replacement_neighbor = nb;
        break;
      }
    }
    if (backup_replacement_neighbor == UINT32_MAX) {
      printf("[bang_kernel] WARNING: No non-deleted neighbor found for deleted row %llu\n",
             (unsigned long long)cur_row);
    }
  }

  __syncthreads();

  // Each marked forward slot represents an IN node omitted from the reduced CSR.
  for (int64_t col = col_idx; col < s_in_count + params.graph_cols; col += blockDim.x) {
    uint32_t in_node;
    if (col < s_in_count) {
      in_node = params.reverse_graph[s_row_start + static_cast<uint32_t>(col)];
    } else {
      auto forward_col = col - s_in_count;
      if (!(params.bitmask_csr[cur_row] & (uint32_t{1} << forward_col))) { continue; }
      in_node = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + forward_col];
      bool seen = false;
      for (int64_t prev = 0; prev < forward_col; ++prev) {
        if ((params.bitmask_csr[cur_row] & (uint32_t{1} << prev)) &&
            params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + prev] == in_node) {
          seen = true;
          break;
        }
      }
      if (seen) { continue; }
    }
    if (static_cast<int64_t>(in_node) >= params.graph_rows || params.deleted_rows[in_node] == 1) { continue; } // skip invalid or deleted in_nodes
    // scan the adjacency list of in_node to find cur_row and replace it
    for (int64_t c = 0; c < params.graph_cols; ++c) {
      auto off      = in_node * static_cast<uint64_t>(params.graph_cols) + c;
      auto neighbor = params.graph[off];
      if (neighbor == cur_row) {
        // Determine the replacement node and write it into the forward graph.
        // Priority 1: cur_row's neighbor at the same column (spatially close).
        // Priority 2: backup_replacement_neighbor (first live node in cur_row's adj list).
        // Priority 3: in_node's own live neighbors — used when the entire deleted
        //             row's adj list is within the same deletion batch (spatial cluster).
        uint32_t replacement = UINT32_MAX;
        uint32_t candidate = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
        if (static_cast<int64_t>(candidate) < params.graph_rows && params.deleted_rows[candidate] != 1) {
          replacement = candidate;
        } else if (backup_replacement_neighbor != UINT32_MAX) {
          replacement = backup_replacement_neighbor;
        } else {
          // Both primary fallbacks are deleted — scan in_node's own adj list for any live node.
          for (int64_t c_fb = 0; c_fb < params.graph_cols; ++c_fb) {
            uint32_t fb = params.graph[in_node * static_cast<uint64_t>(params.graph_cols) + c_fb];
            if (static_cast<int64_t>(fb) < params.graph_rows && fb != cur_row &&
                params.deleted_rows[fb] != 1) {
              replacement = fb;
              break;
            }
          }
          if (replacement == UINT32_MAX) {
            printf("[bang_kernel] WARNING: No live replacement found for in_node %llu -> cur_row %llu; edge left unchanged.\n",
                   (unsigned long long)in_node, (unsigned long long)cur_row);
          }
        }

        if (replacement != UINT32_MAX) {
          // forward graph update
          params.graph[off] = replacement;
        }
        else
        {
          printf("[bang_kernel] WARNING: No live replacement found for in_node %llu -> cur_row %llu; edge left unchanged.\n",
                 (unsigned long long)in_node, (unsigned long long)cur_row);
        }
    }
  }
}
}




__global__ void cuvs_bang_delete_kernel2_naive(DeleteKernelParams params)
{
  // Print graph dimensions once from thread 0 and also first and last row_num to be deleted
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_kernel] graph_rows=%lld graph_cols=%lld num_ids=%llu first_row=%llu last_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids,
           (unsigned long long)params.row_num[0], (unsigned long long)params.row_num[params.num_ids - 1]);
  }

  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.graph_cols) { return; }

  // identify the current row to be deleted by this thread-block
  auto cur_row = params.row_num[row_idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }

  if (params.deleted_rows[cur_row] != 1) { return; } // skip if not marked deleted

  // find a guaranteed non-deleted neighbour of cur_row to replace deleted-row references.
  // Only thread 0 scans the adjacency list; all others wait at __syncthreads().
  // Using uint32_t to match the graph element type; UINT32_MAX is the "not found" sentinel.
  __shared__ uint32_t backup_replacement_neighbor ;
  if (col_idx == 0) {
    backup_replacement_neighbor = UINT32_MAX; // sentinel: no valid backup found yet
    for (int64_t c = 0; c < params.graph_cols; c++) {
      uint32_t nb = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(nb) < params.graph_rows && params.deleted_rows[nb] != 1) {
        backup_replacement_neighbor = nb;
        break;
      }
    }
    if (backup_replacement_neighbor == UINT32_MAX) {
      printf("[bang_kernel] WARNING: No non-deleted neighbor found for deleted row %llu\n",
             (unsigned long long)cur_row);
    }
  }

  __syncthreads();

  //uint32_t circular_counter = 0;
  // scan the entire graph to find the occurrence of cur_row
  for (int64_t col = col_idx; col < params.graph_cols; col += blockDim.x) {
  for (int64_t row = 0; row < params.graph_rows; row++) {
    if (params.deleted_rows[row] == 1)  { continue; } // skip deleted rows

    
      auto neighbor = params.graph[row * static_cast<uint64_t>(params.graph_cols) + col];
      if (neighbor == cur_row) {
        
        
        //uint32_t cur_row_neighbour = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + circular_counter];
        //if (params.deleted_rows[cur_row_neighbour] != 1){
          // Replace the deleted-node reference with a live neighbor from the deleted row.
          {
            uint32_t candidate = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + col];
            if (static_cast<int64_t>(candidate) < params.graph_rows && params.deleted_rows[candidate] != 1) {
              params.graph[row * static_cast<uint64_t>(params.graph_cols) + col] = candidate;
            } else if (backup_replacement_neighbor != UINT32_MAX) {
              params.graph[row * static_cast<uint64_t>(params.graph_cols) + col] = backup_replacement_neighbor;
            }
            // else: no live node available; leave the slot as-is (graph is severely degraded)
          }


          // NOTE: no break here — multiple rows can have cur_row at the same column
          // position, so we must continue scanning all rows for this column.
          //cur_row_neighbour;
          //if (++circular_counter >= params.graph_cols ) circular_counter = 0;
        //  break; // go to next neighbor
        //} else {
        //    if (++circular_counter >= params.graph_cols ) circular_counter = 0;
        //}
      
      } // end if neighbor match
    }  // end for cols  
  } // end for rows

    #if 0
      uint32_t temp_iter = 0;
      while (temp_iter++ < params.graph_cols-1) {
        uint32_t cur_neighbour = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + temp_iter];
        if (params.deleted_rows[cur_neighbour] != 1) {
          // Copy adjacency list of a live neighbor into the deleted row.
          for (int64_t col = 0; col < params.graph_cols; col++) {
            uint32_t candidate = params.graph[cur_neighbour * static_cast<uint64_t>(params.graph_cols) + col];
            if ((params.deleted_rows[candidate] != 1)) {
              params.graph[(cur_row * static_cast<uint64_t>(params.graph_cols)) + col] = candidate;
            } else {
              params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + col] = 1;
            }
          }
          break;
        }
      } // end while
    #endif
}




void cuvs_bang_kernel_init()
{

}

void launch_cuvs_bang_build_reverse_graph_kernel(const uint32_t* graph,
                                                 int64_t graph_rows,
                                                 int64_t graph_cols,
                                                 uint32_t* reverse_graph,
                                                 int64_t reverse_graph_cols,
                                                 const uint8_t* deleted_rows,
                                                 uint32_t* reverse_row_ptr,
                                                 uint32_t* reverse_counts)
{
  if (!graph || !reverse_graph || !reverse_row_ptr || !reverse_counts) { return; }
  if (graph_rows <= 0 || graph_cols <= 0 || reverse_graph_cols <= 0) { return; }
  // TODO: Support multiword forward-edge bitmasks when graph_cols exceeds 32.
  assert(graph_cols <= 32 && "reverse CSR supports at most 32 forward neighbors per row");

  auto reverse_capacity = static_cast<uint64_t>(graph_rows) * static_cast<uint64_t>(reverse_graph_cols);
  RAFT_CUDA_TRY(cudaMemset(reverse_graph, 0xFF, reverse_capacity * sizeof(uint32_t)));

  uint32_t* d_skipped_invalid_dst = nullptr;
  uint32_t* d_skipped_deleted_src = nullptr;
  uint32_t* d_skipped_deleted_dst = nullptr;
  RAFT_CUDA_TRY(cudaMemset(reverse_counts, 0, static_cast<size_t>(graph_rows) * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(reverse_row_ptr, 0, static_cast<size_t>(graph_rows + 1) * sizeof(uint32_t)));

  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_skipped_invalid_dst), sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_skipped_deleted_src), sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_skipped_deleted_dst), sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(d_skipped_invalid_dst, 0, sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(d_skipped_deleted_src, 0, sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(d_skipped_deleted_dst, 0, sizeof(uint32_t)));

  uint32_t threads = static_cast<uint32_t>(graph_cols > 1024 ? 1024 : graph_cols);
  if (threads == 0) {
    RAFT_CUDA_TRY(cudaFree(d_skipped_invalid_dst));
    RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_src));
    RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_dst));
    return;
  }

  constexpr uint32_t kMaxBlocks = 10000;
  auto blocks = static_cast<uint32_t>(graph_rows < static_cast<int64_t>(kMaxBlocks)
                                        ? graph_rows
                                        : static_cast<int64_t>(kMaxBlocks));
  if (blocks == 0) {
    RAFT_CUDA_TRY(cudaFree(d_skipped_invalid_dst));
    RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_src));
    RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_dst));
    return;
  }

  auto* timing_env = std::getenv("CUVS_BENCH_TIME_REVERSE_COUNT_KERNEL");
  bool time_count  = timing_env && std::strcmp(timing_env, "0") != 0;
  cudaEvent_t count_start{};
  cudaEvent_t count_stop{};
  if (time_count) {
    RAFT_CUDA_TRY(cudaEventCreate(&count_start));
    RAFT_CUDA_TRY(cudaEventCreate(&count_stop));
    RAFT_CUDA_TRY(cudaEventRecord(count_start));
  }

  cuvs_bang_count_reverse_graph_kernel<<<blocks, threads>>>(graph,
                                                            graph_rows,
                                                            graph_cols,
                                                            deleted_rows,
                                                            reverse_counts,
                                                            d_skipped_invalid_dst,
                                                            d_skipped_deleted_src,
                                                            d_skipped_deleted_dst);

  if (time_count) {
    float count_kernel_ms = 0.0f;
    RAFT_CUDA_TRY(cudaEventRecord(count_stop));
    RAFT_CUDA_TRY(cudaEventSynchronize(count_stop));
    RAFT_CUDA_TRY(cudaEventElapsedTime(&count_kernel_ms, count_start, count_stop));
    std::printf("[bang][timing] count_reverse_graph_kernel=%.3f ms\n", count_kernel_ms);
    RAFT_CUDA_TRY(cudaEventDestroy(count_start));
    RAFT_CUDA_TRY(cudaEventDestroy(count_stop));
  }

  // Build canonical CSR row pointers:
  //   row_ptr[0] = 0
  //   row_ptr[i+1] = sum(counts[0..i])
  // We use InclusiveSum into row_ptr+1 to directly produce the inclusive prefix.
  void* d_scan_tmp = nullptr;
  size_t scan_tmp_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    d_scan_tmp, scan_tmp_bytes, reverse_counts, reverse_row_ptr + 1, static_cast<int>(graph_rows)));
  RAFT_CUDA_TRY(cudaMalloc(&d_scan_tmp, scan_tmp_bytes));
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    d_scan_tmp, scan_tmp_bytes, reverse_counts, reverse_row_ptr + 1, static_cast<int>(graph_rows)));
  RAFT_CUDA_TRY(cudaFree(d_scan_tmp));

 #if 0
  // Debug: print total reverse edges from CSR tail pointer.
  uint32_t h_total_reverse_edges = 0;
  RAFT_CUDA_TRY(cudaMemcpy(&h_total_reverse_edges,
                           reverse_row_ptr + graph_rows,
                           sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));  
  std::printf("[bang] total_reverse_edges=%u\n", h_total_reverse_edges);
#endif
  // Keep the CUDA allocation alive through shutdown; destroying it after RMM teardown can call
  // a resource whose dynamic type has already been destroyed.
  static auto* write_offsets_buf = new std::shared_ptr<rmm::device_buffer>();
  auto write_offsets_bytes = static_cast<size_t>(graph_rows) * sizeof(uint32_t);
  if (!*write_offsets_buf || (*write_offsets_buf)->size() < write_offsets_bytes) {
    *write_offsets_buf = std::make_shared<rmm::device_buffer>(write_offsets_bytes,
                                                              rmm::cuda_stream_view{});
  }
  auto* d_reverse_write_offsets = static_cast<uint32_t*>((*write_offsets_buf)->data());
  RAFT_CUDA_TRY(cudaMemcpy(d_reverse_write_offsets,
                           reverse_row_ptr,
                           static_cast<size_t>(graph_rows) * sizeof(uint32_t),
                           cudaMemcpyDeviceToDevice));

  cuvs_bang_fill_reverse_graph_kernel<<<blocks, threads>>>(graph,
                                                           graph_rows,
                                                           graph_cols,
                                                           deleted_rows,
                                                           reverse_graph,
                                                           d_reverse_write_offsets);

  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
#if 0
  uint32_t h_skipped_invalid_dst = 0;
  uint32_t h_skipped_deleted_src = 0;
  uint32_t h_skipped_deleted_dst = 0;
  RAFT_CUDA_TRY(cudaMemcpy(
    &h_skipped_invalid_dst, d_skipped_invalid_dst, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  RAFT_CUDA_TRY(cudaMemcpy(
    &h_skipped_deleted_src, d_skipped_deleted_src, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  RAFT_CUDA_TRY(cudaMemcpy(
    &h_skipped_deleted_dst, d_skipped_deleted_dst, sizeof(uint32_t), cudaMemcpyDeviceToHost));

  // Debug consistency check:
  // counted reverse edges must match total valid forward edges consumed by count kernel.
  auto total_forward_slots = static_cast<uint64_t>(graph_rows) * static_cast<uint64_t>(graph_cols);
  auto skipped_total       = static_cast<uint64_t>(h_skipped_deleted_src) +
                       static_cast<uint64_t>(h_skipped_invalid_dst) +
                       static_cast<uint64_t>(h_skipped_deleted_dst);
  auto expected_reverse_edges = total_forward_slots >= skipped_total
                                  ? (total_forward_slots - skipped_total)
                                  : 0ULL;
  if (expected_reverse_edges != static_cast<uint64_t>(h_total_reverse_edges)) {
    std::printf(
      "[bang][WARN] reverse edge mismatch: csr_total=%u expected_valid_forward_edges=%llu (rows=%lld cols=%lld skipped_deleted_src=%u skipped_invalid_dst=%u skipped_deleted_dst=%u)\n",
      h_total_reverse_edges,
      static_cast<unsigned long long>(expected_reverse_edges),
      static_cast<long long>(graph_rows),
      static_cast<long long>(graph_cols),
      h_skipped_deleted_src,
      h_skipped_invalid_dst,
      h_skipped_deleted_dst);
  }

  // Consolidated post-build diagnostic: check reverse edge totals against
  // allocated reverse-graph capacity (in edge slots).
  auto reverse_capacity_edges = reverse_capacity;
  if (static_cast<uint64_t>(h_total_reverse_edges) > reverse_capacity_edges) {
    std::printf(
      "[bang][WARN] reverse capacity overflow risk: csr_total=%u capacity_edges=%llu (rows=%lld rev_cols=%lld)\n",
      h_total_reverse_edges,
      static_cast<unsigned long long>(reverse_capacity_edges),
      static_cast<long long>(graph_rows),
      static_cast<long long>(reverse_graph_cols));
  }
  if (expected_reverse_edges > reverse_capacity_edges) {
    std::printf(
      "[bang][WARN] reverse capacity too small for expected edges: expected_valid_forward_edges=%llu capacity_edges=%llu (rows=%lld cols=%lld rev_cols=%lld)\n",
      static_cast<unsigned long long>(expected_reverse_edges),
      static_cast<unsigned long long>(reverse_capacity_edges),
      static_cast<long long>(graph_rows),
      static_cast<long long>(graph_cols),
      static_cast<long long>(reverse_graph_cols));
  }
  std::printf(
    "[bang][post_diag] reverse edges: csr_total=%u expected_valid_forward_edges=%llu capacity_edges=%llu\n",
    h_total_reverse_edges,
    static_cast<unsigned long long>(expected_reverse_edges),
    static_cast<unsigned long long>(reverse_capacity_edges));

  if (h_skipped_invalid_dst > 0 || h_skipped_deleted_src > 0 || h_skipped_deleted_dst > 0) {
    std::printf(
      "[bang] reverse_graph build skipped invalid_dst=%u deleted_src=%u deleted_dst=%u (rows=%lld fwd_cols=%lld rev_cols=%lld)\n",
      h_skipped_invalid_dst,
      h_skipped_deleted_src,
      h_skipped_deleted_dst,
      static_cast<long long>(graph_rows),
      static_cast<long long>(graph_cols),
      static_cast<long long>(reverse_graph_cols));
  }
#endif
  RAFT_CUDA_TRY(cudaFree(d_skipped_invalid_dst));
  RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_src));
  RAFT_CUDA_TRY(cudaFree(d_skipped_deleted_dst));
}

void launch_cuvs_bang_delete_kernel(const uint64_t* ids,
                                    size_t num_ids,
                                    const uint32_t* graph_ptr,
                                    int64_t graph_rows,
                                    int64_t graph_cols,
                                    const std::shared_ptr<rmm::device_buffer>& d_deleted_rows,
                                    const void* dataset,
                                    int64_t dataset_stride,
                                    int64_t dataset_dim,
                                    ReverseStageDataType dataset_type,
                                    ReverseStageMetric metric,
                                    DeleteReverseGraphMode reverse_graph_mode,
                                    uint32_t* reverse_graph,
                                    int64_t reverse_graph_cols,
                                    uint32_t* reverse_row_ptr,
                                    uint32_t* reverse_counts,
                                    uint32_t* reduced_graph,
                                    uint32_t* reduced_row_ptr,
                                    uint32_t* reduced_counts,
                                    uint32_t* bitmask_csr)
{
  (void)reduced_graph;
  if (num_ids == 0) { return; }
  if (graph_rows <= 0 || graph_cols <= 0) { return; }
  if (static_cast<uint64_t>(graph_rows) * graph_cols > UINT32_MAX) {
    throw std::runtime_error("reverse CSR 32-bit row pointers cannot represent all graph edges");
  }
  auto* mutable_graph_ptr = const_cast<uint32_t*>(graph_ptr);
  auto* deleted_rows      = static_cast<uint8_t*>(d_deleted_rows->data());
  if (reverse_graph_mode != DeleteReverseGraphMode::kReducedCsrDelta &&
      reverse_graph_mode != DeleteReverseGraphMode::kBaseCsrWithDelta &&
      reverse_graph_mode != DeleteReverseGraphMode::kBaseCsrNoDelta) {
    throw std::runtime_error("Unsupported delete reverse graph mode");
  }
  log_delete_reverse_graph_mode(reverse_graph_mode);

  uint64_t* device_ids = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&device_ids), num_ids * sizeof(uint64_t)));
  try {
    RAFT_CUDA_TRY(cudaMemcpy(device_ids, ids, num_ids * sizeof(uint64_t), cudaMemcpyHostToDevice));
    if (reverse_graph_mode == DeleteReverseGraphMode::kBaseCsrNoDelta) {
      reverse_naive_delete(mutable_graph_ptr,
                           graph_rows,
                           graph_cols,
                           deleted_rows,
                           device_ids,
                           num_ids);
      reverse_stage_invalidate();
    } else {
      auto* validation_env = std::getenv("CUVS_BENCH_VALIDATE_REDUCED_CSR");
      auto validation = validation_env ? ReverseStageValidation::kBatch
                   : ReverseStageValidation::kDisabled;
      if (validation_env && std::strcmp(validation_env, "0") == 0) {
        validation = ReverseStageValidation::kDisabled;
      } else if (validation_env && std::strcmp(validation_env, "2") == 0) {
        validation = ReverseStageValidation::kAllRows;
      }

      if (validation != ReverseStageValidation::kDisabled) {
        if (!reverse_graph || !reverse_row_ptr || !reverse_counts) {
          throw std::runtime_error("ReverseStage validation requires baseline reverse CSR buffers");
        }
        launch_cuvs_bang_build_reverse_graph_kernel(mutable_graph_ptr,
                                                    graph_rows,
                                                    graph_cols,
                                                    reverse_graph,
                                                    reverse_graph_cols,
                                                    deleted_rows,
                                                    reverse_row_ptr,
                                                    reverse_counts);
      }

      ReverseStageBuffers buffers{reduced_row_ptr,
                                  reduced_counts,
                                  bitmask_csr,
                                  reverse_graph,
                                  reverse_row_ptr};
      reverse_stage_delete(mutable_graph_ptr,
                           graph_rows,
                           graph_cols,
                           deleted_rows,
                           dataset,
                           dataset_stride,
                           dataset_dim,
                           dataset_type,
                           metric,
                           device_ids,
                           num_ids,
                           buffers,
                           validation,
                           reverse_graph_mode == DeleteReverseGraphMode::kBaseCsrWithDelta);
    }
  } catch (...) {
    cudaFree(device_ids);
    throw;
  }
  RAFT_CUDA_TRY(cudaFree(device_ids));
  if (grand_cagra_verbose_logging_enabled()) {
    std::printf("[bang] delete processed=%zu ids\n", num_ids);
  }
}



__global__ void cuvs_bang_delete_kernel2_BFS_shm(DeleteKernelParams params,
                                                 uint32_t* frontier_curr_all,
                                                 uint32_t* frontier_next_all,
                                                 int* frontier_size_all,
                                                 int* next_size_all,
                                                 int64_t frontier_capacity)
{
  // Print graph dimensions once from thread 0 and also first and last row_num to be deleted
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_kernel] graph_rows=%lld graph_cols=%lld num_ids=%llu first_row=%llu last_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids,
           (unsigned long long)params.row_num[0], (unsigned long long)params.row_num[params.num_ids - 1]);
  }

  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.graph_cols) { return; }

  // identify the current row to be deleted by this thread-block
  auto cur_row = params.row_num[row_idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }

  if (params.deleted_rows[cur_row] != 1) { return; } // skip if not marked deleted

  auto block_offset = static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(frontier_capacity);
  auto* frontier_curr = frontier_curr_all + block_offset;
  auto* frontier_next = frontier_next_all + block_offset;
  auto* frontier_size = frontier_size_all + row_idx;
  auto* next_size     = next_size_all + row_idx;

  // Diagnostics: count IN-edge replacements discovered by BFS.
  __shared__ unsigned long long bfs_in_edges_count;
  if (col_idx == 0) {
    bfs_in_edges_count    = 0;
  }
  __syncthreads();

  // find a guaranteed non-deleted neighbour of cur_row to replace deleted-row references.
  // Only thread 0 scans the adjacency list; all others wait at __syncthreads().
  // Using uint32_t to match the graph element type; UINT32_MAX is the "not found" sentinel.
  __shared__ uint32_t backup_replacement_neighbor ;
  if (col_idx == 0) {
    backup_replacement_neighbor = UINT32_MAX; // sentinel: no valid backup found yet
    for (int64_t c = 0; c < params.graph_cols; c++) {
      uint32_t nb = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(nb) < params.graph_rows && params.deleted_rows[nb] != 1) {
        backup_replacement_neighbor = nb;
        break;
      }
    }
    if (backup_replacement_neighbor == UINT32_MAX) {
      printf("[bang_kernel] WARNING: No non-deleted neighbor found for deleted row %llu\n",
             (unsigned long long)cur_row);
    }
  }

  __syncthreads();
#if 0
  // Ground truth: linear scan over the full graph for incoming references to cur_row.
  for (int64_t col = col_idx; col < params.graph_cols; col += blockDim.x) {
    unsigned long long local_hits = 0;
    for (int64_t row = 0; row < params.graph_rows; ++row) {
      auto neighbor = params.graph[row * static_cast<uint64_t>(params.graph_cols) + col];
      if (neighbor == cur_row) { ++local_hits; }
    }
    if (local_hits > 0) { atomicAdd(&linear_in_edges_count, local_hits); }
  }
  #endif
  __syncthreads();

  // Bounded BFS over candidate rows likely to contain incoming references to cur_row.
  // This avoids a full O(graph_rows * graph_cols) scan per deleted row.
  constexpr int kBfsLevels      = 2;

  if (col_idx == 0) {
    *frontier_size = 0;
    *next_size     = 0;
    for (int64_t c = 0; c < params.graph_cols && *frontier_size < frontier_capacity; ++c) {
      uint32_t seed = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(seed) >= params.graph_rows) { continue; }
      if (seed == cur_row || params.deleted_rows[seed] == 1) { continue; }
      frontier_curr[(*frontier_size)++] = seed;
    }
  }
  __syncthreads();

  for (int level = 0; level < kBfsLevels; ++level) {
    int curr_size = *frontier_size;
    if (curr_size == 0) { break; }

    for (int node_pos = col_idx; node_pos < curr_size; node_pos += blockDim.x) {
      uint32_t node = frontier_curr[node_pos];
      if (static_cast<int64_t>(node) >= params.graph_rows || params.deleted_rows[node] == 1) {
        // log this as a warning, but continue processing other nodes in the frontier
       /* printf("[bang_kernel][WARNING] BFS frontier node %llu is invalid or deleted; skipping.\n",
               (unsigned long long)node);*/
        continue;
      }

      // Each thread owns a distinct frontier node and scans its full adjacency list.
      unsigned long long local_bfs_hits = 0;
      for (int64_t col = 0; col < params.graph_cols; ++col) {
        auto off      = node * static_cast<uint64_t>(params.graph_cols) + col;
        auto neighbor = params.graph[off];

        if (static_cast<int64_t>(neighbor) < params.graph_rows && neighbor != cur_row &&
            params.deleted_rows[neighbor] != 1) {
          int pos = atomicAdd(next_size, 1);
          if (pos < frontier_capacity) 
          { 
            frontier_next[pos] = neighbor; 
          }
          else
          {
            /* printf("[bang_kernel][WARNING] BFS frontier capacity exceeded for deleted row %llu; some neighbors may not be processed.\n",
                   (unsigned long long)cur_row);*/
          }
        }

        if (neighbor == cur_row) {
          ++local_bfs_hits;
          uint32_t candidate = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + col];
          if (static_cast<int64_t>(candidate) < params.graph_rows && params.deleted_rows[candidate] != 1) {
            params.graph[off] = candidate;
          } else if (backup_replacement_neighbor != UINT32_MAX) {
            params.graph[off] = backup_replacement_neighbor;
          }
        }
      }
      if (local_bfs_hits > 0) { atomicAdd(&bfs_in_edges_count, local_bfs_hits); }
    } // end for for current frontier

    __syncthreads();

    // Swap next frontier into current frontier for the next iteration.
    int capped_size = *next_size > frontier_capacity ? static_cast<int>(frontier_capacity)
                                                     : *next_size;
    for (int i = col_idx; i < capped_size; i += blockDim.x) {
      frontier_curr[i] = frontier_next[i];
    }
    __syncthreads();

    if (col_idx == 0) {
      *frontier_size = capped_size;
      *next_size     = 0;
    }
    __syncthreads();
  } // end for BFS levels
#if 0
  if (col_idx == 0 && bfs_in_edges_count != linear_in_edges_count) {
    printf("\n[bang_kernel][WARNING][IN_EDGE_MISMATCH] ***************************************\n");
    printf("[bang_kernel][WARNING][IN_EDGE_MISMATCH] deleted_row=%llu linear_in_edges=%llu bfs_discovered_in_edges=%llu\n",
           (unsigned long long)cur_row,
           (unsigned long long)linear_in_edges_count,
           (unsigned long long)bfs_in_edges_count);
    printf("[bang_kernel][WARNING][IN_EDGE_MISMATCH] BFS did not match linear scan.\n");
    printf("[bang_kernel][WARNING][IN_EDGE_MISMATCH] ***************************************\n\n");
  }

#endif
}

__global__ void cuvs_bang_delete_kernel2_BFS_shm_bkp(DeleteKernelParams params,
                                                 uint32_t* frontier_curr_all,
                                                 uint32_t* frontier_next_all,
                                                 int* frontier_size_all,
                                                 int* next_size_all,
                                                 int64_t frontier_capacity)
{
  // Print graph dimensions once from thread 0 and also first and last row_num to be deleted
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[bang_kernel] graph_rows=%lld graph_cols=%lld num_ids=%llu first_row=%llu last_row=%llu\n",
           (long long)params.graph_rows, (long long)params.graph_cols, (unsigned long long)params.num_ids,
           (unsigned long long)params.row_num[0], (unsigned long long)params.row_num[params.num_ids - 1]);
  }

  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.graph_cols) { return; }

  // identify the current row to be deleted by this thread-block
  auto cur_row = params.row_num[row_idx];

  if (cur_row >= static_cast<uint64_t>(params.graph_rows)) { return; }

  if (params.deleted_rows[cur_row] != 1) { return; } // skip if not marked deleted

  auto block_offset = static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(frontier_capacity);
  auto* frontier_curr = frontier_curr_all + block_offset;
  auto* frontier_next = frontier_next_all + block_offset;
  auto* frontier_size = frontier_size_all + row_idx;
  auto* next_size     = next_size_all + row_idx;

  // find a guaranteed non-deleted neighbour of cur_row to replace deleted-row references.
  // Only thread 0 scans the adjacency list; all others wait at __syncthreads().
  // Using uint32_t to match the graph element type; UINT32_MAX is the "not found" sentinel.
  __shared__ uint32_t backup_replacement_neighbor ;
  if (col_idx == 0) {
    backup_replacement_neighbor = UINT32_MAX; // sentinel: no valid backup found yet
    for (int64_t c = 0; c < params.graph_cols; c++) {
      uint32_t nb = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(nb) < params.graph_rows && params.deleted_rows[nb] != 1) {
        backup_replacement_neighbor = nb;
        break;
      }
    }
    if (backup_replacement_neighbor == UINT32_MAX) {
      printf("[bang_kernel] WARNING: No non-deleted neighbor found for deleted row %llu\n",
             (unsigned long long)cur_row);
    }
  }

  __syncthreads();

  // Bounded BFS over candidate rows likely to contain incoming references to cur_row.
  // This avoids a full O(graph_rows * graph_cols) scan per deleted row.
  constexpr int kBfsLevels      = 8;

  if (col_idx == 0) {
    *frontier_size = 0;
    *next_size     = 0;
    for (int64_t c = 0; c < params.graph_cols && *frontier_size < frontier_capacity; ++c) {
      uint32_t seed = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + c];
      if (static_cast<int64_t>(seed) >= params.graph_rows) { continue; }
      if (seed == cur_row || params.deleted_rows[seed] == 1) { continue; }
      frontier_curr[(*frontier_size)++] = seed;
    }
  }
  __syncthreads();

  for (int level = 0; level < kBfsLevels; ++level) {
    int curr_size = *frontier_size;
    if (curr_size == 0) { break; }

    for (int node_pos = 0; node_pos < curr_size; ++node_pos) {
      uint32_t node = frontier_curr[node_pos];
      if (static_cast<int64_t>(node) >= params.graph_rows || params.deleted_rows[node] == 1) {
        continue;
      }

      // Parallel-in-column replacement for this candidate row.
      for (int64_t col = col_idx; col < params.graph_cols; col += blockDim.x) {
        auto off      = node * static_cast<uint64_t>(params.graph_cols) + col;
        auto neighbor = params.graph[off];
        if (neighbor == cur_row) {
          uint32_t candidate = params.graph[cur_row * static_cast<uint64_t>(params.graph_cols) + col];
          if (static_cast<int64_t>(candidate) < params.graph_rows && params.deleted_rows[candidate] != 1) {
            params.graph[off] = candidate;
          } else if (backup_replacement_neighbor != UINT32_MAX) {
            params.graph[off] = backup_replacement_neighbor;
          }
        }
      }
      __syncthreads();

      // Expand BFS frontier from this node.
      for (int64_t col = col_idx; col < params.graph_cols; col += blockDim.x) {
        uint32_t nb = params.graph[node * static_cast<uint64_t>(params.graph_cols) + col];
        if (static_cast<int64_t>(nb) >= params.graph_rows) { continue; }
        if (nb == cur_row || params.deleted_rows[nb] == 1) { continue; }
        int pos = atomicAdd(next_size, 1);
        if (pos < frontier_capacity) { frontier_next[pos] = nb; }
      }
      __syncthreads();
    }

    // Swap next frontier into current frontier for the next iteration.
    int capped_size = *next_size > frontier_capacity ? static_cast<int>(frontier_capacity)
                                                     : *next_size;
    for (int i = col_idx; i < capped_size; i += blockDim.x) {
      frontier_curr[i] = frontier_next[i];
    }
    __syncthreads();

    if (col_idx == 0) {
      *frontier_size = capped_size;
      *next_size     = 0;
    }
    __syncthreads();
  } // end for BFS levels


}

// Explicit template instantiations for supported types
template void launch_cuvs_bang_insert_kernel<float>(const uint64_t* ids,
                                                     size_t num_ids,
                                                     const uint32_t* graph_ptr,
                                                     int64_t graph_rows,
                                                     int64_t graph_cols,
                                                     const std::shared_ptr<rmm::device_buffer>&
                                                       d_deleted_rows,
                                                     const std::shared_ptr<rmm::device_buffer>&
                                                       d_distance_threshold1,
                                                     const std::shared_ptr<rmm::device_buffer>&
                                                       d_distance_threshold2,
                                                     const float* h_insert_vectors,
                                                     float* d_dataset_vectors,
                                                     int vector_dim,
                                                     const algo_base::index_type* d_search_neighbors,
                                                     const float* d_search_distances,
                                                     int recall_at_k,
                                                     uint32_t* reverse_graph,
                                                     int64_t reverse_graph_cols,
                                                     uint32_t* reverse_counts,
                                                     DeleteReverseGraphMode reverse_graph_mode);

template void launch_cuvs_bang_insert_kernel<half>(const uint64_t* ids,
                                                    size_t num_ids,
                                                    const uint32_t* graph_ptr,
                                                    int64_t graph_rows,
                                                    int64_t graph_cols,
                                                    const std::shared_ptr<rmm::device_buffer>&
                                                      d_deleted_rows,
                                                    const std::shared_ptr<rmm::device_buffer>&
                                                      d_distance_threshold1,
                                                    const std::shared_ptr<rmm::device_buffer>&
                                                      d_distance_threshold2,
                                                    const half* h_insert_vectors,
                                                    half* d_dataset_vectors,
                                                    int vector_dim,
                                                    const algo_base::index_type* d_search_neighbors,
                                                    const float* d_search_distances,
                                                    int recall_at_k,
                                                    uint32_t* reverse_graph,
                                                    int64_t reverse_graph_cols,
                                                    uint32_t* reverse_counts,
                                                    DeleteReverseGraphMode reverse_graph_mode);

template void launch_cuvs_bang_insert_kernel<int8_t>(const uint64_t* ids,
                                                      size_t num_ids,
                                                      const uint32_t* graph_ptr,
                                                      int64_t graph_rows,
                                                      int64_t graph_cols,
                                                      const std::shared_ptr<rmm::device_buffer>&
                                                        d_deleted_rows,
                                                      const std::shared_ptr<rmm::device_buffer>&
                                                        d_distance_threshold1,
                                                      const std::shared_ptr<rmm::device_buffer>&
                                                        d_distance_threshold2,
                                                      const int8_t* h_insert_vectors,
                                                      int8_t* d_dataset_vectors,
                                                      int vector_dim,
                                                      const algo_base::index_type* d_search_neighbors,
                                                      const float* d_search_distances,
                                                      int recall_at_k,
                                                      uint32_t* reverse_graph,
                                                      int64_t reverse_graph_cols,
                                                      uint32_t* reverse_counts,
                                                      DeleteReverseGraphMode reverse_graph_mode);

template void launch_cuvs_bang_insert_kernel<uint8_t>(const uint64_t* ids,
                                                       size_t num_ids,
                                                       const uint32_t* graph_ptr,
                                                       int64_t graph_rows,
                                                       int64_t graph_cols,
                                                       const std::shared_ptr<rmm::device_buffer>&
                                                         d_deleted_rows,
                                                       const std::shared_ptr<rmm::device_buffer>&
                                                         d_distance_threshold1,
                                                       const std::shared_ptr<rmm::device_buffer>&
                                                         d_distance_threshold2,
                                                       const uint8_t* h_insert_vectors,
                                                       uint8_t* d_dataset_vectors,
                                                       int vector_dim,
                                                       const algo_base::index_type* d_search_neighbors,
                                                       const float* d_search_distances,
                                                       int recall_at_k,
                                                       uint32_t* reverse_graph,
                                                       int64_t reverse_graph_cols,
                                                       uint32_t* reverse_counts,
                                                       DeleteReverseGraphMode reverse_graph_mode);


}  // namespace cuvs::bench::detail