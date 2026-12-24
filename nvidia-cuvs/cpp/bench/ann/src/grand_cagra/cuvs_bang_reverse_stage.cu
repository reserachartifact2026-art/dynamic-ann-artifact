/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cuvs_bang_reverse_stage.cuh"
#include "grand_cagra_verbose.hpp"

#include <cuda_fp16.h>
#include <raft/util/cudart_utils.hpp>
#include <cub/cub.cuh>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuvs::bench::detail {

__global__ void reverse_stage_count_base_csr_kernel(const uint32_t* graph,
                                                    int64_t graph_rows,
                                                    int64_t graph_cols,
                                                    const uint8_t* deleted_rows,
                                                    uint32_t* reverse_counts,
                                                    uint32_t* bitmask_csr,
                                                    bool full_csr)
{
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  for (int64_t src_row = blockIdx.x; src_row < graph_rows; src_row += gridDim.x) {
    if (deleted_rows && deleted_rows[src_row] == 1) { continue; }
    for (int64_t col = col_idx; col < graph_cols; col += blockDim.x) {
      auto dst = graph[static_cast<uint64_t>(src_row) * graph_cols + col];
      if (static_cast<int64_t>(dst) >= graph_rows ||
          (deleted_rows && deleted_rows[dst] == 1)) {
        continue;
      }

      bool reciprocal = false;
      for (int64_t out_col = 0; !full_csr && out_col < graph_cols; ++out_col) {
        if (graph[static_cast<uint64_t>(dst) * graph_cols + out_col] == src_row) {
          atomicOr(bitmask_csr + dst, uint32_t{1} << out_col);
          reciprocal = true;
        }
      }
      if (reciprocal) { continue; }

      bool seen = false;
      for (int64_t prev = 0; prev < col; ++prev) {
        if (graph[static_cast<uint64_t>(src_row) * graph_cols + prev] == dst) {
          seen = true;
          break;
        }
      }
      if (!seen) { atomicAdd(reverse_counts + dst, 1U); }
    }
  }
}

__global__ void reverse_stage_fill_base_csr_kernel(const uint32_t* graph,
                                                   int64_t graph_rows,
                                                   int64_t graph_cols,
                                                   const uint8_t* deleted_rows,
                                                   const uint32_t* bitmask_csr,
                                                   uint32_t* reverse_graph,
                                                   uint32_t* reverse_write_offsets,
                                                   bool full_csr)
{
  auto col_idx = static_cast<int64_t>(threadIdx.x);
  for (int64_t src_row = blockIdx.x; src_row < graph_rows; src_row += gridDim.x) {
    if (deleted_rows && deleted_rows[src_row] == 1) { continue; }
    for (int64_t col = col_idx; col < graph_cols; col += blockDim.x) {
      auto dst = graph[static_cast<uint64_t>(src_row) * graph_cols + col];
      if (static_cast<int64_t>(dst) >= graph_rows ||
          (deleted_rows && deleted_rows[dst] == 1)) {
        continue;
      }

      bool reciprocal = false;
      for (int64_t out_col = 0; !full_csr && out_col < graph_cols; ++out_col) {
        if (graph[static_cast<uint64_t>(dst) * graph_cols + out_col] == src_row &&
            (bitmask_csr[dst] & (uint32_t{1} << out_col))) {
          reciprocal = true;
          break;
        }
      }
      if (reciprocal) { continue; }

      bool seen = false;
      for (int64_t prev = 0; prev < col; ++prev) {
        if (graph[static_cast<uint64_t>(src_row) * graph_cols + prev] == dst) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        auto pos = atomicAdd(reverse_write_offsets + dst, 1U);
        reverse_graph[pos] = static_cast<uint32_t>(src_row);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// ReverseStage: incremental IN-neighbor maintenance with a log of CSRs.
// IN(r) = valid entries of r in every CSR + forward entries w of r whose row contains r.
// ---------------------------------------------------------------------------
constexpr uint32_t kReverseStageInvalid   = UINT32_MAX;
constexpr size_t kReverseStageMaxDeltas   = 32;
constexpr unsigned kReverseStageFullWarp  = 0xffffffffu;
enum ReverseStageCounter : int { kTmpCount = 0, kBufCount, kOverflow, kUnresolved, kKept, kDedup, kOverlapFallback, kNumCounters };

bool reverse_stage_stats_enabled()
{
  auto* value = std::getenv("CUVS_BENCH_REVERSE_STAGE_STATS");
  return value && std::strcmp(value, "0") != 0;
}

ReverseStageDeleteRepair reverse_stage_delete_repair()
{
  auto* min_value = std::getenv("CUVS_BENCH_DELETE_MIN_OVERLAP");
  auto* max_value = std::getenv("CUVS_BENCH_DELETE_MAX_OVERLAP");
  if (!min_value && !max_value) { return ReverseStageDeleteRepair::kMaxOverlap; }
  bool min_overlap = min_value && std::strcmp(min_value, "0") != 0;
  bool max_overlap = max_value && std::strcmp(max_value, "0") != 0;
  if ((min_value && std::strcmp(min_value, "0") != 0 && std::strcmp(min_value, "1") != 0) ||
      (max_value && std::strcmp(max_value, "0") != 0 && std::strcmp(max_value, "1") != 0)) {
    throw std::runtime_error("Delete overlap environment variables must be 0 or 1");
  }
  if (min_overlap && max_overlap) {
    throw std::runtime_error("Enable only one of minimum-overlap or maximum-overlap delete repair");
  }
  if (min_overlap) { return ReverseStageDeleteRepair::kMinOverlap; }
  if (max_overlap) { return ReverseStageDeleteRepair::kMaxOverlap; }
  return ReverseStageDeleteRepair::kPosition;
}

struct CsrView {
  const uint32_t* row_ptr;  // null for delta CSRs, which are sorted by dst instead
  const uint32_t* keys;
  uint32_t* vals;
  uint32_t num_edges;
};

struct ReverseStageCtx {
  uint32_t* graph;
  int64_t rows;
  int64_t cols;
  const uint8_t* deleted;
  uint32_t* dirty_bits;
  uint8_t* dirty_rows;
  const CsrView* views;
  int num_views;
  uint32_t* tmp_row;
  uint32_t* tmp_col;
  uint32_t* tmp_val;
  unsigned long long tmp_cap;
  uint32_t* buf_src;
  uint32_t* buf_dst;
  unsigned long long buf_cap;
  unsigned long long* counters;
  bool full_csr;
};

__device__ bool reverse_stage_unlink_in_edge(const ReverseStageCtx& ctx,
                                             uint32_t row,
                                             uint32_t col,
                                             uint32_t new_value);

struct ReverseStageInsertParams {
  const uint64_t* ids;
  size_t num_ids;
  uint32_t* graph;
  int64_t rows;
  int64_t cols;
  uint8_t* deleted;
};

__global__ void reverse_stage_activate_insert_batch_kernel(ReverseStageInsertParams params,
                                                            ReverseStageCtx ctx,
                                                            bool finalize)
{
  auto batch_row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch_row >= params.num_ids) { return; }
  auto row = params.ids[batch_row];
  if (row < static_cast<uint64_t>(params.rows)) {
    if (finalize) {
      ctx.dirty_bits[row] = params.cols >= 32 ? ~uint32_t{0} : (uint32_t{1} << params.cols) - 1;
    } else {
      params.deleted[row] = 0;
      ctx.dirty_rows[row] = 1;
      ctx.dirty_bits[row] = 0;
    }
  }
}

__global__ void reverse_stage_insert_edges_kernel(ReverseStageInsertParams params,
                                                  ReverseStageCtx ctx,
                                                  int64_t reverse_degree)
{
  auto row_idx = blockIdx.x;
  auto col_idx = threadIdx.x;
  if (row_idx >= params.num_ids || col_idx >= params.cols) { return; }

  auto cur_row = params.ids[row_idx];
  if (cur_row >= static_cast<uint64_t>(params.rows)) { return; }

  for (int64_t col = static_cast<int64_t>(col_idx); col < reverse_degree;
       col += static_cast<int64_t>(blockDim.x)) {
    auto neighbor = params.graph[cur_row * static_cast<uint64_t>(params.cols) + col];
    if (static_cast<int64_t>(neighbor) >= params.rows || params.deleted[neighbor] == 1 ||
      neighbor == cur_row) {
      continue;
    }

    bool edge_added = false;
    for (int64_t neighbor_col = 0; neighbor_col < params.cols; ++neighbor_col) {
      auto candidate = params.graph[static_cast<uint64_t>(neighbor) * params.cols + neighbor_col];
      if (static_cast<int64_t>(candidate) >= params.rows || params.deleted[candidate] == 1) {
        continue;
      }
      for (int64_t entry = 0; entry < params.cols; ++entry) {
        if (params.graph[cur_row * static_cast<uint64_t>(params.cols) + entry] == candidate) {
          edge_added = reverse_stage_unlink_in_edge(
            ctx, neighbor, static_cast<uint32_t>(neighbor_col), static_cast<uint32_t>(cur_row));
          break;
        }
      }
      if (edge_added) { break; }
    }
  }
}

__global__ void reverse_stage_mark_deleted_kernel(const uint64_t* ids,
                                                  size_t num_ids,
                                                  int64_t rows,
                                                  uint8_t* deleted,
                                                  uint8_t value)
{
  auto idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_ids) { return; }
  auto row = ids[idx];
  if (row < static_cast<uint64_t>(rows)) { deleted[row] = value; }
}

__global__ void reverse_stage_save_deleted_kernel(const uint64_t* ids,
                                                   size_t num_ids,
                                                   int64_t rows,
                                                   const uint8_t* deleted,
                                                   uint8_t* previous)
{
  auto idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_ids) { return; }
  auto row = ids[idx];
  previous[idx] = row < static_cast<uint64_t>(rows) ? deleted[row] : uint8_t{0xff};
}

__global__ void reverse_stage_restore_deleted_kernel(const uint64_t* ids,
                                                      size_t num_ids,
                                                      int64_t rows,
                                                      uint8_t* deleted,
                                                      const uint8_t* previous)
{
  auto idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_ids) { return; }
  auto row = ids[idx];
  if (row < static_cast<uint64_t>(rows)) { deleted[row] = previous[idx]; }
}

__device__ __forceinline__ void reverse_stage_csr_range(const CsrView& view,
                                                 uint32_t row,
                                                 uint32_t& begin,
                                                 uint32_t& end)
{
  if (view.row_ptr) {
    begin = view.row_ptr[row];
    end   = view.row_ptr[row + 1];
    return;
  }
  uint32_t lo = 0, hi = view.num_edges;
  while (lo < hi) {
    auto mid = (lo + hi) >> 1;
    if (view.keys[mid] < row) { lo = mid + 1; } else { hi = mid; }
  }
  begin = lo;
  hi    = view.num_edges;
  while (lo < hi) {
    auto mid = (lo + hi) >> 1;
    if (view.keys[mid] <= row) { lo = mid + 1; } else { hi = mid; }
  }
  end = lo;
}

__device__ __forceinline__ bool reverse_stage_row_contains(const ReverseStageCtx& ctx, uint32_t row, uint32_t value)
{
  auto base = static_cast<uint64_t>(row) * ctx.cols;
  for (int64_t c = 0; c < ctx.cols; ++c) {
    if (ctx.graph[base + c] == value) { return true; }
  }
  return false;
}

__device__ __forceinline__ void reverse_stage_append_edge(const ReverseStageCtx& ctx, uint32_t src, uint32_t dst)
{
  auto idx = atomicAdd(ctx.counters + kBufCount, 1ULL);
  if (idx < ctx.buf_cap) {
    ctx.buf_src[idx] = src;
    ctx.buf_dst[idx] = dst;
  } else {
    atomicAdd(ctx.counters + kOverflow, 1ULL);
  }
}

// Stages U[pos] = new_value; returns false if (U,pos) already has a pending update.
__device__ bool reverse_stage_unlink_in_edge(const ReverseStageCtx& ctx, uint32_t u, uint32_t pos, uint32_t new_value)
{
  auto bit = uint32_t{1} << pos;
  if (atomicOr(ctx.dirty_bits + u, bit) & bit) { return false; }
  ctx.dirty_rows[u] = 1;

  auto v = ctx.graph[static_cast<uint64_t>(u) * ctx.cols + pos];
  if (!ctx.full_csr && static_cast<int64_t>(v) < ctx.rows && ctx.deleted[v] != 1 && v != u) {
    for (int k = 0; k < ctx.num_views; ++k) {
      uint32_t begin, end;
      reverse_stage_csr_range(ctx.views[k], v, begin, end);
      for (auto i = begin; i < end; ++i) {
        if (ctx.views[k].vals[i] == u) { ctx.views[k].vals[i] = kReverseStageInvalid; }
      }
    }
    uint32_t occ = 0;
    auto v_base  = static_cast<uint64_t>(v) * ctx.cols;
    for (int64_t c = 0; c < ctx.cols; ++c) {
      if (ctx.graph[v_base + c] == u) { occ |= uint32_t{1} << c; }
    }
    // Claim every slot of U in V; if all were already pending, V->U is being removed too.
    if (occ && (atomicOr(ctx.dirty_bits + v, occ) & occ) != occ) { reverse_stage_append_edge(ctx, v, u); }
  }

  auto idx = atomicAdd(ctx.counters + kTmpCount, 1ULL);
  if (idx < ctx.tmp_cap) {
    ctx.tmp_row[idx] = u;
    ctx.tmp_col[idx] = pos;
    ctx.tmp_val[idx] = new_value;
  } else {
    atomicAdd(ctx.counters + kOverflow, 1ULL);
  }
  return true;
}

__global__ void reverse_stage_update_out_edges_kernel(ReverseStageCtx ctx, unsigned long long n)
{
  for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
    ctx.graph[static_cast<uint64_t>(ctx.tmp_row[i]) * ctx.cols + ctx.tmp_col[i]] = ctx.tmp_val[i];
  }
}

// One warp per dirty row; replaces dirty duplicates/self-loops with neighbors of the duplicate.
__global__ void reverse_stage_dedupe_dirty_rows_kernel(ReverseStageCtx ctx)
{
  auto lane        = static_cast<int>(threadIdx.x & 31);
  auto warp        = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  auto num_warps   = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  bool active      = lane < ctx.cols;
  for (int64_t row = warp; row < ctx.rows; row += num_warps) {
    if (ctx.dirty_rows[row] == 0 || ctx.deleted[row] == 1) { continue; }
    auto base  = static_cast<uint64_t>(row) * ctx.cols;
    auto self  = static_cast<uint32_t>(row);
    uint32_t v = active ? ctx.graph[base + lane] : kReverseStageInvalid;
    bool valid = active && static_cast<int64_t>(v) < ctx.rows;
    bool dirty = active && ((ctx.dirty_bits[row] >> lane) & 1u);

    unsigned peers      = __match_any_sync(kReverseStageFullWarp, valid ? v : kReverseStageInvalid);
    unsigned dirty_mask = __ballot_sync(kReverseStageFullWarp, dirty);
    unsigned keepers    = (peers & ~dirty_mask) ? (peers & ~dirty_mask) : peers;
    bool bad            = dirty && valid && (v == self || lane != __ffs(keepers) - 1);
    unsigned bad_mask   = __ballot_sync(kReverseStageFullWarp, bad);
    bool changed        = false;

    while (bad_mask) {
      int target = __ffs(bad_mask) - 1;
      bad_mask &= bad_mask - 1;
      if (lane == 0) { atomicAdd(ctx.counters + kDedup, 1ULL); }
      uint32_t dup   = __shfl_sync(kReverseStageFullWarp, v, target);
      uint32_t found = kReverseStageInvalid;
      for (int hub_lane = -1; hub_lane < ctx.cols && found == kReverseStageInvalid; ++hub_lane) {
        uint32_t hub = hub_lane < 0 ? dup : __shfl_sync(kReverseStageFullWarp, v, hub_lane);
        if (static_cast<int64_t>(hub) >= ctx.rows || (hub_lane >= 0 && hub == dup)) { continue; }
        uint32_t cand =
          active ? ctx.graph[static_cast<uint64_t>(hub) * ctx.cols + lane] : kReverseStageInvalid;
        bool ok = static_cast<int64_t>(cand) < ctx.rows && cand != self && ctx.deleted[cand] != 1;
        for (int k = 0; k < ctx.cols; ++k) {
          if (__shfl_sync(kReverseStageFullWarp, v, k) == cand) { ok = false; }
        }
        unsigned ok_mask = __ballot_sync(kReverseStageFullWarp, ok);
        if (ok_mask) { found = __shfl_sync(kReverseStageFullWarp, cand, __ffs(ok_mask) - 1); }
      }
      if (found == kReverseStageInvalid) {
        if (lane == 0) { atomicAdd(ctx.counters + kUnresolved, 1ULL); }
      } else if (lane == target) {
        v       = found;
        changed = true;
      }
    }
    if (changed) { ctx.graph[base + lane] = v; }
  }
}

__global__ void reverse_stage_link_in_edges_kernel(ReverseStageCtx ctx)
{
  auto lane      = static_cast<int>(threadIdx.x & 31);
  auto warp      = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  auto num_warps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  bool active    = lane < ctx.cols;
  for (int64_t row = warp; row < ctx.rows; row += num_warps) {
    if (ctx.dirty_rows[row] == 0 || ctx.deleted[row] == 1) { continue; }
    auto self  = static_cast<uint32_t>(row);
    uint32_t v = active ? ctx.graph[static_cast<uint64_t>(row) * ctx.cols + lane] : kReverseStageInvalid;
    bool valid = active && static_cast<int64_t>(v) < ctx.rows && v != self && ctx.deleted[v] != 1;
    bool dirty = active && ((ctx.dirty_bits[row] >> lane) & 1u);

    unsigned peers      = __match_any_sync(kReverseStageFullWarp, v);
    unsigned dirty_mask = __ballot_sync(kReverseStageFullWarp, dirty);
    // A clean slot with the same value means the edge is already represented.
    bool first_new = dirty && valid && (peers & ~dirty_mask) == 0 && lane == __ffs(peers) - 1;
    if (first_new && (ctx.full_csr || !reverse_stage_row_contains(ctx, v, self))) {
      reverse_stage_append_edge(ctx, self, v);
    }
  }
}

// Keeps only edges that still exist and are still non-reciprocal after the batch.
__global__ void reverse_stage_filter_edges_kernel(ReverseStageCtx ctx,
                                           unsigned long long n,
                                           uint32_t* keys,
                                           uint32_t* vals)
{
  for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
    auto src = ctx.buf_src[i];
    auto dst = ctx.buf_dst[i];
    if (static_cast<int64_t>(src) >= ctx.rows || static_cast<int64_t>(dst) >= ctx.rows ||
        src == dst || ctx.deleted[src] == 1 || ctx.deleted[dst] == 1) {
      continue;
    }
    if (!reverse_stage_row_contains(ctx, src, dst) ||
      (!ctx.full_csr && reverse_stage_row_contains(ctx, dst, src))) { continue; }
    auto idx  = atomicAdd(ctx.counters + kKept, 1ULL);
    keys[idx] = dst;
    vals[idx] = src;
  }
}

// One block per deleted row D. kCountOnly sizes the temp buffer; otherwise stages repairs.
template <bool kCountOnly>
__global__ void reverse_stage_delete_repair_kernel(ReverseStageCtx ctx,
                                                   const uint64_t* ids,
                                                   size_t num_ids,
                                                   const void* dataset,
                                                   int64_t dataset_stride,
                                                   int64_t dataset_dim,
                                                   ReverseStageDataType dataset_type,
                                                   ReverseStageMetric metric)
{
  if (blockIdx.x >= num_ids) { return; }
  auto d = ids[blockIdx.x];
  if (d >= static_cast<uint64_t>(ctx.rows) || ctx.deleted[d] != 1) { return; }
  auto dead   = static_cast<uint32_t>(d);
  auto d_base = static_cast<uint64_t>(d) * ctx.cols;

  __shared__ uint32_t rhs[32];
  __shared__ int rhs_n;
  if (!kCountOnly && threadIdx.x == 0) {
    int n = 0;
    auto try_add = [&](uint32_t w) {
      if (static_cast<int64_t>(w) >= ctx.rows || w == dead || ctx.deleted[w] == 1) { return; }
      for (int i = 0; i < n; ++i) {
        if (rhs[i] == w) { return; }
      }
      rhs[n++] = w;
    };
    for (int64_t c = 0; c < ctx.cols && n < ctx.cols; ++c) { try_add(ctx.graph[d_base + c]); }
    int direct = n;
    for (int i = 0; i < direct && n < ctx.cols; ++i) {
      auto hub_base = static_cast<uint64_t>(rhs[i]) * ctx.cols;
      for (int64_t c = 0; c < ctx.cols && n < ctx.cols; ++c) { try_add(ctx.graph[hub_base + c]); }
    }
    rhs_n = n;
  }
  __syncthreads();

  unsigned long long local = 0;
  auto process = [&](uint32_t x) {
    if (static_cast<int64_t>(x) >= ctx.rows || x == dead || ctx.deleted[x] == 1) { return; }
    auto x_base = static_cast<uint64_t>(x) * ctx.cols;
    for (int64_t col = 0; col < ctx.cols; ++col) {
      if (ctx.graph[x_base + col] != dead) { continue; }
      if (kCountOnly) {
        ++local;
        continue;
      }
      uint32_t replacement = kReverseStageInvalid;
      if (rhs_n > 0) {
        replacement = rhs[col % rhs_n];
      } else {
        for (int64_t fallback_col = 0; fallback_col < ctx.cols; ++fallback_col) {
          auto candidate = ctx.graph[x_base + fallback_col];
          if (static_cast<int64_t>(candidate) < ctx.rows && candidate != dead &&
              candidate != x && ctx.deleted[candidate] != 1) {
            replacement = candidate;
            break;
          }
        }
      }
      if (replacement == kReverseStageInvalid) {
        atomicAdd(ctx.counters + kUnresolved, 1ULL);
      } else {
        reverse_stage_unlink_in_edge(ctx, x, static_cast<uint32_t>(col), replacement);
      }
    }
  };

  for (int k = 0; k < ctx.num_views; ++k) {
    uint32_t begin, end;
    reverse_stage_csr_range(ctx.views[k], dead, begin, end);
    for (auto entry = begin + threadIdx.x; entry < end; entry += blockDim.x) {
      process(ctx.views[k].vals[entry]);
    }
  }
  for (auto c = static_cast<int64_t>(threadIdx.x); !ctx.full_csr && c < ctx.cols; c += blockDim.x) {
    auto x = ctx.graph[d_base + c];
    if (static_cast<int64_t>(x) < ctx.rows && reverse_stage_row_contains(ctx, x, dead)) { process(x); }
  }
  if (kCountOnly && local) { atomicAdd(ctx.counters + kTmpCount, local); }
}

__global__ void reverse_stage_delete_overlap_kernel(ReverseStageCtx ctx,
                                                    const uint64_t* ids,
                                                    size_t num_ids,
                                                    bool max_overlap)
{
  if (blockIdx.x >= num_ids) { return; }
  auto dead_id = ids[blockIdx.x];
  if (dead_id >= static_cast<uint64_t>(ctx.rows) || ctx.deleted[dead_id] != 1) { return; }
  auto dead = static_cast<uint32_t>(dead_id);
  auto dead_base = dead_id * ctx.cols;
  __shared__ uint32_t candidates[32];
  __shared__ int direct_count;
  __shared__ int candidate_count;
  if (threadIdx.x == 0) {
    int count = 0;
    auto add = [&](uint32_t candidate) {
      if (static_cast<int64_t>(candidate) >= ctx.rows || candidate == dead ||
          ctx.deleted[candidate] == 1) { return; }
      for (int previous = 0; previous < count; ++previous) {
        if (candidates[previous] == candidate) { return; }
      }
      candidates[count++] = candidate;
    };
    for (int64_t col = 0; col < ctx.cols && count < ctx.cols; ++col) {
      add(ctx.graph[dead_base + col]);
    }
    direct_count = count;
    for (int direct = 0; direct < direct_count && count < ctx.cols; ++direct) {
      auto base = static_cast<uint64_t>(candidates[direct]) * ctx.cols;
      for (int64_t col = 0; col < ctx.cols && count < ctx.cols; ++col) {
        add(ctx.graph[base + col]);
      }
    }
    candidate_count = count;
  }
  __syncthreads();

  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int warp_count = blockDim.x >> 5;
  auto process = [&](uint32_t incoming) {
    if (static_cast<int64_t>(incoming) >= ctx.rows || incoming == dead ||
        ctx.deleted[incoming] == 1) { return; }
    auto incoming_base = static_cast<uint64_t>(incoming) * ctx.cols;
    auto neighbor = lane < ctx.cols ? ctx.graph[incoming_base + lane] : kReverseStageInvalid;
    auto dead_slots = __ballot_sync(kReverseStageFullWarp, neighbor == dead);
    if (dead_slots == 0) { return; }
    bool neighbor_live = static_cast<int64_t>(neighbor) < ctx.rows && neighbor != incoming &&
                         ctx.deleted[neighbor] != 1;
    auto live_neighbor = neighbor_live ? neighbor : kReverseStageInvalid;

    // Lane i caches the overlap for direct candidate i; two-hop nodes are fallback only.
    uint32_t own_score = UINT32_MAX;
    for (int candidate_idx = 0; candidate_idx < direct_count; ++candidate_idx) {
      auto candidate = candidates[candidate_idx];
      bool present = __any_sync(kReverseStageFullWarp, neighbor == candidate);
      if (candidate == incoming || present) { continue; }
      auto candidate_base = static_cast<uint64_t>(candidate) * ctx.cols;
      auto value = lane < ctx.cols ? ctx.graph[candidate_base + lane] : kReverseStageInvalid;
      bool valid = static_cast<int64_t>(value) < ctx.rows && value != candidate &&
                   ctx.deleted[value] != 1;
      auto peers = __match_any_sync(kReverseStageFullWarp, valid ? value : kReverseStageInvalid);
      bool unique = valid && lane == __ffs(peers) - 1;
      auto live_count = __popc(__ballot_sync(kReverseStageFullWarp, unique));
      bool common = false;
      for (int col = 0; col < ctx.cols; ++col) {
        auto other = __shfl_sync(kReverseStageFullWarp, live_neighbor, col);
        common = common || (valid && value == other);
      }
      auto overlap = static_cast<uint32_t>(
        __popc(__ballot_sync(kReverseStageFullWarp, unique && common)));
      if (lane == candidate_idx && live_count > 0) {
        own_score = max_overlap ? static_cast<uint32_t>(ctx.cols) - overlap : overlap;
      }
    }

    while (dead_slots) {
      int slot = __ffs(dead_slots) - 1;
      dead_slots &= dead_slots - 1;
      auto own_candidate = lane < direct_count ? candidates[lane] : kReverseStageInvalid;
      uint32_t priority = own_candidate ^ (incoming * 0x9e3779b9u) ^
                          (dead * 0x85ebca6bu) ^ static_cast<uint32_t>(slot);
      priority ^= priority >> 16;
      priority *= 0x7feb352du;
      priority ^= priority >> 15;
      uint32_t best_score = own_score;
      uint32_t best_priority = priority;
      int best_lane = lane;
      for (int offset = 16; offset > 0; offset >>= 1) {
        auto other_score = __shfl_xor_sync(kReverseStageFullWarp, best_score, offset);
        auto other_priority = __shfl_xor_sync(kReverseStageFullWarp, best_priority, offset);
        auto other_lane = __shfl_xor_sync(kReverseStageFullWarp, best_lane, offset);
        if (other_score < best_score ||
          (other_score == best_score &&
             (other_priority < best_priority ||
              (other_priority == best_priority && other_lane < best_lane)))) {
          best_score = other_score;
          best_priority = other_priority;
          best_lane = other_lane;
        }
      }
      bool fallback = best_score == UINT32_MAX;
      uint32_t replacement = kReverseStageInvalid;
      if (!fallback) {
        replacement = candidates[best_lane];
      } else if (candidate_count > 0) {
        replacement = candidates[slot % candidate_count];
      } else {
        for (int col = 0; col < ctx.cols; ++col) {
          auto value = __shfl_sync(kReverseStageFullWarp, live_neighbor, col);
          if (value != kReverseStageInvalid && value != dead) {
            replacement = value;
            break;
          }
        }
      }
      int staged = 0;
      if (lane == 0) {
        if (replacement == kReverseStageInvalid) {
          atomicAdd(ctx.counters + kUnresolved, 1ULL);
        } else {
          staged = reverse_stage_unlink_in_edge(ctx, incoming, static_cast<uint32_t>(slot), replacement);
          if (staged && fallback) { atomicAdd(ctx.counters + kOverlapFallback, 1ULL); }
        }
      }
      staged = __shfl_sync(kReverseStageFullWarp, staged, 0);
      if (staged && !fallback && lane == best_lane) { own_score = UINT32_MAX; }
    }
  };

  for (int view_idx = 0; view_idx < ctx.num_views; ++view_idx) {
    uint32_t begin, end;
    reverse_stage_csr_range(ctx.views[view_idx], dead, begin, end);
    for (auto entry = begin + warp; entry < end; entry += warp_count) {
      auto incoming = __shfl_sync(kReverseStageFullWarp, ctx.views[view_idx].vals[entry], 0);
      process(incoming);
    }
  }
  for (auto col = static_cast<int64_t>(warp); !ctx.full_csr && col < ctx.cols; col += warp_count) {
    auto incoming = ctx.graph[dead_base + col];
    process(incoming);
  }
}

__global__ void reverse_stage_unlink_deleted_rows_kernel(ReverseStageCtx ctx, const uint64_t* ids, size_t num_ids)
{
  if (blockIdx.x >= num_ids) { return; }
  auto d = ids[blockIdx.x];
  if (d >= static_cast<uint64_t>(ctx.rows) || ctx.deleted[d] != 1) { return; }
  auto dead = static_cast<uint32_t>(d);
  for (int k = 0; k < ctx.num_views; ++k) {
    uint32_t begin, end;
    reverse_stage_csr_range(ctx.views[k], dead, begin, end);
    for (auto i = begin + threadIdx.x; i < end; i += blockDim.x) {
      ctx.views[k].vals[i] = kReverseStageInvalid;
    }
  }
  for (auto c = static_cast<int64_t>(threadIdx.x); c < ctx.cols; c += blockDim.x) {
    auto x = ctx.graph[static_cast<uint64_t>(d) * ctx.cols + c];
    if (static_cast<int64_t>(x) >= ctx.rows || x == dead) { continue; }
    for (int k = 0; k < ctx.num_views; ++k) {
      uint32_t begin, end;
      reverse_stage_csr_range(ctx.views[k], x, begin, end);
      for (auto i = begin; i < end; ++i) {
        if (ctx.views[k].vals[i] == dead) { ctx.views[k].vals[i] = kReverseStageInvalid; }
      }
    }
  }
}

// Two-way set comparison of IN(row) against the naive baseline CSR. ids == nullptr checks all rows.
__global__ void reverse_stage_validate_in_nodes_kernel(const uint64_t* ids,
                                                size_t num_rows,
                                                ReverseStageCtx ctx,
                                                const uint32_t* baseline,
                                                const uint32_t* baseline_row_ptr,
                                                unsigned long long* error)
{
  for (auto idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_rows;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    auto row64 = ids ? ids[idx] : static_cast<uint64_t>(idx);
    if (row64 >= static_cast<uint64_t>(ctx.rows) || ctx.deleted[row64] == 1) { continue; }
    auto row = static_cast<uint32_t>(row64);

    auto in_baseline = [&](uint32_t src) {
      for (auto i = baseline_row_ptr[row]; i < baseline_row_ptr[row + 1]; ++i) {
        if (baseline[i] == src) { return true; }
      }
      return false;
    };
    auto in_csrs = [&](uint32_t src) {
      for (int k = 0; k < ctx.num_views; ++k) {
        uint32_t begin, end;
        reverse_stage_csr_range(ctx.views[k], row, begin, end);
        for (auto i = begin; i < end; ++i) {
          if (ctx.views[k].vals[i] == src) { return true; }
        }
      }
      return false;
    };
    auto forward_in = [&](uint32_t src) {
      return reverse_stage_row_contains(ctx, row, src) && reverse_stage_row_contains(ctx, src, row);
    };
    auto report = [&](uint32_t src, unsigned long long reason) {
      if (atomicCAS(error, ~0ULL, static_cast<unsigned long long>(row)) == ~0ULL) {
        error[1] = src;
        error[2] = reason;
      }
    };

    bool ok = true;
    for (auto i = baseline_row_ptr[row]; ok && i < baseline_row_ptr[row + 1]; ++i) {
      auto src = baseline[i];
      if (static_cast<int64_t>(src) >= ctx.rows || ctx.deleted[src] == 1) { continue; }
      if (!in_csrs(src) && (ctx.full_csr || !forward_in(src))) { report(src, 1); ok = false; }
    }
    for (int k = 0; ok && k < ctx.num_views; ++k) {
      uint32_t begin, end;
      reverse_stage_csr_range(ctx.views[k], row, begin, end);
      for (auto i = begin; ok && i < end; ++i) {
        auto src = ctx.views[k].vals[i];
        if (ctx.full_csr &&
          (src == kReverseStageInvalid || static_cast<int64_t>(src) >= ctx.rows ||
           ctx.deleted[src] == 1 || !reverse_stage_row_contains(ctx, src, row))) { continue; }
        if (src != kReverseStageInvalid && !in_baseline(src)) { report(src, 2); ok = false; }
      }
    }
    auto base = static_cast<uint64_t>(row) * ctx.cols;
    for (int64_t c = 0; !ctx.full_csr && ok && c < ctx.cols; ++c) {
      auto src = ctx.graph[base + c];
      if (static_cast<int64_t>(src) >= ctx.rows || ctx.deleted[src] == 1) { continue; }
      if (reverse_stage_row_contains(ctx, src, row) && !in_baseline(src)) { report(src, 3); ok = false; }
    }
  }
}

// Allocates from the current RMM resource: the bench pool otherwise absorbs memory freed by cudaFree.
template <typename T>
struct DevBuf {
  std::shared_ptr<rmm::device_buffer> buf;
  T* p     = nullptr;
  size_t n = 0;
  T* reserve(size_t need)
  {
    if (need > n) {
      buf.reset();
      buf = std::make_shared<rmm::device_buffer>(need * sizeof(T), rmm::cuda_stream_view{});
      p   = static_cast<T*>(buf->data());
      n   = need;
    }
    return p;
  }
  void release()
  {
    buf.reset();
    p = nullptr;
    n = 0;
  }
};

struct ReverseStageDelta {
  DevBuf<uint32_t> keys;
  DevBuf<uint32_t> vals;
  uint32_t num_edges = 0;
};

struct ReverseStageState {
  const uint32_t* graph = nullptr;
  int64_t rows          = 0;
  int64_t cols          = 0;
  DevBuf<uint32_t> dirty_bits;
  DevBuf<uint8_t> dirty_rows;
  DevBuf<unsigned long long> counters;
  DevBuf<uint32_t> tmp_row, tmp_col, tmp_val, buf_src, buf_dst, keys_in, vals_in;
  DevBuf<uint8_t> previous_deleted;
  DevBuf<CsrView> views;
  DevBuf<uint8_t> scan_tmp;
  unsigned long long tmp_cap = 0;
  unsigned long long buf_cap = 0;
  bool base_ready            = false;
  bool full_csr              = false;
  uint32_t* base_row_ptr     = nullptr;
  uint32_t* base_counts      = nullptr;
  uint32_t* base_bitmask     = nullptr;
  DevBuf<uint32_t> base_vals;
  uint32_t base_edges          = 0;
  std::vector<ReverseStageDelta> deltas;
};

// Intentionally leaked: destroying CUDA buffers after context teardown at exit is unsafe.
ReverseStageState& reverse_stage_state()
{
  static auto* state = new ReverseStageState();
  return *state;
}

void reverse_stage_release_deltas(ReverseStageState& st)
{
  for (auto& delta : st.deltas) {
    delta.keys.release();
    delta.vals.release();
  }
  st.deltas.clear();
}

void reverse_stage_invalidate()
{
  auto& st = reverse_stage_state();
  reverse_stage_release_deltas(st);
  st.base_ready = false;
  if (st.rows > 0) {
    RAFT_CUDA_TRY(cudaMemset(st.dirty_bits.p, 0, static_cast<size_t>(st.rows) * sizeof(uint32_t)));
    RAFT_CUDA_TRY(cudaMemset(st.dirty_rows.p, 0, static_cast<size_t>(st.rows) * sizeof(uint8_t)));
  }
}

ReverseStageState& reverse_stage_prepare(const uint32_t* graph, int64_t rows, int64_t cols,
                                          bool full_csr)
{
  if (cols > 32) { throw std::runtime_error("ReverseStage dirty bitmask requires graph_cols <= 32"); }
  auto& st = reverse_stage_state();
  if (st.graph != graph || st.rows != rows || st.cols != cols || st.full_csr != full_csr) {
    reverse_stage_release_deltas(st);
    st.base_ready = false;
    st.graph      = graph;
    st.rows       = rows;
    st.cols       = cols;
    st.full_csr   = full_csr;
    RAFT_CUDA_TRY(cudaMemset(st.dirty_bits.reserve(rows), 0, rows * sizeof(uint32_t)));
    RAFT_CUDA_TRY(cudaMemset(st.dirty_rows.reserve(rows), 0, rows * sizeof(uint8_t)));
  }
  st.counters.reserve(kNumCounters);
  return st;
}

uint32_t reverse_stage_build_base_csr(const uint32_t* graph,
                                      int64_t graph_rows,
                                      int64_t graph_cols,
                                      const uint8_t* deleted_rows,
                                      DevBuf<uint32_t>& reverse_graph,
                                      uint32_t* reverse_row_ptr,
                                      uint32_t* reverse_counts,
                                      uint32_t* bitmask_csr,
                                      bool full_csr);

// Consolidates all deltas by rebuilding the base CSR from the forward graph.
void reverse_stage_rebuild_base(ReverseStageState& st, const uint8_t* deleted)
{
  reverse_stage_release_deltas(st);
  st.base_edges = reverse_stage_build_base_csr(st.graph,
                                               st.rows,
                                               st.cols,
                                               deleted,
                                               st.base_vals,
                                               st.base_row_ptr,
                                               st.base_counts,
                                               st.base_bitmask,
                                               st.full_csr);
  st.base_ready = true;
}

int reverse_stage_upload_views(ReverseStageState& st)
{
  std::vector<CsrView> host;
  if (st.base_ready) { host.push_back({st.base_row_ptr, nullptr, st.base_vals.p, st.base_edges}); }
  for (auto& delta : st.deltas) {
    host.push_back({nullptr, delta.keys.p, delta.vals.p, delta.num_edges});
  }
  if (!host.empty()) {
    RAFT_CUDA_TRY(cudaMemcpy(st.views.reserve(host.size()),
                             host.data(),
                             host.size() * sizeof(CsrView),
                             cudaMemcpyHostToDevice));
  }
  return static_cast<int>(host.size());
}

ReverseStageCtx reverse_stage_begin_batch(ReverseStageState& st,
                             uint8_t* deleted,
                             int num_views,
                             unsigned long long tmp_cap,
                             unsigned long long buf_cap)
{
  st.tmp_cap = tmp_cap;
  st.buf_cap = buf_cap;
  st.tmp_row.reserve(tmp_cap + 1);
  st.tmp_col.reserve(tmp_cap + 1);
  st.tmp_val.reserve(tmp_cap + 1);
  st.buf_src.reserve(buf_cap + 1);
  st.buf_dst.reserve(buf_cap + 1);
  RAFT_CUDA_TRY(cudaMemset(st.counters.p, 0, kNumCounters * sizeof(unsigned long long)));
  return ReverseStageCtx{const_cast<uint32_t*>(st.graph), st.rows,      st.cols,      deleted,
                   st.dirty_bits.p,                 st.dirty_rows.p, st.views.p, num_views,
                   st.tmp_row.p,                    st.tmp_col.p, st.tmp_val.p, tmp_cap,
                   st.buf_src.p,                    st.buf_dst.p, buf_cap,      st.counters.p,
                   st.full_csr};
}

void reverse_stage_read_counters(const ReverseStageState& st, unsigned long long* out)
{
  RAFT_CUDA_TRY(cudaMemcpy(
    out, st.counters.p, kNumCounters * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
}

uint32_t reverse_stage_grid(unsigned long long work, uint32_t per_block)
{
  auto blocks = (work + per_block - 1) / per_block;
  return static_cast<uint32_t>(blocks < 1 ? 1 : (blocks > 8192 ? 8192 : blocks));
}

// UpdateOUTEdge -> dedupe -> linkINEdges.
void reverse_stage_apply_updates(ReverseStageState& st, const ReverseStageCtx& ctx)
{
  unsigned long long counters[kNumCounters];
  reverse_stage_read_counters(st, counters);
  auto n = counters[kTmpCount] < st.tmp_cap ? counters[kTmpCount] : st.tmp_cap;
  if (n > 0) { reverse_stage_update_out_edges_kernel<<<reverse_stage_grid(n, 256), 256>>>(ctx, n); }
  // eight rows per thread block
  auto row_blocks = reverse_stage_grid(static_cast<unsigned long long>(st.rows), 8);
  reverse_stage_dedupe_dirty_rows_kernel<<<row_blocks, 256>>>(ctx);
  reverse_stage_link_in_edges_kernel<<<row_blocks, 256>>>(ctx);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

// Builds a delta CSR from edge buffer1 and clears the dirty state.
void reverse_stage_commit(ReverseStageState& st, const ReverseStageCtx& ctx, const char* tag)
{
  unsigned long long counters[kNumCounters];
  reverse_stage_read_counters(st, counters);
  RAFT_CUDA_TRY(cudaMemset(st.dirty_bits.p, 0, st.rows * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(st.dirty_rows.p, 0, st.rows * sizeof(uint8_t)));
  if (counters[kOverflow] > 0) {
    throw std::runtime_error(std::string("ReverseStage ") + tag + " buffer overflow: staged=" +
                             std::to_string(counters[kTmpCount]) + "/" +
                             std::to_string(st.tmp_cap) + " edges=" +
                             std::to_string(counters[kBufCount]) + "/" +
                             std::to_string(st.buf_cap));
  }

  unsigned long long kept = 0;
  auto buffered           = counters[kBufCount];
  if (st.base_ready && buffered > 0) {
    reverse_stage_filter_edges_kernel<<<reverse_stage_grid(buffered, 256), 256>>>(
      ctx, buffered, st.keys_in.reserve(buffered), st.vals_in.reserve(buffered));
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    reverse_stage_read_counters(st, counters);
    kept = counters[kKept];
  }
  if (kept > 0) {
    ReverseStageDelta delta;
    delta.num_edges = static_cast<uint32_t>(kept);
    delta.keys.reserve(kept);
    delta.vals.reserve(kept);
    size_t scan_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  scan_bytes,
                                                  st.keys_in.p,
                                                  delta.keys.p,
                                                  st.vals_in.p,
                                                  delta.vals.p,
                                                  static_cast<int>(kept)));
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(st.scan_tmp.reserve(scan_bytes + 1),
                                                  scan_bytes,
                                                  st.keys_in.p,
                                                  delta.keys.p,
                                                  st.vals_in.p,
                                                  delta.vals.p,
                                                  static_cast<int>(kept)));
    st.deltas.push_back(delta);
  }
  if (reverse_stage_stats_enabled()) {
    size_t free_bytes = 0, total_bytes = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::printf("[bang][reverse_stage][%s] staged=%llu buffered=%llu delta_edges=%llu deltas=%zu "
                "unresolved=%llu dedup=%llu overlap_fallback=%llu gpu_free_mb=%zu mode=%s\n",
                tag,
                counters[kTmpCount],
                buffered,
                kept,
                st.deltas.size(),
                counters[kUnresolved],
                counters[kDedup],
                counters[kOverlapFallback],
                free_bytes >> 20,
                st.full_csr ? "basecsr_delta" : "reducedcsr_delta");
  }
}

uint32_t reverse_stage_build_base_csr(const uint32_t* graph,
                                      int64_t graph_rows,
                                      int64_t graph_cols,
                                      const uint8_t* deleted_rows,
                                      DevBuf<uint32_t>& reverse_graph,
                                      uint32_t* reverse_row_ptr,
                                      uint32_t* reverse_counts,
                                      uint32_t* bitmask_csr,
                                      bool full_csr)
{
  if (!graph || !reverse_row_ptr || !reverse_counts || !bitmask_csr ||
      graph_rows <= 0 || graph_cols <= 0) {
    throw std::runtime_error("reduced reverse CSR requires allocated graph and row buffers");
  }
  assert(graph_cols <= 32 && "bitmask_csr supports at most 32 forward neighbors per row");
  if (graph_cols > 32) { throw std::runtime_error("reduced reverse CSR requires graph_cols <= 32"); }

  RAFT_CUDA_TRY(cudaMemset(reverse_counts, 0, graph_rows * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(reverse_row_ptr, 0, (graph_rows + 1) * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(bitmask_csr, 0, graph_rows * sizeof(uint32_t)));

  auto blocks = static_cast<uint32_t>(graph_rows < 10000 ? graph_rows : 10000);
  auto threads = static_cast<uint32_t>(graph_cols);
  reverse_stage_count_base_csr_kernel<<<blocks, threads>>>(
    graph, graph_rows, graph_cols, deleted_rows, reverse_counts, bitmask_csr, full_csr);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  void* scan_tmp = nullptr;
  size_t scan_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    scan_tmp, scan_bytes, reverse_counts, reverse_row_ptr + 1, static_cast<int>(graph_rows)));
  RAFT_CUDA_TRY(cudaMalloc(&scan_tmp, scan_bytes));
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    scan_tmp, scan_bytes, reverse_counts, reverse_row_ptr + 1, static_cast<int>(graph_rows)));
  RAFT_CUDA_TRY(cudaFree(scan_tmp));

  uint32_t used = 0;
  RAFT_CUDA_TRY(cudaMemcpy(
    &used, reverse_row_ptr + graph_rows, sizeof(used), cudaMemcpyDeviceToHost));
  if (reverse_stage_stats_enabled()) {
    std::printf("[bang][reverse_stage][base_csr] used=%u slots (%llu bytes)\n",
                used,
                static_cast<unsigned long long>(used) * sizeof(uint32_t));
  }
  // Headroom so consolidation rebuilds rarely free and reallocate the base.
  if (reverse_graph.n < static_cast<size_t>(used) + 1) {
    reverse_graph.reserve(static_cast<size_t>(used) + used / 8 + 1);
  }
  if (used == 0) { return 0; }

  // Counts are no longer needed after the scan, so reuse them as write offsets.
  auto* write_offsets = reverse_counts;
  RAFT_CUDA_TRY(cudaMemcpy(write_offsets,
                           reverse_row_ptr,
                           graph_rows * sizeof(uint32_t),
                           cudaMemcpyDeviceToDevice));
  reverse_stage_fill_base_csr_kernel<<<blocks, threads>>>(graph,
                                                                   graph_rows,
                                                                   graph_cols,
                                                                   deleted_rows,
                                                                   bitmask_csr,
                                                                   reverse_graph.p,
                                                                   write_offsets,
                                                                   full_csr);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  return used;
}

void reverse_stage_bind_buffers(ReverseStageState& st, ReverseStageBuffers buffers)
{
  if (buffers.base_row_ptr) { st.base_row_ptr = buffers.base_row_ptr; }
  if (buffers.base_counts) { st.base_counts = buffers.base_counts; }
  if (buffers.reciprocal_bitmask) { st.base_bitmask = buffers.reciprocal_bitmask; }
}

void reverse_stage_validate(const ReverseStageState& st,
                            const ReverseStageCtx& ctx,
                            const uint64_t* ids,
                            size_t num_ids,
                            ReverseStageBuffers buffers,
                            ReverseStageValidation validation)
{
  if (validation == ReverseStageValidation::kDisabled) { return; }
  if (!buffers.validation_reverse || !buffers.validation_row_ptr) {
    throw std::runtime_error("ReverseStage validation requires baseline reverse CSR buffers");
  }

  auto all_rows = validation == ReverseStageValidation::kAllRows;
  auto check_rows = all_rows ? static_cast<size_t>(st.rows) : num_ids;
  unsigned long long* error = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&error), 3 * sizeof(unsigned long long)));
  RAFT_CUDA_TRY(cudaMemset(error, 0xFF, 3 * sizeof(unsigned long long)));
  reverse_stage_validate_in_nodes_kernel<<<reverse_stage_grid(check_rows, 128), 128>>>(
    all_rows ? nullptr : ids,
    check_rows,
    ctx,
    buffers.validation_reverse,
    buffers.validation_row_ptr,
    error);
  auto launch_status = cudaPeekAtLastError();
  if (launch_status != cudaSuccess) {
    cudaFree(error);
    RAFT_CUDA_TRY(launch_status);
  }

  unsigned long long result[3];
  auto copy_status = cudaMemcpy(result, error, sizeof(result), cudaMemcpyDeviceToHost);
  cudaFree(error);
  RAFT_CUDA_TRY(copy_status);
  if (result[0] != ~0ULL) {
    const char* reason = result[2] == 1 ? "missing from CSRs and verified forward scan"
                       : result[2] == 2 ? "CSR has extra neighbor"
                                        : "forward scan has extra neighbor";
    throw std::runtime_error("ReverseStage IN-neighbor mismatch: row=" +
                             std::to_string(result[0]) + " neighbor=" +
                             std::to_string(result[1]) + " reason=" + reason);
  }
}

void reverse_stage_insert(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids,
                          ReverseStageBuffers buffers,
                          bool full_csr)
{
  if (num_ids == 0) { return; }
  if (!graph || !deleted_rows || !device_ids || graph_rows <= 0 || graph_cols <= 0) {
    throw std::runtime_error("ReverseStage insert requires graph, deleted mask, IDs, and dimensions");
  }
  auto reverse_degree = std::min<int64_t>(32, graph_cols);
  if (const char* value = std::getenv("CUVS_BENCH_INSERT_REVERSE_DEGREE")) {
    char* end = nullptr;
    auto parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 1 || parsed > graph_cols) {
      throw std::runtime_error("CUVS_BENCH_INSERT_REVERSE_DEGREE must be in [1, graph degree]");
    }
    reverse_degree = static_cast<int64_t>(parsed);
  }
  if (grand_cagra_verbose_logging_enabled()) {
    std::printf("[bang][insert_reverse_ablation] reverse_degree=%lld graph_degree=%lld\n",
                static_cast<long long>(reverse_degree), static_cast<long long>(graph_cols));
  }

  auto& st = reverse_stage_prepare(graph, graph_rows, graph_cols, full_csr);
  bool buffers_changed = (buffers.base_row_ptr && st.base_row_ptr != buffers.base_row_ptr) ||
                         (buffers.base_counts && st.base_counts != buffers.base_counts) ||
                         (buffers.reciprocal_bitmask &&
                          st.base_bitmask != buffers.reciprocal_bitmask);
  reverse_stage_bind_buffers(st, buffers);
  if (st.base_ready && (buffers_changed || st.deltas.size() >= kReverseStageMaxDeltas)) {
    reverse_stage_rebuild_base(st, deleted_rows);
  }

  auto num_views = reverse_stage_upload_views(st);
  auto tmp_cap = static_cast<unsigned long long>(num_ids) * graph_cols;
  auto ctx = reverse_stage_begin_batch(st, deleted_rows, num_views, tmp_cap, 4 * tmp_cap);
  ReverseStageInsertParams params{device_ids, num_ids, graph, graph_rows, graph_cols, deleted_rows};
  reverse_stage_activate_insert_batch_kernel<<<static_cast<uint32_t>((num_ids + 255) / 256), 256>>>(
    params, ctx, false);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  auto threads = static_cast<uint32_t>(reverse_degree);
  reverse_stage_insert_edges_kernel<<<static_cast<uint32_t>(num_ids), threads>>>(
    params, ctx, reverse_degree);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  reverse_stage_activate_insert_batch_kernel<<<static_cast<uint32_t>((num_ids + 255) / 256), 256>>>(
    params, ctx, true);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  reverse_stage_apply_updates(st, ctx);
  reverse_stage_commit(st, ctx, "insert");
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
}

void reverse_stage_delete(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const void* dataset,
                          int64_t dataset_stride, // not used 
                          int64_t dataset_dim,
                          ReverseStageDataType dataset_type,
                          ReverseStageMetric metric,
                          const uint64_t* device_ids,
                          size_t num_ids,
                          ReverseStageBuffers buffers,
                          ReverseStageValidation validation,
                          bool full_csr)
{
  if (num_ids == 0) { return; }
  if (!graph || !deleted_rows || !dataset || !device_ids || graph_rows <= 0 || graph_cols <= 0 ||
      graph_cols > 32 || dataset_stride < dataset_dim || dataset_dim <= 0 ||
      !buffers.base_row_ptr || !buffers.base_counts || !buffers.reciprocal_bitmask) {
    throw std::runtime_error("ReverseStage delete requires graph, IDs, dimensions, and base CSR buffers");
  }
  auto repair = reverse_stage_delete_repair();
  if (grand_cagra_verbose_logging_enabled()) {
    if (repair == ReverseStageDeleteRepair::kMaxOverlap) {
      std::printf("[bang][reverse_stage][delete_max_overlap_repair] ids=%zu\n", num_ids);
    } else if (repair == ReverseStageDeleteRepair::kMinOverlap) {
      std::printf("[bang][reverse_stage][delete_min_overlap_repair] ids=%zu\n", num_ids);
    } else {
      std::printf("[bang][reverse_stage][delete_position_repair] ids=%zu\n", num_ids);
    }
  }
  if (static_cast<uint64_t>(graph_rows) * graph_cols > UINT32_MAX) {
    throw std::runtime_error("ReverseStage CSR row pointers cannot represent all graph edges");
  }

  auto& st = reverse_stage_prepare(graph, graph_rows, graph_cols, full_csr);
  bool buffers_changed = st.base_row_ptr != buffers.base_row_ptr ||
                         st.base_counts != buffers.base_counts ||
                         st.base_bitmask != buffers.reciprocal_bitmask;
  reverse_stage_bind_buffers(st, buffers);
  if (!st.base_ready || buffers_changed || st.deltas.size() >= kReverseStageMaxDeltas) {
    reverse_stage_rebuild_base(st, deleted_rows);
  }
  auto num_views = reverse_stage_upload_views(st);
  auto validation_ctx = reverse_stage_begin_batch(st, deleted_rows, num_views, 0, 0);
  reverse_stage_validate(st, validation_ctx, device_ids, num_ids, buffers, validation);

  auto mark_blocks = static_cast<uint32_t>((num_ids + 255) / 256);
  auto* previous_deleted = st.previous_deleted.reserve(num_ids);
  reverse_stage_save_deleted_kernel<<<mark_blocks, 256>>>(
    device_ids, num_ids, graph_rows, deleted_rows, previous_deleted);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  reverse_stage_mark_deleted_kernel<<<mark_blocks, 256>>>(
    device_ids, num_ids, graph_rows, deleted_rows, uint8_t{1});
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  constexpr uint32_t repair_threads = 128;
  auto count_ctx = reverse_stage_begin_batch(st, deleted_rows, num_views, 0, 0);
  reverse_stage_delete_repair_kernel<true><<<static_cast<uint32_t>(num_ids), repair_threads>>>(
    count_ctx, device_ids, num_ids, dataset, dataset_stride, dataset_dim, dataset_type, metric);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  unsigned long long counters[kNumCounters];
  reverse_stage_read_counters(st, counters);
  auto slots = counters[kTmpCount];

  auto ctx = reverse_stage_begin_batch(st, deleted_rows, num_views, slots, 3 * slots);
  auto* timing_env = std::getenv("CUVS_BENCH_REPAIR_TIMING");
  const bool timing = timing_env && std::strcmp(timing_env, "0") != 0;
  auto t0 = std::chrono::steady_clock::now();
  auto lap = [&]() {
    if (!timing) { return 0.0; }
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    t0 = t1;
    return ms;
  };
  if (repair != ReverseStageDeleteRepair::kPosition) {
    reverse_stage_delete_overlap_kernel<<<static_cast<uint32_t>(num_ids), repair_threads>>>(
      ctx, device_ids, num_ids, repair == ReverseStageDeleteRepair::kMaxOverlap);
  } else {
    reverse_stage_delete_repair_kernel<false><<<static_cast<uint32_t>(num_ids), repair_threads>>>(
      ctx, device_ids, num_ids, dataset, dataset_stride, dataset_dim, dataset_type, metric);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  reverse_stage_read_counters(st, counters);
  if (counters[kUnresolved] > 0) {
    reverse_stage_restore_deleted_kernel<<<mark_blocks, 256>>>(
      device_ids, num_ids, graph_rows, deleted_rows, previous_deleted);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    reverse_stage_invalidate();
    throw std::runtime_error("ReverseStage delete aborted: no live replacement exists for " +
                             std::to_string(counters[kUnresolved]) + " graph edges");
  }
  double t_repair = lap();
  reverse_stage_apply_updates(st, ctx);
  double t_apply = lap();
  reverse_stage_unlink_deleted_rows_kernel<<<static_cast<uint32_t>(num_ids), repair_threads>>>(
    ctx, device_ids, num_ids);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  double t_unlink = lap();
  reverse_stage_commit(st, ctx, "delete");
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  double t_commit = lap();
  if (timing) {
    std::printf("[bang][reverse_stage][delete_timing] repair=%.2f apply=%.2f unlink=%.2f commit=%.2f ms\n",
                t_repair, t_apply, t_unlink, t_commit);
  }
}



}  // namespace cuvs::bench::detail
