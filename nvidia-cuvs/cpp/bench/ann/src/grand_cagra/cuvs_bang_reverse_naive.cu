/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cuvs_bang_reverse_naive.cuh"
#include "cuvs_bang_reverse_stage.cuh"

#include <cub/cub.cuh>
#include <raft/util/cudart_utils.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace cuvs::bench::detail {
namespace {

struct NaiveFallbackCounters {
  uint64_t unresolved;
  uint32_t affected_count;
  uint32_t exceptional_count;
  uint64_t local_slots;
  uint64_t global_slots;
};

template <typename T>
struct ScratchBuffer {
  std::shared_ptr<rmm::device_buffer> buffer;
  T* data{};
  size_t capacity{};

  T* reserve(size_t count)
  {
    if (count > capacity) {
      buffer = std::make_shared<rmm::device_buffer>(
        std::max<size_t>(count, 1) * sizeof(T), rmm::cuda_stream_view{});
      data     = static_cast<T*>(buffer->data());
      capacity = count;
    }
    return data;
  }
};

struct ReverseNaiveState {
  ScratchBuffer<uint32_t> counts;
  ScratchBuffer<uint32_t> row_ptr;
  ScratchBuffer<uint32_t> write_offsets;
  ScratchBuffer<uint32_t> entries;
  ScratchBuffer<uint32_t> replacements;
  ScratchBuffer<NaiveFallbackCounters> fallback_counters;
  ScratchBuffer<uint32_t> affected_flags;
  ScratchBuffer<uint32_t> affected_rows;
  ScratchBuffer<uint32_t> exceptional_rows;
  ScratchBuffer<uint8_t> previous_deleted;
  ScratchBuffer<uint8_t> scan_temp;
};

ReverseNaiveState& reverse_naive_state()
{
  static auto* state = new ReverseNaiveState();
  return *state;
}

__device__ __forceinline__ bool naive_is_live(uint32_t node,
                                               int64_t rows,
                                               const uint8_t* deleted)
{
  return static_cast<int64_t>(node) < rows && (!deleted || deleted[node] == 0);
}

__global__ void reverse_naive_count_kernel(const uint32_t* graph,
                                           int64_t rows,
                                           int64_t cols,
                                           const uint8_t* deleted,
                                           uint32_t* counts)
{
  auto row_lane = static_cast<int64_t>(blockIdx.x);
  auto col_lane = static_cast<int64_t>(threadIdx.x);
  for (int64_t src = row_lane; src < rows; src += static_cast<int64_t>(gridDim.x)) {
    if (deleted && deleted[src] != 0) { continue; }
    for (int64_t col = col_lane; col < cols; col += static_cast<int64_t>(blockDim.x)) {
      auto dst = graph[static_cast<uint64_t>(src) * cols + col];
      if (naive_is_live(dst, rows, deleted)) { atomicAdd(counts + dst, 1U); }
    }
  }
}

__global__ void reverse_naive_fill_kernel(const uint32_t* graph,
                                          int64_t rows,
                                          int64_t cols,
                                          const uint8_t* deleted,
                                          uint32_t* entries,
                                          uint32_t* write_offsets)
{
  auto row_lane = static_cast<int64_t>(blockIdx.x);
  auto col_lane = static_cast<int64_t>(threadIdx.x);
  for (int64_t src = row_lane; src < rows; src += static_cast<int64_t>(gridDim.x)) {
    if (deleted && deleted[src] != 0) { continue; }
    for (int64_t col = col_lane; col < cols; col += static_cast<int64_t>(blockDim.x)) {
      auto dst = graph[static_cast<uint64_t>(src) * cols + col];
      if (!naive_is_live(dst, rows, deleted)) { continue; }
      auto pos = atomicAdd(write_offsets + dst, 1U);
      entries[pos] = static_cast<uint32_t>(src);
    }
  }
}

__global__ void reverse_naive_save_deleted_kernel(const uint64_t* ids,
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

__global__ void reverse_naive_set_deleted_kernel(const uint64_t* ids,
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

__global__ void reverse_naive_restore_deleted_kernel(const uint64_t* ids,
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

__device__ __forceinline__ bool naive_row_contains(const uint32_t* graph,
                                                    int64_t cols,
                                                    uint32_t row,
                                                    uint32_t value,
                                                    int64_t ignored_col)
{
  auto base = static_cast<uint64_t>(row) * cols;
  for (int64_t col = 0; col < cols; ++col) {
    if (col != ignored_col && graph[base + col] == value) { return true; }
  }
  return false;
}

__device__ __forceinline__ uint32_t naive_hash_priority(uint32_t candidate,
                                                        uint32_t incoming,
                                                        uint32_t dead,
                                                        uint32_t slot)
{
  uint32_t value = candidate ^ (incoming * 0x9e3779b9u) ^ (dead * 0x85ebca6bu) ^ slot;
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  return value;
}

__device__ uint32_t naive_choose_position_replacement(const uint32_t* graph,
                                                      int64_t rows,
                                                      int64_t cols,
                                                      const uint8_t* deleted,
                                                      uint32_t dead,
                                                      uint32_t incoming,
                                                      int64_t slot,
                                                      const uint32_t* candidates,
                                                      int candidate_count)
{
  for (int offset = 0; offset < candidate_count; ++offset) {
    auto candidate = candidates[(slot + offset) % candidate_count];
    if (candidate != incoming && naive_is_live(candidate, rows, deleted) &&
        !naive_row_contains(graph, cols, incoming, candidate, slot)) {
      return candidate;
    }
  }

  auto base = static_cast<uint64_t>(incoming) * cols;
  for (int64_t col = 0; col < cols; ++col) {
    auto candidate = graph[base + col];
    if (candidate != dead && candidate != incoming && naive_is_live(candidate, rows, deleted) &&
        !naive_row_contains(graph, cols, incoming, candidate, slot)) {
      return candidate;
    }
  }
  return UINT32_MAX;
}

__device__ void naive_preflight_overlap_row(const uint32_t* graph,
                                                     int64_t rows,
                                                     int64_t cols,
                                                     const uint8_t* deleted,
                                                     uint32_t dead,
                                                     uint32_t incoming,
                                                     const uint32_t* direct,
                                                     int direct_count,
                                                     const uint32_t* candidates,
                                                     int candidate_count,
                                                     bool maximize,
                                                     uint32_t* replacements,
                                                     uint64_t* unresolved)
{
  constexpr unsigned full_warp = 0xffffffffu;
  auto lane = static_cast<int>(threadIdx.x & 31);
  if (!naive_is_live(incoming, rows, deleted) || incoming == dead) { return; }
  auto incoming_base = static_cast<uint64_t>(incoming) * cols;
  auto neighbor = lane < cols ? graph[incoming_base + lane] : UINT32_MAX;
  auto dead_slots = __ballot_sync(full_warp, lane < cols && neighbor == dead);
  if (dead_slots == 0) { return; }
  uint32_t own_score = UINT32_MAX;
  for (int candidate_idx = 0; candidate_idx < direct_count; ++candidate_idx) {
    auto candidate = direct[candidate_idx];
    bool present = __any_sync(full_warp, lane < cols && neighbor == candidate);
    if (candidate == incoming || present) { continue; }
    auto base = static_cast<uint64_t>(candidate) * cols;
    auto value = lane < cols ? graph[base + lane] : UINT32_MAX;
    bool valid = lane < cols && value != candidate && naive_is_live(value, rows, deleted);
    auto peers = __match_any_sync(full_warp, valid ? value : UINT32_MAX);
    bool unique = valid && lane == __ffs(peers) - 1;
    auto live_count = __popc(__ballot_sync(full_warp, unique));
    bool common = false;
    for (int col = 0; col < cols; ++col) {
      auto other = __shfl_sync(full_warp, neighbor, col);
      common = common || (valid && value != dead && value == other);
    }
    auto overlap = static_cast<uint32_t>(__popc(__ballot_sync(full_warp, unique && common)));
    if (lane == candidate_idx && live_count > 0) {
      own_score = maximize ? static_cast<uint32_t>(cols) - overlap : overlap;
    }
  }
  while (dead_slots) {
    auto slot = __ffs(dead_slots) - 1;
    dead_slots &= dead_slots - 1;
    auto own_candidate = lane < direct_count ? direct[lane] : UINT32_MAX;
    auto best_score = own_score;
    auto best_priority = naive_hash_priority(own_candidate, incoming, dead,
                                             static_cast<uint32_t>(slot));
    auto best_lane = lane;
    for (int offset = 16; offset > 0; offset >>= 1) {
      auto other_score = __shfl_xor_sync(full_warp, best_score, offset);
      auto other_priority = __shfl_xor_sync(full_warp, best_priority, offset);
      auto other_lane = __shfl_xor_sync(full_warp, best_lane, offset);
      if (other_score < best_score ||
          (other_score == best_score &&
           (other_priority < best_priority ||
            (other_priority == best_priority && other_lane < best_lane)))) {
        best_score = other_score;
        best_priority = other_priority;
        best_lane = other_lane;
      }
    }
    if (lane == 0) {
      auto replacement = best_score != UINT32_MAX
                           ? direct[best_lane]
                           : naive_choose_position_replacement(graph, rows, cols, deleted,
                                                                dead, incoming, slot,
                                                                candidates, candidate_count);
      if (replacement == UINT32_MAX) {
        atomicAdd(reinterpret_cast<unsigned long long*>(unresolved), 1ULL);
      } else {
        replacements[incoming_base + slot] = replacement;
      }
    }
  }
}

__global__ void reverse_naive_preflight_kernel(const uint32_t* graph,
                                               int64_t rows,
                                               int64_t cols,
                                               const uint8_t* deleted,
                                               const uint64_t* ids,
                                               size_t num_ids,
                                               const uint32_t* row_ptr,
                                               const uint32_t* entries,
                                               ReverseStageDeleteRepair repair,
                                               uint32_t* replacements,
                                               uint64_t* unresolved,
                                               uint32_t* affected_flags,
                                               uint32_t* affected_rows,
                                               NaiveFallbackCounters* counters)
{
  auto batch_idx = static_cast<size_t>(blockIdx.x);
  if (batch_idx >= num_ids) { return; }
  auto dead_id = ids[batch_idx];
  if (dead_id >= static_cast<uint64_t>(rows) || deleted[dead_id] == 0) { return; }
  auto dead = static_cast<uint32_t>(dead_id);
  auto begin = row_ptr[dead];
  auto end = row_ptr[dead + 1];

  __shared__ uint32_t direct[32];
  __shared__ uint32_t candidates[32];
  __shared__ int direct_count;
  __shared__ int candidate_count;
  if (threadIdx.x == 0) {
    int count = 0;
    auto add = [&](uint32_t candidate, bool allow_deleted) {
      if (static_cast<int64_t>(candidate) >= rows || candidate == dead ||
          (!allow_deleted && deleted[candidate] != 0)) {
        return;
      }
      for (int previous = 0; previous < count; ++previous) {
        if (candidates[previous] == candidate) { return; }
      }
      candidates[count++] = candidate;
    };
    for (int64_t col = 0; col < cols && count < cols; ++col) {
      auto candidate = graph[dead_id * cols + col];
      auto previous_count = count;
      add(candidate, false);
      if (count != previous_count) { direct[count - 1] = candidate; }
    }
    direct_count = count;
    auto direct_size = direct_count;
    for (int idx = 0; idx < direct_size && count < cols; ++idx) {
      auto base = static_cast<uint64_t>(direct[idx]) * cols;
      for (int64_t col = 0; col < cols && count < cols; ++col) {
        add(graph[base + col], false);
      }
    }
    candidate_count = count;
  }
  __syncthreads();

  if (repair != ReverseStageDeleteRepair::kPosition) {
    auto lane = static_cast<int>(threadIdx.x & 31);
    auto warp = static_cast<uint32_t>(threadIdx.x >> 5);
    auto warp_count = static_cast<uint32_t>(blockDim.x >> 5);
    for (auto entry = begin + warp; entry < end; entry += warp_count) {
      auto incoming = __shfl_sync(0xffffffffu, entries[entry], 0);
      bool duplicate_source = false;
       for (auto previous = static_cast<uint64_t>(begin) + lane;
         previous < entry; previous += 32) {
        if (entries[previous] == incoming) { duplicate_source = true; break; }
      }
      if (__any_sync(0xffffffffu, duplicate_source)) { continue; }
      if (lane == 0 && naive_is_live(incoming, rows, deleted) &&
          atomicExch(affected_flags + incoming, 1U) == 0) {
        affected_rows[atomicAdd(&counters->affected_count, 1U)] = incoming;
      }
      naive_preflight_overlap_row(graph, rows, cols, deleted, dead, incoming,
                                   direct, direct_count, candidates, candidate_count,
                                   repair == ReverseStageDeleteRepair::kMaxOverlap,
                                   replacements, unresolved);
    }
    return;
  }

  for (auto entry = begin + threadIdx.x; entry < end; entry += blockDim.x) {
    auto incoming = entries[entry];
    if (incoming >= static_cast<uint32_t>(rows) || deleted[incoming] != 0) { continue; }
    bool duplicate_source = false;
    for (auto previous = begin; previous < entry; ++previous) {
      if (entries[previous] == incoming) { duplicate_source = true; break; }
    }
    if (duplicate_source) { continue; }
    if (atomicExch(affected_flags + incoming, 1U) == 0) {
      affected_rows[atomicAdd(&counters->affected_count, 1U)] = incoming;
    }

    auto base = static_cast<uint64_t>(incoming) * cols;
    for (int64_t slot = 0; slot < cols; ++slot) {
      if (graph[base + slot] != dead) { continue; }
      auto replacement = naive_choose_position_replacement(graph,
                                                               rows,
                                                               cols,
                                                               deleted,
                                                               dead,
                                                               incoming,
                                                               slot,
                                                               candidates,
                                                               candidate_count);
      if (replacement == UINT32_MAX) {
        atomicAdd(reinterpret_cast<unsigned long long*>(unresolved), 1ULL);
      } else {
        replacements[base + slot] = replacement;
      }
    }
  }
}

__global__ void reverse_naive_check_rows_kernel(const uint32_t* graph,
                                                int64_t rows,
                                                int64_t cols,
                                                const uint8_t* deleted,
                                                const uint32_t* replacements,
                                                const uint32_t* affected_rows,
                                                uint32_t* exceptional_rows,
                                                NaiveFallbackCounters* counters)
{
  constexpr unsigned full_warp = 0xffffffffu;
  auto lane = static_cast<int>(threadIdx.x & 31);
  auto warp = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  auto stride = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
  for (auto index = warp; index < counters->affected_count; index += stride) {
    auto row = affected_rows[index];
    if (deleted[row] != 0) { continue; }
    auto base = static_cast<uint64_t>(row) * cols;
    auto original = lane < cols ? graph[base + lane] : UINT32_MAX;
    auto proposed = lane < cols ? replacements[base + lane] : UINT32_MAX;
    auto value = proposed != UINT32_MAX ? proposed : original;
    bool valid = lane < cols && value != row && naive_is_live(value, rows, deleted);
    auto peers = __match_any_sync(full_warp, value);
    auto clean = __ballot_sync(full_warp, valid && proposed == UINT32_MAX);
    auto keepers = (peers & clean) ? (peers & clean) : peers;
    bool bad = lane < cols && (!valid || lane != __ffs(keepers) - 1);
    auto bad_mask = __ballot_sync(full_warp, bad);
    if (lane == 0 && bad_mask) {
      exceptional_rows[atomicAdd(&counters->exceptional_count, 1U)] = row;
    }
  }
}

__global__ void reverse_naive_fallback_rows_kernel(const uint32_t* graph,
                                                   int64_t rows,
                                                   int64_t cols,
                                                   const uint8_t* deleted,
                                                   uint32_t* replacements,
                                                   const uint32_t* exceptional_rows,
                                                   NaiveFallbackCounters* counters)
{
  constexpr unsigned full_warp = 0xffffffffu;
  auto lane = static_cast<int>(threadIdx.x & 31);
  auto warp = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  auto stride = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
  for (auto index = warp; index < counters->exceptional_count; index += stride) {
    auto row = exceptional_rows[index];
    auto base = static_cast<uint64_t>(row) * cols;
    auto original = lane < cols ? graph[base + lane] : UINT32_MAX;
    auto proposed = lane < cols ? replacements[base + lane] : UINT32_MAX;
    auto value = proposed != UINT32_MAX ? proposed : original;
    bool valid = lane < cols && value != row && naive_is_live(value, rows, deleted);
    auto peers = __match_any_sync(full_warp, value);
    auto clean = __ballot_sync(full_warp, valid && proposed == UINT32_MAX);
    auto keepers = (peers & clean) ? (peers & clean) : peers;
    bool bad = lane < cols && (!valid || lane != __ffs(keepers) - 1);
    auto bad_mask = __ballot_sync(full_warp, bad);
    if (bad) { value = UINT32_MAX; }

    while (bad_mask) {
      auto target = __ffs(bad_mask) - 1;
      bad_mask &= bad_mask - 1;
      uint32_t found = UINT32_MAX;
      auto try_candidate = [&](uint32_t candidate) {
        bool available = candidate != row && naive_is_live(candidate, rows, deleted);
        for (int col = 0; col < cols; ++col) {
          auto selected = __shfl_sync(full_warp, value, col);
          available = available && candidate != selected;
        }
        auto choices = __ballot_sync(full_warp, available);
        if (choices) {
          found = __shfl_sync(full_warp, candidate, __ffs(choices) - 1);
        }
      };

      for (int pass = 0; pass < 2 && found == UINT32_MAX; ++pass) {
        for (int hub_col = 0; hub_col < cols && found == UINT32_MAX; ++hub_col) {
          auto hub = __shfl_sync(full_warp, pass == 0 ? value : original, hub_col);
          if (static_cast<int64_t>(hub) >= rows) { continue; }
          auto candidate = lane < cols
                             ? graph[static_cast<uint64_t>(hub) * cols + lane]
                             : UINT32_MAX;
          try_candidate(candidate);
        }
      }
      bool global_fallback = found == UINT32_MAX;
      if (global_fallback) {
        auto start = static_cast<uint64_t>(
          naive_hash_priority(row, row, row, static_cast<uint32_t>(target))) % rows;
        for (uint64_t offset = 0;
             offset < static_cast<uint64_t>(rows) && found == UINT32_MAX; offset += 32) {
          auto candidate = offset + lane < static_cast<uint64_t>(rows)
                             ? static_cast<uint32_t>((start + offset + lane) % rows)
                             : UINT32_MAX;
          try_candidate(candidate);
        }
      }
      if (found == UINT32_MAX) {
        if (lane == 0) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&counters->unresolved), 1ULL);
        }
      } else {
        if (lane == target) { value = found; }
        if (lane == 0) {
          auto* count = global_fallback ? &counters->global_slots : &counters->local_slots;
          atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ULL);
        }
      }
    }
    if (lane < cols && value != UINT32_MAX && value != original) {
      replacements[base + lane] = value;
    }
  }
}

__global__ void reverse_naive_apply_kernel(uint32_t* graph,
                                           uint64_t num_slots,
                                           const uint32_t* replacements)
{
  auto idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; idx < num_slots; idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    auto replacement = replacements[idx];
    if (replacement != UINT32_MAX) { graph[idx] = replacement; }
  }
}

__global__ void reverse_naive_insert_rewire_kernel(uint32_t* graph,
                                                   int64_t rows,
                                                   int64_t cols,
                                                   const uint8_t* deleted,
                                                   const uint64_t* ids,
                                                   size_t num_ids)
{
  auto batch_idx = static_cast<size_t>(blockIdx.x);
  if (batch_idx >= num_ids) { return; }
  auto inserted = ids[batch_idx];
  if (inserted >= static_cast<uint64_t>(rows)) { return; }

  auto inserted_base = inserted * static_cast<uint64_t>(cols);
  for (int64_t neighbor_col = threadIdx.x; neighbor_col < cols; neighbor_col += blockDim.x) {
    auto neighbor = graph[inserted_base + neighbor_col];
    if (!naive_is_live(neighbor, rows, deleted) || neighbor == inserted) { continue; }
    auto neighbor_base = static_cast<uint64_t>(neighbor) * cols;
    bool edge_added = false;
    for (int64_t col = 0; col < cols && !edge_added; ++col) {
      auto candidate = graph[neighbor_base + col];
      if (!naive_is_live(candidate, rows, deleted)) { continue; }
      for (int64_t inserted_col = 0; inserted_col < cols; ++inserted_col) {
        if (graph[inserted_base + inserted_col] == candidate) {
          auto previous = atomicCAS(graph + neighbor_base + col, candidate,
                                    static_cast<uint32_t>(inserted));
          if (previous == candidate || previous == inserted) { edge_added = true; }
          break;
        }
      }
    }
  }
}

void build_full_reverse_csr(uint32_t* graph,
                            int64_t rows,
                            int64_t cols,
                            const uint8_t* deleted,
                            uint32_t* counts,
                            uint32_t* row_ptr,
                            uint32_t* offsets,
                            uint32_t* entries,
                            uint8_t* scan_temp,
                            size_t scan_temp_bytes)
{
  auto blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 8192));
  auto threads = static_cast<uint32_t>(std::min<int64_t>(cols, 256));
  RAFT_CUDA_TRY(cudaMemset(counts, 0, static_cast<size_t>(rows) * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemset(row_ptr, 0, (static_cast<size_t>(rows) + 1) * sizeof(uint32_t)));
  reverse_naive_count_kernel<<<blocks, threads>>>(graph, rows, cols, deleted, counts);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  size_t required_scan_temp = 0;
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    nullptr, required_scan_temp, counts, row_ptr + 1, static_cast<int>(rows)));
  if (required_scan_temp > scan_temp_bytes) {
    throw std::runtime_error("BaseCsrNoDelta scan scratch allocation is too small");
  }
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    scan_temp, required_scan_temp, counts, row_ptr + 1, static_cast<int>(rows)));
  RAFT_CUDA_TRY(cudaMemcpy(offsets,
                           row_ptr,
                           static_cast<size_t>(rows) * sizeof(uint32_t),
                           cudaMemcpyDeviceToDevice));
  reverse_naive_fill_kernel<<<blocks, threads>>>(graph, rows, cols, deleted, entries, offsets);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
}

}  // namespace

void reverse_naive_insert(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids)
{
  if (num_ids == 0) { return; }
  if (!graph || !deleted_rows || !device_ids || graph_rows <= 0 || graph_cols <= 0 ||
      graph_cols > 32) {
    throw std::runtime_error("BaseCsrNoDelta insert requires graph, IDs, and degree in [1, 32]");
  }
  auto blocks = static_cast<uint32_t>((num_ids + 255) / 256);
  reverse_naive_set_deleted_kernel<<<blocks, 256>>>(device_ids, num_ids, graph_rows, deleted_rows, 0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  reverse_naive_insert_rewire_kernel<<<static_cast<uint32_t>(num_ids),
                                      static_cast<uint32_t>(graph_cols)>>>(
    graph, graph_rows, graph_cols, deleted_rows, device_ids, num_ids);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
}

void reverse_naive_delete(uint32_t* graph,
                          int64_t graph_rows,
                          int64_t graph_cols,
                          uint8_t* deleted_rows,
                          const uint64_t* device_ids,
                          size_t num_ids)
{
  if (num_ids == 0) { return; }
  if (!graph || !deleted_rows || !device_ids || graph_rows <= 0 || graph_cols <= 0 ||
      graph_cols > 32 || graph_rows > INT_MAX ||
      static_cast<uint64_t>(graph_rows) * static_cast<uint64_t>(graph_cols) > UINT32_MAX) {
    throw std::runtime_error("BaseCsrNoDelta delete requires graph degree <= 32 and 32-bit CSR offsets");
  }

  auto repair = reverse_stage_delete_repair();

  auto& state = reverse_naive_state();
  auto num_slots = static_cast<size_t>(graph_rows) * static_cast<size_t>(graph_cols);
  auto* counts = state.counts.reserve(static_cast<size_t>(graph_rows));
  auto* row_ptr = state.row_ptr.reserve(static_cast<size_t>(graph_rows) + 1);
  auto* offsets = state.write_offsets.reserve(static_cast<size_t>(graph_rows));
  auto* entries = state.entries.reserve(num_slots);
  auto* replacements = state.replacements.reserve(num_slots);
  auto* counters = state.fallback_counters.reserve(1);
  auto* affected_flags = state.affected_flags.reserve(static_cast<size_t>(graph_rows));
  auto* affected_rows = state.affected_rows.reserve(static_cast<size_t>(graph_rows));
  auto* exceptional_rows = state.exceptional_rows.reserve(static_cast<size_t>(graph_rows));
  auto* previous = state.previous_deleted.reserve(num_ids);
  size_t scan_temp_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    nullptr, scan_temp_bytes, counts, row_ptr + 1, static_cast<int>(graph_rows)));
  auto* scan_temp = state.scan_temp.reserve(scan_temp_bytes);

  build_full_reverse_csr(graph,
                         graph_rows,
                         graph_cols,
                         deleted_rows,
                         counts,
                         row_ptr,
                         offsets,
                         entries,
                         scan_temp,
                         state.scan_temp.capacity * sizeof(uint8_t));

  auto id_blocks = static_cast<uint32_t>((num_ids + 255) / 256);
  reverse_naive_save_deleted_kernel<<<id_blocks, 256>>>(
    device_ids, num_ids, graph_rows, deleted_rows, previous);
  reverse_naive_set_deleted_kernel<<<id_blocks, 256>>>(
    device_ids, num_ids, graph_rows, deleted_rows, uint8_t{1});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaMemset(replacements, 0xff, num_slots * sizeof(uint32_t)));
  RAFT_CUDA_TRY(cudaMemsetAsync(counters, 0, sizeof(NaiveFallbackCounters)));
  RAFT_CUDA_TRY(cudaMemsetAsync(affected_flags, 0,
                               static_cast<size_t>(graph_rows) * sizeof(uint32_t)));

  reverse_naive_preflight_kernel<<<static_cast<uint32_t>(num_ids), 128>>>(graph,
                                                                         graph_rows,
                                                                         graph_cols,
                                                                         deleted_rows,
                                                                         device_ids,
                                                                         num_ids,
                                                                         row_ptr,
                                                                         entries,
                                                                         repair,
                                                                         replacements,
                                                                         &counters->unresolved,
                                                                         affected_flags,
                                                                         affected_rows,
                                                                         counters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaMemsetAsync(&counters->unresolved, 0, sizeof(uint64_t)));
  auto row_blocks = static_cast<uint32_t>(
    std::min<int64_t>((graph_rows + 7) / 8, 8192));
  reverse_naive_check_rows_kernel<<<row_blocks, 256>>>(graph, graph_rows, graph_cols,
                                                       deleted_rows, replacements,
                                                       affected_rows, exceptional_rows, counters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto* timing_env = std::getenv("CUVS_BENCH_REPAIR_TIMING");
  bool timing = timing_env && std::strcmp(timing_env, "0") != 0;
  cudaEvent_t fallback_start{}, fallback_stop{};
  if (timing) {
    RAFT_CUDA_TRY(cudaEventCreate(&fallback_start));
    RAFT_CUDA_TRY(cudaEventCreate(&fallback_stop));
    RAFT_CUDA_TRY(cudaEventRecord(fallback_start));
  }
  reverse_naive_fallback_rows_kernel<<<row_blocks, 256>>>(graph, graph_rows, graph_cols,
                                                          deleted_rows, replacements,
                                                          exceptional_rows, counters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (timing) { RAFT_CUDA_TRY(cudaEventRecord(fallback_stop)); }
  NaiveFallbackCounters result{};
  RAFT_CUDA_TRY(cudaMemcpy(&result,
                           counters,
                           sizeof(result),
                           cudaMemcpyDeviceToHost));
  float fallback_ms = 0.0f;
  if (timing) {
    RAFT_CUDA_TRY(cudaEventElapsedTime(&fallback_ms, fallback_start, fallback_stop));
    RAFT_CUDA_TRY(cudaEventDestroy(fallback_start));
    RAFT_CUDA_TRY(cudaEventDestroy(fallback_stop));
  }
  auto* stats_env = std::getenv("CUVS_BENCH_REVERSE_STAGE_STATS");
  bool stats = stats_env && std::strcmp(stats_env, "0") != 0;
  if (result.exceptional_count != 0 || stats || timing) {
    std::printf("[bang][basecsr_nodelta][fallback] affected_rows=%u exceptional_rows=%u "
                "local_slots=%llu global_slots=%llu unresolved=%llu\n",
                result.affected_count, result.exceptional_count,
                static_cast<unsigned long long>(result.local_slots),
                static_cast<unsigned long long>(result.global_slots),
                static_cast<unsigned long long>(result.unresolved));
    if (timing) {
      std::printf("[bang][basecsr_nodelta][fallback_timing] fallback_ms=%.3f\n", fallback_ms);
    }
  }
  if (result.unresolved != 0) {
    reverse_naive_restore_deleted_kernel<<<id_blocks, 256>>>(
      device_ids, num_ids, graph_rows, deleted_rows, previous);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    throw std::runtime_error("BaseCsrNoDelta delete aborted: insufficient unique live neighbors for " +
                             std::to_string(result.unresolved) + " graph slots");
  }

  auto apply_blocks = static_cast<uint32_t>((num_slots + 255) / 256);
  reverse_naive_apply_kernel<<<apply_blocks, 256>>>(graph, num_slots, replacements);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
}

}  // namespace cuvs::bench::detail