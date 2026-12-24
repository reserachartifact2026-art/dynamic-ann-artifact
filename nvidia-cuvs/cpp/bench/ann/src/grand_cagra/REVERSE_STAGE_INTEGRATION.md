# ReverseStage Integration Notes

This guide describes where to connect the reverse-graph workflow to another ANN implementation. The `.cu` file contains the implementation, not a drop-in, framework-independent API. Expect to adapt the allocator, stream handling, state ownership, and the caller kernels to your ANN code.

## Data Model

The forward graph is row-major and fixed-degree:

```text
graph[row * graph_degree + slot]
```

ReverseStage represents incoming neighbors as a combination of:

- A base CSR containing unique, valid, non-reciprocal incoming edges.
- Zero or more destination-sorted delta CSRs accumulated by update batches.
- Reciprocal edges represented by the forward graph, rather than duplicated in the base CSR.

The base builder uses a per-row reciprocal bitmask as a temporary construction aid: it clears the mask, marks reciprocal outgoing slots during the count pass, and consults it during the fill pass. It is not maintained as a live invariant during insert/delete batches; the batch kernels update the base/delta entries and the forward graph instead.

The current implementation assumes `graph_degree <= 32`. `UINT32_MAX` is treated as an invalid graph entry. Graph IDs and row pointers/counts are 32-bit; batch IDs passed to the host API are device-resident `uint64_t` values.

### Porting to degree 64

Degree 64 is not supported by merely changing the validation check or changing one mask type. The current code rejects degrees above 32 and has multiple 32-wide assumptions:

- Dirty-slot tracking and the reciprocal build mask use one `uint32_t` per row. Widen these consistently, or use two 32-bit words per row. Update mask initialization, bit shifts, atomic operations, and all-bits masks; avoid shifting by the type width.
- Dirty-row deduplication and link kernels use one 32-lane warp per row with full-warp ballot, match, and shuffle operations. A warp cannot cover 64 slots. Redesign these kernels for multiple warps/passes per row and handle duplicates that span the two halves.
- Delete repair uses `__shared__ uint32_t rhs[32]`; its capacity and loops must support the full degree.
- Review insertion's `graph_cols / 2` traversal and all launch dimensions; they encode the current BANG insertion workflow, not a generic degree-independent update interface.
- Recalculate temporary-buffer capacities and memory use because slot work and candidate scans grow with degree.
- Preserve the 32-bit CSR row-pointer limit: `rows * graph_degree` must fit in `uint32_t`, or the CSR index type and its callers must be widened too.

Audit every `uint32_t{1} << slot`, fixed-size shared array, lane/warp loop, and `cols <= 32` guard in the implementation. Validate degree 64 with reciprocal edges and duplicates positioned across the 32-slot boundary.

## Integration Touchpoints

### 1. Own the ReverseStage state

The current implementation has one process-wide state object and is intended for one active graph at a time. If your ANN implementation can update multiple indexes concurrently, change this to per-index state. Keep the graph allocation and the base CSR metadata buffers stable across batches where possible; pointer changes cause a base rebuild.

The module owns the base CSR values, delta CSRs, dirty masks, and scratch buffers through its internal RMM-backed allocator. The caller supplies device pointers for:

- Forward graph and deleted-row mask.
- Base `row_ptr` (`rows + 1` entries), `counts` (`rows` entries), and reciprocal bitmask (`rows` entries).
- Optional full reverse-CSR baseline buffers, only when validation is enabled.

### 2. Build the base before the first monitored mutation

The base must describe the forward graph before ReverseStage starts observing mutations. In this CAGRA integration, the first `reverse_stage_delete` call lazily builds the base before marking the batch's rows deleted. That ordering is correct for the delete path.

If your update stream can insert or otherwise modify graph rows before its first delete, do not wait for that delete: move or expose the base-build step and run it against the initial graph and deleted mask before the first monitored batch. The current `reverse_stage_insert` entry point does not initialize a missing base; it is tailored to the existing CAGRA insertion path.

The base is also rebuilt before a batch when the delta limit is reached (currently 32 deltas), or when the caller-provided base metadata pointers change. Rebuild from the current graph and deleted mask, before applying the new delete batch.

### 3. Call unlink before changing a forward slot

For a forward edge mutation from `u -> old_v` at slot `pos`, run the unlink workflow before overwriting that slot. The core device helper is `reverse_stage_unlink_in_edge(ctx, u, pos, replacement)`.

It claims the slot in the dirty mask, invalidates the corresponding incoming entry in the base/delta views, records the pending forward-slot replacement, and accounts for affected reciprocal edges. A `false` result means the slot already has a pending update in this batch; avoid staging a duplicate update for that slot.

The helper is internal to the `.cu` file. If your mutation kernel lives in another translation unit, either move the relevant caller and helper into the same `.cu` file or deliberately configure relocatable device code. The simplest adaptation is to keep the device call graph together in your ANN translation unit.

### 4. Finish each batch as a pipeline

The intended batch order is:

1. Ensure the base is initialized and allocate/reset per-batch counters and scratch capacities.
2. For each changed forward slot, call the unlink helper before the actual write; stage the new value.
3. Apply staged forward writes.
4. Dedupe dirty rows and link the new incoming relationships.
5. Filter staged reverse edges against the updated graph, sort by destination, and append the resulting delta CSR.
6. Clear dirty state during final commit; treat an overflow as a failed batch, not a successful commit.

These operations are represented by `reverse_stage_begin_batch`, `reverse_stage_apply_updates`, and `reverse_stage_commit` in the implementation. They are not currently public functions in the header; adapt them to your batch scheduler rather than treating `reverse_stage_insert` as a generic edge-update entry point.

Size temporary slot and edge buffers for the entire batch before launching kernels. The implementation checks overflow and throws rather than silently committing a partial delta. Preserve the ordering between graph writes and reverse-link generation on your chosen CUDA stream; the current implementation uses default-stream CUDA/RMM operations and synchronizes during commit.

## Existing Host Entry Points

`cuvs_bang_reverse_stage.cuh` declares two raw-device-pointer operations:

- `reverse_stage_insert(...)` runs the current CAGRA-specific inserted-row back-edge workflow. It expects the caller to have already populated the inserted rows' forward neighbors and device IDs.
- `reverse_stage_delete(...)` validates optionally, builds/rebuilds the base before marking rows deleted, repairs affected rows, unlinks deleted rows, and commits the batch.

For a different ANN algorithm, use these as lifecycle examples. The per-edge integration point is the internal unlink helper plus the batch apply/commit pipeline, not necessarily either host entry point unchanged.

## Validation and Diagnostics

`ReverseStageValidation::kBatch` checks rows in the current delete batch; `kAllRows` checks every row; `kDisabled` skips the baseline comparison. Validation requires a separate full reverse-CSR baseline and can use substantial additional GPU memory.

The `[base_csr] used=...` message reports the exact number of entries in the reduced base CSR after its count/scan pass. It excludes reciprocal edges, delta CSRs, scratch, and allocation headroom. The current values allocation adds approximately 12.5% headroom; tune or remove that policy if memory is constrained.
