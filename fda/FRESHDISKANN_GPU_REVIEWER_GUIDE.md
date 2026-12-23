# FreshDiskANN-GPU: Reviewer Guide

This document provides a high-level guide to **FreshDiskANN-GPU**, the GPU port of FreshDiskANN used as a baseline in *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*. Its algorithms are given in the Supplementary Material, Section A (Algorithms 1–3).

FreshDiskANN-GPU follows the FreshDiskANN design: a Long-Term Index (LTI), up to `M` read-only temporary indices, and one read-write (RW) index that receives new inserts. Deletes are tombstones in a delete bitset. A merge later consolidates the temporary indices into a new LTI and removes deleted points. The batched operations run on the GPU, reusing the BANG search and Vamana pruning kernels.

The purpose of this guide is to help reviewers locate the relevant code and connect it with the algorithms described in the Supplementary Material.

The code lives in `fda/`. All paths below are relative to `fda/`.

## 1. Code Organisation

| Component | Source file | Purpose |
|---|---|---|
| Driver | [`fda_main.cu`](src/fda_main.cu) | Loads the base graph (the LTI), dataset and workload; sets `M`, `T` and the delete-list capacity |
| Executor | [`fda_executor.cu`](src/fda_executor.cu) | Turns workload operations into insert / delete / search batches, seals RW indices, triggers merges |
| Index layout | [`fda_index.h`](src/fda_index.h), [`fda_index.cu`](src/fda_index.cu) | One device allocation partitioned into LTI, temporary indices and the RW index; delete bitset |
| Batched insertion | [`fda_insert.cu`](src/fda_insert.cu) | Greedy search, RobustPrune, locked reverse-edge insertion |
| Per-node locks | [`fda_locks.cuh`](src/fda_locks.cuh) | 8-bit lock per node; only RW nodes are ever locked |
| RobustPrune | [`fda_robust_prune.cuh`](src/fda_robust_prune.cuh) | Block-parallel α-RNG prune |
| Batched search | [`fda_search.cu`](src/fda_search.cu) | Searches every index from its own medoid, filters deletes, merges the per-index top-k |
| Merge | [`fda_merge.cu`](src/fda_merge.cu), [`FdaExecutor::mergeNow()`](src/fda_executor.cu#L366-L489) | Streaming merge into a new LTI |
| Workload loader | [`v11_loader.hpp`](src/v11_loader.hpp) | Reads the WLG workload files |
| GPU primitives | [`baseline_src/`](baseline_src) | BANG greedy search, distance kernels, Bloom filter; graph layout and compile-time `D`, `R` in [`vamana.h`](baseline_src/vamana.h) |

**Recommended starting point:** [`fda_index.h`](src/fda_index.h#L29-L46), which explains how the LTI, temporary and RW indices share one allocation, then [`FdaExecutor::flushInsertBatch()`](src/fda_executor.cu#L113-L206).

**Index layout.** All indices live in one device graph array: slots `[0, L)` are the LTI, followed by `M` temporary indices of `T` slots each, followed by the active RW index. Sealing the RW index ([`sealCurrentRW()`](src/fda_index.cu#L89-L102)) only moves the RW boundary; no data is copied.

## 2. Dynamic Operations

### 2.1 Batched Insertion — Supplementary Algorithm 1

**High-level execution flow:**

`Insert batch → Reserve RW slots → Greedy search from the RW medoid → RobustPrune → Locked reverse-edge insertion → (RW full) Seal`

| Step | Code location | Description |
|---|---|---|
| 1. Receive insertion batch | [`flushInsertBatch()`](src/fda_executor.cu#L113-L206) | Splits the batch at RW boundaries, seals a full RW index ([L148](src/fda_executor.cu#L148), [L191](src/fda_executor.cu#L191)), calls `insertBatchUnified()` |
| 2. Reserve slots, write vectors (lines 1–5) | [`writeNewVectorsAndZeroDegree`](src/fda_insert.cu#L90) launched at [L575](src/fda_insert.cu#L575) | Writes each new vector into its RW slot with degree 0 |
| 3. Search (lines 6–7) | [`greedySearchLockedPrealloc()`](src/fda_insert.cu#L581) | BANG greedy search, reading RW adjacency lists under the node lock |
| 4. Out-edges (lines 8–9) | [`robustPruneBatchKernel`](src/fda_insert.cu#L396-L495) | RobustPrune of the candidate set down to `R` |
| 5. Reverse edges (lines 10–17) | [`collectReverseEdgesKernel`](src/fda_insert.cu#L124), [`appendReverseEdgesRoutedKernel`](src/fda_insert.cu#L259-L388) | Each reverse edge locks its target ([`acquireNodeLock`](src/fda_locks.cuh#L59)); it is appended if the target has fewer than `R` neighbours, otherwise the target is re-pruned with RobustPrune. Insert search stays inside the RW index, so reverse edges only reach RW nodes |

The kernel pipeline is in [`insertBatchUnified()`](src/fda_insert.cu#L500-L639). The same pipeline, writing into the new graph during a merge, is [`insertBatchToView()`](src/fda_insert.cu#L647-L713).

### 2.2 Batched Search — Supplementary Algorithm 2

| Step | Code location | Description |
|---|---|---|
| 1. Receive query batch | [`launchSearchBatch()`](src/fda_executor.cu#L247-L309) | Gathers query vectors and calls `searchUnified()` |
| 2. Search each index | [`searchUnified()`](src/fda_search.cu#L278-L357), [`searchOneIndex()`](src/fda_search.cu#L180-L215) | LTI, each temporary index and the RW index are searched from their own medoids |
| 3. Drop deleted points | [`filterDeletesKernel`](src/fda_search.cu#L121-L153) | Keeps the first `k` non-deleted results per index |
| 4. Merge results | [`mergeMultiIndexTopK`](src/fda_search.cu#L220-L276) | Returns the `k` closest results over all indices |

### 2.3 Batched Deletion

| Step | Code location | Description |
|---|---|---|
| 1. Receive deletion batch | [`flushDeleteBatch()`](src/fda_executor.cu#L208-L245) | Maps point ids to slots |
| 2. Tombstone | [`batchMarkDeleted()`](src/fda_index.cu#L157-L167) | Sets the points' bits in the delete bitset; the graph is not modified |
| 3. Merge trigger | [`triggerMergeIfNeeded()`](src/fda_executor.cu#L311-L336) | Starts a merge when the temporary indices are full, the delete list is full, or the total state reaches `L + M·T + D` |

Unlike GrAND, deleted points stay in the graph until the next merge; searches filter them out.

### 2.4 Streaming Merge — Supplementary Algorithm 3

[`mergeNow()`](src/fda_executor.cu#L366-L489):

| Phase | Code location | Description |
|---|---|---|
| Drain and allocate (lines 1–2) | [`mergeNow()`](src/fda_executor.cu#L366-L397) | Waits for queued work, allocates the new graph |
| Phase A: remove deleted points (lines 3–9) | [L399–L414](src/fda_executor.cu#L399-L414), [`mergePhaseAOutOfPlaceKernel`](src/fda_merge.cu#L66-L149) | Copies live LTI and temporary nodes to the new graph, drops deleted neighbours and re-runs RobustPrune |
| Phase B: re-insert temporary points (lines 10–13) | [L416–L423](src/fda_executor.cu#L416-L423), [`phaseBReinsertAllTempRWToView()`](src/fda_executor.cu#L663-L745) | Inserts every live point of the temporary indices into the new LTI with the standard insert |
| Keep the RW index (line 14) | [L425](src/fda_executor.cu#L425) | Copies the active RW index unchanged |
| Swap and clean up (lines 15–20) | [L446](src/fda_executor.cu#L446), [L470](src/fda_executor.cu#L470) | Swaps the graphs under the global write lock, enlarges the LTI, clears the delete list, frees the old graph |

## 3. Quick Paper-to-Code Reference

| Supplementary Material | Main implementation |
|---|---|
| Algorithm 1: FreshDiskANN-GPU InsertBatch | `flushInsertBatch()`, `insertBatchUnified()`, `robustPruneBatchKernel`, `appendReverseEdgesRoutedKernel` |
| Algorithm 2: FreshDiskANN-GPU SearchBatch | `launchSearchBatch()`, `searchUnified()`, `filterDeletesKernel`, `mergeMultiIndexTopK` |
| Algorithm 3: FreshDiskANN-GPU StreamingMerge | `mergeNow()`, `mergePhaseAOutOfPlaceKernel`, `phaseBReinsertAllTempRWToView()` |
| Delete (delete bitset) | `flushDeleteBatch()`, `batchMarkDeleted()`, `triggerMergeIfNeeded()` |
| Per-vertex locks on the RW index | `fda_locks.cuh` |

## 4. Building and Running

`D` (dimension) and `R` (degree, 64) are compile-time constants in [`baseline_src/vamana.h`](baseline_src/vamana.h). Set `D` for the dataset before building.

```bash
make compile                     # -> bin/fda_fresh_diskann
./bin/fda_fresh_diskann seed_graph.out workload.jsonl queries.bin gt.bin \
    --base-data base.fbin --metric l2 --searchL 100 --k 10 [--m 4] [--t T] [--del-cap N]
```

The seed graph is the same file GrAND-Vamana uses (see `fda2/GRAND_VAMANA_REVIEWER_GUIDE.md`). `--m` is the number of temporary indices before a merge (default 4), `--t` the capacity of each temporary/RW index (default: workload inserts / `m`), and `--del-cap` the delete-list capacity. `k` can be up to 128.

## 5. Suggested Reading Order for Reviewers

1. **Read [`fda_index.h`](src/fda_index.h)** for the LTI / temporary / RW layout.
2. **Follow the insertion path** from `flushInsertBatch()` to `insertBatchUnified()` and `appendReverseEdgesRoutedKernel` (Supplementary Algorithm 1).
3. **Follow the search path** in `searchUnified()` (Supplementary Algorithm 2).
4. **Read `mergeNow()`** with `mergePhaseAOutOfPlaceKernel` (Supplementary Algorithm 3), and compare its deferred consolidation with GrAND's in-place deletion.

---

**Scope:** This guide covers the FreshDiskANN-GPU baseline only. GrAND-Vamana, GrAND-CAGRA and the workload generator are documented separately.
