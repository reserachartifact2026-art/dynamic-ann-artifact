# GrAND-Vamana: Reviewer Guide

This document provides a high-level guide to the **GrAND-Vamana** implementation presented in *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*.

GrAND-Vamana keeps a single Vamana graph on the GPU and updates it in place with GPU-native batched insertion and deletion. Insertion follows Vamana (greedy search, RobustPrune, reverse edges). Deletion uses a reverse graph to find the in-neighbours of deleted nodes and repairs their adjacency lists eagerly.

The purpose of this guide is to help reviewers locate the relevant code and connect it with the algorithms and techniques described in the paper.

The code lives in `fda2/` (the internal name of GrAND-Vamana). All paths below are relative to `fda2/`.

## 1. Code Organisation

| Component | Source file | Purpose |
|---|---|---|
| Driver | [`fda2_main.cu`](src/fda2_main.cu) | Loads the seed graph, the dataset and the workload; selects the reverse-graph mode; runs the executor |
| Executor | [`fda2_executor.cu`](src/fda2_executor.cu) | Groups workload operations into insert / delete / search batches and dispatches them (phased: one operation type at a time) |
| Graph state | [`fda2_graph.h`](src/fda2_graph.h) | Device graph, deleted flags, dirty list, medoid |
| Batched insertion | [`fda2_insert.cu`](src/fda2_insert.cu) | Greedy search, forward RobustPrune, reverse-edge collection and prune |
| RobustPrune | [`fda2_prune.cuh`](src/fda2_prune.cuh) | Block-parallel α-RNG RobustPrune used by insert |
| Batched deletion, naive reverse graph | [`fda2_delete_cagra.cu`](src/fda2_delete_cagra.cu) | Rebuilds the reverse graph each delete batch, then repairs in-neighbours |
| Batched deletion, reduced CSR | [`fda2_reverse_csr.cu`](src/fda2_reverse_csr.cu), [`fda2_reverse_csr.h`](src/fda2_reverse_csr.h) | Reverse graph maintained across insert and delete batches (base CSR + delta CSRs) |
| Batched search | [`fda2_search.cu`](src/fda2_search.cu) | Greedy search over the live graph, top-k extraction |
| Workload loader | [`v11_loader.hpp`](src/v11_loader.hpp) | Reads the WLG workload files (`.jsonl` with embedded ground truth) |
| GPU primitives | [`baseline_src/`](baseline_src) | BANG greedy search, distance kernels, Bloom filter; graph layout and compile-time `D`, `R` in [`vamana.h`](baseline_src/vamana.h) |
| Seed-graph builder | [`graph_builder/`](graph_builder) | Static GPU Vamana builder used to build the initial graph |

**Recommended starting point:** [`Executor::flushInserts()`](src/fda2_executor.cu#L99) and [`Executor::flushDeletes()`](src/fda2_executor.cu#L162), the entry points of the two dynamic operations.

**Graph layout.** Each node is one fixed-size entry `| vector (D values) | degree (4 B) | R neighbour ids (4 B each) |` in a single device array ([`vamana.h`](baseline_src/vamana.h#L72)). The vector type is `float` or `uint8_t` (`make compile STORE=uint8_t`).

## 2. Dynamic Operations

The executor processes the workload in phases: consecutive operations of the same type form a batch, and a batch of one type finishes before the next type starts ([`runWorkload()`](src/fda2_executor.cu#L251)). Inside a batch, all points are processed in parallel on the GPU.

### 2.1 Batched Insertion

**High-level execution flow:**

`Insert batch → Greedy search per new node → Forward RobustPrune → Collect reverse edges → Prune affected nodes → (reduced CSR) Update reverse graph`

| Step | Code location | Description |
|---|---|---|
| 1. Receive insertion batch | [`flushInserts()`](src/fda2_executor.cu#L99-L139) | Assigns graph slots to the new points and calls `insertBatch()` |
| 2. Write new nodes | [`insertBatch()` step 0](src/fda2_insert.cu#L324-L326), [`writeNewVectorsKernel`](src/fda2_insert.cu#L75-L91) | Copies vectors into their entries with degree 0 |
| 3. Discover neighbours | [`insertBatch()` step 1](src/fda2_insert.cu#L328-L337) | Batched greedy search from the medoid; deleted nodes are skipped |
| 4. Select out-edges | [`robustPruneForwardKernel`](src/fda2_insert.cu#L98-L153), [`robustPruneBANG()`](src/fda2_prune.cuh#L203) | RobustPrune (α-RNG) of the visited set down to `R` out-neighbours |
| 5. Collect reverse edges | [`collectReverseEdgesKernel`](src/fda2_insert.cu#L159-L179), [step 3b](src/fda2_insert.cu#L351-L370) | Gathers (neighbour, new node) pairs, groups them by neighbour with CUB radix sort and run-length encoding; the neighbours form the dirty list |
| 6. Prune affected nodes | [`pruneAddScratchKernel`](src/fda2_insert.cu#L201-L290), [step 4](src/fda2_insert.cu#L372-L384) | For each dirty node, RobustPrune over its current neighbours plus up to `P` new candidates, back down to `R` |
| 7. Update the reverse graph (reduced CSR only) | [`rcsrInsertCommit()`](src/fda2_reverse_csr.cu#L1090-L1121) | Compares each pruned row with its snapshot and applies the changed edges to the reverse graph (Section 3) |

**Connection to the paper:** Section IV (*GrAND-Vamana BatchInsert*).

Each new node gets its out-edges from greedy search plus RobustPrune, as in Vamana. Incoming edges are added by pruning each affected node over the union of its current list and the new candidates. Unlike GrAND-CAGRA's detour-edge insertion, this step runs RobustPrune and computes distances, which keeps graph quality close to a static Vamana build.

### 2.2 Batched Deletion — Algorithm 4

**High-level execution flow:**

`Delete batch → Mark deleted → Reverse-graph lookup → Repair each in-neighbour's list → Tombstone deleted rows → (if needed) move the entry point`

| Step | Code location | Description |
|---|---|---|
| 1. Receive deletion batch | [`flushDeletes()`](src/fda2_executor.cu#L162-L210) | Maps point ids to slots and calls the delete for the selected reverse-graph mode |
| 2a. Naive reverse graph | [`cagraDeleteBatch()`](src/fda2_delete_cagra.cu#L248-L291) | Rebuilds the reverse graph from the current graph ([`buildReverseGraph()`](src/fda2_delete_cagra.cu#L177-L224)), marks the batch deleted ([`deleteKernel1`](src/fda2_delete_cagra.cu#L87-L94)), then repairs ([`deleteKernel2ReverseGraph`](src/fda2_delete_cagra.cu#L98-L158)) |
| 2b. Reduced CSR | [`rcsrDeleteBatch()`](src/fda2_reverse_csr.cu#L1123-L1168) | Marks the batch deleted, repairs in-neighbours ([`deleteRepairKernel`](src/fda2_reverse_csr.cu#L542)), unlinks the deleted rows ([`unlinkDeletedRowsKernel`](src/fda2_reverse_csr.cu#L610)) and commits a delta CSR |
| 3. Repair rule | [`deleteKernel2ReverseGraph`](src/fda2_delete_cagra.cu#L139-L155) | In an in-neighbour's list, the deleted node is replaced by (1) the deleted node's neighbour in the same column, else (2) its first live neighbour, else (3) the in-neighbour's own first live neighbour |
| 4. Entry point | [`findLiveMedoid()`](src/fda2_executor.cu#L147-L157) | If the medoid was deleted, greedy search restarts from a live node |

**Connection to the paper:** Section III-C, Algorithm 4 (*Generic BatchDelete*), specialised for Vamana in Section IV.

This is an **eager in-place deletion**: the graph is repaired as part of each delete batch. There is no tombstone accumulation and no background consolidation.

An alternative delete that follows IP-DiskANN is kept for comparison ([`deleteBatch()`](src/fda2_delete.cu#L796), built with `make compile DELIP=1`). It does not use a reverse graph.

## 3. Reverse-Graph Construction and Maintenance

The reverse graph lists the in-neighbours of every node, so a delete can find the lists to repair without scanning the whole graph. GrAND-Vamana has two representations, selected with `--reverse-graph naive|csr|auto` ([`fda2_main.cu`](src/fda2_main.cu#L274-L276)). `auto` picks the reduced CSR when the graph capacity is at least 50M nodes, and naive otherwise.

| Representation | Construction | Maintenance | Memory |
|---|---|---|---|
| **Naive** ([`fda2_delete_cagra.cu`](src/fda2_delete_cagra.cu)) | Count and fill passes over all edges ([`countReverseGraphKernel`](src/fda2_delete_cagra.cu#L41-L63), [`fillReverseGraphKernel`](src/fda2_delete_cagra.cu#L66-L84)) | Rebuilt before every delete batch | One CSR over all edges |
| **Reduced CSR** ([`fda2_reverse_csr.cu`](src/fda2_reverse_csr.cu)) | Base CSR of unique, live, non-reciprocal in-edges ([`countBaseKernel`](src/fda2_reverse_csr.cu#L112), [`fillBaseKernel`](src/fda2_reverse_csr.cu#L133), [`buildBase()`](src/fda2_reverse_csr.cu#L806)) | Each insert or delete batch appends a destination-sorted delta CSR; the base is rebuilt after 32 deltas ([`prepareBatch()`](src/fda2_reverse_csr.cu#L847-L849)) | Reciprocal edges are not stored; they are read from the forward graph |

The reduced-CSR update pipeline, shared by insert and delete ([`rcsrInsertCommit()`](src/fda2_reverse_csr.cu#L1090-L1121), [`rcsrDeleteBatch()`](src/fda2_reverse_csr.cu#L1123-L1168)):

`Unlink changed in-edges → Apply staged writes → Dedupe dirty rows → Link new in-edges → Commit delta CSR`

| Stage | Code location |
|---|---|
| Unlink changed in-edges (insert) | [`insertUnlinkKernel`](src/fda2_reverse_csr.cu#L487) |
| Dedupe dirty rows / link new in-edges | [`dedupeDirtyRowsKernel`](src/fda2_reverse_csr.cu#L324), [`linkInEdgesKernel`](src/fda2_reverse_csr.cu#L391), [`dedupeAndLink()`](src/fda2_reverse_csr.cu#L881) |
| Commit delta | [`commitBatch()`](src/fda2_reverse_csr.cu#L894) |

Setting `FDA2_RCSR_VALIDATE=1` (or `2`) checks the reduced CSR against a naive reverse graph rebuilt from the forward graph after every batch.

## 4. Quick Paper-to-Code Reference

| Paper | Main implementation |
|---|---|
| Algorithm 2: Reverse CSR Construction | Naive: `countReverseGraphKernel`, `fillReverseGraphKernel`. Reduced CSR: `countBaseKernel`, `fillBaseKernel`, `buildBase()` |
| Figure 4: Reverse Graph Update Pipeline | `rcsrInsertCommit()`, `rcsrDeleteBatch()`, `commitBatch()` |
| Algorithm 4: Generic BatchDelete | `flushDeletes()`, `cagraDeleteBatch()` / `rcsrDeleteBatch()`, `deleteKernel2ReverseGraph`, `deleteRepairKernel` |
| Section IV: GrAND-Vamana BatchInsert | `flushInserts()`, `insertBatch()`, `robustPruneForwardKernel`, `pruneAddScratchKernel` |
| RobustPrune (α-RNG) | `robustPruneBANG()` in `fda2_prune.cuh` |

## 5. Building and Running

`D` (dimension) and `R` (degree, 64) are compile-time constants in [`baseline_src/vamana.h`](baseline_src/vamana.h). Set `D` for the dataset before building.

```bash
make compile ARCH=sm_80                  # float vectors -> bin/fda2_fresh_diskann
make compile ARCH=sm_80 STORE=uint8_t    # uint8 vectors -> bin/fda2_fresh_diskann_u8
make -C graph_builder                    # seed-graph builder -> graph_builder/bin/vamana
```

Build the seed graph on the first half of the base set in two passes. The first argument is the starting graph; a path that does not exist means a random starting graph. The second pass starts from the first pass's graph, which leaves far fewer unreachable nodes than a single pass:

```bash
graph_builder/bin/vamana no_initial_graph seed.fbin seed.pass1 --alpha 1.2
graph_builder/bin/vamana seed.pass1 seed.fbin seed_graph.out --alpha 1.2
```

Run a workload produced by the WLG (see `wlg/WLG_REVIEWER_GUIDE.md`):

```bash
FDA2_MEDOID_LAST=1 ./bin/fda2_fresh_diskann seed_graph.out workload.jsonl queries.bin gt.bin \
    --base-data base.fbin --metric l2 --searchL 100 --k 10 [--reverse-graph naive|csr|auto]
```

WLG workloads carry their own ground truth, which is what recall is computed against; the `gt.bin` argument is still required. The program prints per-batch throughput lines (`[PSTEP]`), per-batch recall, and totals for insert, delete and search throughput and Recall@k.

## 6. Suggested Reading Order for Reviewers

1. **Start with [`fda2_executor.cu`](src/fda2_executor.cu)** to see how workload operations become insert, delete and search batches.
2. **Follow the insertion path** from `flushInserts()` into `insertBatch()` (steps 0–5), and read `robustPruneBANG()`.
3. **Follow the deletion path** from `flushDeletes()` into `cagraDeleteBatch()` (naive) and the repair rule in `deleteKernel2ReverseGraph`, corresponding to Algorithm 4.
4. **Read the reduced CSR** ([`fda2_reverse_csr.h`](src/fda2_reverse_csr.h) first, then `rcsrDeleteBatch()` and `rcsrInsertCommit()`), corresponding to Algorithm 2 and Figure 4.

---

**Scope:** This guide covers GrAND-Vamana only. GrAND-CAGRA, the FreshDiskANN-GPU baseline and the workload generator are documented separately.
