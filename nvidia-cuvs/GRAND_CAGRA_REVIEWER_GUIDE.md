# GrAND-CAGRA: Reviewer Guide

This document provides a high-level guide to the **GrAND-CAGRA** implementation presented in *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*.

GrAND-CAGRA extends NVIDIA cuVS/CAGRA with GPU-native batched insertion and deletion, while retaining CAGRA's underlying graph index and search capabilities.

The purpose of this guide is to help reviewers locate the relevant code and connect it with the algorithms and techniques described in the paper.

## 1. Code Organisation

GrAND-CAGRA is implemented within the `nvidia-cuvs/` directory. The main files are:

| Component | Source file | Purpose |
|---|---|---|
| CAGRA integration | [`cuvs_cagra_wrapper.h`](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h) | Connects batched insert/delete operations to the CAGRA index |
| GPU update implementation | [`cuvs_bang_reverse_stage.cu`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu) | Implements GPU graph updates, reverse-graph construction and deletion repair |
| GPU update interface | [`cuvs_bang_reverse_stage.cuh`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cuh) | Declarations and interfaces for the GPU update routines |
| Original CAGRA interface | [`cagra.hpp`](cpp/include/cuvs/neighbors/cagra.hpp) | Underlying CAGRA index and search functionality |

**Recommended starting point:** `cuvs_cagra_wrapper.h`, which exposes the insertion and deletion entry points and dispatches the GPU update routines.

## 2. Integrating Dynamic Operations into CAGRA

The original CAGRA implementation supports graph construction and approximate nearest-neighbour search. GrAND-CAGRA extends this functionality with two dynamic operations:

- **BatchInsert:** Adds new vectors, discovers their neighbours using CAGRA search, and updates graph edges.
- **BatchDelete:** Identifies the incoming neighbours of deleted nodes through a reverse-graph representation and repairs the affected adjacency lists.

Both operations are initiated from the CAGRA benchmark wrapper and delegate graph modifications to GPU kernels.

### 2.1 Batched Insertion — Algorithm 6

**High-level execution flow:**

`Insert batch → CAGRA search → Forward adjacency creation → Atomic incoming-edge updates → Updated graph`

| Step | Code location | Description |
|---|---|---|
| 1. Receive insertion batch | [`insert()`](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h#L1609) | Entry point for dynamic insertion |
| 2. Discover neighbours | [`search_ex()` invocation](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h#L1699-L1730) | Uses CAGRA search to identify candidate neighbours |
| 3. Dispatch GPU updates | [`launch_cuvs_bang_insert_kernel()`](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h#L1829-L1846) | Launches GPU-side insertion processing |
| 4. Update incoming edges | [`reverse_stage_insert_edges_kernel`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu#L200-L234) | Performs common-neighbour-based atomic edge replacement |

**Connection to the paper:** Section IV-B, Algorithm 6 (*GrAND-CAGRA BatchInsert*).

For each inserted node, GrAND-CAGRA uses CAGRA search to construct its outgoing adjacency list. Incoming edges are established using the **detour-edge insertion** technique: a common neighbour is identified and replaced with the newly inserted node through an atomic operation.

Unlike GrAND-Vamana, this insertion strategy avoids expensive RobustPrune operations and associated distance computations during incoming-edge creation.

### 2.2 Batched Deletion — Algorithm 4

**High-level execution flow:**

`Delete batch → Reverse-graph lookup → Incoming-neighbour discovery → Local graph repair → Update graph and deletion state`

| Step | Code location | Description |
|---|---|---|
| 1. Receive deletion batch | [`delete_vectors()`](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h#L1896) | Entry point for dynamic deletion |
| 2. Dispatch deletion processing | [`launch_cuvs_bang_delete_kernel()`](cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h#L1975-L2005) | Launches GPU-side deletion processing |
| 3. Discover and repair affected neighbourhoods | [`reverse_stage_delete()`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu#L1197-L1300) | Performs reverse-neighbour discovery and graph maintenance |

**Connection to the paper:** Section III-C, Algorithm 4 (*Generic BatchDelete*), and Section IV-B (*GrAND-CAGRA BatchDelete*).

The reverse graph provides incoming-neighbour information for each deleted node. GrAND-CAGRA uses this information to identify the affected adjacency lists and perform local repair.

This is an **eager in-place deletion** strategy: graph maintenance is performed as part of deletion processing rather than being deferred to a background rebuild.

## 3. Reverse-Graph Construction and Maintenance

The reverse-graph representation is central to GrAND's deletion mechanism.

| Paper component | Source location |
|---|---|
| Section III-B, Algorithm 2 — Full reverse-graph CSR construction | [`reverse_stage_count_base_csr_kernel` and `reverse_stage_fill_base_csr_kernel`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu#L27-L106) |
| Section III-B, Figure 4 — Reverse-graph update pipeline | [`cuvs_bang_reverse_stage.cu`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu) |
| Section III-C, Algorithm 4 — Batched deletion | [`reverse_stage_delete()`](cpp/bench/ann/src/grand_cagra/cuvs_bang_reverse_stage.cu#L1197-L1300) |

The reverse graph enables accurate incoming-edge discovery without scanning every adjacency list during each deletion.

As described in Section IV-B, GrAND-CAGRA uses an updatable CSR representation without reciprocal-edge filtering (U-CSR), trading additional memory for faster maintenance and search performance.

## 4. Quick Paper-to-Code Reference

| Paper | Main implementation |
|---|---|
| Algorithm 2: Reverse CSR Construction | `reverse_stage_count_base_csr_kernel`, `reverse_stage_fill_base_csr_kernel` |
| Figure 4: Reverse Graph Update Pipeline | `cuvs_bang_reverse_stage.cu` |
| Algorithm 4: Generic BatchDelete | `delete_vectors()`, `reverse_stage_delete()` |
| Algorithm 6: GrAND-CAGRA BatchInsert | `insert()`, `search_ex()`, `reverse_stage_insert_edges_kernel` |
| Section IV-B: GrAND-CAGRA Extensions | `cuvs_cagra_wrapper.h`, `cuvs_bang_reverse_stage.cu` |

## 5. Suggested Reading Order for Reviewers

To understand the implementation without examining the complete cuVS codebase:

1. **Start with `cuvs_cagra_wrapper.h`** to see how GrAND exposes insertion and deletion operations through the CAGRA benchmark interface.
2. **Follow the insertion path** from `insert()` through CAGRA search to the GPU edge-update kernel, corresponding to Algorithm 6.
3. **Follow the deletion path** from `delete_vectors()` to `reverse_stage_delete()`, corresponding to Algorithm 4.
4. **Examine the reverse-graph construction kernels** to connect the implementation with Algorithm 2 and the update pipeline illustrated in Figure 4.

The paper presents generic algorithms independently of the underlying graph index. This implementation demonstrates their specialisation for CAGRA, combining lightweight atomic insertion with reverse-graph-based in-place deletion.

---

**Scope:** This guide covers GrAND-CAGRA only. GrAND-Vamana is documented separately.
