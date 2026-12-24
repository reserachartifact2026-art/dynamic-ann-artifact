# WLG (Workload Generator): Reviewer Guide

This document provides a high-level guide to **WLG**, the workload generator used to produce the dynamic workloads evaluated in *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*.

WLG turns a static ANN dataset into a stream of batched insert, delete and search operations. For every search batch it computes the exact top-k neighbours over the points that are live at that moment, and embeds them in the workload file. Every system (GrAND-Vamana, GrAND-CAGRA, FreshDiskANN-GPU and the other baselines) replays the same files, so recall is measured against the same ground truth for all of them.

The purpose of this guide is to help reviewers locate the relevant code and understand how the workloads and their ground truth are produced.

The code lives in `wlg/`. All paths below are relative to `wlg/`.

## 1. Where WLG Fits

WLG is the first stage of every experiment. It writes workload files and does not run any index. Each system has its own driver that replays the same files:

`WLG → workload .jsonl (operation ids + exact ground truth) → one driver per system → throughput and recall`

| System | Driver that replays the workload | Guide |
|---|---|---|
| GrAND-Vamana | [`fda2_main.cu`](../fda2/src/fda2_main.cu) | [GrAND-Vamana guide](../fda2/GRAND_VAMANA_REVIEWER_GUIDE.md) |
| GrAND-CAGRA | [`grand_cagra_v11_driver.cpp`](../grand_cagra_driver/v11_drivers/grand_cagra_v11_driver.cpp) | [GrAND-CAGRA driver guide](../grand_cagra_driver/GRAND_CAGRA_DRIVER_REVIEWER_GUIDE.md) |
| FreshDiskANN-GPU | [`fda_main.cu`](../fda/src/fda_main.cu) | [FreshDiskANN-GPU guide](../fda/FRESHDISKANN_GPU_REVIEWER_GUIDE.md) |

All drivers read the files with the same header-only loader, `v11_loader.hpp`, and compute recall against the ground truth that WLG embedded in the file. Because the ground truth is fixed in the file, every system is scored against identical answers.

## 2. Code Organisation

| Component | Source file | Purpose |
|---|---|---|
| Command line and main loop | [`main.cpp`](src/main.cpp) | Parses options, loads the dataset, generates operations, replays them to compute ground truth, writes the files |
| Workload patterns | [`workload_generator.cpp`](src/workload_generator.cpp), [`workload_generator.hpp`](src/workload_generator.hpp) | One generator per workload type; the JSONL, JSON and binary writers |
| Streaming ground truth | [`ground_truth.cpp`](src/ground_truth.cpp), [`ground_truth.hpp`](src/ground_truth.hpp) | Exact brute-force top-k over the live set (L2, inner product, cosine) |
| Datasets | [`dataset.cpp`](src/dataset.cpp), [`dataset.hpp`](src/dataset.hpp) | Dataset registry, download and loading (`.fvecs`, `.bvecs`, `.fbin`, `.u8bin`, `.hdf5`) |
| Ground-truth check | [`verify.cpp`](src/verify.cpp) | Recomputes ground truth for a dataset's query set and compares it with a reference ground-truth file |
| Benchmark runner (not used for the paper's results) | [`benchmark_runner.cpp`](src/benchmark_runner.cpp), [`anns_index_interface.h`](src/anns_index_interface.h), [`bruteforce_index.cpp`](src/bruteforce_index.cpp) | Replays a `.json` workload against any index plugin implementing `IAnnsIndex`; a brute-force plugin is included |
| GPU ground truth (not used by default) | [`gpu_ground_truth.cu`](src/gpu_ground_truth.cu) | Experimental CUDA version of the ground-truth computation; the published workloads use the CPU path |

**Recommended starting point:** the main loop in [`main.cpp`](src/main.cpp#L146-L182), which shows how operations are replayed to produce the ground truth.

## 3. How a Workload Is Produced

**High-level execution flow:**

`Load dataset → Seed live set with the base points → Generate operation list → Replay operations, computing exact top-k at each search → Write workload + metadata`

| Step | Code location | Description |
|---|---|---|
| 1. Load dataset | [`DatasetLoader::load()`](src/dataset.cpp#L336-L428) | Downloads the dataset on first use ([`download()`](src/dataset.cpp#L288-L334)) |
| 2. Seed the live set | [`main.cpp`](src/main.cpp#L123-L136) | Points `[0, base_offset)` are the pre-built seed graph; they are live from the start |
| 3. Generate operations | [`generate()`](src/workload_generator.cpp#L118-L127) | Dispatches to the selected workload pattern (Section 4) |
| 4. Replay and compute ground truth | [`main.cpp`](src/main.cpp#L152-L182) | Inserts add points to the live set, deletes remove them, and each search batch gets the exact top-k over the live set at that step ([`compute_ground_truth_batch()`](src/ground_truth.cpp#L205-L298)) |
| 5. Write the workload | [`save_workload_jsonl()`](src/workload_generator.cpp#L755-L892) | One JSON object per operation, with the ground truth embedded in each search, plus a `.meta.json` summary |

Inserts and deletes refer to rows of the dataset's base file, and searches to rows of its query file, so the workload stores ids only. The ground truth is exact: each query is compared with every live point using a bounded top-k heap, parallelised over queries with OpenMP. The default `k` is 100; drivers report recall at a smaller `k` from the same lists. A fixed random seed (`--seed`, default 42) makes the output deterministic for a given platform.

### Workload file format

The drivers read this format with `v11_loader.hpp` (a copy is in `fda/src/`, `fda2/src/` and `grand_cagra_driver/v11_drivers/`):

```text
{"op_type": "insert", "step": 1, "vector_ids": [500000, 500001, ...], "num_vectors": 10000}
{"op_type": "search", "step": 2, "point_id": [0, 1, ...], "groundtruth": [[...], ...]}
{"op_type": "delete", "step": 3, "vector_ids": [0, 1, ...], "num_vectors": 10000, "reason": "..."}
```

The `.meta.json` file records the dataset, workload type, metric, `k`, `base_offset`, and the numbers of inserts, deletes and search batches.

## 4. Workload Patterns

All patterns start from a seed graph over `[0, base_offset)` and insert the remaining points in batches of `B` (`--insert-batch`), with searches of `S` queries (`--search-batch`).

| Workload (`--workload`) | Code location | Pattern |
|---|---|---|
| `sliding_window` | [`gen_sliding_window()`](src/workload_generator.cpp#L138-L201) | Each cycle: insert `B` new points, search, delete the `B` oldest live points (FIFO), search. The live set stays at the seed size |
| `expiration_time` | [`gen_expiration_time()`](src/workload_generator.cpp#L209-L289) | Each inserted point gets a lifetime of 10 cycles, 50 cycles or permanent, in ratio 10:2:1; each cycle deletes the expired points |
| `clustered` | [`gen_clustered()`](src/workload_generator.cpp#L299-L470) | k-means partitions the insert pool; clusters are visited in random order; each cluster is inserted and then deleted, with searches in between |
| `msturing_ih` (insert-heavy) | [`gen_msturing_ih()`](src/workload_generator.cpp#L478-L538) | Each step is an insert batch with probability 0.9, else a search; no deletes |
| `interleaved` | [`gen_interleaved()`](src/workload_generator.cpp#L548-L644) | Each cycle: insert `B`, search, delete `B` random live points, search |

## 5. Building and Running

```bash
make build                 # -> ./workload_generator (needs HDF5 headers; see Makefile, HDF5_DIR)
make verify                # -> ./verify
```

Example: the SIFT-1M sliding-window workload used in the paper (seed graph over the first 500K points):

```bash
./workload_generator --workload sliding_window --dataset sift-1m --output workloads/ \
    --base-offset 500000 --insert-batch 10000 --delete-batch 10000 --search-batch 10000
```

On Linux this reproduces the published `sift-1m_sliding_window.jsonl` byte for byte. Datasets are downloaded into `--data-dir` (default `./data`) on first use. Run `./workload_generator` with no arguments for the full option list.

## 6. Suggested Reading Order for Reviewers

1. **Read [`main.cpp`](src/main.cpp)**, in particular the replay loop that computes the ground truth.
2. **Read one pattern**, e.g. `gen_sliding_window()`, then compare the others in Section 4.
3. **Read [`compute_ground_truth_batch()`](src/ground_truth.cpp#L205-L298)** to see how exact top-k is computed over the live set.
4. **Read `save_workload_jsonl()`** for the file format the drivers consume.

---

**Scope:** This guide covers the workload generator only. GrAND-Vamana, GrAND-CAGRA, the GrAND-CAGRA driver and the FreshDiskANN-GPU baseline are documented separately.
