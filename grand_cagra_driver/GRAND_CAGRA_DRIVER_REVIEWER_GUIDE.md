# GrAND-CAGRA Driver: Reviewer Guide

This document provides a high-level guide to the **GrAND-CAGRA driver**, the program that replays the dynamic workloads on GrAND-CAGRA and reports the throughput and recall numbers in *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*.

The driver contains no index algorithms. The GrAND-CAGRA insertion, deletion and reverse-graph code lives in `nvidia-cuvs/` and is documented in the [GrAND-CAGRA reviewer guide](../nvidia-cuvs/GRAND_CAGRA_REVIEWER_GUIDE.md). This guide explains how a workload reaches that code and how the reported numbers are measured.

The code lives in `grand_cagra_driver/`. Paths below are relative to `grand_cagra_driver/` unless they start with `../`.

## 1. Where the Driver Fits

Every system in the paper is evaluated on the same workload files:

`WLG (wlg/) → workload .jsonl (operation ids + exact ground truth) → one driver per system → throughput and recall`

| System | Driver | Reads the workload with |
|---|---|---|
| GrAND-CAGRA | [`grand_cagra_v11_driver.cpp`](v11_drivers/grand_cagra_v11_driver.cpp) (this folder) | [`v11_loader.hpp`](v11_drivers/v11_loader.hpp) |
| GrAND-Vamana | [`fda2_main.cu`](../fda2/src/fda2_main.cu) | [`fda2/src/v11_loader.hpp`](../fda2/src/v11_loader.hpp) |
| FreshDiskANN-GPU | [`fda_main.cu`](../fda/src/fda_main.cu) | [`fda/src/v11_loader.hpp`](../fda/src/v11_loader.hpp) |

The workload generator only writes the files; it does not run any index (see the [WLG reviewer guide](../wlg/WLG_REVIEWER_GUIDE.md)). All three drivers parse the files with the same header-only loader, and all compute recall against the ground truth embedded in the file.

Inside GrAND-CAGRA, a call passes through three layers:

`grand_cagra_v11_driver → GrandCagra<T> API (libgrand_cagra.so) → cuVS CAGRA benchmark plugin (libcuvs_cagra_ann_bench.so) → GrAND GPU kernels`

| Layer | Source | Role |
|---|---|---|
| Driver | [`grand_cagra_v11_driver.cpp`](v11_drivers/grand_cagra_v11_driver.cpp) | Loads vectors, streams the workload, times each batch, computes recall |
| `GrandCagra<T>` API | [`grand_cagra.hpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra.hpp), [`grand_cagra_wrapper.cpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp) | Small C++ interface: build or load an index, then `BatchedInsert` / `BatchedDelete` / `BatchedSearch` |
| Plugin loader | [`grand_cagra_helpers.hpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_helpers.hpp) | `dlopen`s the cuVS benchmark plugin and creates the CAGRA algorithm object |
| Index operations | [`cuvs_cagra_wrapper.h`](../nvidia-cuvs/cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h) | `insert()`, `delete_vectors()` and search, which launch the GrAND kernels (see the GrAND-CAGRA guide) |

## 2. Code Organisation

| Component | Source file | Purpose |
|---|---|---|
| Workload driver | [`v11_drivers/grand_cagra_v11_driver.cpp`](v11_drivers/grand_cagra_v11_driver.cpp) | The driver used for all GrAND-CAGRA results in the paper |
| Workload loader | [`v11_drivers/v11_loader.hpp`](v11_drivers/v11_loader.hpp) | Streams the multi-line JSON workload and loads `.fbin` / `.fvecs` vectors; shared with GrAND-Vamana and FreshDiskANN-GPU |
| Workload self-test | [`v11_drivers/v11_selftest.cpp`](v11_drivers/v11_selftest.cpp) | Checks a workload file without running any index: parse counts, id ranges, and a brute-force recomputation of the first query's ground truth |
| Build | [`v11_drivers/Makefile`](v11_drivers/Makefile) | Builds the driver against `libgrand_cagra.so`, and the self-test |
| Example configuration | [`v11_drivers/grand_cagra.cfg`](v11_drivers/grand_cagra.cfg), [`v11_drivers/grand_cagra.json`](v11_drivers/grand_cagra.json), [`configs/`](configs) | Templates for the two configuration files (Section 4) |
| Earlier API snapshot | [`wrapper_cuvs_bench/`](wrapper_cuvs_bench) | Older copy of the `GrandCagra` API sources, kept for reference. The build uses the copy in `../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/` |

The same `nvidia-cuvs/cpp/bench/ann/src/grand_cagra/` folder also has [`grand_cagra_driver.cpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_driver.cpp), a standalone test driver configured entirely by `grand_cagra.cfg`. It was used during development and is not used for the paper's workloads.

**Recommended starting point:** the workload loop in [`grand_cagra_v11_driver.cpp`](v11_drivers/grand_cagra_v11_driver.cpp#L178-L237), where each insert, delete and search batch is passed to the index.

## 3. How a Workload Is Replayed

**High-level execution flow:**

`Load base and query vectors → Create the index object → Build and save, or load → Warm up → Stream the workload batch by batch → Report statistics`

| Step | Code location | Description |
|---|---|---|
| 1. Parse options | [`run()`](v11_drivers/grand_cagra_v11_driver.cpp#L52-L81) | `--k`, `--base-rows`, `--slot-rows`, `--metric`, `--cfg`, `--build` / `--load`, `--dtype` |
| 2. Load vectors | [L92-L101](v11_drivers/grand_cagra_v11_driver.cpp#L92-L101) | Loads up to `--slot-rows` base rows and the full query set ([`loadVectors()`](v11_drivers/v11_loader.hpp#L101-L106)) |
| 3. Cosine only | [L103-L114](v11_drivers/grand_cagra_v11_driver.cpp#L103-L114) | L2-normalises base and query, then uses inner product |
| 4. Create the index object | [L116-L124](v11_drivers/grand_cagra_v11_driver.cpp#L116-L124) | `SetDatasetParams`, then [`CreateAlgo()`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp#L313-L405), which reads `grand_cagra.cfg` and the JSON configuration and creates the cuVS CAGRA object |
| 5. Build or load | [L126-L142](v11_drivers/grand_cagra_v11_driver.cpp#L126-L142) | `--build`: builds a CAGRA index over the first `--base-rows` points (the seed), saves it, and exits. `--load`: loads that index and continues |
| 6. Warm-up | [L148-L164](v11_drivers/grand_cagra_v11_driver.cpp#L148-L164) | Three untimed searches on the first query batch, so the measurements reflect steady state |
| 7. Stream the workload | [L178-L237](v11_drivers/grand_cagra_v11_driver.cpp#L178-L237) | [`v11::stream_batched()`](v11_drivers/v11_loader.hpp#L237-L252) calls back once per batch (below) |
| 8. Report | [L242-L257](v11_drivers/grand_cagra_v11_driver.cpp#L242-L257) | Totals, per-operation throughput, and mean Recall@k |

For each batch in step 7:

| Batch | Driver code | API call → index operation |
|---|---|---|
| Insert | [L181-L197](v11_drivers/grand_cagra_v11_driver.cpp#L181-L197) | Gathers the base vectors by id; [`BatchedInsert()`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp#L877-L1014) → `insert()` in `cuvs_cagra_wrapper.h` |
| Delete | [L199-L208](v11_drivers/grand_cagra_v11_driver.cpp#L199-L208) | [`BatchedDelete()`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp#L1016-L1112) → `delete_vectors()` in `cuvs_cagra_wrapper.h` |
| Search | [L210-L237](v11_drivers/grand_cagra_v11_driver.cpp#L210-L237) | Gathers the query vectors by id; [`BatchedSearch()`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp#L683-L795) → CAGRA search; then recall against the embedded ground truth |

**What is measured.**
- Each timer wraps only the API call. Reading the workload and gathering vectors are not timed.
- Throughput is the number of points processed divided by the summed time of that operation's batches.
- Recall@k is computed per query as |returned top-k ∩ ground-truth top-k| / k, then averaged over all queries in the workload. The ground truth is exact over the points live at that step (computed by WLG).
- Every batch also prints a `[PSTEP]` line with its own time, throughput and (for searches) recall.

## 4. Configuration Files

The driver takes two configuration files:

| File | Format | Contents |
|---|---|---|
| `grand_cagra.cfg` (passed with `--cfg`) | `key=value` | `data_prefix=` (folder holding the dataset file named in the JSON) and `index_prefix=` (folder where the index is saved and loaded). The driver changes into this file's folder, and `CreateAlgo()` reads it from there |
| JSON configuration (4th argument) | cuVS benchmark format | `dataset` (`base_file`, `rows`, `dims`, `distance`), CAGRA `build_param` (`graph_degree`, `intermediate_graph_degree`, `graph_build_algo`), `insert_param`, index `name` / `file`, and `search_params` (`itopk`, `search_width`) |

[`configs/sift_gc.json`](configs/sift_gc.json) is a complete SIFT-1M example. `base_file` must be a `.fbin` file in `data_prefix` that holds the same vectors as the driver's `<base>` argument. `${DATA_ROOT}` in the templates is a placeholder; replace it with a real path.

## 5. Building and Running

**1. Build the cuVS CAGRA benchmark plugin** (`libcuvs_cagra_ann_bench.so`) from `../nvidia-cuvs/`, with the CAGRA benchmark enabled (`CUVS_ANN_BENCH_USE_CUVS_CAGRA`; the GrAND sources are listed in [`cpp/bench/ann/CMakeLists.txt`](../nvidia-cuvs/cpp/bench/ann/CMakeLists.txt)).

**2. Build the `GrandCagra` API library**, with the conda environment used for cuVS active:

```bash
cd nvidia-cuvs/cpp/bench/ann/src/grand_cagra
make CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++ libgrand_cagra.so
```

**3. Build the driver and the self-test:**

```bash
cd grand_cagra_driver/v11_drivers
make GC_DIR=<repo>/nvidia-cuvs/cpp/bench/ann/src/grand_cagra
```

**4. Run in two steps.** Both steps use the same arguments except the last flag:

```bash
export LD_LIBRARY_PATH=<GC_DIR>:<folder with libcuvs_cagra_ann_bench.so>:$CONDA_PREFIX/lib
./grand_cagra_v11_driver base.fbin query.fbin sift-1m_sliding_window.jsonl sift_gc.json \
    --cfg grand_cagra.cfg --k 10 --base-rows 500000 --slot-rows 1000000 --metric l2 --build
./grand_cagra_v11_driver base.fbin query.fbin sift-1m_sliding_window.jsonl sift_gc.json \
    --cfg grand_cagra.cfg --k 10 --base-rows 500000 --slot-rows 1000000 --metric l2 --load
```

- `--base-rows` is the seed size (`base_offset` in the workload's `.meta.json`).
- `--slot-rows` is the index capacity: the largest point id in the workload plus one.
- `--metric` must match the `metric` field in the workload's `.meta.json`: `L2` → `l2`, `IP` → `ip`, `cosine` → `cosine`. The embedded ground truth was computed with that metric, so a mismatch lowers recall sharply: on Text2Image-10M (`IP`), `--metric l2` gives about 65% Recall@10 instead of about 91%.

On an A100, the SIFT-1M sliding-window run reports about 99.5% Recall@10, about 350K inserts/s, about 1M deletes/s and about 385K queries/s.

To check a workload file without any GPU code:

```bash
./v11_selftest <workload.jsonl> <base> <query> <dim> <l2|cosine> <base_offset> <k>
```

## 6. Suggested Reading Order for Reviewers

1. **Read the workload loop** in [`grand_cagra_v11_driver.cpp`](v11_drivers/grand_cagra_v11_driver.cpp#L178-L237) to see how batches are timed and how recall is computed.
2. **Read [`grand_cagra.hpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra.hpp)**, the whole API in about 100 lines.
3. **Follow one insert** from `BatchedInsert()` in [`grand_cagra_wrapper.cpp`](../nvidia-cuvs/cpp/bench/ann/src/grand_cagra/grand_cagra_wrapper.cpp#L877-L1014) into `insert()` in `cuvs_cagra_wrapper.h`, then continue with the [GrAND-CAGRA reviewer guide](../nvidia-cuvs/GRAND_CAGRA_REVIEWER_GUIDE.md).
4. **Skim [`v11_loader.hpp`](v11_drivers/v11_loader.hpp)** to confirm that all systems read the workloads the same way.

---

**Scope:** This guide covers the GrAND-CAGRA driver only. The GrAND-CAGRA algorithms, GrAND-Vamana, FreshDiskANN-GPU and the workload generator are documented separately.
