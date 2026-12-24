# GrAND: Artifact

Code for *GrAND: GPU-based Dynamic Graph Indexes for Approximate Nearest Neighbour Search*.

## How the pieces fit together

`wlg/ (workload generator) → workload files with exact ground truth → one driver per system → throughput and recall`

The workload generator writes each workload once. Every system then replays the same files, so all systems are scored against identical ground truth.

| Folder | What it contains | Reviewer guide |
|---|---|---|
| [`wlg/`](wlg) | **WLG**, the workload generator: turns a dataset into batched insert / delete / search operations and embeds the exact top-k for every search | [WLG_REVIEWER_GUIDE.md](wlg/WLG_REVIEWER_GUIDE.md) |
| [`fda2/`](fda2) | **GrAND-Vamana**: the index and its workload driver (`fda2_main.cu`) | [GRAND_VAMANA_REVIEWER_GUIDE.md](fda2/GRAND_VAMANA_REVIEWER_GUIDE.md) |
| [`nvidia-cuvs/`](nvidia-cuvs) | **GrAND-CAGRA**: cuVS/CAGRA extended with batched insertion and deletion (`cpp/bench/ann/src/grand_cagra/`, `cpp/bench/ann/src/cuvs/cuvs_cagra_wrapper.h`) | [GRAND_CAGRA_REVIEWER_GUIDE.md](nvidia-cuvs/GRAND_CAGRA_REVIEWER_GUIDE.md) |
| [`grand_cagra_driver/`](grand_cagra_driver) | The **GrAND-CAGRA driver**: replays workloads on GrAND-CAGRA and reports throughput and recall | [GRAND_CAGRA_DRIVER_REVIEWER_GUIDE.md](grand_cagra_driver/GRAND_CAGRA_DRIVER_REVIEWER_GUIDE.md) |
| [`fda/`](fda) | **FreshDiskANN-GPU**, the GPU FreshDiskANN baseline, and its workload driver (`fda_main.cu`) | [FRESHDISKANN_GPU_REVIEWER_GUIDE.md](fda/FRESHDISKANN_GPU_REVIEWER_GUIDE.md) |
| [`bench_harness/`](bench_harness) | Scripts that ran the experiments across systems and datasets, plus dataset-preparation and result-parsing helpers | — |

`Supplementary Material.pdf` contains the supplementary material referenced in the paper.
