#include "dataset.hpp"
#include "ground_truth.hpp"
#include "workload_generator.hpp"
// #include "gpu_ground_truth.cuh"
#include <iostream>
#include <chrono>
#include <map>
#include <string>
#include <omp.h>

void print_help() {
    std::cout <<
"Usage:\n"
"  ./workload_generator --workload sliding_window --dataset sift-1m --output ./workloads/\n\n"
"Workload types (mirror Python WLG):\n"
"  sliding_window   - fixed window of recent vectors (insert + delete-old + search per cycle)\n"
"  expiration_time  - vectors with TTL 10:2:1 (short:long:permanent)\n"
"  clustered        - per-cluster insert → search → delete → search\n"
"  msturing_ih      - 90% insert / 10% search, no deletes\n"
"  interleaved      - random mix with --insert-prob/--search-prob/--delete-prob\n\n"
"Required:\n"
"  --workload, --dataset, --output\n\n"
"Common options:\n"
"  --total-vectors N  inserts beyond the prebuilt graph (default: num_base - base_offset)\n"
"  --total-queries N  default 10000\n"
"  --insert-batch N   default 1000\n"
"  --delete-batch N   default 1000\n"
"  --search-batch N   default 100\n"
"  --k N              GT max neighbors (default 100)\n"
"  --seed N           default 42\n"
"  --base-offset N    insert IDs start here; GT seeded with [0,base_offset). Use with prebuilt graph.\n"
"  --insert-prob F    interleaved only (default 0.5)\n"
"  --search-prob F    interleaved only (default 0.3)\n"
"  --delete-prob F    interleaved only (default 0.2)\n"
"  --format json|jsonl  default jsonl (BANG-vamana-gpu stream format with embedded GT)\n"
"  --data-dir PATH    dataset cache directory (default ./data)\n"
"\nDownload-only mode:\n"
"  ./workload_generator --download --dataset sift-1m [--data-dir ./data]\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) { print_help(); return 1; }

    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.substr(0,2) == "--") {
            if (i + 1 < argc && std::string(argv[i+1]).substr(0,2) != "--") {
                args[a.substr(2)] = argv[i+1]; ++i;
            } else {
                args[a.substr(2)] = "true";
            }
        }
    }

    std::string data_dir = args.count("data-dir") ? args["data-dir"] : "./data";

    // Download-only mode: --download --dataset <name> [--data-dir <path>]
    if (args.count("download")) {
        if (!args.count("dataset")) {
            std::cerr << "Missing required: --dataset (when using --download)\n";
            return 1;
        }
        DatasetLoader dl(data_dir);
        return dl.download(args["dataset"]) ? 0 : 1;
    }

    if (!args.count("workload") || !args.count("dataset") || !args.count("output")) {
        std::cerr << "Missing required: --workload, --dataset, --output\n";
        print_help();
        return 1;
    }

    WorkloadParams params;
    params.workload_type = args["workload"];
    if (args.count("total-vectors")) params.total_vectors = std::stoull(args["total-vectors"]);
    if (args.count("total-queries")) params.total_queries = std::stoull(args["total-queries"]);
    if (args.count("insert-batch"))  params.insert_batch  = std::stoull(args["insert-batch"]);
    if (args.count("delete-batch"))  params.delete_batch  = std::stoull(args["delete-batch"]);
    if (args.count("search-batch"))  params.search_batch  = std::stoull(args["search-batch"]);
    if (args.count("k"))             params.k             = std::stoull(args["k"]);
    if (args.count("seed"))          params.seed          = std::stoi(args["seed"]);
    if (args.count("base-offset"))   params.base_offset   = std::stoull(args["base-offset"]);
    if (args.count("insert-prob"))   params.insert_prob   = std::stof(args["insert-prob"]);
    if (args.count("search-prob"))   params.search_prob   = std::stof(args["search-prob"]);
    if (args.count("delete-prob"))   params.delete_prob   = std::stof(args["delete-prob"]);

    DatasetLoader loader(data_dir);
    Dataset dataset;
    size_t max_base = args.count("max-base") ? std::stoull(args["max-base"]) : 0;
    try {
        dataset = loader.load(args["dataset"], max_base);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load dataset: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Dataset loaded: " << dataset.num_base << " base, "
              << dataset.num_queries << " queries\n";

    if (!args.count("total-vectors")) {
        params.total_vectors = (dataset.num_base > params.base_offset)
                               ? (dataset.num_base - params.base_offset) : 0;
    }
    if (params.base_offset + params.total_vectors > dataset.num_base) {
        std::cerr << "[error] base_offset (" << params.base_offset
                  << ") + total_vectors (" << params.total_vectors
                  << ") > dataset size (" << dataset.num_base << ")\n";
        return 1;
    }
    if (params.base_offset + params.total_vectors != dataset.num_base) {
        std::cerr << "[warn] base_offset + total_vectors ("
                  << (params.base_offset + params.total_vectors)
                  << ") != dataset size (" << dataset.num_base
                  << "). Recall meaningful only if prebuilt graph covers exactly IDs 0.."
                  << (params.base_offset > 0 ? params.base_offset - 1 : 0) << ".\n";
    }

    DistanceMetric metric = DistanceMetric::L2;
    if (dataset.distance_metric == "IP") metric = DistanceMetric::IP;
    else if (dataset.distance_metric == "cosine") metric = DistanceMetric::COSINE;

    StreamingGroundTruth gt(dataset.num_base, dataset.dimensions, metric);
    // CudaGroundTruth gt(dataset.base_vectors_float.data(), dataset.num_base, dataset.dimensions);

    if (params.base_offset > 0) {
        std::cout << "Seeding GT with " << params.base_offset
                  << " prebuilt IDs (0.." << (params.base_offset - 1) << ")\n";
        std::vector<uint64_t> ids(params.base_offset);
        std::vector<float> vecs(params.base_offset * dataset.dimensions);
        for (size_t i = 0; i < params.base_offset; ++i) ids[i] = i;
        std::copy(dataset.base_vectors_float.data(),
                  dataset.base_vectors_float.data() + params.base_offset * dataset.dimensions,
                  vecs.data());
        gt.insert_batch(ids, vecs);
    }

    SimpleWorkloadGenerator gen(dataset, params);
    std::vector<Operation> ops = gen.generate();
    std::vector<std::vector<GroundTruthResult>> all_search_results;

    uint32_t timestamp = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::cout << "Total Steps: " << ops.size() << "\n";

    // Process ops in CANONICAL order (the order the generator emitted them).
    // GT for each search op reflects the active set at that point — which is
    // the post-cycle state, matching Python's runner. The JSONL writer will
    // shuffle within-cycle for the on-disk file, but GT is correct because
    // it's computed here, before shuffling.
    for (auto& op : ops) {
        timestamp++;
        op.step = timestamp;
        if (op.type == "insert") {
            std::vector<float> ins(op.num_vectors * dataset.dimensions);
            for (size_t i = 0; i < op.num_vectors; ++i) {
                uint64_t id = op.vector_ids[i];
                std::copy(dataset.base_vectors_float.data() + id * dataset.dimensions,
                          dataset.base_vectors_float.data() + (id + 1) * dataset.dimensions,
                          ins.data() + i * dataset.dimensions);
            }
            gt.insert_batch(op.vector_ids, ins);
        } else if (op.type == "delete") {
            gt.remove_batch(op.vector_ids);
        } else if (op.type == "search") {
            std::vector<float> q(op.num_queries * dataset.dimensions);
            for (size_t i = 0; i < op.num_queries; ++i) {
                uint32_t gid = op.query_ids_start + (uint32_t)i;
                std::copy(dataset.query_vectors_float.data() + gid * dataset.dimensions,
                          dataset.query_vectors_float.data() + (gid + 1) * dataset.dimensions,
                          q.data() + i * dataset.dimensions);
            }
            auto res = gt.compute_ground_truth_batch(q, params.k, timestamp,
                                                    omp_get_max_threads());
            all_search_results.push_back(res);
            op.active_count = gt.get_active_count();
        }
        if (timestamp % 50 == 0) {
            std::cout << "  Step " << timestamp << ", Active: " << gt.get_active_count() << "\n";
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    float total_s = std::chrono::duration<float>(t1 - t0).count();

    std::string format = args.count("format") ? args["format"] : "jsonl";
    if (format == "jsonl") {
        gen.save_workload_jsonl(args["dataset"], args["output"], ops, all_search_results);
    } else if (format == "json") {
        gen.save_workload_json(args["dataset"], args["output"], ops, all_search_results, total_s);
    } else if (format == "bin") {
        gen.save_workload_bin(args["dataset"], args["output"], ops, all_search_results);
    } else {
        std::cerr << "Unknown --format: " << format << " (use json or jsonl)\n";
        return 1;
    }

    return 0;
}
