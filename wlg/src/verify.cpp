// verify.cpp — check that StreamingGroundTruth produces results matching a
// reference groundtruth binary file.
//
// Groundtruth binary format (little-endian):
//   uint32  n   — number of queries
//   uint32  k   — neighbors per query
//   uint32[n*k] — neighbor IDs, row-major
//
// Usage:
//   ./verify --dataset <name> --gt <path-to-gt.bin>
//            [--k N]          (how many neighbors to check; defaults to k in file)
//            [--data-dir PATH] (default ./data)
//            [--threads N]    (OMP threads; default: all available)
//            [--max-base N]   (limit base vectors loaded; 0 = all)

#include "dataset.hpp"
#include "ground_truth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

// ---------------------------------------------------------------------------
// Load the binary groundtruth file.
// ---------------------------------------------------------------------------
struct GTFile {
    uint32_t n;   // number of queries
    uint32_t k;   // neighbors per query
    std::vector<uint32_t> ids;  // n*k row-major neighbor IDs
};

static GTFile load_gt_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open groundtruth file: " + path);

    GTFile gt{};
    f.read(reinterpret_cast<char*>(&gt.n), sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(&gt.k), sizeof(uint32_t));
    if (!f)
        throw std::runtime_error("Groundtruth file too short (missing header)");

    gt.ids.resize((size_t)gt.n * gt.k);
    f.read(reinterpret_cast<char*>(gt.ids.data()),
           (std::streamsize)gt.ids.size() * sizeof(uint32_t));

    if (!f)
        throw std::runtime_error(
            "Groundtruth file is truncated — expected " +
            std::to_string((size_t)gt.n * gt.k) + " uint32s after header");

    return gt;
}

// ---------------------------------------------------------------------------
// Recall@k: fraction of computed neighbors found in the reference top-ref_k.
// We check recall of the first `check_k` computed neighbors against the
// reference top-`ref_k` neighbors (ref_k typically == check_k).
// ---------------------------------------------------------------------------
static double recall_at_k(
    const std::vector<uint32_t>& computed,   // check_k entries
    const uint32_t*               ref,        // ref_k entries from GT file
    size_t                        check_k,
    size_t                        ref_k)
{
    size_t found = 0;
    for (size_t i = 0; i < check_k; ++i) {
        uint32_t id = computed[i];
        for (size_t j = 0; j < ref_k; ++j) {
            if (ref[j] == id) { ++found; break; }
        }
    }
    return static_cast<double>(found) / static_cast<double>(check_k);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
static void print_help() {
    std::cout <<
"Usage:\n"
"  ./verify --dataset <name> --gt <path>\n"
"           [--k N]          neighbors to verify (default: k in GT file)\n"
"           [--data-dir PATH] dataset cache dir (default ./data)\n"
"           [--threads N]    OMP threads (default: all available)\n"
"           [--max-base N]   limit base vectors loaded (default: all)\n"
"           [--output PATH]  write computed GT to binary file (same format as --gt)\n"
"\n"
"Groundtruth binary format:\n"
"  uint32  n   — number of queries\n"
"  uint32  k   — neighbors per query\n"
"  uint32[n*k] — neighbor IDs, row-major\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) { print_help(); return 1; }

    // ---- Parse arguments ----
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.size() >= 2 && a.substr(0, 2) == "--") {
            if (i + 1 < argc && std::string(argv[i+1]).substr(0, 2) != "--") {
                args[a.substr(2)] = argv[i+1]; ++i;
            } else {
                args[a.substr(2)] = "true";
            }
        }
    }

    if (args.count("help")) { print_help(); return 0; }

    if (!args.count("dataset") || !args.count("gt")) {
        std::cerr << "Missing required arguments: --dataset and --gt\n";
        print_help();
        return 1;
    }

    std::string dataset_name = args["dataset"];
    std::string gt_path      = args["gt"];
    std::string data_dir     = args.count("data-dir") ? args["data-dir"] : "./data";
    std::string output_path  = args.count("output")   ? args["output"] : "";
    size_t      max_base     = args.count("max-base")  ? std::stoull(args["max-base"]) : 0;
    int         num_threads  = args.count("threads")   ? std::stoi(args["threads"])
                                                        : omp_get_max_threads();

    // ---- Load groundtruth file ----
    std::cout << "Loading groundtruth file: " << gt_path << "\n";
    GTFile gt_file;
    try {
        gt_file = load_gt_bin(gt_path);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    std::cout << "  n=" << gt_file.n << "  k=" << gt_file.k << "\n";

    // Determine k to verify
    size_t check_k = args.count("k") ? std::stoull(args["k"]) : (size_t)gt_file.k;
    if (check_k == 0) {
        std::cerr << "k must be > 0\n";
        return 1;
    }
    if (check_k > (size_t)gt_file.k) {
        std::cerr << "Requested k=" << check_k << " exceeds GT file k=" << gt_file.k << "\n";
        return 1;
    }

    // ---- Load dataset ----
    std::cout << "Loading dataset: " << dataset_name << "\n";
    DatasetLoader loader(data_dir);
    Dataset dataset;
    try {
        dataset = loader.load(dataset_name, max_base);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load dataset: " << e.what() << "\n";
        return 1;
    }
    std::cout << "  base=" << dataset.num_base
              << "  queries=" << dataset.num_queries
              << "  dim=" << dataset.dimensions << "\n";

    // Sanity check
    if (dataset.num_queries < (size_t)gt_file.n) {
        std::cerr << "[warn] GT file has " << gt_file.n << " query rows but dataset has only "
                  << dataset.num_queries << " queries; clamping to dataset.\n";
        gt_file.n = (uint32_t)dataset.num_queries;
    }

    // ---- Build StreamingGroundTruth with all base vectors ----
    DistanceMetric metric = DistanceMetric::L2;
    if      (dataset.distance_metric == "IP")     metric = DistanceMetric::IP;
    else if (dataset.distance_metric == "cosine") metric = DistanceMetric::COSINE;

    std::cout << "Inserting " << dataset.num_base
              << " base vectors into StreamingGroundTruth (metric=" << dataset.distance_metric << ")...\n";

    StreamingGroundTruth sgt(dataset.num_base, dataset.dimensions, metric);

    {
        std::vector<uint64_t> ids(dataset.num_base);
        std::iota(ids.begin(), ids.end(), uint64_t(0));
        sgt.insert_batch(ids, dataset.base_vectors_float);
    }

    // ---- Compute GT for all queries ----
    size_t nq = (size_t)gt_file.n;
    const std::vector<float>& qvecs = dataset.query_vectors_float;

    if (qvecs.size() < nq * dataset.dimensions) {
        std::cerr << "Error: query vector buffer too small ("
                  << qvecs.size() << " floats, expected "
                  << nq * dataset.dimensions << ")\n";
        return 1;
    }

    std::cout << "Computing ground truth for " << nq << " queries (k=" << check_k
              << ", threads=" << num_threads << ")...\n";

    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<float> query_buf(qvecs.begin(), qvecs.begin() + nq * dataset.dimensions);
    auto results = sgt.compute_ground_truth_batch(query_buf, check_k, /*timestamp=*/0, num_threads);

    auto t1 = std::chrono::high_resolution_clock::now();
    float elapsed_s = std::chrono::duration<float>(t1 - t0).count();
    std::cout << "  Done in " << std::fixed << std::setprecision(2) << elapsed_s << " s ("
              << std::setprecision(3) << (elapsed_s / nq * 1000.0f) << " ms/query)\n";

    // ---- Write output file if requested ----
    if (!output_path.empty()) {
        std::ofstream out(output_path, std::ios::binary);
        if (!out) {
            std::cerr << "Error: cannot open output file: " << output_path << "\n";
            return 1;
        }
        uint32_t out_n = (uint32_t)nq;
        uint32_t out_k = (uint32_t)check_k;
        out.write(reinterpret_cast<const char*>(&out_n), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&out_k), sizeof(uint32_t));
        for (size_t qi = 0; qi < nq; ++qi) {
            const auto& res = results[qi];
            for (size_t i = 0; i < check_k; ++i) {
                uint32_t id = res.neighbor_ids[i];
                out.write(reinterpret_cast<const char*>(&id), sizeof(uint32_t));
            }
        }
        for (size_t qi = 0; qi < nq; ++qi) {
            const auto& res = results[qi];
            for (size_t i = 0; i < check_k; ++i) {
                float dist = res.distances[i];
                out.write(reinterpret_cast<const char*>(&dist), sizeof(float));
            }
        }
        if (!out)
            std::cerr << "[warn] Write error on output file: " << output_path << "\n";
        else
            std::cout << "Computed GT written to: " << output_path
                      << "  (n=" << out_n << ", k=" << out_k << ", + distances)\n";
    }

    // ---- Compare ----
    std::cout << "Comparing computed GT against reference...\n";

    size_t   total_correct  = 0;
    size_t   total_possible = nq * check_k;
    double   sum_recall     = 0.0;
    double   min_recall     = 1.0;
    double   max_recall     = 0.0;
    size_t   perfect        = 0;   // queries with recall == 1.0

    std::vector<double> recalls(nq);

    for (size_t qi = 0; qi < nq; ++qi) {
        const auto& res = results[qi];
        const uint32_t* ref = gt_file.ids.data() + qi * gt_file.k;
        size_t ref_k_used   = std::min((size_t)gt_file.k, check_k);

        double r = recall_at_k(res.neighbor_ids, ref, check_k, ref_k_used);
        recalls[qi] = r;

        size_t found = (size_t)::round(r * check_k);
        total_correct += found;
        sum_recall    += r;
        if (r < min_recall) min_recall = r;
        if (r > max_recall) max_recall = r;
        if (r >= 1.0 - 1e-9) ++perfect;
    }

    double mean_recall = sum_recall / (double)nq;

    // Percentile helper (sorts a copy)
    auto percentile = [&](double pct) -> double {
        std::vector<double> sorted = recalls;
        std::sort(sorted.begin(), sorted.end());
        size_t idx = std::min((size_t)(pct / 100.0 * sorted.size()), sorted.size() - 1);
        return sorted[idx];
    };

    // ---- Report ----
    std::cout << "\n";
    std::cout << "=== Verification Results ===\n";
    std::cout << "  Dataset         : " << dataset_name << "\n";
    std::cout << "  Base vectors    : " << dataset.num_base << "\n";
    std::cout << "  Queries checked : " << nq << "\n";
    std::cout << "  k               : " << check_k << "\n";
    std::cout << "  Distance metric : " << dataset.distance_metric << "\n";
    std::cout << "\n";
    std::cout << "  Mean recall@" << check_k << "  : "
              << std::fixed << std::setprecision(4) << mean_recall * 100.0 << " %\n";
    std::cout << "  Min  recall@" << check_k << "  : "
              << std::setprecision(4) << min_recall * 100.0 << " %\n";
    std::cout << "  Max  recall@" << check_k << "  : "
              << std::setprecision(4) << max_recall * 100.0 << " %\n";
    std::cout << "  P50  recall@" << check_k << "  : "
              << std::setprecision(4) << percentile(50) * 100.0 << " %\n";
    std::cout << "  P95  recall@" << check_k << "  : "
              << std::setprecision(4) << percentile(95) * 100.0 << " %\n";
    std::cout << "  P99  recall@" << check_k << "  : "
              << std::setprecision(4) << percentile(99) * 100.0 << " %\n";
    std::cout << "  Perfect queries : " << perfect << " / " << nq
              << " (" << std::setprecision(2) << 100.0 * perfect / nq << " %)\n";
    std::cout << "  Total correct   : " << total_correct << " / " << total_possible << "\n";

    if (mean_recall >= 1.0 - 1e-6) {
        std::cout << "\n[PASS] Groundtruth is exact — 100% recall across all queries.\n";
        return 0;
    } else if (mean_recall >= 0.99) {
        std::cout << "\n[PASS] Mean recall >= 99% (may be floating-point ties in distances).\n";
        return 0;
    } else {
        std::cout << "\n[FAIL] Mean recall " << std::setprecision(2) << mean_recall * 100.0
                  << "% is below 99% threshold.\n";
        return 2;
    }
}
