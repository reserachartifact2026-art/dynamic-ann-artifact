#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <dlfcn.h>
#include <iomanip>
#include <map>
#include <set>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <fstream>

#include "FreshANN.hpp"
#include "anns_index_interface.h"
#include "npy_loader.hpp"
#include "simple_json.hpp"

// Global config states
static uint32_t g_dimensions = 0;
static std::string g_metric = "L2";
static std::string g_config = "{}";
static uint32_t g_k = 10;

// Symbol loaders using templates
template<typename T>
struct PluginVars {
    static IAnnsIndex<T>* (*create_fn)(uint32_t, const char*, const char*);
    static void (*destroy_fn)(IAnnsIndex<T>*);
};

template<typename T>
IAnnsIndex<T>* (*PluginVars<T>::create_fn)(uint32_t, const char*, const char*) = nullptr;

template<typename T>
void (*PluginVars<T>::destroy_fn)(IAnnsIndex<T>*) = nullptr;

struct SearchMetrics {
    uint32_t timestamp;
    uint32_t num_queries;
    uint32_t k;
    uint32_t active_vector_count;
    double latency_ms;
    double latency_per_query_ms;
    double qps;
    std::map<uint32_t, double> recall_at_k;
};

struct OperationMetrics {
    std::string op_type;
    uint32_t timestamp;
    uint32_t num_vectors;
    double latency_ms;
    double throughput;
};

struct Stats {
    double mean = 0;
    double min = 0;
    double max = 0;
    double std = 0;
    double p50 = 0;
    double p95 = 0;
    double p99 = 0;
    double final_val = 0;
};

Stats compute_stats(std::vector<double> values) {
    Stats s;
    if (values.empty()) return s;
    std::sort(values.begin(), values.end());
    
    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    s.mean = sum / values.size();
    s.min = values.front();
    s.max = values.back();
    s.final_val = values.back();
    
    double sq_sum = 0;
    for (double v : values) sq_sum += (v - s.mean) * (v - s.mean);
    s.std = std::sqrt(sq_sum / values.size());
    
    s.p50 = values[values.size() * 0.50];
    s.p95 = values[values.size() * 0.95];
    s.p99 = values[values.size() * 0.99];
    
    return s;
}

std::string stats_to_json(const Stats& s, bool include_final = false) {
    std::stringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "{\"mean\": " << s.mean << ", \"min\": " << s.min << ", \"max\": " << s.max 
       << ", \"std\": " << s.std << ", \"p50\": " << s.p50 << ", \"p95\": " << s.p95 
       << ", \"p99\": " << s.p99;
    if (include_final) ss << ", \"final\": " << s.final_val;
    ss << "}";
    return ss.str();
}

template<typename T>
FreshANNS<T>::FreshANNS() {
    m_pImpl = nullptr;
}

template<typename T>
FreshANNS<T>::~FreshANNS() {
    if (m_pImpl && PluginVars<T>::destroy_fn) {
        PluginVars<T>::destroy_fn(static_cast<IAnnsIndex<T>*>(m_pImpl));
    }
}

template<typename T>
void FreshANNS<T>::Init() {
    if (PluginVars<T>::create_fn) {
        m_pImpl = PluginVars<T>::create_fn(g_dimensions, g_metric.c_str(), g_config.c_str());
    }
}

template<typename T>
bool FreshANNS<T>::BuildIndex(const T* BaseVectors, uint32_t uNumBaseVectors, uint32_t uDim) {
    if (m_pImpl) {
        return static_cast<IAnnsIndex<T>*>(m_pImpl)->BuildIndex(BaseVectors, uNumBaseVectors, uDim);
    }
    return false;
}

template<typename T>
bool FreshANNS<T>::SetSearchParams(SearchParams params) {
    if (m_pImpl) {
        typename IAnnsIndex<T>::SearchParams iparams;
        iparams.uRecall = params.uRecall;
        return static_cast<IAnnsIndex<T>*>(m_pImpl)->SetSearchParams(iparams);
    }
    return false;
}

template<typename T>
void FreshANNS<T>::BatchedSearch(const T* SearchVectors, uint32_t uBatchSize, uint32_t* uNeighbors, float* fDistances) {
    if (m_pImpl) {
        static_cast<IAnnsIndex<T>*>(m_pImpl)->BatchedSearch(SearchVectors, uBatchSize, uNeighbors, fDistances);
    }
}

template<typename T>
void FreshANNS<T>::BatchedInsert(const T* InsertVectors, const uint64_t* uIDs, uint32_t uBatchSize) {
    if (m_pImpl) {
        static_cast<IAnnsIndex<T>*>(m_pImpl)->BatchedInsert(InsertVectors, uIDs, uBatchSize);
    }
}

template<typename T>
void FreshANNS<T>::BatchedDelete(const uint64_t* uIDs, uint32_t uBatchSize) {
    if (m_pImpl) {
        static_cast<IAnnsIndex<T>*>(m_pImpl)->BatchedDelete(uIDs, uBatchSize);
    }
}

template<typename T>
void FreshANNS<T>::Cleanup() {
}

void print_help() {
    std::cout << "Usage: ./anns_benchmark --workload <workload.json> --index <index.so> [--config <config_json>] [--output <output.json>] [--index_name <name>]\n";
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        print_help();
        return 1;
    }

    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 2) == "--") {
            if (i + 1 < argc && std::string(argv[i+1]).substr(0, 2) != "--") {
                args[arg.substr(2)] = argv[i+1];
                ++i;
            } else {
                args[arg.substr(2)] = "true";
            }
        }
    }

    if (args.find("workload") == args.end() || args.find("index") == args.end()) {
        print_help();
        return 1;
    }

    std::string workload_path = args["workload"];
    std::string index_path = args["index"];
    std::string config = args.count("config") ? args["config"] : "{}";
    std::string output_file = args.count("output") ? args["output"] : "";
    std::string index_name = args.count("index_name") ? args["index_name"] : "C++ Index";

    std::cout << "Loading workload: " << workload_path << "..." << std::endl;
    SimpleJson workload;
    try {
        workload = SimpleJson::parse(workload_path);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing workload: " << e.what() << std::endl;
        return 1;
    }

    std::string base_path = workload_path.substr(0, workload_path.find_last_of('.')) + "_base_vectors.npy";
    std::string query_path = workload_path.substr(0, workload_path.find_last_of('.')) + "_query_vectors.npy";

    std::vector<float> base_vectors;
    std::vector<float> query_vectors;
    size_t base_rows, base_cols, query_rows, query_cols;

    std::cout << "Loading vectors..." << std::endl;
    try {
        NpyLoader::load(base_path, base_vectors, base_rows, base_cols);
        NpyLoader::load(query_path, query_vectors, query_rows, query_cols);
    } catch (const std::exception& e) {
        std::cerr << "Error loading vectors: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "  Base: " << base_rows << " x " << base_cols << std::endl;
    std::cout << "  Query: " << query_rows << " x " << query_cols << std::endl;

    std::cout << "Loading index library: " << index_path << "..." << std::endl;
    void* handle = dlopen(index_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::cerr << "Error loading library: " << dlerror() << std::endl;
        return 1;
    }

    PluginVars<float>::create_fn = (IAnnsIndex<float>* (*)(uint32_t, const char*, const char*))dlsym(handle, "create_index");
    PluginVars<float>::destroy_fn = (void (*)(IAnnsIndex<float>*))dlsym(handle, "destroy_index");

    if (!PluginVars<float>::create_fn || !PluginVars<float>::destroy_fn) {
        std::cerr << "Error: Shared library missing create/destroy symbols." << std::endl;
        dlclose(handle);
        return 1;
    }

    g_dimensions = workload.dimensions;
    g_config = config;

    FreshANNS<float> index;
    index.Init();
    
    std::map<uint32_t, std::vector<SimpleJson::GroundTruth>> gt_map;
    for (const auto& sr : workload.search_results) {
        gt_map[sr.timestamp] = sr.ground_truth;
    }

    std::vector<SearchMetrics> search_metrics;
    std::vector<OperationMetrics> operation_metrics;
    std::vector<double> all_qps;
    std::vector<double> all_insert_throughput;
    std::vector<double> all_delete_throughput;
    std::map<uint32_t, std::vector<double>> all_recalls;

    uint32_t vectors_inserted = 0, vectors_deleted = 0;
    uint32_t total_queries = 0;
    double insert_time_seconds = 0, delete_time_seconds = 0, search_time_seconds = 0;

    auto start_all = std::chrono::high_resolution_clock::now();

    for (const auto& op : workload.operations) {
        if (op.type == "insert") {
            std::vector<float> batch_vecs(op.vector_ids.size() * workload.dimensions);
            for (size_t i = 0; i < op.vector_ids.size(); ++i) {
                std::copy(base_vectors.data() + op.vector_ids[i] * workload.dimensions,
                          base_vectors.data() + (op.vector_ids[i] + 1) * workload.dimensions,
                          batch_vecs.data() + i * workload.dimensions);
            }
            std::vector<uint64_t> ids(op.vector_ids.begin(), op.vector_ids.end());
            
            auto s1 = std::chrono::high_resolution_clock::now();
            index.BatchedInsert(batch_vecs.data(), ids.data(), op.vector_ids.size());
            auto s2 = std::chrono::high_resolution_clock::now();
            
            double latency_ms = std::chrono::duration<double, std::milli>(s2 - s1).count();
            double throughput = op.vector_ids.size() / (latency_ms / 1000.0);
            
            operation_metrics.push_back({"insert", op.step, (uint32_t)op.vector_ids.size(), latency_ms, throughput});
            all_insert_throughput.push_back(throughput);
            vectors_inserted += op.vector_ids.size();
            insert_time_seconds += latency_ms / 1000.0;
            
        } else if (op.type == "delete") {
            std::vector<uint64_t> ids(op.vector_ids.begin(), op.vector_ids.end());
            
            auto s1 = std::chrono::high_resolution_clock::now();
            index.BatchedDelete(ids.data(), op.vector_ids.size());
            auto s2 = std::chrono::high_resolution_clock::now();
            
            double latency_ms = std::chrono::duration<double, std::milli>(s2 - s1).count();
            double throughput = op.vector_ids.size() / (latency_ms / 1000.0);
            
            operation_metrics.push_back({"delete", op.step, (uint32_t)op.vector_ids.size(), latency_ms, throughput});
            all_delete_throughput.push_back(throughput);
            vectors_deleted += op.vector_ids.size();
            delete_time_seconds += latency_ms / 1000.0;
            
        } else if (op.type == "search") {
            g_k = op.k; 
            
            FreshANNS<float>::SearchParams sp;
            sp.uRecall = op.k;
            index.SetSearchParams(sp);

            std::vector<float> queries(op.num_queries * workload.dimensions);
            std::copy(query_vectors.data() + op.query_ids_start * workload.dimensions,
                      query_vectors.data() + (op.query_ids_end + 1) * workload.dimensions,
                      queries.data());

            std::vector<uint32_t> res_ids(op.num_queries * op.k);
            std::vector<float> res_dists(op.num_queries * op.k);

            auto s1 = std::chrono::high_resolution_clock::now();
            index.BatchedSearch(queries.data(), op.num_queries, res_ids.data(), res_dists.data());
            auto s2 = std::chrono::high_resolution_clock::now();
            
            double search_time_ms = std::chrono::duration<double, std::milli>(s2 - s1).count();
            double qps_val = op.num_queries / (search_time_ms / 1000.0);
            all_qps.push_back(qps_val);
            search_time_seconds += search_time_ms / 1000.0;
            total_queries += op.num_queries;

            SearchMetrics sm;
            sm.timestamp = op.step;
            sm.num_queries = op.num_queries;
            sm.k = op.k;
            sm.latency_ms = search_time_ms;
            sm.latency_per_query_ms = search_time_ms / op.num_queries;
            sm.qps = qps_val;
            sm.active_vector_count = (op.active_count > 0) ? op.active_count : (vectors_inserted - vectors_deleted); 

            if (gt_map.count(op.step)) {
                const auto& batch_gt = gt_map[op.step];
                double batch_recall = 0;
                for (size_t q = 0; q < std::min((size_t)op.num_queries, batch_gt.size()); ++q) {
                    std::set<uint32_t> gt_set(batch_gt[q].neighbor_ids.begin(), batch_gt[q].neighbor_ids.end());
                    size_t count = 0;
                    for (size_t j = 0; j < op.k; ++j) {
                        if (gt_set.count(res_ids[q * op.k + j])) count++;
                    }
                    batch_recall += (double)count / op.k;
                }
                double avg_batch_recall = batch_recall / op.num_queries;
                sm.recall_at_k[op.k] = avg_batch_recall;
                all_recalls[op.k].push_back(avg_batch_recall);
            }
            search_metrics.push_back(sm);
        }
    }

    auto end_all = std::chrono::high_resolution_clock::now();
    double total_time_s = std::chrono::duration<double>(end_all - start_all).count();

    std::vector<double> final_recalls;
    for(auto const& [k, r_vec] : all_recalls) {
        final_recalls.insert(final_recalls.end(), r_vec.begin(), r_vec.end());
    }

    double avg_recall = final_recalls.empty() ? 0 : std::accumulate(final_recalls.begin(), final_recalls.end(), 0.0) / final_recalls.size();
    double avg_latency = search_metrics.empty() ? 0 : std::accumulate(search_metrics.begin(), search_metrics.end(), 0.0, [](double sum, const SearchMetrics& sm){ return sum + sm.latency_per_query_ms; }) / search_metrics.size();
    double qps = total_queries / total_time_s;

    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "Benchmark Results: " << index_name << "\n";
    std::cout << std::string(60, '=') << "\n";
    std::cout << std::left << std::setw(20) << "Dataset:" << workload.dataset << "\n";
    std::cout << std::left << std::setw(20) << "Workload:" << workload.workload_mode << "\n";
    std::cout << std::left << std::setw(20) << "Total Time:" << std::fixed << std::setprecision(2) << total_time_s << " s\n";
    std::cout << std::left << std::setw(20) << "Total Queries:" << total_queries << "\n";
    std::cout << std::left << std::setw(20) << "Avg Recall:" << std::fixed << std::setprecision(4) << avg_recall * 100 << "%\n";
    std::cout << std::left << std::setw(20) << "Avg Latency:" << std::fixed << std::setprecision(4) << avg_latency << " ms/query\n";
    std::cout << std::left << std::setw(20) << "Throughput:" << std::fixed << std::setprecision(2) << qps << " QPS\n";
    std::cout << std::string(60, '=') << std::endl;

    if (!output_file.empty()) {
        std::ofstream out(output_file);
        if (out.is_open()) {
            out << std::fixed << std::setprecision(6);
            out << "{\n";
            out << "  \"workload_file\": \"" << workload_path << "\",\n";
            out << "  \"index_name\": \"" << index_name << "\",\n";
            out << "  \"dataset\": \"" << workload.dataset << "\",\n";
            out << "  \"workload\": \"" << workload.workload_mode << "\",\n";
            out << "  \"dimensions\": " << workload.dimensions << ",\n";
            
            out << "  \"operations\": {\n";
            out << "    \"total\": " << workload.operations.size() << ",\n";
            out << "    \"inserts\": " << std::count_if(workload.operations.begin(), workload.operations.end(), [](const SimpleJson::Operation& o){ return o.type == "insert"; }) << ",\n";
            out << "    \"deletes\": " << std::count_if(workload.operations.begin(), workload.operations.end(), [](const SimpleJson::Operation& o){ return o.type == "delete"; }) << ",\n";
            out << "    \"searches\": " << search_metrics.size() << ",\n";
            out << "    \"vectors_inserted\": " << vectors_inserted << ",\n";
            out << "    \"vectors_deleted\": " << vectors_deleted << ",\n";
            out << "    \"queries_executed\": " << total_queries << "\n";
            out << "  },\n";

            out << "  \"timing\": {\n";
            out << "    \"total_seconds\": " << total_time_s << ",\n";
            out << "    \"insert_seconds\": " << insert_time_seconds << ",\n";
            out << "    \"delete_seconds\": " << delete_time_seconds << ",\n";
            out << "    \"search_seconds\": " << search_time_seconds << "\n";
            out << "  },\n";

            out << "  \"recall_summary\": {\n";
            bool first_k = true;
            for (auto const& [k, r_vec] : all_recalls) {
                if (!first_k) out << ",\n";
                out << "    \"" << k << "\": " << stats_to_json(compute_stats(r_vec), true);
                first_k = false;
            }
            out << "\n  },\n";

            out << "  \"throughput\": {\n";
            out << "    \"search_qps\": " << stats_to_json(compute_stats(all_qps)) << ",\n";
            out << "    \"insert_throughput\": " << stats_to_json(compute_stats(all_insert_throughput)) << ",\n";
            out << "    \"delete_throughput\": " << stats_to_json(compute_stats(all_delete_throughput)) << "\n";
            out << "  },\n";

            out << "  \"search_metrics\": [\n";
            for (size_t i = 0; i < search_metrics.size(); ++i) {
                const auto& m = search_metrics[i];
                out << "    {\n";
                out << "      \"timestamp\": " << m.timestamp << ",\n";
                out << "      \"num_queries\": " << m.num_queries << ",\n";
                out << "      \"k\": " << m.k << ",\n";
                out << "      \"active_vector_count\": " << m.active_vector_count << ",\n";
                out << "      \"latency_ms\": " << m.latency_ms << ",\n";
                out << "      \"qps\": " << m.qps << ",\n";
                out << "      \"recall_at_k\": {";
                bool first_rk = true;
                for (auto const& [rk, rv] : m.recall_at_k) {
                    if (!first_rk) out << ", ";
                    out << "\"" << rk << "\": " << rv;
                    first_rk = false;
                }
                out << "}\n";
                out << "    }" << (i == search_metrics.size() - 1 ? "" : ",") << "\n";
            }
            out << "  ]\n";
            out << "}\n";
            std::cout << "Results saved to: " << output_file << std::endl;
        } else {
            std::cerr << "Error: Could not open output file: " << output_file << std::endl;
        }
    }

    index.Cleanup();
    return 0;
}
