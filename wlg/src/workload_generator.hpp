#pragma once

#include "dataset.hpp"
#include "ground_truth.hpp"
#include <vector>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <deque>
#include <random>

// Mirrors Python's WorkloadParams field-for-field.
struct WorkloadParams {
    std::string workload_type;
    size_t total_vectors = 100000;
    size_t total_queries = 10000;
    size_t insert_batch = 1000;
    size_t delete_batch = 1000;
    size_t search_batch = 100;
    size_t k = 100;
    int seed = 42;
    size_t base_offset = 0;

    float insert_prob = 0.5f;
    float search_prob = 0.3f;
    float delete_prob = 0.2f;

    size_t num_insert_ops() const {
        return std::max((size_t)1, total_vectors / insert_batch);
    }
    size_t num_search_ops() const {
        return std::max((size_t)1, total_queries / search_batch);
    }
    size_t max_points() const {
        return base_offset + total_vectors;
    }
};

// One atomic op. cycle_id groups ops that should be shuffled together at
// emit time (one Python loop iteration = one cycle).
struct Operation {
    std::string type;          // "insert" | "delete" | "search"
    uint32_t step = 0;
    uint32_t cycle_id = 0;

    // insert / delete
    std::vector<uint64_t> vector_ids;
    size_t num_vectors = 0;
    std::string reason;

    // search
    uint32_t query_ids_start = 0;
    uint32_t query_ids_end = 0;
    size_t num_queries = 0;
    size_t k = 0;
    size_t active_count = 0;   // populated by runner at GT-compute time
};

// 1:1 port of Python's SimpleWorkloadGenerator. Single class, type-dispatched.
class SimpleWorkloadGenerator {
public:
    SimpleWorkloadGenerator(const Dataset& dataset, const WorkloadParams& params);

    // Returns ops in CANONICAL ORDER (insert → delete → search within each cycle)
    // so the runner can compute GT correctly. The JSONL writer shuffles within
    // cycles before emission.
    std::vector<Operation> generate();

    // Emit canonical-order JSON state-machine file (legacy format).
    void save_workload_json(const std::string& dataset_name,
                            const std::string& output_dir,
                            const std::vector<Operation>& ops,
                            const std::vector<std::vector<GroundTruthResult>>& all_search_results,
                            float total_time_s);

    // Emit JSONL for BANG-vamana-gpu with per-cycle in-place shuffling.
    void save_workload_jsonl(const std::string& dataset_name,
                             const std::string& output_dir,
                             const std::vector<Operation>& ops,
                             const std::vector<std::vector<GroundTruthResult>>& all_search_results);

    // Emit compact binary workload (.bin + .meta.json).
    // Binary layout (little-endian):
    //   Header: magic(u32) version(u32) num_ops(u64) dimensions(u32) k(u32)
    //           base_offset(u64) max_points(u64)
    //   Per op: op_type(u8) step(u32)
    //     insert/delete: num_vectors(u64) vector_ids[num_vectors](u64)
    //                    [delete] reason_len(u16) reason[reason_len](char)
    //     search: query_ids_start(u32) query_ids_end(u32) num_queries(u32)
    //             active_count(u64)
    //             [if GT] per query: k neighbor_ids(u32)
    void save_workload_bin(const std::string& dataset_name,
                           const std::string& output_dir,
                           const std::vector<Operation>& ops,
                           const std::vector<std::vector<GroundTruthResult>>& all_search_results);

private:
    const Dataset& dataset_;
    WorkloadParams params_;
    std::mt19937 rng_;

    size_t next_vector_id_ = 0;
    size_t next_query_id_ = 0;
    std::unordered_set<uint64_t> active_ids_;
    std::unordered_map<uint64_t, int> insertion_time_;
    std::unordered_map<uint64_t, int> lifetimes_;
    // FIFO of active IDs for classical sliding-window deletes (oldest first).
    // Seeded with [0..base_offset) at the start of each generator that uses it,
    // so cycle 1's delete pops from the pre-built base graph.
    std::deque<uint64_t> fifo_active_;

    struct Stats {
        size_t insert_ops = 0;
        size_t delete_ops = 0;
        size_t search_ops = 0;
        size_t vectors_inserted = 0;
        size_t vectors_deleted = 0;
        size_t queries_executed = 0;
    } stats_;

    // helpers — mirror Python's _get_next_*, _*_op
    void get_next_vectors(size_t count, std::vector<uint64_t>& out_ids,
                          std::vector<float>& out_vectors);
    size_t get_next_queries(size_t count, std::vector<float>& out_queries,
                            uint32_t& start_id);

    Operation make_insert(const std::vector<uint64_t>& ids, uint32_t step, uint32_t cycle_id);
    Operation make_delete(const std::vector<uint64_t>& ids, uint32_t step, uint32_t cycle_id,
                          const std::string& reason);
    Operation make_search(uint32_t start_id, size_t num_queries, uint32_t step, uint32_t cycle_id);

    // generators
    void gen_sliding_window(std::vector<Operation>& ops);
    void gen_expiration_time(std::vector<Operation>& ops);
    void gen_clustered(std::vector<Operation>& ops);
    void gen_msturing_ih(std::vector<Operation>& ops);
    void gen_interleaved(std::vector<Operation>& ops);
};
