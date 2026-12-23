#include "workload_generator.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <omp.h>

// =============================================================================
// Construction + helpers
// =============================================================================

SimpleWorkloadGenerator::SimpleWorkloadGenerator(const Dataset& dataset,
                                                 const WorkloadParams& params)
    : dataset_(dataset), params_(params), rng_((uint32_t)params.seed) {}

void SimpleWorkloadGenerator::get_next_vectors(size_t count,
                                               std::vector<uint64_t>& out_ids,
                                               std::vector<float>& out_vectors) {
    // Mirrors Python's _get_next_vectors: emits global IDs (base_offset + local)
    // and reads dataset vectors at the same global indices.
    size_t remaining = (params_.total_vectors > next_vector_id_)
                       ? (params_.total_vectors - next_vector_id_) : 0;
    size_t actual = std::min(count, remaining);
    out_ids.resize(actual);
    out_vectors.resize(actual * dataset_.dimensions);
    if (actual == 0) return;

    size_t global_start = params_.base_offset + next_vector_id_;
    if (global_start + actual > dataset_.num_base) {
        actual = (global_start < dataset_.num_base) ? (dataset_.num_base - global_start) : 0;
        out_ids.resize(actual);
        out_vectors.resize(actual * dataset_.dimensions);
    }

    for (size_t i = 0; i < actual; ++i) {
        out_ids[i] = global_start + i;
    }
    std::copy(dataset_.base_vectors_float.data() + global_start * dataset_.dimensions,
              dataset_.base_vectors_float.data() + (global_start + actual) * dataset_.dimensions,
              out_vectors.data());
    next_vector_id_ += actual;
}

size_t SimpleWorkloadGenerator::get_next_queries(size_t count,
                                                 std::vector<float>& out_queries,
                                                 uint32_t& start_id) {
    if (next_query_id_ >= dataset_.num_queries) {
        next_query_id_ = 0;
    }
    start_id = (uint32_t)next_query_id_;
    size_t end_id = std::min(next_query_id_ + count, dataset_.num_queries);
    size_t actual = end_id - next_query_id_;
    out_queries.resize(actual * dataset_.dimensions);
    if (actual > 0) {
        std::copy(dataset_.query_vectors_float.data() + next_query_id_ * dataset_.dimensions,
                  dataset_.query_vectors_float.data() + end_id * dataset_.dimensions,
                  out_queries.data());
    }
    next_query_id_ = end_id;
    return actual;
}

Operation SimpleWorkloadGenerator::make_insert(const std::vector<uint64_t>& ids,
                                               uint32_t step, uint32_t cycle_id) {
    for (auto v : ids) {
        active_ids_.insert(v);
        insertion_time_[v] = (int)step;
    }
    stats_.insert_ops++;
    stats_.vectors_inserted += ids.size();
    Operation op;
    op.type = "insert";
    op.step = step;
    op.cycle_id = cycle_id;
    op.vector_ids = ids;
    op.num_vectors = ids.size();
    return op;
}

Operation SimpleWorkloadGenerator::make_delete(const std::vector<uint64_t>& ids,
                                               uint32_t step, uint32_t cycle_id,
                                               const std::string& reason) {
    for (auto v : ids) active_ids_.erase(v);
    stats_.delete_ops++;
    stats_.vectors_deleted += ids.size();
    Operation op;
    op.type = "delete";
    op.step = step;
    op.cycle_id = cycle_id;
    op.vector_ids = ids;
    op.num_vectors = ids.size();
    op.reason = reason;
    return op;
}

Operation SimpleWorkloadGenerator::make_search(uint32_t start_id, size_t num_queries,
                                               uint32_t step, uint32_t cycle_id) {
    stats_.search_ops++;
    stats_.queries_executed += num_queries;
    Operation op;
    op.type = "search";
    op.step = step;
    op.cycle_id = cycle_id;
    op.query_ids_start = start_id;
    op.query_ids_end = num_queries > 0 ? start_id + (uint32_t)num_queries - 1 : start_id;
    op.num_queries = num_queries;
    op.k = params_.k;
    op.active_count = active_ids_.size();
    return op;
}

// =============================================================================
// Dispatch
// =============================================================================

std::vector<Operation> SimpleWorkloadGenerator::generate() {
    std::vector<Operation> ops;
    if (params_.workload_type == "sliding_window") gen_sliding_window(ops);
    else if (params_.workload_type == "expiration_time") gen_expiration_time(ops);
    else if (params_.workload_type == "clustered") gen_clustered(ops);
    else if (params_.workload_type == "msturing_ih") gen_msturing_ih(ops);
    else if (params_.workload_type == "interleaved") gen_interleaved(ops);
    else throw std::runtime_error("Unknown workload: " + params_.workload_type);
    return ops;
}

// =============================================================================
// SLIDING WINDOW — classical fixed-window sliding from a pre-built base graph.
//
// Setup: caller has loaded a base graph of size `base_offset` (IDs [0..base_offset)).
// Insert pool: IDs [base_offset .. base_offset + total_vectors).
// Per cycle:  insert B new -> search S -> delete B oldest (FIFO) -> search S.
// Cycle count = total_vectors / B. Active size stays at base_offset (peaks at +B mid-cycle).
// After one full pass through the insert pool the workload stops.
// =============================================================================
void SimpleWorkloadGenerator::gen_sliding_window(std::vector<Operation>& ops) {
    size_t B = params_.insert_batch;
    size_t S = params_.search_batch;
    size_t window_shift_amount = (params_.base_offset + params_.total_vectors) / 100;
    size_t num_cycles = (B > 0) ? params_.total_vectors / window_shift_amount: 0;
    
    std::cout << "Sliding Window (classical):\n"
              << "  Window size (base graph): " << params_.base_offset << "\n"
              << "  Shift Amount: " << window_shift_amount << "\n"
              << "  Insert pool: " << params_.total_vectors << "\n"
              << "  Batch B: " << B << "  Search S: " << S << "\n"
              << "  Cycles: " << num_cycles
              << "  (events = " << num_cycles * 4 << ")\n"
              << "  Pattern: insert B -> search S -> delete B(oldest) -> search S\n";

    // Seed FIFO and active set with the pre-built base graph IDs [0..base_offset).
    // First cycle's delete pops from these.
    fifo_active_.clear();
    for (uint64_t id = 0; id < params_.base_offset; ++id) {
        active_ids_.insert(id);
        fifo_active_.push_back(id);
    }

    uint32_t step = 0;
    uint32_t cycle = 0;

    auto emit_search = [&]() {
        std::vector<float> qvecs; uint32_t qstart = 0;
        size_t qactual = get_next_queries(S, qvecs, qstart);
        if (qactual > 0) {
            ops.push_back(make_search(qstart, qactual, step, cycle));
            step++; cycle++;
        }
    };

    for (size_t c = 0; c < num_cycles; ++c) {
        for (size_t i = 0; i < window_shift_amount; i += B) {
            std::vector<uint64_t> ins_ids; std::vector<float> ins_vecs;
            get_next_vectors(B, ins_ids, ins_vecs);
            if (ins_ids.empty()) break;
            ops.push_back(make_insert(ins_ids, step, cycle));
            for (auto id : ins_ids) fifo_active_.push_back(id);
            step++; cycle++;
        }
        
        emit_search();

        for (size_t i = 0; i < window_shift_amount; i += B) {
            std::vector<uint64_t> del_ids;
            del_ids.reserve(B);
            while (!fifo_active_.empty() && del_ids.size() < B) {
                uint64_t id = fifo_active_.front();
                fifo_active_.pop_front();
                if (active_ids_.count(id)) del_ids.push_back(id);
            }
            if (!del_ids.empty()) {
                ops.push_back(make_delete(del_ids, step, cycle, "fifo_oldest"));
                step++; cycle++;
            }
        }

        emit_search();
    }
}

// =============================================================================
// EXPIRATION TIME — classical pattern: base graph pre-loaded, per cycle do
//   insert B -> search S -> delete TTL-expired -> search S.
// TTLs (in cycles) are sampled from {short, long, permanent} with ratio 10:2:1.
// Stops after one full pass through the insert pool (total_vectors / B cycles).
// =============================================================================
void SimpleWorkloadGenerator::gen_expiration_time(std::vector<Operation>& ops) {
    const int TTL_SHORT = 10, TTL_LONG = 50, TTL_PERMANENT = 1000000;
    size_t B = params_.insert_batch;
    size_t S = params_.search_batch;
    size_t window_shift_amount = (params_.base_offset + params_.total_vectors) / 100;
    size_t num_cycles = (B > 0) ? params_.total_vectors / window_shift_amount: 0;

    std::cout << "Expiration Time (classical):\n"
              << "  Window (base graph): " << params_.base_offset << "\n"
              << "  Insert pool: " << params_.total_vectors << "\n"
              << "  Batch B: " << B << "  Search S: " << S << "\n"
              << "  Cycles: " << num_cycles << "\n"
              << "  TTL ratio 10:2:1 (short=10c, long=50c, permanent)\n"
              << "  Pattern: insert B -> search S -> delete TTL-expired -> search S\n";

    // Seed active set with the pre-built base graph. Base IDs are treated as
    // permanent (no TTL) so they survive the workload.
    for (uint64_t id = 0; id < params_.base_offset; ++id) {
        active_ids_.insert(id);
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto assign_ttl = [&]() {
        double r = uni(rng_) * 13.0;
        if (r < 10.0) return TTL_SHORT;
        if (r < 12.0) return TTL_LONG;
        return TTL_PERMANENT;
    };

    uint32_t step = 0;
    uint32_t cycle = 0;
    std::unordered_map<uint64_t, int> insert_cycle;  // when (in cycle index) each id arrived

    auto emit_search = [&]() {
        std::vector<float> qvecs; uint32_t qstart = 0;
        size_t qactual = get_next_queries(S, qvecs, qstart);
        if (qactual > 0) {
            ops.push_back(make_search(qstart, qactual, step, cycle));
            step++; cycle++;
        }
    };

    for (size_t c = 0; c < num_cycles; ++c) {
        // insert B
        for (size_t i = 0; i < window_shift_amount; i += B) {
            std::vector<uint64_t> ins_ids; std::vector<float> ins_vecs;
            get_next_vectors(B, ins_ids, ins_vecs);
            if (ins_ids.empty()) break;
            for (auto v : ins_ids) {
                lifetimes_[v] = assign_ttl();
                insert_cycle[v] = (int)c;
            }
            ops.push_back(make_insert(ins_ids, step, cycle));
            step++; cycle++;
        }

        emit_search();

        // delete TTL-expired (skip base graph IDs — they're permanent)
        std::vector<uint64_t> expired;
        for (auto v : active_ids_) {
            if (v < params_.base_offset) continue;
            auto it_ic = insert_cycle.find(v);
            auto it_lt = lifetimes_.find(v);
            if (it_ic != insert_cycle.end() && it_lt != lifetimes_.end()) {
                int age = (int)c - it_ic->second;
                if (age >= it_lt->second) expired.push_back(v);
            }
        }
        if (!expired.empty()) {
            // Cap one delete op per cycle at B; remaining expired roll into next
            // cycle's expired set naturally (their age still satisfies the TTL).
            size_t cnt = std::min(B, expired.size());
            std::vector<uint64_t> batch(expired.begin(), expired.begin() + cnt);
            ops.push_back(make_delete(batch, step, cycle, "ttl_expired"));
            step++; cycle++;
        }

        emit_search();
    }
}

// =============================================================================
// CLUSTERED — classical insert-only with cluster locality.
// Base graph pre-loaded; in-house Lloyd's KMeans partitions the insert pool;
// clusters are visited in shuffled order, and each cluster's points stream out
// in batches of B with search-after-insert. No deletes (v8 convention; the
// "clustered" axis is about correlated insert order, not churn).
// Stops after one full pass — every insert-pool point gets touched exactly once.
// =============================================================================
void SimpleWorkloadGenerator::gen_clustered(std::vector<Operation>& ops) {
    size_t B = params_.insert_batch;
    size_t S = params_.search_batch;

    // size_t num_clusters = std::min((size_t)64, dataset_.num_base / 100);
    size_t num_clusters = 64;
    if (num_clusters < 1) num_clusters = 1;

    size_t available = (dataset_.num_base > params_.base_offset)
                       ? (dataset_.num_base - params_.base_offset) : 0;
    size_t num_points = std::min(available, params_.total_vectors);
    size_t one_percent = (params_.base_offset + params_.total_vectors) / 100;
    std::vector<uint32_t> labels(num_points, 0);

    std::cout << "Clustered (classical, per-cluster churn):\n"
              << "  Window (base graph): " << params_.base_offset << "\n"
              << "  Insert pool: " << num_points << "\n"
              << "  Batch B: " << B << "  Search S: " << S << "\n"
              << "  Clusters: " << num_clusters << "\n"
              << "  Pattern: per cluster -> [insert B -> search S]* -> [delete B -> search S]*\n"
              << "  Clustering vectors...\n";

    if (num_clusters > 1 && num_points > 0) {
        std::vector<float> centroids(num_clusters * dataset_.dimensions);
        std::uniform_int_distribution<size_t> pick(0, num_points - 1);
        for (size_t c = 0; c < num_clusters; ++c) {
            size_t g = params_.base_offset + pick(rng_);
            std::copy(dataset_.base_vectors_float.data() + g * dataset_.dimensions,
                      dataset_.base_vectors_float.data() + (g + 1) * dataset_.dimensions,
                      centroids.data() + c * dataset_.dimensions);
        }

        for (int iter = 0; iter < 30; ++iter) {
            std::vector<size_t> counts(num_clusters, 0);
            std::vector<float> new_centroids(num_clusters * dataset_.dimensions, 0.0f);

            #pragma omp parallel for
            for (size_t i = 0; i < num_points; ++i) {
                size_t g = params_.base_offset + i;
                float best = 1e30f;
                size_t bestc = 0;
                for (size_t c = 0; c < num_clusters; ++c) {
                    float dist = 0.0f;
                    for (size_t d = 0; d < dataset_.dimensions; ++d) {
                        float diff = dataset_.base_vectors_float[g * dataset_.dimensions + d]
                                   - centroids[c * dataset_.dimensions + d];
                        dist += diff * diff;
                    }
                    if (dist < best) { best = dist; bestc = c; }
                }
                labels[i] = (uint32_t)bestc;
                #pragma omp atomic
                counts[bestc]++;
                for (size_t d = 0; d < dataset_.dimensions; ++d) {
                    #pragma omp atomic
                    new_centroids[bestc * dataset_.dimensions + d] +=
                        dataset_.base_vectors_float[g * dataset_.dimensions + d];
                }
            }
            for (size_t c = 0; c < num_clusters; ++c) {
                if (counts[c] > 0) {
                    for (size_t d = 0; d < dataset_.dimensions; ++d) {
                        centroids[c * dataset_.dimensions + d] =
                            new_centroids[c * dataset_.dimensions + d] / counts[c];
                    }
                }
            }
        }
    }


    std::cout << "Clustering done\n";
    // Bucket points by label and shuffle cluster traversal order.
    std::unordered_map<int, std::vector<uint64_t>> clusters;
    for (size_t i = 0; i < 64; ++i) {
        clusters[i] = std::vector<uint64_t>();
    }

    for (size_t i = 0; i < num_points; ++i) {
        clusters[labels[i]].push_back(params_.base_offset + i);
    }
    std::vector<int> cluster_ids;
    cluster_ids.reserve(clusters.size());
    for (auto& kv : clusters) cluster_ids.push_back(kv.first);
    std::shuffle(cluster_ids.begin(), cluster_ids.end(), rng_);

    // Seed active set with the pre-built base graph IDs [0..base_offset).
    for (uint64_t id = 0; id < params_.base_offset; ++id) {
        active_ids_.insert(id);
    }
    std::cout << "Number of clusters: " << clusters.size() << "\n";

    uint32_t step = 0;
    uint32_t cycle = 0;
    size_t vectors_inserted = 0;

    auto emit_search = [&]() {
        std::vector<float> qvecs; uint32_t qstart = 0;
        size_t qactual = get_next_queries(S, qvecs, qstart);
        if (qactual > 0) {
            ops.push_back(make_search(qstart, qactual, step, cycle));
            step++; cycle++;
        }
    };

    auto insert_cluster = [&](int cid) {
        auto& vids = clusters[cid];

        for (size_t i = 0; i < vids.size(); i += one_percent) {
            size_t window_end = std::min(i + one_percent, vids.size());

            for (size_t pos = i; pos < window_end; pos += B) {
                size_t cnt = std::min(B, window_end - pos);

                std::vector<uint64_t> batch(
                    vids.begin() + pos,
                    vids.begin() + pos + cnt);

                ops.push_back(make_insert(batch, step, cycle));

                vectors_inserted += cnt;

                ++step;
                ++cycle;
            }

            emit_search();
        }
    };

    auto delete_cluster = [&](int cid) {
        auto& vids = clusters[cid];

        for (size_t i = 0; i < vids.size(); i += one_percent) {
            size_t window_end = std::min(i + one_percent, vids.size());

            for (size_t pos = i; pos < window_end; pos += B) {
                size_t cnt = std::min(B, window_end - pos);

                std::vector<uint64_t> batch(
                    vids.begin() + pos,
                    vids.begin() + pos + cnt);

                ops.push_back(
                    make_delete(
                        batch,
                        step,
                        cycle,
                        "cluster_window"));

                vectors_inserted += cnt;   // verify this is intended

                ++step;
                ++cycle;
            }

            emit_search();
        }
    };

    for (int i = 0; i < 32; i++) {
        int cid = cluster_ids[i];
        insert_cluster(cid);
    }

    for (int i = 32; i < 64; i++) {
        int cid_ins = cluster_ids[i];
        insert_cluster(cid_ins);
        int cid_del = cluster_ids[i - 32];
        delete_cluster(cid_del);
    }
}

// =============================================================================
// MSTURING IH — probabilistic insert-heavy, NO deletes.
// Base graph pre-loaded; per step: 90% chance INSERT batch, 10% chance SEARCH.
// Continues until total_vectors inserted AND total_queries executed.
// Matches Python's _generate_msturing_ih.
// =============================================================================
void SimpleWorkloadGenerator::gen_msturing_ih(std::vector<Operation>& ops) {
    size_t B = params_.insert_batch;
    size_t S = params_.search_batch;
    size_t one_percent = (params_.base_offset + params_.total_vectors) / 100;

    std::cout << "MSTuring Insert-Heavy:\n"
              << "  Window (base graph): " << params_.base_offset << "\n"
              << "  Total vectors to insert: " << params_.total_vectors << "\n"
              << "  Total queries to run: " << params_.total_queries << "\n"
              << "  Ratio: 90% insert, 10% search\n";

    // Seed active set with the pre-built base graph IDs [0..base_offset).
    for (uint64_t id = 0; id < params_.base_offset; ++id) {
        active_ids_.insert(id);
    }

    uint32_t step = 0;
    uint32_t cycle = 0;
    size_t queries_remaining = params_.total_queries;

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // Main loop: random operations until goals met.
    while (next_vector_id_ < params_.total_vectors) {
        if (uni(rng_) < 0.9 && next_vector_id_ < params_.total_vectors) {
            // INSERT (90%)
            for (size_t i = 0; i < one_percent; i += B) {
                std::vector<uint64_t> ins_ids; std::vector<float> ins_vecs;
                get_next_vectors(B, ins_ids, ins_vecs);
                if (!ins_ids.empty()) {
                    ops.push_back(make_insert(ins_ids, step, cycle));
                    step++; cycle++;
                }
            }
        } else {
            // SEARCH (10% or when no more vectors left)
            size_t batch = std::min(S, queries_remaining);
            std::vector<float> qvecs; uint32_t qstart = 0;
            size_t qactual = get_next_queries(batch, qvecs, qstart);
            if (qactual > 0) {
                ops.push_back(make_search(qstart, qactual, step, cycle));
                // queries_remaining -= qactual;
                step++; cycle++;
            }
        }
    }

    // Flush any remaining queries.
    while (queries_remaining > 0) {
        size_t batch = std::min(S, queries_remaining);
        std::vector<float> qvecs; uint32_t qstart = 0;
        size_t qactual = get_next_queries(batch, qvecs, qstart);
        if (qactual > 0) {
            ops.push_back(make_search(qstart, qactual, step, cycle));
            queries_remaining -= qactual;
            step++; cycle++;
        } else {
            break;
        }
    }
}

// =============================================================================
// INTERLEAVED — classical pattern with random deletes.
// Base graph pre-loaded; per cycle: insert B -> search S -> delete B random -> search S.
// Stops after one full pass through the insert pool (total_vectors / B cycles).
// The insert_prob / search_prob / delete_prob fields are intentionally ignored
// here — the cycle structure is fixed for fair comparison with sliding_window
// and expiration_time. Only the *choice* of which IDs to delete is random.
// =============================================================================
void SimpleWorkloadGenerator::gen_interleaved(std::vector<Operation>& ops) {
    size_t B = params_.insert_batch;
    size_t S = params_.search_batch;
    size_t one_percent = (params_.base_offset + params_.total_vectors) / 100;

    float insert_prob = params_.insert_prob;
    float search_prob = params_.search_prob;
    float delete_prob = params_.delete_prob;

    // Normalize probabilities
    float total_prob = insert_prob + search_prob + delete_prob;
    if (total_prob > 0.0f) {
        insert_prob /= total_prob;
        search_prob /= total_prob;
        delete_prob /= total_prob;
    } else {
        insert_prob = 0.5f;
        search_prob = 0.3f;
        delete_prob = 0.2f;
    }

    std::cout << "Interleaved (Random Mix):\n"
              << "  Window (base graph): " << params_.base_offset << "\n"
              << "  Total vectors to insert: " << params_.total_vectors << "\n"
              << "  Total queries to run: " << params_.total_queries << "\n"
              << "  Probabilities: INSERT=" << (insert_prob * 100) << "%, SEARCH=" << (search_prob * 100) << "%, DELETE=" << (delete_prob * 100) << "%\n";

    // Seed active set with the pre-built base graph IDs [0..base_offset).
    for (uint64_t id = 0; id < params_.base_offset; ++id) {
        active_ids_.insert(id);
    }

    uint32_t step = 0;
    uint32_t cycle = 0;
    size_t queries_remaining = params_.total_queries;

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // Main loop: random operations until goals met
    while (next_vector_id_ < params_.total_vectors) {
        double rand = uni(rng_);

        if (rand < insert_prob && next_vector_id_ < params_.total_vectors) {
            // INSERT
            for (size_t i = 0; i < one_percent; i += B) {
                std::vector<uint64_t> ins_ids; std::vector<float> ins_vecs;
                get_next_vectors(B, ins_ids, ins_vecs);
                if (!ins_ids.empty()) {
                    ops.push_back(make_insert(ins_ids, step, cycle));
                    step++; cycle++;
                }
            }
        }
        else if (rand < insert_prob + search_prob) {
            // SEARCH
            if (!active_ids_.empty()) {
                size_t batch = std::min(S, queries_remaining);
                std::vector<float> qvecs; uint32_t qstart = 0;
                size_t qactual = get_next_queries(batch, qvecs, qstart);
                if (qactual > 0) {
                    ops.push_back(make_search(qstart, qactual, step, cycle));
                    // queries_remaining -= qactual;
                    step++; cycle++;
                }
            }
        }
        else {
            // DELETE
            if (active_ids_.size() > one_percent) {
                std::vector<uint64_t> active_list(active_ids_.begin(), active_ids_.end());
                std::shuffle(active_list.begin(), active_list.end(), rng_);
                for (size_t i = 0; i < one_percent; i += params_.delete_batch) {
                    size_t cnt = params_.delete_batch;
                    std::vector<uint64_t> to_del(active_list.begin(), active_list.begin() + cnt);
                    if (!to_del.empty()) {
                        ops.push_back(make_delete(to_del, step, cycle, "random_delete"));
                        step++; cycle++;
                    }
                }
            }
        }
    }

    // Execute any remaining queries
    while (queries_remaining > 0) {
        size_t batch = std::min(S, queries_remaining);
        std::vector<float> qvecs; uint32_t qstart = 0;
        size_t qactual = get_next_queries(batch, qvecs, qstart);
        if (qactual > 0) {
            ops.push_back(make_search(qstart, qactual, step, cycle));
            queries_remaining -= qactual;
            step++; cycle++;
        } else {
            break;
        }
    }
}

// =============================================================================
// JSON formatting helpers
// =============================================================================
namespace {
void wi(std::ofstream& o, int n) { for (int i=0;i<n;++i) o<<"  "; }

void w_uint(std::ofstream& o, const std::vector<uint32_t>& v, int ind) {
    o << "[\n";
    for (size_t i=0;i<v.size();++i) {
        wi(o, ind+1); o << v[i] << (i+1<v.size()?",\n":"\n");
    }
    wi(o, ind); o << "]";
}
void w_uint64(std::ofstream& o, const std::vector<uint64_t>& v, int ind) {
    o << "[\n";
    for (size_t i=0;i<v.size();++i) {
        wi(o, ind+1); o << v[i] << (i+1<v.size()?",\n":"\n");
    }
    wi(o, ind); o << "]";
}
void w_float(std::ofstream& o, const std::vector<float>& v, int ind) {
    o << "[\n";
    for (size_t i=0;i<v.size();++i) {
        wi(o, ind+1); o << std::fixed << std::setprecision(6) << v[i] << (i+1<v.size()?",\n":"\n");
    }
    wi(o, ind); o << "]";
}
}  // namespace

// =============================================================================
// JSON state-machine emitter (legacy)
// =============================================================================
void SimpleWorkloadGenerator::save_workload_json(
    const std::string& dataset_name, const std::string& output_dir,
    const std::vector<Operation>& ops,
    const std::vector<std::vector<GroundTruthResult>>& all_search_results,
    float total_time_s) {

    (void)total_time_s;
    std::string filepath = output_dir + "/" + dataset_name + "_" + params_.workload_type + ".json";
    std::ofstream out(filepath);
    out << "{\n";
    wi(out,1); out << "\"summary\": {\n";
    wi(out,2); out << "\"dataset\": \"" << dataset_name << "\",\n";
    wi(out,2); out << "\"workload_mode\": \"" << params_.workload_type << "\",\n";
    wi(out,2); out << "\"dimension\": " << dataset_.dimensions << ",\n";
    wi(out,2); out << "\"num_base_vectors\": " << dataset_.num_base << ",\n";
    wi(out,2); out << "\"num_queries\": " << dataset_.num_queries << ",\n";
    wi(out,2); out << "\"metric\": \"" << dataset_.distance_metric << "\"\n";
    wi(out,1); out << "},\n";
    wi(out,1); out << "\"config\": {\n";
    wi(out,2); out << "\"dimensions\": " << dataset_.dimensions << ",\n";
    wi(out,2); out << "\"k\": " << params_.k << ",\n";
    wi(out,2); out << "\"total_vectors\": " << params_.total_vectors << ",\n";
    wi(out,2); out << "\"total_queries\": " << params_.total_queries << ",\n";
    wi(out,2); out << "\"insert_batch\": " << params_.insert_batch << ",\n";
    wi(out,2); out << "\"delete_batch\": " << params_.delete_batch << ",\n";
    wi(out,2); out << "\"search_batch\": " << params_.search_batch << ",\n";
    wi(out,2); out << "\"base_offset\": " << params_.base_offset << ",\n";
    wi(out,2); out << "\"max_points\": " << params_.max_points() << "\n";
    wi(out,1); out << "},\n";
    wi(out,1); out << "\"operations\": [\n";
    for (size_t i=0;i<ops.size();++i) {
        const auto& op = ops[i];
        wi(out,2); out << "{\n";
        wi(out,3); out << "\"op_type\": \"" << op.type << "\",\n";
        wi(out,3); out << "\"step\": " << op.step << ",\n";
        if (op.type == "insert" || op.type == "delete") {
            wi(out,3); out << "\"vector_ids\": "; w_uint64(out, op.vector_ids, 3); out << ",\n";
            wi(out,3); out << "\"num_vectors\": " << op.num_vectors;
            if (op.type == "delete") { out << ",\n"; wi(out,3); out << "\"reason\": \"" << op.reason << "\"\n"; }
            else out << "\n";
        } else {
            wi(out,3); out << "\"query_ids_start\": " << op.query_ids_start << ",\n";
            wi(out,3); out << "\"query_ids_end\": " << op.query_ids_end << ",\n";
            wi(out,3); out << "\"num_queries\": " << op.num_queries << ",\n";
            wi(out,3); out << "\"k\": " << op.k << ",\n";
            wi(out,3); out << "\"active_count\": " << op.active_count << "\n";
        }
        wi(out,2); out << "}" << (i+1<ops.size()?",\n":"\n");
    }
    wi(out,1); out << "],\n";
    wi(out,1); out << "\"search_results\": [\n";
    for (size_t i=0;i<all_search_results.size();++i) {
        const auto& batch = all_search_results[i];
        if (batch.empty()) continue;
        wi(out,2); out << "{\n";
        wi(out,3); out << "\"timestamp\": " << batch[0].timestamp << ",\n";
        wi(out,3); out << "\"num_queries\": " << batch.size() << ",\n";
        wi(out,3); out << "\"active_vector_count\": " << batch[0].active_vector_count << ",\n";
        wi(out,3); out << "\"ground_truth\": [\n";
        for (size_t j=0;j<batch.size();++j) {
            wi(out,4); out << "{\n";
            wi(out,5); out << "\"query_id\": " << batch[j].query_id << ",\n";
            wi(out,5); out << "\"neighbor_ids\": "; w_uint(out, batch[j].neighbor_ids, 5); out << ",\n";
            wi(out,5); out << "\"distances\": "; w_float(out, batch[j].distances, 5); out << "\n";
            wi(out,4); out << "}" << (j+1<batch.size()?",\n":"\n");
        }
        wi(out,3); out << "]\n";
        wi(out,2); out << "}" << (i+1<all_search_results.size()?",\n":"\n");
    }
    wi(out,1); out << "]\n";
    out << "}\n";
    std::cout << "Saved " << filepath << "\n";
}

// =============================================================================
// JSONL emitter — per-cycle in-place shuffle so concurrency is real
// =============================================================================
void SimpleWorkloadGenerator::save_workload_jsonl(
    const std::string& dataset_name, const std::string& output_dir,
    const std::vector<Operation>& ops,
    const std::vector<std::vector<GroundTruthResult>>& all_search_results) {

    const bool embed_gt = !all_search_results.empty();
    std::string base = output_dir + "/" + dataset_name + "_" + params_.workload_type;
    std::string jsonl_path = base + ".jsonl";
    std::string meta_path  = base + ".meta.json";

    std::ofstream out(jsonl_path);
    if (!out) {
        std::cerr << "Failed to open " << jsonl_path << "\n";
        return;
    }
    // Counters for meta information
    size_t num_inserts = 0, num_deletes = 0, num_queries = 0;

    // Map search-op index → search_results batch index (in canonical order).
    // The runner pushes into all_search_results in the order search ops appear
    // in `ops`. We keep that mapping so post-shuffle each search line gets
    // the correct embedded GT.
    std::vector<int> search_idx(ops.size(), -1);
    {
        int s = 0;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].type == "search") search_idx[i] = s++;
        }
    }

    auto write_json_list_uint64 = [&](std::ofstream& out, const std::vector<uint64_t>& vals) {
        out << "[\n";
        for(size_t i=0; i<vals.size(); ++i) {
            out << vals[i];
            if (i < vals.size() - 1) out << ",\n";
            else out << "\n";
        }
        out << "]";
    };

    // Emit each operation as one JSON object per line
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& op = ops[i];
        out << "{\n";
        out << "  \"op_type\": \"" << op.type << "\",\n";
        out << "  \"step\": " << op.step << ",\n";

        if (op.type == "insert" || op.type == "delete") {
            out << "  \"vector_ids\": ";
            write_json_list_uint64(out, op.vector_ids);
            out << ",\n";
            out << "  \"num_vectors\": " << op.num_vectors;
            if (op.type == "delete") {
                out << ",\n  \"reason\": \"" << op.reason << "\"";
                num_deletes += op.num_vectors;
            } else {
                num_inserts += op.num_vectors;
            }
            out << "\n";
        } else if (op.type == "search") {
            // Build list of query IDs for this batch
            std::vector<uint64_t> qids;
            for (uint32_t q = op.query_ids_start; q <= op.query_ids_end; ++q) {
                qids.push_back(q);
            }
            out << "  \"point_id\": ";
            write_json_list_uint64(out, qids);
            if (embed_gt) {
                int sb = search_idx[i];
                if (sb >= 0 && sb < (int)all_search_results.size()) {
                    out << ",\n  \"groundtruth\": [";
                    const auto& batch = all_search_results[sb];
                    for (size_t qi = 0; qi < batch.size(); ++qi) {
                        if (qi) out << ",";
                        out << "[";
                        const auto& nids = batch[qi].neighbor_ids;
                        for (size_t z = 0; z < nids.size(); ++z) {
                            if (z) out << ",";
                            out << nids[z];
                        }
                        out << "]";
                    }
                    out << "]";
                }
            }
            out << "\n";
            ++num_queries;
        }
        out << "}\n";
    }
    
    out.close();

    // window_size = max atomic ops in any single cycle. The runner should pass
    // this to the binary as --window-size so each binary window contains exactly
    // one cycle's worth of (now-shuffled) ops — making the within-cycle
    // concurrency match what the GT was computed against.
    size_t window_size = 0;
    {
        size_t k = 0;
        while (k < ops.size()) {
            uint32_t cid = ops[k].cycle_id;
            size_t cycle_atomic = 0;
            size_t k2 = k;
            while (k2 < ops.size() && ops[k2].cycle_id == cid) {
                const auto& op = ops[k2];
                cycle_atomic += (op.type == "search") ? op.num_queries : op.vector_ids.size();
                k2++;
            }
            window_size = std::max(window_size, cycle_atomic);
            k = k2;
        }
        if (window_size == 0) window_size = 1024;
    }

    std::ofstream meta(meta_path);
    meta << "{\n"
         << "  \"dataset\": \"" << dataset_name << "\",\n"
         << "  \"workload\": \"" << params_.workload_type << "\",\n"
         << "  \"dimension\": " << dataset_.dimensions << ",\n"
         << "  \"metric\": \"" << dataset_.distance_metric << "\",\n"
         << "  \"k\": " << params_.k << ",\n"
         << "  \"window_size\": " << window_size << ",\n"
         << "  \"base_offset\": " << params_.base_offset << ",\n"
         << "  \"max_points\": " << params_.max_points() << ",\n"
         << "  \"num_inserts\": " << num_inserts << ",\n"
         << "  \"num_deletes\": " << num_deletes << ",\n"
         << "  \"num_queries\": " << num_queries << ",\n"
         << "  \"dynamic_gt_required\": " << (embed_gt ? "false" : "true") << "\n"
         << "}\n";
    meta.close();

    std::cout << "Saved " << jsonl_path
              << " (inserts=" << num_inserts << ", queries=" << num_queries
              << ", deletes=" << num_deletes << "; window_size=" << window_size
              << (embed_gt ? "; GT embedded" : "; requires --dynamic-gt") << ")\n";
    std::cout << "Saved " << meta_path << "\n";
}


// =============================================================================
// Binary emitter — compact little-endian binary + .bin.meta.json sidecar.
//
// Header (40 bytes):
//   magic        u32  = 0x574B4C44 ('W','K','L','D')
//   version      u32  = 1
//   num_ops      u64
//   dimensions   u32
//   k            u32
//   base_offset  u64
//   max_points   u64
//   has_gt       u8
//   _pad         u8[7]
//
// Per-operation record:
//   op_type      u8   (0=insert, 1=delete, 2=search)
//   step         u32
//   -- insert / delete --
//     num_vectors  u64
//     vector_ids   u64[num_vectors]
//     [delete only] reason_len u16  reason char[reason_len]
//   -- search --
//     query_ids_start u32
//     query_ids_end   u32
//     num_queries     u32
//     active_count    u64
//     [if has_gt] per query: neighbor_ids u32[k]
// =============================================================================
void SimpleWorkloadGenerator::save_workload_bin(
    const std::string& dataset_name, const std::string& output_dir,
    const std::vector<Operation>& ops,
    const std::vector<std::vector<GroundTruthResult>>& all_search_results) {

    const bool embed_gt  = !all_search_results.empty();
    std::string base      = output_dir + "/" + dataset_name + "_" + params_.workload_type;
    std::string bin_path  = base + ".bin";
    std::string meta_path = base + ".bin.meta.json";

    std::ofstream out(bin_path, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to open " << bin_path << "\n";
        return;
    }

    // Little-endian write helpers (x86/ARM hosts are LE; no byte-swap needed).
    auto w8  = [&](uint8_t  v){ out.write(reinterpret_cast<const char*>(&v), 1); };
    auto w16 = [&](uint16_t v){ out.write(reinterpret_cast<const char*>(&v), 2); };
    auto w32 = [&](uint32_t v){ out.write(reinterpret_cast<const char*>(&v), 4); };
    auto w64 = [&](uint64_t v){ out.write(reinterpret_cast<const char*>(&v), 8); };

    // --- Header (40 bytes) ---
    w32(0x574B4C44u);               // magic 'WKLD'
    w32(1u);                        // version
    w64((uint64_t)ops.size());      // num_ops
    w32((uint32_t)dataset_.dimensions);
    w32((uint32_t)params_.k);
    w64((uint64_t)params_.base_offset);
    w64((uint64_t)params_.max_points());
    w8(embed_gt ? 1u : 0u);         // has_gt
    for (int p = 0; p < 7; ++p) w8(0u); // pad to 8-byte boundary

    // Build search-op → all_search_results index map (mirrors save_workload_jsonl).
    std::vector<int> search_idx(ops.size(), -1);
    {
        int s = 0;
        for (size_t i = 0; i < ops.size(); ++i)
            if (ops[i].type == "search") search_idx[i] = s++;
    }

    // --- Op records ---
    size_t num_inserts = 0, num_deletes = 0, num_queries = 0;

    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& op = ops[i];

        if (op.type == "insert") {
            w8(0u);
            w32(op.step);
            w64((uint64_t)op.num_vectors);
            for (auto id : op.vector_ids) w64(id);
            num_inserts += op.num_vectors;

        } else if (op.type == "delete") {
            w8(1u);
            w32(op.step);
            w64((uint64_t)op.num_vectors);
            for (auto id : op.vector_ids) w64(id);
            uint16_t rlen = (uint16_t)std::min(op.reason.size(), (size_t)65535u);
            w16(rlen);
            out.write(op.reason.data(), rlen);
            num_deletes += op.num_vectors;

        } else if (op.type == "search") {
            w8(2u);
            w32(op.step);
            w32(op.query_ids_start);
            w32(op.query_ids_end);
            w32((uint32_t)op.num_queries);
            w64((uint64_t)op.active_count);
            if (embed_gt) {
                int sb = search_idx[i];
                if (sb >= 0 && sb < (int)all_search_results.size()) {
                    const auto& batch = all_search_results[sb];
                    for (const auto& res : batch) {
                        size_t written = 0;
                        for (; written < res.neighbor_ids.size() && written < params_.k; ++written)
                            w32((uint32_t)res.neighbor_ids[written]);
                        for (; written < params_.k; ++written)
                            w32(0xFFFFFFFFu);  // pad missing neighbors
                    }
                }
            }
            ++num_queries;
        }
    }
    out.close();

    // Compute window_size (same logic as JSONL emitter).
    size_t window_size = 0;
    {
        size_t ki = 0;
        while (ki < ops.size()) {
            uint32_t cid = ops[ki].cycle_id;
            size_t cycle_atomic = 0, k2 = ki;
            while (k2 < ops.size() && ops[k2].cycle_id == cid) {
                const auto& op = ops[k2];
                cycle_atomic += (op.type == "search") ? op.num_queries : op.vector_ids.size();
                k2++;
            }
            window_size = std::max(window_size, cycle_atomic);
            ki = k2;
        }
        if (window_size == 0) window_size = 1024;
    }

    // --- Sidecar meta JSON ---
    std::ofstream meta(meta_path);
    meta << "{\n"
         << "  \"dataset\": \""             << dataset_name             << "\",\n"
         << "  \"workload\": \""            << params_.workload_type    << "\",\n"
         << "  \"dimension\": "             << dataset_.dimensions      << ",\n"
         << "  \"metric\": \""              << dataset_.distance_metric << "\",\n"
         << "  \"k\": "                     << params_.k                << ",\n"
         << "  \"window_size\": "           << window_size              << ",\n"
         << "  \"base_offset\": "           << params_.base_offset      << ",\n"
         << "  \"max_points\": "            << params_.max_points()     << ",\n"
         << "  \"num_inserts\": "           << num_inserts              << ",\n"
         << "  \"num_deletes\": "           << num_deletes              << ",\n"
         << "  \"num_queries\": "           << num_queries              << ",\n"
         << "  \"has_gt\": "               << (embed_gt ? "true" : "false") << ",\n"
         << "  \"dynamic_gt_required\": "  << (embed_gt ? "false" : "true") << "\n"
         << "}\n";
    meta.close();

    std::cout << "Saved " << bin_path
              << " (inserts=" << num_inserts << ", queries=" << num_queries
              << ", deletes=" << num_deletes << "; window_size=" << window_size
              << (embed_gt ? "; GT embedded" : "; requires --dynamic-gt") << ")\n";
    std::cout << "Saved " << meta_path << "\n";
}
