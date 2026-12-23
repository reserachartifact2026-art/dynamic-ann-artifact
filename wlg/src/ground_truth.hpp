#pragma once

#include <vector>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <stdexcept>

enum class DistanceMetric {
    L2,
    IP,
    COSINE
};

struct GroundTruthResult {
    uint32_t query_id;
    uint32_t timestamp;
    std::vector<uint32_t> neighbor_ids;
    std::vector<float> distances;
    uint32_t active_vector_count;
    float computation_time_ms;
};

class StreamingGroundTruth {
public:
    StreamingGroundTruth(size_t max_vectors,
                         size_t dimensions,
                         DistanceMetric metric);

    void insert(uint64_t vector_id,
                const float* vector);

    void insert_batch(const std::vector<uint64_t>& vector_ids,
                      const std::vector<float>& vectors);

    void remove(uint64_t vector_id);

    void remove_batch(const std::vector<uint64_t>& vector_ids);

    std::vector<GroundTruthResult>
    compute_ground_truth_batch(const std::vector<float>& queries,
                               size_t k,
                               uint32_t timestamp,
                               int num_threads = 4);

    size_t get_active_count() const {
        return active_ids_.size();
    }

private:
    size_t dimensions_;
    DistanceMetric metric_;

    // full vector storage
    std::vector<float> vectors_;

    // cosine norms
    std::vector<float> vector_norms_;

    // active state
    std::vector<uint8_t> active_;

    // active vector IDs
    std::vector<uint32_t> active_ids_;

    // vector_id -> position in active_ids_
    std::vector<uint32_t> positions_;
};