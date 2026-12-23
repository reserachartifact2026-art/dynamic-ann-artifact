#include "ground_truth.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <omp.h>

namespace {

constexpr size_t MAX_K = 256;

struct TopKHeap {
    size_t size = 0;
    size_t k = 0;

    float* dists = nullptr;
    uint32_t* ids = nullptr;

    inline void init(float* d, uint32_t* i, size_t kk) {
        dists = d;
        ids = i;
        k = kk;
        size = 0;
    }

    inline void sift_down(size_t i) {
        while (true) {
            size_t left = 2 * i + 1;
            size_t right = left + 1;
            size_t largest = i;

            if (left < size && dists[left] > dists[largest]) {
                largest = left;
            }

            if (right < size && dists[right] > dists[largest]) {
                largest = right;
            }

            if (largest == i)
                break;

            std::swap(dists[i], dists[largest]);
            std::swap(ids[i], ids[largest]);

            i = largest;
        }
    }

    inline void sift_up(size_t i) {
        while (i > 0) {
            size_t parent = (i - 1) >> 1;
            if (dists[parent] >= dists[i])
                break;

            std::swap(dists[parent], dists[i]);
            std::swap(ids[parent], ids[i]);

            i = parent;
        }
    }

    inline void push(float dist, uint32_t id) {
        if (size < k) {
            dists[size] = dist;
            ids[size] = id;

            sift_up(size);

            ++size;
            return;
        }

        if (dist >= dists[0])
            return;

        dists[0] = dist;
        ids[0] = id;

        sift_down(0);
    }

    inline void sort() {
        size_t original_size = size;

        for (size_t end = size - 1; end > 0; --end) {
            std::swap(dists[0], dists[end]);
            std::swap(ids[0], ids[end]);
            --size;
            sift_down(0);
        }

        size = original_size;
    }
};

inline float l2_distance(const float* a, const float* b, size_t dim) {
    float dist = 0.f;
    #pragma omp simd reduction(+:dist)
    for (size_t d = 0; d < dim; ++d) {
        float diff = a[d] - b[d];
        dist += diff * diff;
    }
    return dist;
}

inline float ip_distance(const float* a, const float* b, size_t dim) {
    float dot = 0.f;
    #pragma omp simd reduction(+:dot)
    for (size_t d = 0; d < dim; ++d)
        dot += a[d] * b[d];
    return -dot;
}

inline float cosine_distance(const float* a, const float* b, float norm_a, float norm_b, size_t dim) {
    float dot = 0.f;
    #pragma omp simd reduction(+:dot)
    for (size_t d = 0; d < dim; ++d)
        dot += a[d] * b[d];
    return 1.f - (dot / (norm_a * norm_b));
}

} // namespace

StreamingGroundTruth::StreamingGroundTruth(
    size_t max_vectors,
    size_t dimensions,
    DistanceMetric metric)
    : dimensions_(dimensions),
      metric_(metric),
      vector_norms_(max_vectors, 0.f),
      active_(max_vectors, 0),
      positions_(max_vectors, UINT32_MAX) {

    vectors_.resize(max_vectors * dimensions_);
}

void StreamingGroundTruth::insert( uint64_t vector_id, const float* vector) {

    if (vector_id >= active_.size())
        throw std::runtime_error("vector_id out of range");

    float* dst = vectors_.data() + vector_id * dimensions_;

    std::copy(vector, vector + dimensions_, dst);

    if (metric_ == DistanceMetric::COSINE) {
        float norm = 0.f;
        #pragma omp simd reduction(+:norm)
        for (size_t d = 0; d < dimensions_; ++d)
            norm += vector[d] * vector[d];

        vector_norms_[vector_id] = std::max(std::sqrt(norm), 1e-10f);
    }

    if (!active_[vector_id]) {
        positions_[vector_id] = active_ids_.size();
        active_ids_.push_back(vector_id);
        active_[vector_id] = 1;
    }
}

void StreamingGroundTruth::insert_batch(
    const std::vector<uint64_t>& vector_ids,
    const std::vector<float>& vectors) {

    size_t n = vector_ids.size();

    for (size_t i = 0; i < n; ++i) {
        insert(vector_ids[i], vectors.data() + i * dimensions_);
    }
}

void StreamingGroundTruth::remove(
    uint64_t vector_id) {

    if (vector_id >= active_.size())
        return;

    if (!active_[vector_id])
        return;

    uint32_t pos = positions_[vector_id];
    uint32_t last = active_ids_.back();

    if (pos != active_ids_.size() - 1) {
        active_ids_[pos] = last;
        positions_[last] = pos;
    }

    active_ids_.pop_back();
    active_[vector_id] = 0;
}

void StreamingGroundTruth::remove_batch(
    const std::vector<uint64_t>& vector_ids) {

    for (uint64_t id : vector_ids)
        remove(id);
}

std::vector<GroundTruthResult>
StreamingGroundTruth::compute_ground_truth_batch(
    const std::vector<float>& queries,
    size_t k,
    uint32_t timestamp,
    int num_threads) {

    if (k > MAX_K)
        throw std::runtime_error("k too large");

    size_t num_queries = queries.size() / dimensions_;

    std::vector<GroundTruthResult> results(num_queries);

    if (active_ids_.empty()) {
        for (size_t i = 0; i < num_queries; ++i) {
            results[i] = { static_cast<uint32_t>(i), timestamp, {}, {}, 0, 0.f };
        }

        return results;
    }

    auto start = std::chrono::high_resolution_clock::now();

    omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(dynamic)
    for (size_t qi = 0; qi < num_queries; ++qi) {

        const float* q = queries.data() + qi * dimensions_;

        float q_norm = 1.f;
        
        if (metric_ == DistanceMetric::COSINE) {
            float norm = 0.f;
            #pragma omp simd reduction(+:norm)
            for (size_t d = 0; d < dimensions_; ++d)
                norm += q[d] * q[d];
            q_norm = std::max(std::sqrt(norm), 1e-10f);
        }

        alignas(64) std::array<float, MAX_K> best_dists;
        alignas(64) std::array<uint32_t, MAX_K> best_ids;

        for (size_t i = 0; i < k; ++i) {
            best_dists[i] = FLT_MAX;
            best_ids[i] = UINT32_MAX;
        }

        TopKHeap heap;

        heap.init(best_dists.data(), best_ids.data(), k);

        for (uint32_t vid : active_ids_) {
            const float* v = vectors_.data() + vid * dimensions_;

            float dist;
            if (metric_ == DistanceMetric::L2) {
                dist = l2_distance( q, v, dimensions_);
            } else if (metric_ == DistanceMetric::IP) {
                dist = ip_distance( q, v, dimensions_);
            } else {
                dist = cosine_distance( q, v, q_norm, vector_norms_[vid], dimensions_);
            }

            heap.push(dist, vid);
        }

        heap.sort();

        std::vector<uint32_t> neighbor_ids(k);
        std::vector<float> distances(k);

        for (size_t i = 0; i < k; ++i) {
            neighbor_ids[i] = best_ids[i];
            distances[i] = best_dists[i];
        }

        results[qi] = {
            static_cast<uint32_t>(qi),
            timestamp,
            std::move(neighbor_ids),
            std::move(distances),
            static_cast<uint32_t>(active_ids_.size()),
            0.f
        };
    }

    auto end = std::chrono::high_resolution_clock::now();
    float elapsed_ms = std::chrono::duration<float, std::milli>(end - start).count();
    float avg_ms = elapsed_ms / num_queries;
    for (auto& r : results) r.computation_time_ms = avg_ms;

    return results;
}