#pragma once

#include <cuda_runtime.h>

#include "ground_truth.hpp"
#include <cstdint>
#include <unordered_set>
#include <vector>


class CudaGroundTruth {
public:
    CudaGroundTruth(const float* host_vectors,
                    size_t num_vectors,
                    size_t dim);

    ~CudaGroundTruth();

    void insert(uint64_t vector_id, const float* vector);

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

    float* vectors() const {
        return d_vectors_;
    }

    uint8_t* deleted() const {
        return d_deleted_;
    }

    size_t num_vectors() const {
        return num_vectors_;
    }

    size_t dim() const {
        return dim_;
    }

private:
    void sync_deleted_to_device();

    static void cuda_check(cudaError_t err);

private:
    float* d_vectors_ = nullptr;
    uint8_t* d_deleted_ = nullptr;

    size_t num_vectors_ = 0;
    size_t dim_ = 0;

    bool dirty_ = false;

    std::vector<uint8_t> host_deleted_;
    std::unordered_set<uint64_t> active_ids_;
};
