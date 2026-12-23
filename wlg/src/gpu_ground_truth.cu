#include "gpu_ground_truth.cuh"

#include <chrono>
#include <cfloat>
#include <stdexcept>

namespace {

constexpr int K = 100;
constexpr int BLOCK_SIZE = 32;

template<int TopK>
__device__ __forceinline__
void topk_insert(float dist,
                 int idx,
                 float* best_dist,
                 int* best_idx) {
    if (dist >= best_dist[TopK - 1])
        return;

    best_dist[TopK - 1] = dist;
    best_idx[TopK - 1] = idx;

    #pragma unroll
    for (int i = TopK - 1; i > 0; --i) {
        if (best_dist[i] < best_dist[i - 1]) {
            float td = best_dist[i];
            best_dist[i] = best_dist[i - 1];
            best_dist[i - 1] = td;

            int ti = best_idx[i];
            best_idx[i] = best_idx[i - 1];
            best_idx[i - 1] = ti;
        }
    }
}

template<int TopK, int Threads>
__global__
void l2_topk_kernel(const float* __restrict__ queries,
                    const float* __restrict__ vectors,
                    const uint8_t* __restrict__ deleted,
                    int num_queries,
                    int num_vectors,
                    int dim,
                    int* __restrict__ out_ids,
                    float* __restrict__ out_dists) {
    int qid = blockIdx.x;

    if (qid >= num_queries)
        return;

    const float* q = queries + qid * dim;

    extern __shared__ float q_shared[];

    for (int d = threadIdx.x; d < dim; d += Threads)
        q_shared[d] = q[d];

    __syncthreads();

    float best_dist[TopK];
    int best_idx[TopK];

    #pragma unroll
    for (int i = 0; i < TopK; ++i) {
        best_dist[i] = FLT_MAX;
        best_idx[i] = -1;
    }

    for (int vid = threadIdx.x; vid < num_vectors; vid += Threads) {
        if (deleted[vid])
            continue;

        const float* v = vectors + vid * dim;

        float dist = 0.f;

        for (int d = 0; d < dim; ++d) {
            float diff = q_shared[d] - v[d];
            dist += diff * diff;
        }

        topk_insert<TopK>(dist, vid, best_dist, best_idx);
    }

    __shared__ float shared_dist[Threads][TopK];
    __shared__ int shared_idx[Threads][TopK];

    #pragma unroll
    for (int i = 0; i < TopK; ++i) {
        shared_dist[threadIdx.x][i] = best_dist[i];
        shared_idx[threadIdx.x][i] = best_idx[i];
    }

    __syncthreads();

    if (threadIdx.x != 0)
        return;

    float final_dist[TopK];
    int final_idx[TopK];

    // #pragma unroll
    for (int i = 0; i < TopK; ++i) {
        final_dist[i] = FLT_MAX;
        final_idx[i] = -1;
    }

    for (int t = 0; t < Threads; ++t) {
        // #pragma unroll
        for (int i = 0; i < TopK; ++i)
            topk_insert<TopK>(shared_dist[t][i],
                              shared_idx[t][i],
                              final_dist,
                              final_idx);
    }

    // #pragma unroll
    for (int i = 0; i < TopK; ++i) {
        out_ids[qid * TopK + i] = final_idx[i];
        out_dists[qid * TopK + i] = final_dist[i];
    }
}

} // namespace

CudaGroundTruth::CudaGroundTruth(const float* host_vectors,
                                 size_t num_vectors,
                                 size_t dim)
    : num_vectors_(num_vectors),
      dim_(dim),
      host_deleted_(num_vectors, 1) {
    size_t vec_bytes = num_vectors_ * dim_ * sizeof(float);
    size_t mask_bytes = num_vectors_ * sizeof(uint8_t);

    cuda_check(cudaMalloc(&d_vectors_, vec_bytes));

    cuda_check(cudaMemcpy(d_vectors_,
                          host_vectors,
                          vec_bytes,
                          cudaMemcpyHostToDevice));

    cuda_check(cudaMalloc(&d_deleted_, mask_bytes));

    cuda_check(cudaMemcpy(d_deleted_,
                          host_deleted_.data(),
                          mask_bytes,
                          cudaMemcpyHostToDevice));
}

CudaGroundTruth::~CudaGroundTruth() {
    if (d_vectors_)
        cudaFree(d_vectors_);

    if (d_deleted_)
        cudaFree(d_deleted_);
}

void CudaGroundTruth::insert(uint64_t vector_id,
                             const float* vector) {
    (void)vector;

    if (vector_id >= num_vectors_)
        throw std::runtime_error("vector_id out of range");

    host_deleted_[vector_id] = 0;
    active_ids_.insert(vector_id);

    dirty_ = true;
}

void CudaGroundTruth::insert_batch(
    const std::vector<uint64_t>& vector_ids,
    const std::vector<float>& vectors) {

    (void)vectors;

    for (uint64_t id : vector_ids) {
        if (id >= num_vectors_)
            throw std::runtime_error("vector_id out of range");

        host_deleted_[id] = 0;
        active_ids_.insert(id);
    }

    dirty_ = true;
}

void CudaGroundTruth::remove(uint64_t vector_id) {
    if (vector_id >= num_vectors_)
        throw std::runtime_error("vector_id out of range");

    host_deleted_[vector_id] = 1;
    active_ids_.erase(vector_id);

    dirty_ = true;
}

void CudaGroundTruth::remove_batch(
    const std::vector<uint64_t>& vector_ids) {

    for (uint64_t id : vector_ids) {
        if (id >= num_vectors_)
            throw std::runtime_error("vector_id out of range");

        host_deleted_[id] = 1;
        active_ids_.erase(id);
    }

    dirty_ = true;
}

std::vector<GroundTruthResult>
CudaGroundTruth::compute_ground_truth_batch(
    const std::vector<float>& queries,
    size_t k,
    uint32_t timestamp,
    int num_threads) {

    (void)num_threads;

    if (k != K)
        throw std::runtime_error("kernel compiled only for K=10");

    sync_deleted_to_device();

    size_t num_queries = queries.size() / dim_;

    size_t query_bytes = queries.size() * sizeof(float);
    size_t out_id_bytes = num_queries * K * sizeof(int);
    size_t out_dist_bytes = num_queries * K * sizeof(float);

    float* d_queries = nullptr;
    int* d_out_ids = nullptr;
    float* d_out_dists = nullptr;

    cuda_check(cudaMalloc(&d_queries, query_bytes));

    cuda_check(cudaMemcpy(d_queries,
                          queries.data(),
                          query_bytes,
                          cudaMemcpyHostToDevice));

    cuda_check(cudaMalloc(&d_out_ids, out_id_bytes));
    cuda_check(cudaMalloc(&d_out_dists, out_dist_bytes));

    dim3 grid(num_queries);
    dim3 block(BLOCK_SIZE);

    size_t shared_mem = dim_ * sizeof(float);

    auto start = std::chrono::high_resolution_clock::now();

    l2_topk_kernel<K, BLOCK_SIZE>
        <<<grid, block, shared_mem>>>(
            d_queries,
            d_vectors_,
            d_deleted_,
            static_cast<int>(num_queries),
            static_cast<int>(num_vectors_),
            static_cast<int>(dim_),
            d_out_ids,
            d_out_dists);

    cuda_check(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();

    std::vector<int> host_ids(num_queries * K);
    std::vector<float> host_dists(num_queries * K);

    cuda_check(cudaMemcpy(host_ids.data(),
                          d_out_ids,
                          out_id_bytes,
                          cudaMemcpyDeviceToHost));

    cuda_check(cudaMemcpy(host_dists.data(),
                          d_out_dists,
                          out_dist_bytes,
                          cudaMemcpyDeviceToHost));

    cudaFree(d_queries);
    cudaFree(d_out_ids);
    cudaFree(d_out_dists);

    float elapsed_ms =
        std::chrono::duration<float, std::milli>(end - start).count();

    float avg_ms = elapsed_ms / num_queries;

    std::vector<GroundTruthResult> results(num_queries);

    for (size_t i = 0; i < num_queries; ++i) {
        std::vector<uint32_t> neighbor_ids(K);
        std::vector<float> distances(K);

        for (int j = 0; j < K; ++j) {
            neighbor_ids[j] =
                static_cast<uint32_t>(host_ids[i * K + j]);

            distances[j] =
                host_dists[i * K + j];
        }

        results[i] = {
            static_cast<uint32_t>(i),
            timestamp,
            std::move(neighbor_ids),
            std::move(distances),
            static_cast<uint32_t>(active_ids_.size()),
            avg_ms
        };
    }

    return results;
}

void CudaGroundTruth::sync_deleted_to_device() {
    if (!dirty_)
        return;

    size_t mask_bytes =
        num_vectors_ * sizeof(uint8_t);

    cuda_check(cudaMemcpy(d_deleted_,
                          host_deleted_.data(),
                          mask_bytes,
                          cudaMemcpyHostToDevice));

    dirty_ = false;
}

void CudaGroundTruth::cuda_check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
