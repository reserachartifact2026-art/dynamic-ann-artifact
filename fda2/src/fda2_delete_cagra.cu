// CUB must come before vamana.h (pulled in via fda2_graph.h): vamana.h #defines N, D and R.
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>   // CUDA 11-13 (cub::TransformInputIterator was removed in CUDA 13)

#include "fda2_delete_cagra.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// Port of the CAGRA delete in grand_cagra/cuvs_bang_kernel.cu
// (launch_cuvs_bang_delete_kernel -> launch_cuvs_bang_build_reverse_graph_kernel,
//  cuvs_bang_delete_kernel1, cuvs_bang_delete_kernel2_reversegraph).
// Kernels, launch shapes, per-batch steps and the replacement rule follow the
// reference.  Adaptations forced by the fda2 graph:
//   * an adjacency list is the first deg(u) <= R slots of u's graph entry, so the
//     reference's "col < graph_cols" loops run over col < deg(u); a slot past the
//     degree plays the role of the reference's invalid id (>= graph_rows);
//   * rows are the occupied slots [0, numPoints);
//   * row pointers are 64-bit (the reference uses uint32, which overflows at ~67M x R=64);
//   * the deleted flag is fda2's unsigned d_deleted[].
// The device printf diagnostics of the reference are left out.

namespace fda2 {

namespace {

__device__ __forceinline__ const unsigned* nbrList(const uint8_t* graph, unsigned id, unsigned* degree) {
    const unsigned* deg = reinterpret_cast<const unsigned*>(
        graph + (size_t)id * graphEntrySize + D * sizeof(GVEC));
    *degree = (*deg > R) ? R : *deg;
    return deg + 1;
}

__device__ __forceinline__ unsigned* degreePtr(uint8_t* graph, unsigned id) {
    return reinterpret_cast<unsigned*>(
        graph + (size_t)id * graphEntrySize + D * sizeof(GVEC));
}

// cuvs_bang_count_reverse_graph_kernel
__global__ void countReverseGraphKernel(const uint8_t* graph,
                                        unsigned graphRows,
                                        const unsigned* deleted,
                                        unsigned* reverseCounts,
                                        unsigned* skippedInvalidDst,
                                        unsigned* skippedDeletedSrc,
                                        unsigned* skippedDeletedDst) {
    const unsigned colIdx = threadIdx.x;
    for (unsigned src = blockIdx.x; src < graphRows; src += gridDim.x) {
        if (deleted && deleted[src] == 1) {
            if (colIdx == 0) atomicAdd(skippedDeletedSrc, (unsigned)R);
            continue;
        }
        unsigned du;
        const unsigned* nbr = nbrList(graph, src, &du);
        for (unsigned col = colIdx; col < du; col += blockDim.x) {
            const unsigned dst = nbr[col];
            if (dst >= graphRows) { atomicAdd(skippedInvalidDst, 1u); continue; }
            if (deleted && deleted[dst] == 1) { atomicAdd(skippedDeletedDst, 1u); continue; }
            atomicAdd(reverseCounts + dst, 1u);
        }
    }
}

// cuvs_bang_fill_reverse_graph_kernel
__global__ void fillReverseGraphKernel(const uint8_t* graph,
                                       unsigned graphRows,
                                       const unsigned* deleted,
                                       unsigned* reverseGraph,
                                       unsigned long long* reverseWriteOffsets) {
    const unsigned colIdx = threadIdx.x;
    for (unsigned src = blockIdx.x; src < graphRows; src += gridDim.x) {
        if (deleted && deleted[src] == 1) continue;
        unsigned du;
        const unsigned* nbr = nbrList(graph, src, &du);
        for (unsigned col = colIdx; col < du; col += blockDim.x) {
            const unsigned dst = nbr[col];
            if (dst >= graphRows) continue;
            if (deleted && deleted[dst] == 1) continue;
            const unsigned long long pos = atomicAdd(reverseWriteOffsets + dst, 1ull);
            reverseGraph[pos] = src;
        }
    }
}

// cuvs_bang_delete_kernel1: mark the batch deleted.
__global__ void deleteKernel1(const unsigned* rowNum, unsigned numIds,
                              unsigned* deleted, unsigned graphRows) {
    const unsigned idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numIds) return;
    const unsigned cur = rowNum[idx];
    if (cur >= graphRows) return;
    deleted[cur] = 1;
}

// cuvs_bang_delete_kernel2_reversegraph: one block per deleted row; threads walk
// its in-list and rewrite each in-node's edge to it.
__global__ void deleteKernel2ReverseGraph(uint8_t* graph,
                                          unsigned graphRows,
                                          const unsigned* deleted,
                                          const unsigned* rowNum,
                                          unsigned numIds,
                                          const unsigned* reverseGraph,
                                          const unsigned long long* reverseRowPtr,
                                          unsigned* pickMisses) {
    const unsigned rowIdx = blockIdx.x;
    const unsigned colIdx = threadIdx.x;
    if (rowIdx >= numIds || colIdx >= (unsigned)R) return;

    const unsigned cur = rowNum[rowIdx];
    if (cur >= graphRows) return;
    if (deleted[cur] != 1) return;
    if (!reverseRowPtr) return;

    unsigned curDeg;
    const unsigned* curNbr = nbrList(graph, cur, &curDeg);

    __shared__ unsigned backup;
    __shared__ unsigned long long sRowStart;
    __shared__ long long sInCount;
    if (colIdx == 0) {
        sRowStart = reverseRowPtr[cur];
        sInCount = (long long)(reverseRowPtr[cur + 1] - sRowStart);
        backup = 0xFFFFFFFFu;
        for (unsigned c = 0; c < curDeg; c++) {
            const unsigned nb = curNbr[c];
            if (nb < graphRows && deleted[nb] != 1) { backup = nb; break; }
        }
    }
    __syncthreads();

    for (long long col = colIdx; col < sInCount; col += blockDim.x) {
        const unsigned inNode = reverseGraph[sRowStart + (unsigned long long)col];
        if (inNode >= graphRows || deleted[inNode] == 1) continue;
        unsigned inDeg;
        unsigned* inNbr = const_cast<unsigned*>(nbrList(graph, inNode, &inDeg));
        for (unsigned c = 0; c < inDeg; ++c) {
            if (inNbr[c] != cur) continue;
            // Priority 1: cur's neighbour at the same column.
            // Priority 2: cur's first live neighbour.
            // Priority 3: inNode's own first live neighbour other than cur.
            unsigned replacement = 0xFFFFFFFFu;
            const unsigned candidate = (c < curDeg) ? curNbr[c] : 0xFFFFFFFFu;
            if (candidate < graphRows && deleted[candidate] != 1) {
                replacement = candidate;
            } else if (backup != 0xFFFFFFFFu) {
                replacement = backup;
            } else {
                for (unsigned cf = 0; cf < inDeg; ++cf) {
                    const unsigned fb = inNbr[cf];
                    if (fb < graphRows && fb != cur && deleted[fb] != 1) { replacement = fb; break; }
                }
            }
            if (replacement != 0xFFFFFFFFu) inNbr[c] = replacement;
            else atomicAdd(pickMisses, 1u);
        }
    }
}

// fda2 bookkeeping (not part of the reference): empty the deleted rows, as the
// IP-DiskANN delete path does, so both fda2 delete variants leave the same layout.
__global__ void tombstoneCagraDeletedKernel(uint8_t* graph,
                                            const unsigned* ids,
                                            unsigned batchSize,
                                            unsigned numNodes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batchSize) return;
    const unsigned p = ids[i];
    if (p < numNodes) *degreePtr(graph, p) = 0;
}

struct ToU64 {
    __host__ __device__ unsigned long long operator()(unsigned v) const { return v; }
};

// launch_cuvs_bang_build_reverse_graph_kernel
void buildReverseGraph(UnifiedGraph* g, CagraDeleteBuffers* b) {
    const unsigned rows = g->numPoints;
    if (rows == 0) return;

    const size_t reverseCapacity = (size_t)b->capacity * R;
    gpuErrchk(cudaMemset(b->d_reverseGraph, 0xFF, reverseCapacity * sizeof(unsigned)));

    unsigned *dSkippedInvalidDst = nullptr, *dSkippedDeletedSrc = nullptr, *dSkippedDeletedDst = nullptr;
    gpuErrchk(cudaMemset(b->d_reverseCounts, 0, (size_t)rows * sizeof(unsigned)));
    gpuErrchk(cudaMemset(b->d_reverseRowPtr, 0, ((size_t)rows + 1) * sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&dSkippedInvalidDst, sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&dSkippedDeletedSrc, sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&dSkippedDeletedDst, sizeof(unsigned)));
    gpuErrchk(cudaMemset(dSkippedInvalidDst, 0, sizeof(unsigned)));
    gpuErrchk(cudaMemset(dSkippedDeletedSrc, 0, sizeof(unsigned)));
    gpuErrchk(cudaMemset(dSkippedDeletedDst, 0, sizeof(unsigned)));

    const unsigned threads = (R > 1024) ? 1024 : R;
    constexpr unsigned kMaxBlocks = 10000;
    const unsigned blocks = (rows < kMaxBlocks) ? rows : kMaxBlocks;

    countReverseGraphKernel<<<blocks, threads>>>(g->d_graph, rows, g->d_deleted, b->d_reverseCounts,
                                                 dSkippedInvalidDst, dSkippedDeletedSrc, dSkippedDeletedDst);
    gpuErrchk(cudaGetLastError());

    // row_ptr[0] = 0, row_ptr[i+1] = sum(counts[0..i])  (InclusiveSum into row_ptr + 1)
    auto counts64 = thrust::make_transform_iterator(static_cast<const unsigned*>(b->d_reverseCounts), ToU64());
    void* dScanTmp = nullptr;
    size_t scanTmpBytes = 0;
    gpuErrchk(cub::DeviceScan::InclusiveSum(dScanTmp, scanTmpBytes, counts64, b->d_reverseRowPtr + 1, (int)rows));
    gpuErrchk(cudaMalloc(&dScanTmp, scanTmpBytes));
    gpuErrchk(cub::DeviceScan::InclusiveSum(dScanTmp, scanTmpBytes, counts64, b->d_reverseRowPtr + 1, (int)rows));
    gpuErrchk(cudaFree(dScanTmp));

    unsigned long long* dWriteOffsets = nullptr;
    gpuErrchk(cudaMalloc(&dWriteOffsets, (size_t)rows * sizeof(unsigned long long)));
    gpuErrchk(cudaMemcpy(dWriteOffsets, b->d_reverseRowPtr, (size_t)rows * sizeof(unsigned long long),
                         cudaMemcpyDeviceToDevice));

    fillReverseGraphKernel<<<blocks, threads>>>(g->d_graph, rows, g->d_deleted, b->d_reverseGraph, dWriteOffsets);
    gpuErrchk(cudaFree(dWriteOffsets));

    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaFree(dSkippedInvalidDst));
    gpuErrchk(cudaFree(dSkippedDeletedSrc));
    gpuErrchk(cudaFree(dSkippedDeletedDst));
}

} // namespace

void allocateCagraDeleteBuffers(CagraDeleteBuffers* b, unsigned /*maxBatch*/, unsigned capacity) {
    std::memset(b, 0, sizeof(*b));
    b->capacity = capacity;
    gpuErrchk(cudaMalloc(&b->d_reverseGraph, (size_t)capacity * R * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_reverseRowPtr, ((size_t)capacity + 1) * sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&b->d_reverseCounts, (size_t)capacity * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_pickMisses, sizeof(unsigned)));
    b->allocated = true;
}

void freeCagraDeleteBuffers(CagraDeleteBuffers* b) {
    if (!b->allocated) return;
    cudaFree(b->d_reverseGraph);
    cudaFree(b->d_reverseRowPtr);
    cudaFree(b->d_reverseCounts);
    cudaFree(b->d_pickMisses);
    std::memset(b, 0, sizeof(*b));
}

// launch_cuvs_bang_delete_kernel
unsigned cagraDeleteBatch(UnifiedGraph* g, const unsigned* h_delIds,
                          unsigned batchSize, CagraDeleteBuffers* b,
                          cudaStream_t stream) {
    if (batchSize == 0) return 0;
    const unsigned rows = g->numPoints;
    if (rows == 0) return 0;
    if (rows > b->capacity) {
        std::fprintf(stderr, "[CAGRA delete] numPoints %u exceeds buffer capacity %u\n", rows, b->capacity);
        std::abort();
    }
    // Earlier work on the executor stream must land before the default-stream calls below.
    gpuErrchk(cudaStreamSynchronize(stream));

    unsigned* dRowNum = nullptr;
    gpuErrchk(cudaMalloc(&dRowNum, (size_t)batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMemcpy(dRowNum, h_delIds, (size_t)batchSize * sizeof(unsigned), cudaMemcpyHostToDevice));

    // Rebuild the reverse graph from the current forward graph immediately before
    // the delete, so kernel2 sees a fresh, consistent in-edge view.
    buildReverseGraph(g, b);

    constexpr unsigned threads = 1024;
    const unsigned blocks = (batchSize + threads - 1) / threads;
    deleteKernel1<<<blocks, threads>>>(dRowNum, batchSize, g->d_deleted, rows);

    gpuErrchk(cudaMemset(b->d_pickMisses, 0, sizeof(unsigned)));
    const unsigned bfsThreads = (R > 1024) ? 1024 : R;
    deleteKernel2ReverseGraph<<<batchSize, bfsThreads>>>(g->d_graph, rows, g->d_deleted, dRowNum, batchSize,
                                                         b->d_reverseGraph, b->d_reverseRowPtr, b->d_pickMisses);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());

    tombstoneCagraDeletedKernel<<<(batchSize + 255) / 256, 256>>>(g->d_graph, dRowNum, batchSize, rows);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    unsigned pickMisses = 0;
    gpuErrchk(cudaMemcpy(&pickMisses, b->d_pickMisses, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (pickMisses != 0) {
        std::fprintf(stderr, "[CAGRA delete] no live replacement for %u edge(s); left unchanged\n", pickMisses);
    }
    gpuErrchk(cudaFree(dRowNum));
    return batchSize;
}

} // namespace fda2
