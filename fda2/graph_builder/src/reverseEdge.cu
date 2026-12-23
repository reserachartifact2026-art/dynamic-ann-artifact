#include <cuda/std/limits>

#ifndef VAMANA_H
#include "vamana.h"
#endif

// When compiled separately (-rdc=true), declare device vars defined elsewhere.
// SINGLE_TU_BUILD is defined in vamana.cu when these files are #included there.
#ifndef SINGLE_TU_BUILD
extern __device__ unsigned d_numPoints;
extern __device__ unsigned d_medoid;
#endif

__global__ void loadQueryVecs(uint8_t *d_graph,
                              float *d_queryVecs) {
    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    float *queryVec = (float*)(d_graph + queryID*graphEntrySize);

    for (int i = tid; i < D; i += blockDim.x) {
        d_queryVecs[queryID*D + i] = queryVec[i];
    }
}


// Convert from the byte-array representation into the usual array-and-length representation
__global__ void parseReverseIndex(uint8_t *d_reverseEdgeIndex,
                                  unsigned *d_reverseEdges,
                                  unsigned *d_reverseEdgeCount,
                                  unsigned *degreeCounts) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    unsigned *entryPtr = (unsigned*)(d_reverseEdgeIndex + queryID*reverseIndexEntrySize);
    unsigned numReverseEdges = *entryPtr;

    if (tid == 0) {
        d_reverseEdgeCount[queryID] = numReverseEdges;
        atomicAdd(&degreeCounts[numReverseEdges], 1);
    }


    for (unsigned ii = tid; ii < numReverseEdges; ii += blockDim.x) {
        d_reverseEdges[queryID*MAX_REVERSE_INDEX_ENTRIES + ii] = entryPtr[1 + ii];
    }
}

__global__ void getPrunableQueryIDs(unsigned *d_reverseEdgeCount, unsigned *d_queryIDs, unsigned *d_queryCount) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned flag = (i < N) && (d_reverseEdgeCount[i] != 0);
    if (i >= N) return;

    // unsigned flag = (d_reverseEdgeCount[i] != 0);
    unsigned mask = __ballot_sync(0xffffffff, flag);
    int warpActive = __popc(mask);

    unsigned warpBase = 0;
    if (lane == 0) {
        warpBase = atomicAdd(d_queryCount, warpActive);
    }
    warpBase = __shfl_sync(0xffffffff, warpBase, 0);

    int posInWarp = __popc(mask & ((1u << lane) - 1));
    if (flag)
        d_queryIDs[warpBase + posInWarp] = i;
}

// Could be merged with mergeIntoVisitedSets
__global__ void mergeIntoReverseEdges(unsigned *d_reverseEdgeCount,
                                      unsigned *d_reverseEdges,
                                      float *d_reverseEdgeDists,
                                      unsigned *d_neighborsCount,
                                      unsigned *d_neighbors,
                                      float *d_neighborsDist) {
    
    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    unsigned reverseEdgeOffset = queryID * MAX_REVERSE_INDEX_ENTRIES;
    unsigned neighborsOffset = queryID * (R + 1);

    unsigned numNeighbors = d_neighborsCount[queryID];
    unsigned reverseEdgeCount = d_reverseEdgeCount[queryID];

    unsigned newReverseEdgeCount = min(numNeighbors + reverseEdgeCount, MAX_REVERSE_INDEX_ENTRIES);

    unsigned id;
    float dist;
    unsigned newPos = MAX_REVERSE_INDEX_ENTRIES;

    if (tid < reverseEdgeCount) {
        unsigned before = lowerBound(&d_neighborsDist[neighborsOffset], 0, numNeighbors, d_reverseEdgeDists[reverseEdgeOffset + tid]);
        id = d_reverseEdges[reverseEdgeOffset + tid];
        dist = d_reverseEdgeDists[reverseEdgeOffset + tid];
        newPos = before + tid;
    } else if (tid >= MAX_REVERSE_INDEX_ENTRIES && tid < MAX_REVERSE_INDEX_ENTRIES + numNeighbors) {
        unsigned idx = tid - MAX_REVERSE_INDEX_ENTRIES;
        unsigned before = upperBound(&d_reverseEdgeDists[reverseEdgeOffset], 0, reverseEdgeCount, d_neighborsDist[neighborsOffset + idx]);
        id = d_neighbors[neighborsOffset + idx];
        dist = d_neighborsDist[neighborsOffset + idx];
        newPos = before + idx;
    }

    __syncthreads();

    if (newPos < newReverseEdgeCount) {
        d_reverseEdges[reverseEdgeOffset + newPos] = id;
        d_reverseEdgeDists[reverseEdgeOffset + newPos] = dist;
    }

    __syncthreads();

    if (tid == 0) {
        d_reverseEdgeCount[queryID] = newReverseEdgeCount;
    }
}

__global__ void pruneReverseEdges(uint8_t *d_graph,
                                  unsigned *d_queryIDs,   
                                  unsigned *d_reverseEdges,
                                  unsigned *d_reverseEdgeCount,
                                  float *d_reverseEdgeDists,
                                  NodeState *d_reverseEdgeStatus,
                                  
                                  float *d_queryVecs,
                                  float alpha) {

    for (unsigned iter=1; ; iter++) {
        // unsigned bid = blockIdx.x;
        // unsigned queryID = d_queryIDs[bid];
        unsigned queryID = blockIdx.x;
        unsigned tid = threadIdx.x;

        unsigned numNodes = d_reverseEdgeCount[queryID];
        unsigned reverseEdgeOffset = queryID * MAX_REVERSE_INDEX_ENTRIES;

        unsigned *degreePtr = (unsigned*)(d_graph + queryID*graphEntrySize + D*sizeof(float));
        unsigned *neighborPtr = degreePtr + 1;

        // printf("%d\n", queryID);


        if (tid == 0 && iter == 1) {
            // Mark all candidate nodes as INIT
            for (unsigned i = 0; i < numNodes; i++) {
                d_reverseEdgeStatus[reverseEdgeOffset + i] = INIT;
            }

            // Set degree to zero
            *degreePtr = 0;
        }
        
        __syncthreads();
        
        // Don't add more neighbors if we already have R neighbors
        if (*degreePtr >= R)
            return;

        __shared__ unsigned pStarShared[1];
        *pStarShared = cuda::std::numeric_limits<unsigned>::max();

        // Find p_star
        if (tid == 0) {
            for (unsigned i = 0; i < numNodes; i++) {
                // Find the closest 'INIT' node (p_star)
                if (d_reverseEdgeStatus[reverseEdgeOffset + i] != INIT) continue;
                
                *pStarShared = d_reverseEdges[reverseEdgeOffset + i];
                
                // Add an edge from the query to p_star
                // TODO: Are we sure that oldDegree is always less than R
                unsigned oldDegree = atomicAdd(degreePtr, 1);
                neighborPtr[oldDegree] = *pStarShared;
                
                if (oldDegree > R) printf("Backward degree exceeded R: %d\n", queryID);

                // Set it to neighbor
                d_reverseEdgeStatus[reverseEdgeOffset + i] = NEIGHBOR;
                // *d_nextIter = true;
                break;
            }
        }

        __syncthreads();

        unsigned pStar = *pStarShared;
        if (pStar == cuda::std::numeric_limits<unsigned>::max())
            return;


        // Copy p_star into shared memory    
        __shared__ float pStarVec[D];
        float *vecPtr = (float*)(d_graph + pStar*graphEntrySize); // Pointer to query vector 
        for (unsigned ii = tid; ii < D; ii += blockDim.x) {
            pStarVec[ii] = vecPtr[ii];
        }

        __syncthreads();

        unsigned laneId = threadIdx.x & 31;
        unsigned warpId = threadIdx.x >> 5;          // warp index within block
        unsigned warpsPerBlock = blockDim.x >> 5;

        for (unsigned ii = warpId; ii < numNodes; ii += warpsPerBlock) {
            if (d_reverseEdgeStatus[reverseEdgeOffset + ii] != INIT) continue;

            unsigned p = d_reverseEdges[reverseEdgeOffset + ii];
            const float *pVec = reinterpret_cast<const float*>(d_graph + p*graphEntrySize);

            // cooperative distance computation
            float partial = 0.0f;
            for (unsigned j = laneId; j < D; j += 32) {
                float diff = pVec[j] - pStarVec[j];
                partial = fmaf(diff, diff, partial);
            }

            // warp reduce sum
            for (int offset = 16; offset > 0; offset >>= 1)
                partial += __shfl_down_sync(0xffffffff, partial, offset);

            if (laneId == 0) {
                float queryDist = d_reverseEdgeDists[reverseEdgeOffset + ii];
                if (partial * alpha <= queryDist) {
                    d_reverseEdgeStatus[reverseEdgeOffset + ii] = PRUNED;
                }
            }
        }
    }
}

void computeReverseEdges(uint8_t *d_graph,
                         uint8_t *d_reverseEdgeIndex,
                         float alpha) {

    // TODO: Replace queryVecs with something better. It seems like a good idea to do this pruning in batches
    float *d_queryVecs;

    gpuErrchk(cudaMalloc(&d_queryVecs, N * D * sizeof(float)));
  
    unsigned *d_reverseEdges;
    unsigned *d_reverseEdgeCount;
    float *d_reverseEdgeDists;
    unsigned *d_reverseEdgesAux;
    float *d_reverseEdgeDistsAux;
    NodeState *d_reverseEdgeStatus;
 
    gpuErrchk(cudaMalloc(&d_reverseEdges, N * MAX_REVERSE_INDEX_ENTRIES * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeCount, N * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeDists, N * MAX_REVERSE_INDEX_ENTRIES * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_reverseEdgesAux, N * MAX_REVERSE_INDEX_ENTRIES * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeDistsAux, N * MAX_REVERSE_INDEX_ENTRIES * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeStatus, N * MAX_REVERSE_INDEX_ENTRIES * sizeof(NodeState)));

    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborDists;
    unsigned *d_neighborsAux;
    float *d_neighborDistsAux;

    gpuErrchk(cudaMalloc(&d_neighbors, N * (R + 1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsCount, N * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDists, N * (R + 1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_neighborsAux, N * (R + 1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDistsAux, N * (R + 1) * sizeof(float)));
    
    // bool nextIter;
    // bool *d_nextIter;

    // gpuErrchk(cudaMalloc(&d_nextIter, sizeof(bool)));

    loadQueryVecs<<<N, D>>>(d_graph, d_queryVecs);

    unsigned *degreeSum;
    gpuErrchk(cudaMalloc(&degreeSum, (MAX_REVERSE_INDEX_ENTRIES + 1) * sizeof(unsigned)));
    gpuErrchk(cudaMemset(degreeSum, 0, (MAX_REVERSE_INDEX_ENTRIES + 1) * sizeof(unsigned)));

    parseReverseIndex<<<N, 1024>>>(d_reverseEdgeIndex,
                                    d_reverseEdges,
                                    d_reverseEdgeCount,
                                    degreeSum);        

    // unsigned h_degreeCounts[MAX_REVERSE_INDEX_ENTRIES + 1];
    // cudaMemcpy(&h_degreeCounts, degreeSum, (MAX_REVERSE_INDEX_ENTRIES + 1) * sizeof(unsigned), cudaMemcpyDeviceToHost);

    // for (int i = 0; i <= MAX_REVERSE_INDEX_ENTRIES; i++) {
    //     if (h_degreeCounts[i] != 0)
    //         printf("%d:%d ", i, h_degreeCounts[i]);
    // }
    // printf("\n");

    unsigned h_queryCount;
    unsigned *d_queryIDs, *d_queryCount;
    gpuErrchk(cudaMalloc(&d_queryIDs, N * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_queryCount, sizeof(unsigned)));
    const int numThreads = 32;
    getPrunableQueryIDs<<<(N + numThreads - 1) / numThreads, numThreads>>>(d_reverseEdgeCount, d_queryIDs, d_queryCount);
    cudaMemcpy(&h_queryCount, d_queryCount, sizeof(unsigned), cudaMemcpyDeviceToHost);

    // printf("%d\n", h_queryCount)

    // Can't use 8*MAX_REVERSE_INDEX_ENTRIES because it exceeds block size limit 
    computeDists<<<N, 1024>>>(d_graph,
                              d_reverseEdges,
                              d_reverseEdgeCount,
                              d_queryVecs,
                              d_reverseEdgeDists,
                              MAX_REVERSE_INDEX_ENTRIES);

    //sortByDistance<<<N, MAX_REVERSE_INDEX_ENTRIES,
    sortByDistance<<<N, 1024,
                     MAX_REVERSE_INDEX_ENTRIES*sizeof(unsigned)>>>(d_reverseEdges,
                                                                   d_reverseEdgeCount,
                                                                   d_reverseEdgeDists,
                                                                   d_reverseEdgesAux,
                                                                   d_reverseEdgeDistsAux,
                                                                   MAX_REVERSE_INDEX_ENTRIES);

    getNeighbors<<<N, R>>>(d_graph,
                           0,
                           nullptr,   // d_pointIds=null: use batchStart+blockIdx.x (=0..N-1)
                           d_neighbors,
                           d_neighborsCount);

    computeDists<<<N, R*8>>>(d_graph,
                             d_neighbors,
                             d_neighborsCount,
                             d_queryVecs,
                             d_neighborDists,
                             (R+1));

    sortByDistance<<<N, R+1, (R+1)*sizeof(unsigned)>>>(d_neighbors,
                                                       d_neighborsCount,
                                                       d_neighborDists,
                                                       d_neighborsAux,
                                                       d_neighborDistsAux,
                                                       R+1);

    mergeIntoReverseEdges<<<N, 1024>>>(d_reverseEdgeCount,
    //mergeIntoReverseEdges<<<N, R+MAX_REVERSE_INDEX_ENTRIES>>>(d_reverseEdgeCount,
                                                              d_reverseEdges,
                                                              d_reverseEdgeDists,
                                                              d_neighborsCount,
                                                              d_neighbors,
                                                              d_neighborDists);

    // unsigned iter = 0;


    h_queryCount = N;
    pruneReverseEdges<<<h_queryCount, 32>>>(d_graph,
                                  d_queryIDs,
                                  d_reverseEdges,
                                  d_reverseEdgeCount,
                                  d_reverseEdgeDists,
                                  d_reverseEdgeStatus,

                                  d_queryVecs,
                                  alpha);

    gpuErrchk(cudaFree(d_queryVecs));

    gpuErrchk(cudaFree(d_reverseEdges));
    gpuErrchk(cudaFree(d_reverseEdgeCount));
    gpuErrchk(cudaFree(d_reverseEdgeDists));
    gpuErrchk(cudaFree(d_reverseEdgesAux));
    gpuErrchk(cudaFree(d_reverseEdgeDistsAux));
    gpuErrchk(cudaFree(d_reverseEdgeStatus));

    gpuErrchk(cudaFree(d_neighbors));
    gpuErrchk(cudaFree(d_neighborsCount));
    gpuErrchk(cudaFree(d_neighborDists));
    gpuErrchk(cudaFree(d_neighborsAux));
    gpuErrchk(cudaFree(d_neighborDistsAux));

    // printf("Reverse edge pruning finished in %d iterations.\n", iter);
}

// ===== FUSED KERNEL IMPLEMENTATIONS (from dev version) =====
// These templated kernels provide optimized fused operations for reverse edge computation

// ===== COMMON FUSED HELPER FUNCTIONS (guarded to prevent duplicate definitions) =====
#ifndef FUSED_HELPERS_DEFINED
#define FUSED_HELPERS_DEFINED

// Helper function for bitonic sort
__device__ constexpr int log2_floor(unsigned x) {
    return x <= 1 ? 0 : 1 + log2_floor(x >> 1);
}

template<int Size, typename Idx, typename Dist>
__device__ __forceinline__ void bitonicSortFused(unsigned length,
                                                 Idx* shm_idx,
                                                 Dist* shm_dist) {
    unsigned tid = threadIdx.x;
    unsigned blockSize = blockDim.x;

    // Pad remaining elements with MAX values
    for (unsigned i = length + tid; i < Size; i += blockSize) {
        shm_dist[i] = 3.402823466e+38f;
        shm_idx[i] = 0xFFFFFFFF;
    }
    __syncthreads();

    unsigned num_stages = log2_floor(Size);

    #pragma unroll
    for (int sort_len = 0; sort_len < num_stages; sort_len++) {
        for (int bitonic_len = sort_len; bitonic_len >= 0; bitonic_len--) {
            int bitonic_len_val = 1 << bitonic_len;
            int bitonic_len_mask = ~(bitonic_len_val - 1);

            for (unsigned t = tid; t < Size / 2; t += blockSize) {
                int ind = t + (t & bitonic_len_mask);
                int partner = ind + bitonic_len_val;

                bool descending = (t >> sort_len) & 0x1;
                bool shouldSwap = (shm_dist[ind] > shm_dist[partner]) != descending;

                if (shouldSwap) {
                    Dist tmpDist = shm_dist[ind];
                    shm_dist[ind] = shm_dist[partner];
                    shm_dist[partner] = tmpDist;

                    Idx tmpIdx = shm_idx[ind];
                    shm_idx[ind] = shm_idx[partner];
                    shm_idx[partner] = tmpIdx;
                }
            }
            __syncthreads();
        }
    }
}

#endif // FUSED_HELPERS_DEFINED

#ifndef GET_NEIGHBORS_FUSED_DEFINED
#define GET_NEIGHBORS_FUSED_DEFINED

template<typename Idx, typename Vec>
__device__ void getNeighborsFused(uint8_t *d_graph,
                                  Idx queryID,
                                  Idx *neighborCount,
                                  Idx *neighborIdxs) {
    unsigned tid = threadIdx.x;

    Idx *degreePtr = (Idx*)(d_graph + graphEntrySzT<Idx, Vec> * queryID + D * sizeof(Vec));
    Idx degree = *degreePtr;
    Idx *neighborPtr = degreePtr + 1;

    if (tid == 0) *neighborCount = degree;

    for (int ii = tid; ii < degree; ii += blockDim.x) {
        neighborIdxs[ii] = neighborPtr[ii];
    }
}

#endif // GET_NEIGHBORS_FUSED_DEFINED

template<typename Idx, typename Dist>
__device__ void mergeIntoReverseEdgesNew(Idx *reverseEdgeCount,
                                         Idx *reverseEdgeIdxs,
                                         Dist *reverseEdgeDists,

                                         Idx *reverseEdgeIdxsAux,
                                         Dist *reverseEdgeDistsAux,

                                         Idx neighborsCount,
                                         Idx *neighborIdxs,
                                         Dist *neighborDists) {
    unsigned tid = threadIdx.x;

    Idx reverseEdgeSize = *reverseEdgeCount;
    Idx numNeighbors = neighborsCount;

    Idx newReverseEdgeSize = min(numNeighbors + reverseEdgeSize, (unsigned int)MAX_REVERSE_INDEX_ENTRIES);

    for (int ii = tid; ii < MAX_REVERSE_INDEX_ENTRIES + R; ii += blockDim.x) {
        if (ii < reverseEdgeSize) {
            // First threads find new position for reverseEdge elements
            unsigned before = lowerBound(&neighborDists[0], 0, numNeighbors, reverseEdgeDists[ii]);
            unsigned newPos = before + ii;
            if (newPos < newReverseEdgeSize) {
                reverseEdgeIdxsAux[newPos] =  reverseEdgeIdxs[ii];
                reverseEdgeDistsAux[newPos] =  reverseEdgeDists[ii];
            }
        } else if (ii >= MAX_REVERSE_INDEX_ENTRIES && ii < MAX_REVERSE_INDEX_ENTRIES + numNeighbors) {
            // Next R threads find new position for neighbors
            unsigned idx = ii - MAX_REVERSE_INDEX_ENTRIES; // Index into the neighbors array
            unsigned before = upperBound(&reverseEdgeDists[0], 0, reverseEdgeSize, neighborDists[idx]);
            unsigned newPos = before + idx;
            if (newPos < newReverseEdgeSize) {
                reverseEdgeIdxsAux[newPos] =  neighborIdxs[idx];
                reverseEdgeDistsAux[newPos] =  neighborDists[idx];
            }
        }
    }

    __syncthreads();

    for (int ii = tid; ii < newReverseEdgeSize; ii += blockDim.x) {
        reverseEdgeIdxs[ii] = reverseEdgeIdxsAux[ii];
        reverseEdgeDists[ii] = reverseEdgeDistsAux[ii];
    }

    if (tid == 0) *reverseEdgeCount = newReverseEdgeSize;
    __syncthreads();

}

template<typename Idx, typename Vec, typename Dist>
__device__ void reverseEdgePrune(uint8_t *d_graph,
                                 unsigned queryID,
                                 Vec *queryVec,

                                 Idx reverseEdgeCount,
                                 Idx *reverseEdgeIdxs,
                                 Dist *reverseEdgeDists,
                                 NodeState *reverseEdgeStatus,

                                 float alpha,
                                 Idx *pStarIdx,
                                 Vec *pStarVec) {
    unsigned tid = threadIdx.x;

    Idx *degreePtr = (Idx*)(d_graph + queryID*graphEntrySzT<Idx, Vec> + D*sizeof(Vec));
    Idx *neighborPtr = degreePtr + 1;

    for (unsigned ii = tid; ii < MAX_REVERSE_INDEX_ENTRIES; ii += blockDim.x) {
        reverseEdgeStatus[ii] = INIT;
    }

    __syncthreads();

    if (tid == 0) {
        *degreePtr = 0;

        if (reverseEdgeCount > 0) {
            *pStarIdx = 0;
        } else {
            *pStarIdx = cuda::std::numeric_limits<Idx>::max();
        }
    }
    __syncthreads();

    while (true) {
        if (*pStarIdx == cuda::std::numeric_limits<Idx>::max()) return;
        if (*degreePtr >= R) return;

        __syncthreads();

        if (tid == 0) {
            Idx oldDegree = atomicAdd(degreePtr, 1);
            neighborPtr[oldDegree] = reverseEdgeIdxs[*pStarIdx];
            reverseEdgeStatus[*pStarIdx] = NEIGHBOR;
        }

        Idx pStar = reverseEdgeIdxs[*pStarIdx];

        // Copy p_star into shared memory
        Vec *vecPtr = (Vec*)(d_graph + pStar*graphEntrySzT<Idx, Vec>); // Pointer to query vector
        for (unsigned ii = tid; ii < D; ii += blockDim.x) {
            pStarVec[ii] = vecPtr[ii];
        }

        __syncthreads();

        unsigned laneId = threadIdx.x & 31;
        unsigned warpId = threadIdx.x >> 5;          // warp index within block
        unsigned warpsPerBlock = blockDim.x >> 5;

        if (tid == 0) *pStarIdx = cuda::std::numeric_limits<Idx>::max();
        __syncthreads();

        for (unsigned ii = warpId; ii < reverseEdgeCount; ii += warpsPerBlock) {
            if (reverseEdgeStatus[ii] != INIT) continue;

            Idx p = reverseEdgeIdxs[ii];
            const Vec *pVec = reinterpret_cast<const Vec*>(d_graph + p*graphEntrySzT<Idx, Vec>);

            // cooperative distance computation
            Dist partial = 0.0f;
            for (unsigned j = laneId; j < D; j += 32) {
                Dist diff = Dist(pVec[j]) - Dist(pStarVec[j]);
                partial = fmaf(diff, diff, partial);
            }

            // warp reduce sum
            for (int offset = 16; offset > 0; offset >>= 1)
                partial += __shfl_down_sync(0xffffffff, partial, offset);

            if (laneId == 0) {
                Dist queryDist = reverseEdgeDists[ii];
                if (partial * alpha <= queryDist) {
                    reverseEdgeStatus[ii] = PRUNED;
                } else {
                    atomicMin(pStarIdx, ii);
                }
            }
        }

        __syncthreads();
    }
}

template<typename Idx, typename Vec, typename Dist>
__global__ void computeReverseEdgesFusedKernel(uint8_t *d_graph,
                                               Vec *d_queryVecs,
                                               Idx *d_queryIDs,

                                               Idx *d_reverseEdgeCount,
                                               Idx *d_reverseEdgeIdxs,
                                               Dist *d_reverseEdgeDists,

                                               float alpha,
                                               unsigned batchStart) {

    unsigned bid = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned idx = bid + batchStart;
    unsigned queryID = d_queryIDs[idx];

    __shared__ Idx neighborCount;
    __shared__ Idx neighborIdxs[R];
    __shared__ Dist neighborDists[R];

    __shared__ Idx reverseEdgeCount;
    __shared__ Idx reverseEdgeIdxs[MAX_REVERSE_INDEX_ENTRIES];
    __shared__ Dist reverseEdgeDists[MAX_REVERSE_INDEX_ENTRIES];
    __shared__ Idx reverseEdgeIdxsAux[MAX_REVERSE_INDEX_ENTRIES];
    __shared__ Dist reverseEdgeDistsAux[MAX_REVERSE_INDEX_ENTRIES];

    __shared__ NodeState reverseEdgeStatus[MAX_REVERSE_INDEX_ENTRIES];

    __shared__ Idx pStarShared;
    __shared__ Vec pStarVec[D];
    __shared__ Vec queryVec[D];

    if (tid == 0) reverseEdgeCount = d_reverseEdgeCount[idx];
    __syncthreads();

    for (int ii = tid; ii < reverseEdgeCount; ii += blockDim.x) {
        reverseEdgeIdxs[ii] = d_reverseEdgeIdxs[idx*MAX_REVERSE_INDEX_ENTRIES + ii];
        reverseEdgeDists[ii] = d_reverseEdgeDists[idx*MAX_REVERSE_INDEX_ENTRIES + ii];
    }
    __syncthreads();

    {   // d_queryVecs == nullptr -> read node queryID's vector from its graph entry
        const Vec *qsrc = d_queryVecs ? (d_queryVecs + (size_t)queryID * D)
                                      : nodeVecPtr<Idx, Vec>(d_graph, queryID);
        for (int ii = tid; ii < D; ii += blockDim.x) {
            queryVec[ii] = qsrc[ii];
        }
    }

    __syncthreads();

    getNeighborsFused<Idx, Vec>(d_graph,
                                queryID,
                                &neighborCount,
                                neighborIdxs);
    __syncthreads();

    // Compute distances to neighbors using warp-based reduction
    {
        unsigned warp = tid >> 5;
        unsigned lane = tid & 31;
        unsigned warpsPerBlock = blockDim.x >> 5;

        for (Idx j = warp; j < neighborCount; j += warpsPerBlock) {
            Idx neighbor = neighborIdxs[j];
            const Vec* nbrVec =
                reinterpret_cast<const Vec*>(
                    d_graph + graphEntrySzT<Idx, Vec> * neighbor);

            Dist sum = 0;

            for (unsigned i = lane; i < D; i += 32) {
                Dist diff = Dist(nbrVec[i]) - Dist(queryVec[i]);
                sum += diff * diff;
            }

            // warp reduction
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            }

            if (lane == 0) {
                neighborDists[j] = sum;
            }
        }
    }

    __syncthreads();

    bitonicSortFused<R, Idx, Dist>(neighborCount,
                        neighborIdxs,
                        neighborDists);
    __syncthreads();

    bitonicSortFused<MAX_REVERSE_INDEX_ENTRIES, Idx, Dist>(reverseEdgeCount,
                                                reverseEdgeIdxs,
                                                reverseEdgeDists);
    __syncthreads();

    mergeIntoReverseEdgesNew<Idx, Dist>(&reverseEdgeCount,
                         reverseEdgeIdxs,
                         reverseEdgeDists,
                         reverseEdgeIdxsAux,
                         reverseEdgeDistsAux,
                         neighborCount,
                         neighborIdxs,
                         neighborDists);
    __syncthreads();

    reverseEdgePrune<Idx, Vec, Dist>(d_graph,
                     queryID,
                     queryVec,

                     reverseEdgeCount,
                     reverseEdgeIdxs,
                     reverseEdgeDists,
                     reverseEdgeStatus,

                     alpha,
                     &pStarShared,
                     pStarVec);

    __syncthreads();
}

// Wrapper function for fused reverse edge computation
template<typename Idx, typename Vec, typename Dist>
void computeReverseEdgesFused(uint8_t *d_graph,
                              Vec *d_queryVecs,
                              Idx queryCount,
                              Idx *d_queryIDs,
                              Idx *d_reverseEdges,
                              Idx *d_reverseEdgeCount,
                              Dist *d_reverseEdgeDists,
                              float alpha) {

    computeReverseEdgesFusedKernel<Idx, Vec, Dist><<<queryCount, 128>>>(d_graph,
                                                                        d_queryVecs,
                                                                        d_queryIDs,
                                                                        d_reverseEdgeCount,
                                                                        d_reverseEdges,
                                                                        d_reverseEdgeDists,
                                                                        alpha,
                                                                        0);

    cudaDeviceSynchronize();
}

// Explicit template instantiations for common types
template __global__ void computeReverseEdgesFusedKernel<unsigned, float, float>(uint8_t*, float*, unsigned*, unsigned*, unsigned*, float*, float, unsigned);
template void computeReverseEdgesFused<unsigned, float, float>(uint8_t*, float*, unsigned, unsigned*, unsigned*, unsigned*, float*, float);
