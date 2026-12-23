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

__global__ void getNeighbors(uint8_t *d_graph,
                             unsigned batchStart,
                             unsigned *d_pointIds,
                             unsigned *d_neighbors,
                             unsigned *d_neighborsCount) {

    unsigned queryID = blockIdx.x;
    unsigned extendedQueryID = (d_pointIds != nullptr) ? d_pointIds[queryID] : (batchStart + queryID);
    unsigned tid = threadIdx.x;
 
    unsigned *degreePtr = (unsigned*)(d_graph + extendedQueryID*graphEntrySize + D*sizeof(float));
    unsigned *neighborPtr = degreePtr + 1;
    
    unsigned degree = *degreePtr;

    if (tid == 0) {
        d_neighborsCount[queryID] = degree;
    }

    // TODO: Test necessity
    __syncthreads();

    // Loop over each neighbor
    for (int ii = tid; ii < degree; ii += blockDim.x) {
        d_neighbors[(R+1)*queryID + ii] = neighborPtr[ii];
    }
}

// Could be merged with mergeIntoWorklist (with a dummy array for d_visited))
__global__ void mergeIntoVisitedSet(unsigned *d_visitedSetCount,
                                    unsigned *d_visitedSet,
                                    float *d_visitedSetDists,
                                    unsigned *d_neighborsCount,
                                    unsigned *d_neighbors,
                                    float *d_neighborsDist) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    unsigned visitedSetOffset = queryID * MAX_PARENTS_PERQUERY;
    unsigned neighborsOffset = queryID * (R + 1);

    unsigned numNeighbors = d_neighborsCount[queryID];
    unsigned visitedSetSize = d_visitedSetCount[queryID];

    unsigned newVisitedSetSize = min(numNeighbors + visitedSetSize, MAX_PARENTS_PERQUERY);

    unsigned id;
    float dist;
    unsigned newPos = MAX_PARENTS_PERQUERY;
    
    if (tid < visitedSetSize) {
        unsigned before = lowerBound(&d_neighborsDist[neighborsOffset], 0, numNeighbors, d_visitedSetDists[visitedSetOffset + tid]);
        id = d_visitedSet[visitedSetOffset + tid];
        dist = d_visitedSetDists[visitedSetOffset + tid];
        newPos = before + tid;
    } else if (tid >= MAX_PARENTS_PERQUERY && tid < MAX_PARENTS_PERQUERY + numNeighbors) {
        unsigned idx = tid - MAX_PARENTS_PERQUERY;
        unsigned before = upperBound(&d_visitedSetDists[visitedSetOffset], 0, visitedSetSize, d_neighborsDist[neighborsOffset + idx]);
        id = d_neighbors[neighborsOffset + idx];
        dist = d_neighborsDist[neighborsOffset + idx];
        newPos = before + idx;
    }

    __syncthreads();

    if (newPos < newVisitedSetSize) {
        d_visitedSet[visitedSetOffset + newPos] = id;
        d_visitedSetDists[visitedSetOffset + newPos] = dist;
    }

    __syncthreads();
    
    if (tid == 0) {
        d_visitedSetCount[queryID] = newVisitedSetSize;
    }
}

// Robust Prune
__global__ void pruneOutNeighbors(uint8_t *d_graph,
                                  unsigned batchStart,
                                  unsigned *d_pointIds,
                                  unsigned *d_visitedSet,
                                  unsigned *d_visitedSetCount,
                                  float *d_visitedSetDists,
                                  NodeState *d_visitedSetStatus,

                                  float *d_queryVecs,
                                  uint8_t *d_reverseEdgeIndex,
                                  float alpha) {

    for (unsigned iter = 1; ; iter++) {
        unsigned queryID = blockIdx.x;
        unsigned extendedQueryID = (d_pointIds != nullptr) ? d_pointIds[queryID] : (batchStart + queryID);
        unsigned tid = threadIdx.x;

        unsigned numNodes = d_visitedSetCount[queryID];
        unsigned visitedSetOffset = queryID * MAX_PARENTS_PERQUERY;

        unsigned *degreePtr = (unsigned*)(d_graph + extendedQueryID*graphEntrySize + D*sizeof(float));
        unsigned *neighborPtr = degreePtr + 1;


        // Initialization
        if (tid == 0 && iter == 1) {
            // Mark all candidate nodes as INIT
            for (unsigned i = 0; i < numNodes; i++) {
                d_visitedSetStatus[visitedSetOffset + i] = INIT;
            }

            // Set degree to zero
            *degreePtr = 0;
        }

        __syncthreads();

        // Don't add more neighbors if we already have R neighbors
        if (*degreePtr >= R) return;

        __shared__ unsigned pStarShared[1];
        *pStarShared = cuda::std::numeric_limits<unsigned>::max();

        // Find p_star
        if (tid == 0) {
            for (unsigned i = 0; i < numNodes; i++) {
                // Find the closest 'INIT' node (p_star)
                if (d_visitedSetStatus[visitedSetOffset + i] != INIT) continue;
                
                *pStarShared = d_visitedSet[visitedSetOffset + i];
                
                // Add an edge from the query to p_star
                unsigned oldDegree = atomicAdd(degreePtr, 1);
                neighborPtr[oldDegree] = *pStarShared;

                // Set it to neighbor
                d_visitedSetStatus[visitedSetOffset + i] = NEIGHBOR;

                // We need to add a reverse edge from p_star to query.
                // d_reverseEdgeIndex may be nullptr when the caller uses the
                // compact reverse-edge pipeline — skip in that case.
                if (d_reverseEdgeIndex != nullptr) {
                    unsigned *entryPtr = (unsigned*)&d_reverseEdgeIndex[*pStarShared * reverseIndexEntrySize];
                    unsigned oldLen = atomicAdd(entryPtr, 1);
                    if (oldLen < MAX_REVERSE_INDEX_ENTRIES) {
                        entryPtr[1 + oldLen] = extendedQueryID;
                    } else {
                        atomicSub(entryPtr, 1);
                    }
                }

                // *d_nextIter = true;
                break;
            }
        }

        __syncthreads();

        int pStar = *pStarShared;
        if (pStar == cuda::std::numeric_limits<unsigned>::max()) {
            return;
        }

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
            if (d_visitedSetStatus[visitedSetOffset + ii] != INIT) continue;

            unsigned p = d_visitedSet[visitedSetOffset + ii];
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
                float queryDist = d_visitedSetDists[visitedSetOffset + ii];
                if (partial * alpha <= queryDist) {
                    d_visitedSetStatus[visitedSetOffset + ii] = PRUNED;
                }
            }
        }
    }
}


void computeOutNeighbors(uint8_t *d_graph,
                         float *d_queryVecs,
                         unsigned *d_visitedSets,
                         unsigned *d_visitedSetCount,
                         float alpha,
                         uint8_t *d_reverseEdgeIndex,
                         unsigned batchStart,
                         unsigned batchSize,
                         unsigned *d_pointIds) {
        
    bool log = false;

    cudaStream_t stream = 0; // default stream
    GPUTimer gputimer(stream, !log);
    // printf("%d\n", batchSize);
                           
    float *d_visitedSetDists;
    unsigned *d_visitedSetAux;
    float *d_visitedSetDistsAux;
    NodeState *d_visitedSetStatus;

    gpuErrchk(cudaMalloc(&d_visitedSetDists, batchSize * MAX_PARENTS_PERQUERY * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_visitedSetAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_visitedSetDistsAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_visitedSetStatus, batchSize * MAX_PARENTS_PERQUERY * sizeof(NodeState)));

    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborsDists;
    unsigned *d_neighborsAux;
    float *d_neighborsDistsAux;

    gpuErrchk(cudaMalloc(&d_neighbors, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsDists, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_neighborsAux, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsDistsAux, batchSize * (R+1) * sizeof(float)));

    // bool nextIter;
    // bool *d_nextIter;
    // gpuErrchk(cudaMalloc(&d_nextIter, sizeof(bool)));

    gputimer.Start();
    getNeighbors<<<batchSize, R>>>(d_graph,
                                     batchStart,
                                     d_pointIds,
                                     d_neighbors,
                                     d_neighborsCount);
    gputimer.Stop();
    gpuErrchk(cudaDeviceSynchronize());
    // printf("getNeighbors GPU time: %f ms\n", gputimer.Elapsed());


    gputimer.Start();
    computeDists<<<batchSize, R*8>>>(d_graph,
                                       d_neighbors,
                                       d_neighborsCount,
                                       d_queryVecs,
                                       d_neighborsDists,
                                       (R+1));
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("computeDists GPU time: %f ms\n", gputimer.Elapsed());


    gputimer.Start();
    sortByDistance<<<batchSize, R+1, (R+1)*sizeof(unsigned)>>>(d_neighbors,
                                                                 d_neighborsCount,
                                                                 d_neighborsDists,
                                                                 d_neighborsAux,
                                                                 d_neighborsDistsAux,
                                                                 R+1);
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("sortByDistance GPU time: %f ms\n", gputimer.Elapsed());

    gputimer.Start();
    computeDists<<<batchSize, 1024>>>(d_graph,
                                      d_visitedSets,
                                      d_visitedSetCount,
                                      d_queryVecs,
                                      d_visitedSetDists,
                                      MAX_PARENTS_PERQUERY);
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("computeDists GPU time: %f ms\n", gputimer.Elapsed());

    gputimer.Start();
    sortByDistance<<<batchSize, MAX_PARENTS_PERQUERY,
                     MAX_PARENTS_PERQUERY*sizeof(unsigned)>>>(d_visitedSets,
                                                              d_visitedSetCount,
                                                              d_visitedSetDists,
                                                              d_visitedSetAux,
                                                              d_visitedSetDistsAux,
                                                              MAX_PARENTS_PERQUERY);
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("sortByDistance GPU time: %f ms\n", gputimer.Elapsed());

    gputimer.Start();
    mergeIntoVisitedSet<<<batchSize, MAX_PARENTS_PERQUERY + R>>>(d_visitedSetCount,
                                                                 d_visitedSets,
                                                                 d_visitedSetDists,
                                                                 d_neighborsCount,
                                                                 d_neighbors,
                                                                 d_neighborsDists);
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("mergeIntoVisitedSet GPU time: %f ms\n", gputimer.Elapsed());

    gputimer.Start();
    pruneOutNeighbors<<<batchSize, 32>>>(d_graph,
                                            batchStart,
                                            d_pointIds,
                                            d_visitedSets,
                                            d_visitedSetCount,
                                            d_visitedSetDists,
                                            d_visitedSetStatus,

                                            d_queryVecs,
                                            d_reverseEdgeIndex,
                                            alpha);
    gputimer.Stop();
    // gpuErrchk(cudaDeviceSynchronize());
    // printf("pruneOutNeighbors GPU time: %f ms\n", gputimer.Elapsed());

    gpuErrchk(cudaFree(d_visitedSetDists));
    gpuErrchk(cudaFree(d_visitedSetAux));
    gpuErrchk(cudaFree(d_visitedSetDistsAux));
    gpuErrchk(cudaFree(d_visitedSetStatus));

    gpuErrchk(cudaFree(d_neighbors));
    gpuErrchk(cudaFree(d_neighborsCount));
    gpuErrchk(cudaFree(d_neighborsDists));
    gpuErrchk(cudaFree(d_neighborsAux));
    gpuErrchk(cudaFree(d_neighborsDistsAux));
    // gpuErrchk(cudaFree(d_nextIter));

    // printf("Out neighbor pruning finished in %d iterations.\n", iter);
}

// ============== Pre-allocated OutNeighbors Functions ==============

void allocateOutNeighborsBuffers(OutNeighborsBuffers* buffers, unsigned batchSize) {
    buffers->batchSize = batchSize;

    gpuErrchk(cudaMalloc(&buffers->d_visitedSetDists, batchSize * MAX_PARENTS_PERQUERY * sizeof(float)));
    gpuErrchk(cudaMalloc(&buffers->d_visitedSetAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_visitedSetDistsAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(float)));
    gpuErrchk(cudaMalloc(&buffers->d_visitedSetStatus, batchSize * MAX_PARENTS_PERQUERY * sizeof(NodeState)));

    gpuErrchk(cudaMalloc(&buffers->d_neighbors, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsDists, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsAux, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsDistsAux, batchSize * (R+1) * sizeof(float)));
}

void freeOutNeighborsBuffers(OutNeighborsBuffers* buffers) {
    gpuErrchk(cudaFree(buffers->d_visitedSetDists));
    gpuErrchk(cudaFree(buffers->d_visitedSetAux));
    gpuErrchk(cudaFree(buffers->d_visitedSetDistsAux));
    gpuErrchk(cudaFree(buffers->d_visitedSetStatus));

    gpuErrchk(cudaFree(buffers->d_neighbors));
    gpuErrchk(cudaFree(buffers->d_neighborsCount));
    gpuErrchk(cudaFree(buffers->d_neighborsDists));
    gpuErrchk(cudaFree(buffers->d_neighborsAux));
    gpuErrchk(cudaFree(buffers->d_neighborsDistsAux));
}

void computeOutNeighborsPrealloc(uint8_t *d_graph,
                                  float *d_queryVecs,
                                  unsigned *d_visitedSets,
                                  unsigned *d_visitedSetCount,
                                  float alpha,
                                  uint8_t *d_reverseEdgeIndex,
                                  unsigned batchStart,
                                  unsigned batchSize,
                                  OutNeighborsBuffers* buffers,
                                  cudaStream_t stream,
                                  unsigned *d_pointIds) {

    // Use pre-allocated buffers (no cudaMalloc overhead!)
    float *d_visitedSetDists = buffers->d_visitedSetDists;
    unsigned *d_visitedSetAux = buffers->d_visitedSetAux;
    float *d_visitedSetDistsAux = buffers->d_visitedSetDistsAux;
    NodeState *d_visitedSetStatus = buffers->d_visitedSetStatus;
    unsigned *d_neighbors = buffers->d_neighbors;
    unsigned *d_neighborsCount = buffers->d_neighborsCount;
    float *d_neighborsDists = buffers->d_neighborsDists;
    unsigned *d_neighborsAux = buffers->d_neighborsAux;
    float *d_neighborsDistsAux = buffers->d_neighborsDistsAux;

    getNeighbors<<<batchSize, R, 0, stream>>>(d_graph,
                                              batchStart,
                                              d_pointIds,
                                              d_neighbors,
                                              d_neighborsCount);

    computeDists<<<batchSize, R*8, 0, stream>>>(d_graph,
                                                 d_neighbors,
                                                 d_neighborsCount,
                                                 d_queryVecs,
                                                 d_neighborsDists,
                                                 (R+1));

    sortByDistance<<<batchSize, R+1, (R+1)*sizeof(unsigned), stream>>>(d_neighbors,
                                                                        d_neighborsCount,
                                                                        d_neighborsDists,
                                                                        d_neighborsAux,
                                                                        d_neighborsDistsAux,
                                                                        R+1);

    computeDists<<<batchSize, 1024, 0, stream>>>(d_graph,
                                                  d_visitedSets,
                                                  d_visitedSetCount,
                                                  d_queryVecs,
                                                  d_visitedSetDists,
                                                  MAX_PARENTS_PERQUERY);

    sortByDistance<<<batchSize, MAX_PARENTS_PERQUERY,
                     MAX_PARENTS_PERQUERY*sizeof(unsigned), stream>>>(d_visitedSets,
                                                                       d_visitedSetCount,
                                                                       d_visitedSetDists,
                                                                       d_visitedSetAux,
                                                                       d_visitedSetDistsAux,
                                                                       MAX_PARENTS_PERQUERY);

    mergeIntoVisitedSet<<<batchSize, MAX_PARENTS_PERQUERY + R, 0, stream>>>(d_visitedSetCount,
                                                                             d_visitedSets,
                                                                             d_visitedSetDists,
                                                                             d_neighborsCount,
                                                                             d_neighbors,
                                                                             d_neighborsDists);

    pruneOutNeighbors<<<batchSize, MAX_PARENTS_PERQUERY, 0, stream>>>(d_graph,
                                                                       batchStart,
                                                                       d_pointIds,
                                                                       d_visitedSets,
                                                                       d_visitedSetCount,
                                                                       d_visitedSetDists,
                                                                       d_visitedSetStatus,
                                                                       d_queryVecs,
                                                                       d_reverseEdgeIndex,
                                                                       alpha);
}

// ===== FUSED KERNEL IMPLEMENTATIONS (from dev version) =====
// These templated kernels provide optimized fused operations for batch graph construction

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
__device__ void mergeIntoVisitedSetNew(Idx *visitedSetCount,
                                       Idx *visitedSetIdxs,
                                       Dist *visitedSetDists,

                                       Idx *visitedSetIdxsAux,
                                       Dist *visitedSetDistsAux,

                                       Idx neighborsCount,
                                       Idx *neighborIdxs,
                                       Dist *neighborDists) {
    unsigned tid = threadIdx.x;

    Idx visitedSetSize = *visitedSetCount;
    Idx numNeighbors = neighborsCount;

    Idx newVisitedSetSize = min(numNeighbors + visitedSetSize, (unsigned int)MAX_PARENTS_PERQUERY);

    for (int ii = tid; ii < MAX_PARENTS_PERQUERY + R; ii += blockDim.x) {
        if (ii < visitedSetSize) {
            // First MAX_PARENTS_PERQUERY threads find new position for visitedSet elements
            unsigned before = lowerBound(&neighborDists[0], 0, numNeighbors, visitedSetDists[ii]);
            unsigned newPos = before + ii;
            if (newPos < newVisitedSetSize) {
                visitedSetIdxsAux[newPos] =  visitedSetIdxs[ii];
                visitedSetDistsAux[newPos] =  visitedSetDists[ii];
            }
        } else if (ii >= MAX_PARENTS_PERQUERY && ii < MAX_PARENTS_PERQUERY + numNeighbors) {
            // Next R threads find new position for neighbors
            unsigned idx = ii - MAX_PARENTS_PERQUERY; // Index into the neighbors array
            unsigned before = upperBound(&visitedSetDists[0], 0, visitedSetSize, neighborDists[idx]);
            unsigned newPos = before + idx;
            if (newPos < newVisitedSetSize) {
                visitedSetIdxsAux[newPos] =  neighborIdxs[idx];
                visitedSetDistsAux[newPos] =  neighborDists[idx];
            }
        }
    }

    __syncthreads();

    for (int ii = tid; ii < newVisitedSetSize; ii += blockDim.x) {
        visitedSetIdxs[ii] = visitedSetIdxsAux[ii];
        visitedSetDists[ii] = visitedSetDistsAux[ii];
    }

    if (tid == 0) *visitedSetCount = newVisitedSetSize;

}

template<typename Idx, typename Vec, typename Dist>
__device__ void visitedSetPrune(uint8_t *d_graph,
                                 unsigned queryID,
                                 Vec *queryVec,

                                 Idx visitedSetCount,
                                 Idx *visitedSetIdxs,
                                 Dist *visitedSetDists,
                                 NodeState *visitedSetStatus,

                                 Idx *d_neighborCount,
                                 Idx *d_neighborIdxs,
                                 Dist *d_neighborDists,

                                 float alpha,
                                 Idx *pStarIdx,
                                 Vec *pStarVec) {
    unsigned tid = threadIdx.x;
    unsigned bid = blockIdx.x;

    Idx *degreePtr = (Idx*)(d_graph + queryID*graphEntrySzT<Idx, Vec> + D*sizeof(Vec));
    Idx *neighborPtr = degreePtr + 1;

    for (unsigned ii = tid; ii < MAX_PARENTS_PERQUERY; ii += blockDim.x) {
        visitedSetStatus[ii] = INIT;
    }

    __syncthreads();

    // Exclude the query node itself. During construction the point is already
    // in the graph, so greedy search returns it at distance 0; sorted first, it
    // would be selected here and written as a self-edge (v in N_out(v)). A
    // self-edge wastes an adjacency slot (search rejects it as already visited)
    // and, if it were ever chosen as p*, d(p*,c) == d(v,c) would occlude every
    // remaining candidate.
    for (unsigned ii = tid; ii < visitedSetCount; ii += blockDim.x) {
        if (visitedSetIdxs[ii] == (Idx)queryID) visitedSetStatus[ii] = PRUNED;
    }
    __syncthreads();

    if (tid == 0) {
        *degreePtr = 0;
        d_neighborCount[bid] = 0;
        *pStarIdx = cuda::std::numeric_limits<Idx>::max();
    }
    __syncthreads();

    // p* = first still-INIT entry (the visited set is sorted ascending by distance).
    for (unsigned ii = tid; ii < visitedSetCount; ii += blockDim.x) {
        if (visitedSetStatus[ii] == INIT) atomicMin(pStarIdx, (Idx)ii);
    }
    __syncthreads();

    while (true) {
        if (*pStarIdx == cuda::std::numeric_limits<Idx>::max()) return;
        if (*degreePtr >= R) return;

        __syncthreads();

        if (tid == 0) {
            Idx oldDegree = atomicAdd(degreePtr, 1);
            neighborPtr[oldDegree] = visitedSetIdxs[*pStarIdx];
            visitedSetStatus[*pStarIdx] = NEIGHBOR;

            Idx oldCount = atomicAdd(&d_neighborCount[bid], 1);
            d_neighborIdxs[R*bid + oldCount] = visitedSetIdxs[*pStarIdx];
            d_neighborDists[R*bid + oldCount] = visitedSetDists[*pStarIdx];
        }

        Idx pStar = visitedSetIdxs[*pStarIdx];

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

        for (unsigned ii = warpId; ii < visitedSetCount; ii += warpsPerBlock) {
            if (visitedSetStatus[ii] != INIT) continue;

            Idx p = visitedSetIdxs[ii];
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
                Dist queryDist = visitedSetDists[ii];
                if (partial * alpha <= queryDist) {
                    visitedSetStatus[ii] = PRUNED;
                } else {
                    atomicMin(pStarIdx, ii);
                }
            }
        }

        __syncthreads();
    }
}

template<typename Idx, typename Vec, typename Dist>
__global__ void computeOutNeighborsFusedKernel(uint8_t *d_graph,
                                               Vec *d_queryVecs,

                                               Idx *d_visitedSetCount,
                                               Idx *d_visitedSetIdxs,
                                               Dist *d_visitedSetDists,

                                               Idx *d_neighborCount,
                                               Idx *d_neighborIdxs,
                                               Dist *d_neighborDists,

                                               float alpha,
                                               unsigned batchStart) {

    unsigned tid = threadIdx.x;
    unsigned bid = blockIdx.x;
    unsigned queryID = bid + batchStart;

    __shared__ Idx neighborCount;
    __shared__ Idx neighborIdxs[R];
    __shared__ Dist neighborDists[R];

    __shared__ Idx visitedSetCount;
    __shared__ Idx visitedSetIdxs[MAX_PARENTS_PERQUERY];
    __shared__ Dist visitedSetDists[MAX_PARENTS_PERQUERY];
    __shared__ Idx visitedSetIdxsAux[MAX_PARENTS_PERQUERY];
    __shared__ Dist visitedSetDistsAux[MAX_PARENTS_PERQUERY];

    __shared__ NodeState visitedSetStatus[MAX_PARENTS_PERQUERY];

    __shared__ Idx pStarShared;
    __shared__ Vec pStarVec[D];
    __shared__ Vec queryVec[D];

    if (tid == 0) visitedSetCount = d_visitedSetCount[bid];
    __syncthreads();

    for (int ii = tid; ii < visitedSetCount; ii += blockDim.x) {
        visitedSetIdxs[ii] = d_visitedSetIdxs[bid*MAX_PARENTS_PERQUERY + ii];
        visitedSetDists[ii] = d_visitedSetDists[bid*MAX_PARENTS_PERQUERY + ii];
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

    bitonicSortFused<MAX_PARENTS_PERQUERY, Idx, Dist>(visitedSetCount,
                                           visitedSetIdxs,
                                           visitedSetDists);
    __syncthreads();

    mergeIntoVisitedSetNew<Idx, Dist>(&visitedSetCount,
                         visitedSetIdxs,
                         visitedSetDists,
                         visitedSetIdxsAux,
                         visitedSetDistsAux,
                         neighborCount,
                         neighborIdxs,
                         neighborDists);
    __syncthreads();

    visitedSetPrune<Idx, Vec, Dist>(d_graph,
                    queryID,
                    queryVec,

                    visitedSetCount,
                    visitedSetIdxs,
                    visitedSetDists,
                    visitedSetStatus,

                    d_neighborCount,
                    d_neighborIdxs,
                    d_neighborDists,

                    alpha,
                    &pStarShared,
                    pStarVec);

    __syncthreads();
}

// Sparse reverse index kernels for efficient reverse edge computation

template<typename Idx>
__global__ void countInDegree(uint64_t batchStart, uint64_t batchSize,
                              Idx *d_neighbors, Idx *d_neighborsCount,
                              Idx *d_reverseEdgeCountDense) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= batchSize * R) return;
    Idx u = idx / R;
    int r = idx % R;
    if (r >= d_neighborsCount[u]) return;
    Idx v = d_neighbors[u*R + r];
    atomicAdd(&d_reverseEdgeCountDense[v], 1);
}

template<typename Idx>
__global__ void computeNodeSlots(Idx *d_reverseEdgeCountDense,
                                 Idx *d_reverseEdgeSlots,
                                 Idx *d_reverseEdgeQueries,
                                 unsigned *d_reverseEdgeQueryCount) {
    Idx v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= N) return;
    if (d_reverseEdgeCountDense[v] > 0) {
        int slot = atomicAdd(d_reverseEdgeQueryCount, 1);
        d_reverseEdgeSlots[v] = slot;
        d_reverseEdgeQueries[slot] = v;
    }
}

template<typename Idx, typename Dist>
__global__ void transposeIndex(uint64_t batchStart,
                               uint64_t batchSize,
                               Idx *d_neighbors,
                               Idx *d_neighborsCount,
                               Dist *d_neighborDists,
                               Idx *d_reverseEdgeSlots,
                               Idx *d_reverseEdgeIdxs,
                               Idx *d_reverseEdgeCount,
                               Dist *d_reverseEdgeDists) {

    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize * R) return;
    Idx u = idx / R;
    unsigned r = idx % R;

    if (r >= d_neighborsCount[u]) return;
    Idx v = d_neighbors[u*R + r];
    unsigned slot = d_reverseEdgeSlots[v];

    int old = atomicAdd(&d_reverseEdgeCount[slot], 1);
    if (old < MAX_REVERSE_INDEX_ENTRIES) {
        d_reverseEdgeIdxs[slot*MAX_REVERSE_INDEX_ENTRIES + old] = batchStart + u;
        d_reverseEdgeDists[slot*MAX_REVERSE_INDEX_ENTRIES + old] = d_neighborDists[u*R + r];
    } else {
        atomicSub(&d_reverseEdgeCount[slot], 1);
    }
}

// Explicit template instantiations for common types
template __global__ void computeOutNeighborsFusedKernel<unsigned, float, float>(uint8_t*, float*, unsigned*, unsigned*, float*, unsigned*, unsigned*, float*, float, unsigned);
template __global__ void countInDegree<unsigned>(uint64_t, uint64_t, unsigned*, unsigned*, unsigned*);
template __global__ void computeNodeSlots<unsigned>(unsigned*, unsigned*, unsigned*, unsigned*);
template __global__ void transposeIndex<unsigned, float>(uint64_t, uint64_t, unsigned*, unsigned*, float*, unsigned*, unsigned*, unsigned*, float*);
