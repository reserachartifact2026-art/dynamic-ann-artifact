#ifndef VAMANA_H
#include "vamana.h"
#endif

// When compiled separately (-rdc=true), declare device vars defined elsewhere.
// SINGLE_TU_BUILD is defined in vamana.cu when these files are #included there.
#ifndef SINGLE_TU_BUILD
extern __device__ unsigned d_numPoints;
extern __device__ unsigned d_medoid;
#endif

#include "dynamic/lockfree_graph.cuh"

__device__ bool contains(unsigned *set, unsigned count, unsigned el) {
    for (int i = 0; i < count; i++) {
        if (set[i] == el) {
            return true;
        }
    }

    return false;
}

// Pick a search seed: prefer MEDOID, but if MEDOID is tombstoned (sliding
// window has removed it), scan forward up to 256 IDs for a live alternative.
// Without this, search seeds from a deleted vertex → its already-deleted
// neighbors → useless first iterations → recall drop on long-running
// sliding-window workloads.
__device__ __forceinline__ unsigned pickLiveSeed(unsigned start, unsigned int *d_deleted) {
    if (d_deleted == nullptr || !d_deleted[start]) return start;
    for (unsigned off = 1; off < 256; off++) {
        unsigned cand = start + off;
        if (cand >= N) cand -= N;
        if (!d_deleted[cand]) return cand;
    }
    return start;
}

__global__ void initializeParents(bool *d_hasParent, unsigned *d_parents,
                                  unsigned int *d_deleted) {
    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    if (tid == 0) {
        d_hasParent[queryID] = true;
        d_parents[queryID] = pickLiveSeed(MEDOID, d_deleted);
    }
}

__global__ void initializeWorklist(uint8_t *d_graph,
                                   float *d_queryVecs,
                                   unsigned *d_worklist,
                                   unsigned *d_worklistCount,
                                   float *d_worklistDist,
                                   bool *d_worklistVisited,
                                   unsigned searchL,
                                   unsigned int *d_deleted) {
    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    unsigned worklistOffset = searchL * queryID;

    float *queryVec = d_queryVecs + D * queryID;
    unsigned seed = pickLiveSeed(MEDOID, d_deleted);
    float *seedVec = (float*)(d_graph + graphEntrySize * seed);

    if (tid == 0) {
        d_worklist[worklistOffset] = seed;
        d_worklistCount[queryID] = 1;
        d_worklistVisited[worklistOffset] = true;

        float dist = 0;
        for (int i = 0; i < D; i++) {
            float diff = queryVec[i] - seedVec[i];
            dist += diff * diff;
        }
        d_worklistDist[worklistOffset] = dist;
    }
}

/**
 * Warm-start: initialize greedy search worklist from a point's existing out-neighbors.
 *
 * Used for the second-pass insert search (pass 2) where each new point already has
 * R first-pass out-neighbors written to the graph by computeOutNeighborsPrealloc.
 * Starting from these cluster-local seeds instead of MEDOID reduces convergence
 * from ~107 iterations to ~20-25 (skips the ~80-hop approach from MEDOID).
 *
 * Protocol (mirrors initializeParents + initializeWorklist):
 *   - Each thread (tid < deg) computes distance to one seed, marks it in BF
 *   - Thread 0 sorts seeds, writes sorted worklist, marks closest as first parent
 *   - MEDOID is added as a fallback seed if not already present
 *
 * Launch: <<<batchSize, R, 0, stream>>>
 */
__global__ void initializeWorklistFromSeeds(
        uint8_t*  d_graph,
        float*    d_queryVecs,
        unsigned* d_pointIds,       // batch point IDs (their out-neighbors = seeds)
        unsigned* d_worklist,
        unsigned* d_worklistCount,
        float*    d_worklistDist,
        bool*     d_worklistVisited,
        bool*     d_hasParent,
        unsigned* d_parents,
        bool*     d_bloomFilters,
        unsigned  searchL)
{
    unsigned queryID = blockIdx.x;
    unsigned tid     = threadIdx.x;  // blockDim.x == R

    unsigned pid    = d_pointIds[queryID];
    uint8_t* entry  = d_graph + (size_t)pid * graphEntrySize;
    unsigned* degPtr    = (unsigned*)(entry + D * sizeof(float));
    unsigned* neighbors = degPtr + 1;
    unsigned  deg = min(*degPtr, (unsigned)R);

    float*  query      = d_queryVecs + (size_t)D * queryID;
    bool*   bloomFilter = d_bloomFilters + (size_t)queryID * BF_MEMORY;
    unsigned worklistOffset = searchL * queryID;

    // Shared: at most R seeds + 1 MEDOID fallback
    __shared__ unsigned sharedIds[R + 1];
    __shared__ float    sharedDists[R + 1];
    __shared__ unsigned sharedCount;

    if (tid == 0) sharedCount = 0;
    __syncthreads();

    // Each thread handles one seed (a first-pass out-neighbor)
    if (tid < deg) {
        unsigned neighbor = neighbors[tid];
        float* vec = (float*)(d_graph + (size_t)neighbor * graphEntrySize);
        float dist = 0.0f;
        for (unsigned i = 0; i < D; i++) {
            float diff = query[i] - vec[i];
            dist += diff * diff;
        }
        bf_set(bloomFilter, neighbor);
        unsigned idx = atomicAdd(&sharedCount, 1);
        sharedIds[idx]  = neighbor;
        sharedDists[idx] = dist;
    }
    __syncthreads();

    if (tid == 0) {
        // Add MEDOID as fallback seed (ensures graph connectivity to whole space)
        if (!bf_check(bloomFilter, MEDOID) && sharedCount < (unsigned)(R + 1)) {
            float* medoidVec = (float*)(d_graph + (size_t)MEDOID * graphEntrySize);
            float dist = 0.0f;
            for (unsigned i = 0; i < D; i++) {
                float diff = query[i] - medoidVec[i];
                dist += diff * diff;
            }
            bf_set(bloomFilter, MEDOID);
            sharedIds[sharedCount]   = MEDOID;
            sharedDists[sharedCount] = dist;
            sharedCount++;
        }

        // Insertion sort (at most R+1 elements)
        for (unsigned i = 1; i < sharedCount; i++) {
            unsigned k_id   = sharedIds[i];
            float    k_dist = sharedDists[i];
            int j = (int)i - 1;
            while (j >= 0 && sharedDists[j] > k_dist) {
                sharedIds[j + 1]   = sharedIds[j];
                sharedDists[j + 1] = sharedDists[j];
                j--;
            }
            sharedIds[j + 1]   = k_id;
            sharedDists[j + 1] = k_dist;
        }

        // Write sorted seeds to worklist (all unvisited = eligible for expansion)
        unsigned count = min(sharedCount, searchL);
        for (unsigned i = 0; i < count; i++) {
            d_worklist[worklistOffset + i]        = sharedIds[i];
            d_worklistDist[worklistOffset + i]    = sharedDists[i];
            d_worklistVisited[worklistOffset + i] = false;
        }
        d_worklistCount[queryID] = count;

        // Select closest seed as first parent; mark it visited in worklist
        if (count > 0) {
            d_worklistVisited[worklistOffset] = true;
            d_hasParent[queryID] = true;
            d_parents[queryID]   = sharedIds[0];
        } else {
            d_hasParent[queryID] = false;
        }
    }
}

/* Adds unvisited neighbours of nodes in d_parents to d_neighbors
 *
 * d_graph           - The graph
 * d_hasParent       - Whether there is a node to be visited (a parent) for a query
 * d_parents         - If the query has a parent, then the index of the parent
 * d_bloomFilters    - The bloom filters for checking if a node has been visited
 * d_neighbors       - Array for putting unvisited neighbors into
 * d_neighborsCount  - No. of unvisited neighbors for each query
 * d_visitedSet      - Array of visited points for each query
 * d_visitedSetCount - No. of visited points for each query
 */
__global__ void filterNeighbors(uint8_t *d_graph,
                                bool *d_hasParent,
                                unsigned *d_parents,
                                bool *d_bloomFilters,
                                unsigned *d_neighbors,
                                unsigned *d_neighborsCount,
                                unsigned *d_visitedSet,
                                unsigned *d_visitedSetCount,
                                unsigned int *d_deleted) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    if (!d_hasParent[queryID]) return;

    bool *bloomFilter = d_bloomFilters + (queryID * BF_MEMORY); // Get the bloom filter for this query
    unsigned parent = d_parents[queryID];                       // Get the parent for this query

    // Get the pointers to the degree and neighbors of the parent
    unsigned *degreePtr = (unsigned*)(d_graph + parent*graphEntrySize + D*sizeof(float));
    unsigned *neighborPtr = degreePtr + 1;

    __syncthreads();

    // Initialize neighbor count to zero, reset hasParent
    if (tid == 0) {
        d_neighborsCount[queryID] = 0;
        d_hasParent[queryID] = false;

        unsigned visitedSetIdx = atomicAdd(&d_visitedSetCount[queryID], 1);
        if (visitedSetIdx < MAX_PARENTS_PERQUERY) {
            d_visitedSet[MAX_PARENTS_PERQUERY*queryID + visitedSetIdx] = parent;
        } else {
            printf("Limit hit for visited set: %d\n", queryID);
            atomicSub(&d_visitedSetCount[queryID], 1);
        }
    }

    __syncthreads();

    // Loop over each neighbor
    unsigned degree = *degreePtr;

    for (unsigned ii = tid; ii < degree; ii += blockDim.x) {
        unsigned neighbor = neighborPtr[ii];

        // NOTE: Removed "neighbor == queryID" check - see filterNeighborsVersioned comment

        // FreshDiskANN: Skip deleted neighbors if deletion filtering is enabled
        if (d_deleted != nullptr && d_deleted[neighbor] != 0)
            continue;

        // Ensure the neighbor has not been visited yet
        if (!bf_check(bloomFilter, neighbor)) {
            bf_set(bloomFilter, neighbor);

            // Add the neighbor to d_neighbors
            unsigned neighborIdx = atomicAdd(&d_neighborsCount[queryID], 1);
            d_neighbors[(R+1)*queryID + neighborIdx] = neighbor;
        }
    }
}

/**
 * Version-based filterNeighbors kernel for concurrent safety
 *
 * Uses version numbers to ensure consistent reads of neighbor lists
 * even when other threads are modifying them concurrently.
 */
__global__ void filterNeighborsVersioned(uint8_t *d_graph,
                                          unsigned *d_versions,
                                          bool *d_hasParent,
                                          unsigned *d_parents,
                                          bool *d_bloomFilters,
                                          unsigned *d_neighbors,
                                          unsigned *d_neighborsCount,
                                          unsigned *d_visitedSet,
                                          unsigned *d_visitedSetCount,
                                          unsigned int *d_deleted) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    if (!d_hasParent[queryID]) return;

    bool *bloomFilter = d_bloomFilters + (queryID * BF_MEMORY);
    unsigned parent = d_parents[queryID];

    // Shared memory for neighbor snapshot
    __shared__ unsigned localNeighbors[R];
    __shared__ unsigned localDegree;

    __syncthreads();

    // Thread 0 takes the snapshot with version check
    if (tid == 0) {
        d_neighborsCount[queryID] = 0;
        d_hasParent[queryID] = false;

        unsigned visitedSetIdx = atomicAdd(&d_visitedSetCount[queryID], 1);
        if (visitedSetIdx < MAX_PARENTS_PERQUERY) {
            d_visitedSet[MAX_PARENTS_PERQUERY*queryID + visitedSetIdx] = parent;
        } else {
            printf("Limit hit for visited set: %d\n", queryID);
            atomicSub(&d_visitedSetCount[queryID], 1);
        }

        // Version-based read with retry
        unsigned retries = 0;
        const unsigned maxRetries = 5;

        while (retries < maxRetries) {
            unsigned v1 = d_versions[parent];
            if (v1 & 1) {
                // Write in progress, small backoff
                retries++;
                continue;
            }
            __threadfence();

            // Read degree and neighbors
            unsigned *degreePtr = (unsigned*)(d_graph + parent*graphEntrySize + D*sizeof(float));
            unsigned *neighborPtr = degreePtr + 1;

            localDegree = *degreePtr;
            unsigned count = min(localDegree, (unsigned)R);

            for (unsigned i = 0; i < count; i++) {
                localNeighbors[i] = neighborPtr[i];
            }

            __threadfence();
            unsigned v2 = d_versions[parent];

            if (v1 == v2) {
                break;  // Consistent read
            }
            retries++;
        }

        // If max retries hit, use last read (bounded staleness)
        if (retries >= maxRetries) {
            unsigned *degreePtr = (unsigned*)(d_graph + parent*graphEntrySize + D*sizeof(float));
            unsigned *neighborPtr = degreePtr + 1;
            localDegree = *degreePtr;
            for (unsigned i = 0; i < min(localDegree, (unsigned)R); i++) {
                localNeighbors[i] = neighborPtr[i];
            }
        }
    }

    __syncthreads();

    // All threads process from the snapshot
    unsigned degree = localDegree;

    for (unsigned ii = tid; ii < degree; ii += blockDim.x) {
        unsigned neighbor = localNeighbors[ii];

        // NOTE: The check "neighbor == queryID" was removed because:
        // - In SEARCH mode: queryID is batch index (0-batchSize), not a node ID
        // - This incorrectly skipped valid neighbors with IDs matching batch indices
        // - In CONSTRUCTION mode: this check should be in the construction kernel, not search

        // Skip deleted neighbors
        if (d_deleted != nullptr && d_deleted[neighbor] != 0)
            continue;

        // Ensure the neighbor has not been visited yet
        if (!bf_check(bloomFilter, neighbor)) {
            bf_set(bloomFilter, neighbor);

            // Add the neighbor to d_neighbors
            unsigned neighborIdx = atomicAdd(&d_neighborsCount[queryID], 1);
            d_neighbors[(R+1)*queryID + neighborIdx] = neighbor;
        }
    }
}


__global__ void mergeIntoWorklist(unsigned *d_worklistCount,
                                  unsigned *d_worklist,
                                  float *d_worklistDist,
                                  bool *d_worklistVisited,

                                  unsigned *d_neighborsCount,
                                  unsigned *d_neighbors,
                                  float *d_neighborsDist,

                                  bool *d_hasParent,
                                  unsigned *d_parents,
                                  bool *d_nextIter,
                                  unsigned searchL) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    unsigned neighborsOffset = queryID * (R + 1);
    unsigned worklistOffset = queryID * searchL;

    unsigned numNeighbors = d_neighborsCount[queryID];
    unsigned worklistSize = d_worklistCount[queryID];
    unsigned newWorklistSize = min(numNeighbors + worklistSize, searchL);

    __shared__ unsigned sortedPositions[R + MAX_L + 1];

    unsigned id;
    float dist;
    bool visited;
    unsigned newPos = searchL;

    if (tid < worklistSize) {
        // First searchL threads find new position for worklist elements
        unsigned before = lowerBound(&d_neighborsDist[neighborsOffset], 0, numNeighbors, d_worklistDist[worklistOffset + tid]);
        id = d_worklist[worklistOffset + tid];
        dist = d_worklistDist[worklistOffset + tid];
        visited = d_worklistVisited[worklistOffset + tid];
        newPos = before + tid;
        sortedPositions[tid] = newPos;
    } else if (tid >= MAX_L && tid < MAX_L + numNeighbors) {
        // Next R + 1 threads find new position for neighbors
        unsigned idx = tid - MAX_L; // Index into the neighbors array
        unsigned before = upperBound(&d_worklistDist[worklistOffset], 0, worklistSize, d_neighborsDist[neighborsOffset + idx]);
        id = d_neighbors[neighborsOffset + idx];
        dist = d_neighborsDist[neighborsOffset + idx];
        visited = false;
        newPos = before + idx;
        sortedPositions[tid] = newPos;
    }
    
    __syncthreads();
    __threadfence_block();

    if (newPos < newWorklistSize) {
        d_worklist[worklistOffset + newPos] = id;
        d_worklistDist[worklistOffset + newPos] = dist;
        d_worklistVisited[worklistOffset + newPos] = visited;
    }

    __syncthreads();
    __threadfence_block();
    
    if (tid == 0) {
        d_worklistCount[queryID] = newWorklistSize;
        
        for (unsigned ii = 0; ii < newWorklistSize; ii++) {
            // Find the closest unvisited node, set it as the parent for the next iteration, and mark it as visited.
            if (!d_worklistVisited[worklistOffset + ii]) {
                *d_nextIter = true; 
                d_hasParent[queryID] = true;
                d_parents[queryID] = d_worklist[worklistOffset + ii];
                d_worklistVisited[worklistOffset + ii] = true;

                break;
            }
        }
    }   
}


// Performs greedy search and returns the visited sets
void greedySearch(uint8_t *d_graph,
                  float *d_queryVecs,
                  unsigned *d_visitedSets,
                  unsigned *d_visitedSetCount,
                  unsigned batchStart,
                  unsigned batchSize,
                  unsigned searchL,
                  unsigned int *d_deleted) {
 
    bool *d_hasParent;
    unsigned *d_parents;
    bool *d_bloomFilters;

    gpuErrchk(cudaMalloc(&d_hasParent, batchSize * sizeof(bool)));
    gpuErrchk(cudaMalloc(&d_parents, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_bloomFilters, batchSize * BF_MEMORY * sizeof(bool)));
    gpuErrchk(cudaMemset(d_bloomFilters, 0, batchSize * BF_MEMORY * sizeof(bool)));

    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborDists;
    unsigned *d_neighborsAux;
    float *d_neighborDistsAux;

    gpuErrchk(cudaMalloc(&d_neighbors, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDists, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_neighborsAux, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDistsAux, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMemset(d_neighbors, 0, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMemset(d_neighborsCount, 0, batchSize * sizeof(unsigned)));
    
    unsigned *d_worklist;
    unsigned *d_worklistCount;
    float *d_worklistDist;
    bool *d_worklistVisited;

    gpuErrchk(cudaMalloc(&d_worklist, batchSize * MAX_L * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_worklistCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_worklistDist, batchSize * MAX_L * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_worklistVisited, batchSize * MAX_L * sizeof(bool)));
    gpuErrchk(cudaMemset(d_worklistCount, 0, batchSize * sizeof(unsigned)));    

    bool nextIter;
    bool *d_nextIter;

    gpuErrchk(cudaMalloc(&d_nextIter, sizeof(bool)));

    initializeParents<<<batchSize, 1>>>(d_hasParent, d_parents, nullptr);
    initializeWorklist<<<batchSize, 1>>>(d_graph,
                                         d_queryVecs,
                                         d_worklist,
                                         d_worklistCount,
                                         d_worklistDist,
                                         d_worklistVisited,
                                         searchL,
                                         nullptr);
    // cudaDeviceSynchronize();

    unsigned *neighbors = (unsigned*)malloc((R+1) * sizeof(unsigned));
    float *neighborsDist = (float*)malloc((R+1) * sizeof(float));
    unsigned *worklist = (unsigned*)malloc(MAX_L * sizeof(unsigned));
    
    int iter = 0;
    do {    
        iter++;
        gpuErrchk(cudaMemset(d_nextIter, false, sizeof(bool)));
        
        filterNeighbors<<<batchSize, R>>>(d_graph,
                                            d_hasParent,
                                            d_parents,
                                            d_bloomFilters,
                                            d_neighbors,
                                            d_neighborsCount,
                                            d_visitedSets,
                                            d_visitedSetCount,
                                            d_deleted);

        // gpuErrchk(cudaDeviceSynchronize());

        computeDists<<<batchSize, R*8>>>(d_graph,
                                           d_neighbors,
                                           d_neighborsCount,
                                           d_queryVecs,
                                           d_neighborDists,
                                           (R+1));
        // gpuErrchk(cudaDeviceSynchronize());

        sortByDistance<<<batchSize, R, R*sizeof(unsigned)>>>(d_neighbors,
                                                                     d_neighborsCount,
                                                                     d_neighborDists,
                                                                     d_neighborsAux,
                                                                     d_neighborDistsAux,
                                                                     R+1);
        // gpuErrchk(cudaDeviceSynchronize());
       
        mergeIntoWorklist<<<batchSize, R+MAX_L>>>(d_worklistCount,
                                                d_worklist,
                                                d_worklistDist,
                                                d_worklistVisited,

                                                d_neighborsCount,
                                                d_neighbors,
                                                d_neighborDists,

                                                d_hasParent,
                                                d_parents,
                                                d_nextIter,
                                                searchL);
        gpuErrchk(cudaMemcpy(&nextIter, d_nextIter, sizeof(bool), cudaMemcpyDeviceToHost));
    }  while (nextIter);
        
    gpuErrchk(cudaFree(d_hasParent));
    gpuErrchk(cudaFree(d_parents));
    gpuErrchk(cudaFree(d_bloomFilters));

    gpuErrchk(cudaFree(d_neighbors));
    gpuErrchk(cudaFree(d_neighborsCount));
    gpuErrchk(cudaFree(d_neighborDists));
    gpuErrchk(cudaFree(d_neighborsAux));
    gpuErrchk(cudaFree(d_neighborDistsAux));

    gpuErrchk(cudaFree(d_worklist));
    gpuErrchk(cudaFree(d_worklistCount));
    gpuErrchk(cudaFree(d_worklistDist));
    gpuErrchk(cudaFree(d_worklistVisited));
    
    gpuErrchk(cudaFree(d_nextIter));

    printf("Greedy search finished in %d iterations.\n", iter);
}

/**
 * Version-based greedy search for concurrent safety
 *
 * Uses version numbers to ensure consistent reads of neighbor lists
 * even when other threads are modifying them concurrently.
 */
void greedySearchVersioned(uint8_t *d_graph,
                           unsigned *d_versions,
                           float *d_queryVecs,
                           unsigned *d_visitedSets,
                           unsigned *d_visitedSetCount,
                           unsigned batchStart,
                           unsigned batchSize,
                           unsigned searchL,
                           unsigned int *d_deleted) {

    bool *d_hasParent;
    unsigned *d_parents;
    bool *d_bloomFilters;

    gpuErrchk(cudaMalloc(&d_hasParent, batchSize * sizeof(bool)));
    gpuErrchk(cudaMalloc(&d_parents, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_bloomFilters, batchSize * BF_MEMORY * sizeof(bool)));
    gpuErrchk(cudaMemset(d_bloomFilters, 0, batchSize * BF_MEMORY * sizeof(bool)));

    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborDists;
    unsigned *d_neighborsAux;
    float *d_neighborDistsAux;

    gpuErrchk(cudaMalloc(&d_neighbors, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborsCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDists, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_neighborsAux, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_neighborDistsAux, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMemset(d_neighbors, 0, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMemset(d_neighborsCount, 0, batchSize * sizeof(unsigned)));

    unsigned *d_worklist;
    unsigned *d_worklistCount;
    float *d_worklistDist;
    bool *d_worklistVisited;

    gpuErrchk(cudaMalloc(&d_worklist, batchSize * MAX_L * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_worklistCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_worklistDist, batchSize * MAX_L * sizeof(float)));
    gpuErrchk(cudaMalloc(&d_worklistVisited, batchSize * MAX_L * sizeof(bool)));
    gpuErrchk(cudaMemset(d_worklistCount, 0, batchSize * sizeof(unsigned)));

    bool nextIter;
    bool *d_nextIter;

    gpuErrchk(cudaMalloc(&d_nextIter, sizeof(bool)));

    initializeParents<<<batchSize, 1>>>(d_hasParent, d_parents, d_deleted);
    initializeWorklist<<<batchSize, 1>>>(d_graph,
                                         d_queryVecs,
                                         d_worklist,
                                         d_worklistCount,
                                         d_worklistDist,
                                         d_worklistVisited,
                                         searchL,
                                         d_deleted);

    int iter = 0;
    do {
        iter++;
        gpuErrchk(cudaMemset(d_nextIter, false, sizeof(bool)));

        // Use versioned filterNeighbors for concurrent safety
        filterNeighborsVersioned<<<batchSize, R>>>(d_graph,
                                                    d_versions,
                                                    d_hasParent,
                                                    d_parents,
                                                    d_bloomFilters,
                                                    d_neighbors,
                                                    d_neighborsCount,
                                                    d_visitedSets,
                                                    d_visitedSetCount,
                                                    d_deleted);

        computeDists<<<batchSize, R*8>>>(d_graph,
                                           d_neighbors,
                                           d_neighborsCount,
                                           d_queryVecs,
                                           d_neighborDists,
                                           (R+1));

        sortByDistance<<<batchSize, R, R*sizeof(unsigned)>>>(d_neighbors,
                                                                     d_neighborsCount,
                                                                     d_neighborDists,
                                                                     d_neighborsAux,
                                                                     d_neighborDistsAux,
                                                                     R+1);

        mergeIntoWorklist<<<batchSize, R+MAX_L>>>(d_worklistCount,
                                                d_worklist,
                                                d_worklistDist,
                                                d_worklistVisited,

                                                d_neighborsCount,
                                                d_neighbors,
                                                d_neighborDists,

                                                d_hasParent,
                                                d_parents,
                                                d_nextIter,
                                                searchL);
        gpuErrchk(cudaMemcpy(&nextIter, d_nextIter, sizeof(bool), cudaMemcpyDeviceToHost));
    }  while (nextIter);

    gpuErrchk(cudaFree(d_hasParent));
    gpuErrchk(cudaFree(d_parents));
    gpuErrchk(cudaFree(d_bloomFilters));

    gpuErrchk(cudaFree(d_neighbors));
    gpuErrchk(cudaFree(d_neighborsCount));
    gpuErrchk(cudaFree(d_neighborDists));
    gpuErrchk(cudaFree(d_neighborsAux));
    gpuErrchk(cudaFree(d_neighborDistsAux));

    gpuErrchk(cudaFree(d_worklist));
    gpuErrchk(cudaFree(d_worklistCount));
    gpuErrchk(cudaFree(d_worklistDist));
    gpuErrchk(cudaFree(d_worklistVisited));

    gpuErrchk(cudaFree(d_nextIter));
}

// Allocate pre-allocated buffers for greedySearchVersioned
void allocateGreedySearchBuffers(GreedySearchBuffers* buffers, unsigned batchSize) {
    buffers->batchSize = batchSize;

    gpuErrchk(cudaMalloc(&buffers->d_hasParent, batchSize * sizeof(bool)));
    gpuErrchk(cudaMalloc(&buffers->d_parents, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_bloomFilters, batchSize * BF_MEMORY * sizeof(bool)));

    gpuErrchk(cudaMalloc(&buffers->d_neighbors, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborDists, batchSize * (R+1) * sizeof(float)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborsAux, batchSize * (R+1) * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_neighborDistsAux, batchSize * (R+1) * sizeof(float)));

    gpuErrchk(cudaMalloc(&buffers->d_worklist, batchSize * MAX_L * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_worklistCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&buffers->d_worklistDist, batchSize * MAX_L * sizeof(float)));
    gpuErrchk(cudaMalloc(&buffers->d_worklistVisited, batchSize * MAX_L * sizeof(bool)));

    gpuErrchk(cudaMalloc(&buffers->d_nextIter, sizeof(bool)));
    gpuErrchk(cudaMallocHost(&buffers->h_nextIter, sizeof(bool)));  // Pinned memory
}

// Free pre-allocated buffers
void freeGreedySearchBuffers(GreedySearchBuffers* buffers) {
    gpuErrchk(cudaFree(buffers->d_hasParent));
    gpuErrchk(cudaFree(buffers->d_parents));
    gpuErrchk(cudaFree(buffers->d_bloomFilters));

    gpuErrchk(cudaFree(buffers->d_neighbors));
    gpuErrchk(cudaFree(buffers->d_neighborsCount));
    gpuErrchk(cudaFree(buffers->d_neighborDists));
    gpuErrchk(cudaFree(buffers->d_neighborsAux));
    gpuErrchk(cudaFree(buffers->d_neighborDistsAux));

    gpuErrchk(cudaFree(buffers->d_worklist));
    gpuErrchk(cudaFree(buffers->d_worklistCount));
    gpuErrchk(cudaFree(buffers->d_worklistDist));
    gpuErrchk(cudaFree(buffers->d_worklistVisited));

    gpuErrchk(cudaFree(buffers->d_nextIter));
    gpuErrchk(cudaFreeHost(buffers->h_nextIter));  // Free pinned memory
}

// Version using pre-allocated buffers (much faster)
void greedySearchVersionedPrealloc(uint8_t *d_graph,
                                    unsigned *d_versions,
                                    float *d_queryVecs,
                                    unsigned *d_visitedSets,
                                    unsigned *d_visitedSetCount,
                                    unsigned batchStart,
                                    unsigned batchSize,
                                    unsigned searchL,
                                    unsigned int *d_deleted,
                                    GreedySearchBuffers* buffers,
                                    cudaStream_t stream,
                                    unsigned* d_seedPointIds,  // Warm-start seeds (nullptr = MEDOID)
                                    int checkInterval,         // Convergence check interval
                                    int maxIterations)         // Hard iteration cap (-1 = run to convergence)
{

    // Reset buffers for this query (async on stream)
    gpuErrchk(cudaMemsetAsync(buffers->d_bloomFilters, 0, batchSize * BF_MEMORY * sizeof(bool), stream));
    gpuErrchk(cudaMemsetAsync(buffers->d_neighbors, 0, batchSize * (R+1) * sizeof(unsigned), stream));
    gpuErrchk(cudaMemsetAsync(buffers->d_neighborsCount, 0, batchSize * sizeof(unsigned), stream));
    gpuErrchk(cudaMemsetAsync(buffers->d_worklistCount, 0, batchSize * sizeof(unsigned), stream));

    if (d_seedPointIds != nullptr) {
        // Warm-start: initialize worklist from each point's existing out-neighbors.
        // Combines initializeParents + initializeWorklist into one kernel.
        initializeWorklistFromSeeds<<<batchSize, R, 0, stream>>>(
                d_graph, d_queryVecs, d_seedPointIds,
                buffers->d_worklist, buffers->d_worklistCount,
                buffers->d_worklistDist, buffers->d_worklistVisited,
                buffers->d_hasParent, buffers->d_parents,
                buffers->d_bloomFilters, searchL);
    } else {
        initializeParents<<<batchSize, 1, 0, stream>>>(buffers->d_hasParent, buffers->d_parents, d_deleted);
        initializeWorklist<<<batchSize, 1, 0, stream>>>(d_graph,
                                             d_queryVecs,
                                             buffers->d_worklist,
                                             buffers->d_worklistCount,
                                             buffers->d_worklistDist,
                                             buffers->d_worklistVisited,
                                             searchL,
                                             d_deleted);
    }

    // Use pinned memory for truly async copy
    bool* h_nextIter = buffers->h_nextIter;
    *h_nextIter = true;

    int iter = 0;

    while (*h_nextIter && iter < searchL * 2) {  // Upper bound to prevent infinite loops
        // Run multiple iterations before checking termination
        for (int i = 0; i < checkInterval && iter < searchL * 2; i++) {
            // Hard iteration cap: stop early without waiting for convergence.
            // The caller will sync the stream before using d_visitedSets.
            if (maxIterations > 0 && iter >= maxIterations) return;
            iter++;
            gpuErrchk(cudaMemsetAsync(buffers->d_nextIter, false, sizeof(bool), stream));

            filterNeighborsVersioned<<<batchSize, R, 0, stream>>>(d_graph,
                                                        d_versions,
                                                        buffers->d_hasParent,
                                                        buffers->d_parents,
                                                        buffers->d_bloomFilters,
                                                        buffers->d_neighbors,
                                                        buffers->d_neighborsCount,
                                                        d_visitedSets,
                                                        d_visitedSetCount,
                                                        d_deleted);

            computeDists<<<batchSize, R*8, 0, stream>>>(d_graph,
                                               buffers->d_neighbors,
                                               buffers->d_neighborsCount,
                                               d_queryVecs,
                                               buffers->d_neighborDists,
                                               (R+1));

            sortByDistance<<<batchSize, R, R*sizeof(unsigned), stream>>>(buffers->d_neighbors,
                                                                         buffers->d_neighborsCount,
                                                                         buffers->d_neighborDists,
                                                                         buffers->d_neighborsAux,
                                                                         buffers->d_neighborDistsAux,
                                                                         R+1);

            mergeIntoWorklist<<<batchSize, R+MAX_L, 0, stream>>>(buffers->d_worklistCount,
                                                    buffers->d_worklist,
                                                    buffers->d_worklistDist,
                                                    buffers->d_worklistVisited,

                                                    buffers->d_neighborsCount,
                                                    buffers->d_neighbors,
                                                    buffers->d_neighborDists,

                                                    buffers->d_hasParent,
                                                    buffers->d_parents,
                                                    buffers->d_nextIter,
                                                    searchL);
        }

        // Check termination condition (only once per CHECK_INTERVAL iterations)
        gpuErrchk(cudaMemcpyAsync(h_nextIter, buffers->d_nextIter, sizeof(bool), cudaMemcpyDeviceToHost, stream));
        gpuErrchk(cudaStreamSynchronize(stream));
    }

    // printf("Greedy search finished in %d iterations.\n", iter);
}

// ===== FUSED KERNEL IMPLEMENTATIONS (from dev version) =====
// These templated kernels provide optimized fused operations for batch graph construction

template<typename Idx, typename Vec, typename Dist>
__device__ void filterNeighborsNew(uint8_t *d_graph,
                                   Idx parent,
                                   bool *bloomFilter,
                                   Idx *neighborCount,
                                   Idx *neighborIdxs) {

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    Idx *degreePtr = (Idx*)(d_graph + parent*graphEntrySzT<Idx, Vec> + D*sizeof(Vec));
    Idx *neighborPtr = degreePtr + 1;
    unsigned degree = *degreePtr;

    for (unsigned ii = tid; ii < degree; ii += blockDim.x) {
        Idx neighbor = neighborPtr[ii];

        // NOTE: Removed "neighbor == queryID" check
        // queryID is batch index (0 to batchSize-1), NOT node ID
        // Checking neighbor == queryID incorrectly skips valid neighbors

        // Ensure the neighbor has not been visited yet
        if (!bf_check(bloomFilter, neighbor)) {
            bf_set(bloomFilter, neighbor);

            // Add the neighbor to d_neighbors
            Idx oldCount = atomicAdd(neighborCount, 1ULL);
            if (oldCount > R) printf("Uh oh! %d %d %d\n", parent, degree, oldCount);
            neighborIdxs[oldCount] = neighbor;
        }
    }
}

template<typename Idx, typename Vec, typename Dist>
__device__ void computeDistsNew(uint8_t *d_graph,
                                Vec *queryVec,
                                Idx neighborCount,
                                Idx *neighborIdxs,
                                Dist *neighborDists) {
    unsigned tid = threadIdx.x;

    for (unsigned i = tid; i < neighborCount; i += blockDim.x) {
        neighborDists[i] = 0;
    }

    __syncthreads();

    unsigned warp = tid >> 5;          // warp index
    unsigned lane = tid & 31;          // lane in warp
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

    __syncthreads();
}

// ===== COMMON FUSED HELPER FUNCTIONS (guarded to prevent duplicate definitions) =====
#ifndef FUSED_HELPERS_DEFINED
#define FUSED_HELPERS_DEFINED

__device__ constexpr int log2_floor(unsigned x) {
    return x <= 1 ? 0 : 1 + log2_floor(x >> 1);
}

template<int Size, typename Idx, typename Dist>
__device__ __forceinline__ void bitonicSortFused(unsigned length,
                                                 Idx* shm_idx,
                                                 Dist* shm_dist) {
    unsigned tid = threadIdx.x;
    unsigned blockSize = blockDim.x;

    // Pad remaining elements with MAX values (Up to 64)
    for (unsigned i = length + tid; i < Size; i += blockSize) {
        shm_dist[i] = 3.402823466e+38f;
        shm_idx[i] = 0xFFFFFFFF;
    }
    __syncthreads();

    unsigned num_stages = log2_floor(Size);

    // 6 stages for 64 elements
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

template<typename Idx, typename Vec, typename Dist>
__device__ void mergeIntoWorklistNew(Idx *worklistCount,
                                     Idx *worklistIdxs,
                                     Dist *worklistDists,
                                     bool *worklistVisited,

                                     Idx *worklistIdxsAux,
                                     Dist *worklistDistsAux,
                                     bool *worklistVisitedAux,

                                     Idx neighborsCount,
                                     Idx *neighborIdxs,
                                     Dist *neighborDists,

                                     bool *hasParent,
                                     Idx *parent,
                                     Dist *parentDist) {
    unsigned tid = threadIdx.x;

    Idx worklistSize = *worklistCount;
    Idx numNeighbors = neighborsCount;

    Idx newWorklistSize = min(numNeighbors + worklistSize, (unsigned int)L);

    for (int ii = tid; ii < L + R; ii += blockDim.x) {
        if (ii < worklistSize) {
            // First L threads find new position for worklist elements
            unsigned before = lowerBound(&neighborDists[0], 0, numNeighbors, worklistDists[ii]);
            unsigned newPos = before + ii;
            if (newPos < newWorklistSize) {
                worklistIdxsAux[newPos] =  worklistIdxs[ii];
                worklistDistsAux[newPos] =  worklistDists[ii];
                worklistVisitedAux[newPos] =  worklistVisited[ii];
            }
        } else if (ii >= L && ii < L + numNeighbors) {
            // Next R threads find new position for neighbors
            unsigned idx = ii - L; // Index into the neighbors array
            unsigned before = upperBound(&worklistDists[0], 0, worklistSize, neighborDists[idx]);
            unsigned newPos = before + idx;
            if (newPos < newWorklistSize) {
                worklistIdxsAux[newPos] =  neighborIdxs[idx];
                worklistDistsAux[newPos] =  neighborDists[idx];
                worklistVisitedAux[newPos] =  false;
            }
        }
    }

    __syncthreads();

    for (int ii = tid; ii < newWorklistSize; ii += blockDim.x) {
        worklistIdxs[ii] = worklistIdxsAux[ii];
        worklistDists[ii] = worklistDistsAux[ii];
        worklistVisited[ii] = worklistVisitedAux[ii];
    }

    __syncthreads();

    if (tid == 0) {
        *worklistCount = newWorklistSize;
        *hasParent = false;

        for (unsigned ii = 0; ii < newWorklistSize; ii++) {
            // Find the closest unvisited node, set it as the parent
            // for the next iteration, and mark it as visited.
            if (!worklistVisited[ii]) {
                worklistVisited[ii] = true;
                *hasParent = true;
                *parent = worklistIdxs[ii];
                *parentDist = worklistDists[ii];
                break;
            }
        }
    }
}

template<typename Idx, typename Vec, typename Dist>
__global__ void greedySearchFusedKernel(uint8_t *d_graph,
                                        Vec *d_queryVecs,
                                        bool *d_bloomFilters,
                                        Idx *d_visitedSetCount,
                                        Idx *d_visitedSetIdxs,
                                        Dist *d_visitedSetDists,
                                        uint64_t vecBase) {

    __shared__ bool hasParent;
    __shared__ Idx parent;
    __shared__ Dist parentDist;
    __shared__ Vec queryVec[D];

    __shared__ Idx neighborCount;
    __shared__ Idx neighborIdxs[R];
    __shared__ Dist neighborDists[R];

    __shared__ Idx worklistCount;
    __shared__ Idx worklistIdxs[L];
    __shared__ Dist worklistDists[L];
    __shared__ bool worklistVisited[L];

    __shared__ Idx worklistIdxsAux[L];
    __shared__ Dist worklistDistsAux[L];
    __shared__ bool worklistVisitedAux[L];

    unsigned queryID = blockIdx.x;
    unsigned tid = threadIdx.x;

    bool *bloomFilter = (d_bloomFilters + queryID*BF_MEMORY);

    // d_queryVecs == nullptr: the query is graph node (vecBase + queryID) and its
    // coordinates are read in place from the graph entry (no duplicate array).
    const Vec *qsrc = d_queryVecs ? (d_queryVecs + (size_t)D * queryID)
                                  : nodeVecPtr<Idx, Vec>(d_graph, vecBase + queryID);
    for (int ii = tid; ii < D; ii += blockDim.x) {
        queryVec[ii] = qsrc[ii];
    }

    __syncthreads();

    if (tid == 0) {
        hasParent = true;

        neighborCount = 0;

        // Compute distance to medoid
        Dist dist = 0;
        Vec *medoidVec = (Vec*)(d_graph + MEDOID*graphEntrySzT<Idx, Vec>);
        for (int i = 0; i < D; i++) {
            Dist diff = Dist(queryVec[i]) - Dist(medoidVec[i]);
            dist += diff * diff;
        }

        parent = MEDOID;
        parentDist = dist;

        worklistCount = 1;
        worklistIdxs[0] = MEDOID;
        worklistDists[0] = dist;
        worklistVisited[0] = true;

        d_visitedSetCount[queryID] = 0;
    }


    __syncthreads();

    int iter = 0;
    while (hasParent) {

        __syncthreads();

        if (tid == 0) {
            // Add parent to visited set
            Idx oldCount = d_visitedSetCount[queryID];
            if (oldCount < MAX_PARENTS_PERQUERY) {
                d_visitedSetCount[queryID]++;
                d_visitedSetIdxs[MAX_PARENTS_PERQUERY*queryID + oldCount] = parent;
                d_visitedSetDists[MAX_PARENTS_PERQUERY*queryID + oldCount] = parentDist;
            } else {
                printf("Limit hit for visited set: %d\n", queryID);
            }

            hasParent = false;
            neighborCount = 0;
        }

        __syncthreads();


        filterNeighborsNew<Idx, Vec, Dist>(d_graph,
                           parent,
                           bloomFilter,
                           &neighborCount,
                           neighborIdxs);

        __syncthreads();
        computeDistsNew<Idx, Vec, Dist>(d_graph,
                        queryVec,
                        neighborCount,
                        neighborIdxs,
                        neighborDists);
        __syncthreads();

        if (!neighborCount) continue;

        bitonicSortFused<R, Idx, Dist>(neighborCount,
                            neighborIdxs,
                            neighborDists);

        __syncthreads();


        mergeIntoWorklistNew<Idx, Vec, Dist>(&worklistCount,
                             worklistIdxs,
                             worklistDists,
                             worklistVisited,

                             worklistIdxsAux,
                             worklistDistsAux,
                             worklistVisitedAux,

                             neighborCount,
                             neighborIdxs,
                             neighborDists,

                             &hasParent,
                             &parent,
                             &parentDist);

        __syncthreads();

        iter++;
    }
}

// Wrapper function for fused greedy search
template<typename Idx, typename Vec, typename Dist>
void greedySearchFused(uint8_t *d_graph,
                       Vec *d_queryVecs,
                       Idx *d_visitedSets,
                       Idx *d_visitedSetCount,
                       uint64_t batchStart,
                       uint64_t batchSize) {
    // Allocate bloom filters
    bool *d_bloomFilters;
    gpuErrchk(cudaMalloc(&d_bloomFilters, batchSize * BF_MEMORY * sizeof(bool)));
    gpuErrchk(cudaMemset(d_bloomFilters, 0, batchSize * BF_MEMORY * sizeof(bool)));

    // Allocate visited set distance buffer
    Dist *d_visitedSetDists;
    gpuErrchk(cudaMalloc(&d_visitedSetDists, batchSize * MAX_PARENTS_PERQUERY * sizeof(Dist)));

    Vec *queryVecs = &d_queryVecs[D * batchStart];

    greedySearchFusedKernel<Idx, Vec, Dist><<<batchSize, 64>>>(
        d_graph, queryVecs, d_bloomFilters,
        d_visitedSetCount, d_visitedSets, d_visitedSetDists);
    cudaDeviceSynchronize();

    gpuErrchk(cudaFree(d_bloomFilters));
    gpuErrchk(cudaFree(d_visitedSetDists));
}

// Explicit template instantiations for common types
template void greedySearchFused<unsigned, float, float>(uint8_t*, float*, unsigned*, unsigned*, uint64_t, uint64_t);

// ============================================================================
// expandVisitedSetKernel
//
// The fused kernel records only EXPANDED parents in the visited set (~107
// entries for L=150).  greedySearchVersionedPrealloc calls
// mergeNeighborsIntoVisitedSet every iteration, which adds ALL neighbors
// of each expanded node and keeps the closest MAX_PARENTS_PERQUERY=600.
//
// Without expansion, RobustPrune sees only ~107 candidates and selects
// poorer neighbors for inserted points → recall drops ~7%.
//
// This kernel fills the visited set to MAX_PARENTS_PERQUERY by appending
// all R=64 neighbors of the FINAL parents (closest to the inserted point),
// processing parents in REVERSE order and COOPERATIVELY (all 64 threads on
// one parent at a time) to achieve DEPTH-FIRST coverage:
//
//   Parent 106 (closest) → all 64 neighbors added first   (slots 107-170)
//   Parent 105           → all 64 neighbors               (slots 171-234)
//   ...
//   Parent ~99           → partial neighbors fill last slots
//
// This mirrors the versioned search's sorted-merge, which also concentrates
// on the closest ~9 parents' full neighborhoods.
//
// The PREVIOUS approach (thread-strided, each thread owns its parents) was
// ROUND-ROBIN: j=0 adds one neighbor from EACH of 64 parents simultaneously,
// j=1 adds another from each, etc.  After ~8 rounds, all 493 slots fill with
// only the FIRST 8 neighbors of 64 different parents — shallow coverage.
// The COOPERATIVE approach here gives DEEP coverage: all 64 neighbors of the
// 7 final parents, which is exactly what versioned search produces.
//
// Note: distances are NOT computed here; computeOutNeighborsPrealloc already
// recomputes all visited-set distances via computeDists before RobustPrune.
//
// Called immediately after greedySearchFusedKernel on the same stream.
// One block per query, 64 threads per block (matches fused kernel config).
// ============================================================================
__global__ static void expandVisitedSetKernel(
    uint8_t  *d_graph,
    unsigned *d_visitedSetCount,   // [batchSize]  in/out
    unsigned *d_visitedSetIdxs     // [batchSize × MAX_PARENTS_PERQUERY]  in/out
) {
    unsigned queryID = blockIdx.x;
    unsigned tid     = threadIdx.x;

    __shared__ unsigned parentCount;
    __shared__ int      nextParentIdx;  // shared loop counter — all threads advance together
    __shared__ bool     full;           // true when all expansion slots are exhausted

    if (tid == 0) {
        parentCount   = d_visitedSetCount[queryID];
        nextParentIdx = (int)parentCount - 1;  // start from final (closest) parent
        full          = false;
    }
    __syncthreads();

    unsigned *visitedSet = d_visitedSetIdxs + (size_t)queryID * MAX_PARENTS_PERQUERY;
    unsigned *count      = d_visitedSetCount + queryID;

    // Cooperative depth-first expansion:
    //   ALL 64 threads work on the SAME parent index each iteration.
    //   Thread i handles neighbor j=i of the current parent.
    //   With degree ≤ R = blockDim.x = 64, the inner loop runs AT MOST ONCE
    //   per thread per parent — no partial-completion divergence.
    //
    // Result: parent 106's full 64-neighbor set is added before parent 105's,
    // giving the same depth-first candidate pool as the versioned search.
    while (!full && nextParentIdx >= 0) {
        int parentIdx = nextParentIdx;   // all threads read the same shared value

        unsigned  parentId = visitedSet[parentIdx];
        uint8_t  *entry    = d_graph + (uint64_t)parentId * GRAPH_ENTRY_SIZE_BYTES;
        unsigned  degree   = *(unsigned *)(entry + D * sizeof(float));
        unsigned *nbrs     = (unsigned *)(entry + D * sizeof(float) + sizeof(unsigned));

        // Each thread handles neighbor j=tid (≤ 1 iteration since degree ≤ blockDim.x)
        for (unsigned j = tid; j < degree; j += blockDim.x) {
            if (full) break;
            unsigned slot = atomicAdd(count, 1u);
            if (slot >= MAX_PARENTS_PERQUERY) {
                atomicSub(count, 1u);
                full = true;   // all threads will see this on the next iteration
                break;
            }
            visitedSet[slot] = nbrs[j];
        }

        __syncthreads();   // ensure all threads finish this parent before advancing

        if (tid == 0) nextParentIdx--;   // advance to next parent
        __syncthreads();   // broadcast new nextParentIdx
    }
}

// ============================================================================
// greedySearchFusedForInsert
//
// Drop-in replacement for greedySearchVersionedPrealloc in the insert pipeline.
// Uses pre-allocated buffers (no cudaMalloc/cudaFree) and a SINGLE kernel
// launch (all L iterations run inside greedySearchFusedKernel) instead of the
// 5-kernel-per-iteration loop in the versioned path (~535 launches for L=107).
//
// No version-check: safe for the direct-batch insert pipeline where inserts
// are processed sequentially and no concurrent reader/writer exists.
//
// NOTE: expandVisitedSetKernel is called after the fused kernel to fill the
// visited set to MAX_PARENTS_PERQUERY candidates for RobustPrune.  The fused
// kernel alone produces only ~107 parents (one per greedy step); the versioned
// search produces ~600 via mergeNeighborsIntoVisitedSet.  Without expansion,
// recall drops ~7%.  The expansion kernel is COOPERATIVE + DEPTH-FIRST: all 64
// threads work on one parent at a time (adding all R=64 of its neighbors before
// moving to the next parent in reverse order), replicating the versioned
// search's deep coverage of the final ~9 parents' full neighborhoods.
// ============================================================================
void greedySearchFusedForInsert(uint8_t*     d_graph,
                                 float*       d_queryVecs,    // [batchSize × D]
                                 unsigned*    d_visitedSets,  // output: node indices
                                 unsigned*    d_visitedSetCount, // output: sizes
                                 float*       d_visitedSetDists, // scratch: distances
                                 bool*        d_bloomFilters, // scratch: BF per query
                                 unsigned     batchSize,
                                 cudaStream_t stream) {
    // Reset bloom filters (must be zero before fused kernel reads them)
    gpuErrchk(cudaMemsetAsync(d_bloomFilters, 0,
                               (size_t)batchSize * BF_MEMORY * sizeof(bool), stream));
    // Reset visited counts (fused kernel uses atomicAdd to populate)
    gpuErrchk(cudaMemsetAsync(d_visitedSetCount, 0,
                               (size_t)batchSize * sizeof(unsigned), stream));

    // Single kernel launch: all L iterations run inside this kernel.
    // 64 threads/block — matches the fused kernel's internal loop stride.
    greedySearchFusedKernel<unsigned, float, float><<<batchSize, 64, 0, stream>>>(
        d_graph, d_queryVecs, d_bloomFilters,
        d_visitedSetCount, d_visitedSets, d_visitedSetDists);

    // Expand visited set: cooperatively add all neighbors of the final parents
    // (depth-first, reverse order) so RobustPrune receives ~MAX_PARENTS_PERQUERY
    // candidates instead of ~107.  Distances are recomputed by
    // computeOutNeighborsPrealloc → no distance work needed here.
    expandVisitedSetKernel<<<batchSize, 64, 0, stream>>>(
        d_graph, d_visitedSetCount, d_visitedSets);
}
