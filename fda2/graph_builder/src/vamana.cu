// Must be defined before ANY #include so that vamana.h skips the
// extern __device__ declarations (CUDA forbids extern + definition in same TU).
#define SINGLE_TU_BUILD

#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// CRITICAL: Include CUB BEFORE vamana.h to avoid macro N conflicts
#include <cub/cub.cuh>

#ifndef VAMANA_H
#include "vamana.h"
#endif

// ============================================================================
// GLOBAL RUNTIME VARIABLES (defined here, declared extern in vamana.h)
// ============================================================================
unsigned g_numPoints = 0;       // Set at runtime based on dataset
unsigned g_medoid = 0;          // Set at runtime (typically N/2)
unsigned g_numQueries = 10000;  // Default batch size for construction

// Device-side copies — must match host values. Synced via cudaMemcpyToSymbol.
__device__ unsigned d_numPoints = 0;
__device__ unsigned d_medoid = 0;

// Include .cu files directly for fused kernel template instantiation
#include "util.cu"
#include "greedySearch.cu"
#include "outNeighbors.cu"
#include "reverseEdge.cu"
#include "bloomFilter.cu"

// ===== OPTIMIZED FUSED BUFFER STRUCTURES =====

template<typename Idx, typename Dist>
struct GreedySearchBuffersFast {
    bool *d_bloomFilters;
    Idx *d_visitedSetIdxs;
    Dist *d_visitedSetDists;
    Idx *d_visitedSetCount;
};

template<typename Idx, typename Dist>
struct OutNeighborsBuffersFast {
    Idx *d_visitedSets;
    Idx *d_visitedSetCount;
    Dist *d_visitedSetDists;
    Idx *d_visitedSetAux;
    Dist *d_visitedSetDistsAux;
    NodeState *d_visitedSetStatus;
    Idx *d_neighbors;
    Idx *d_neighborsCount;
    Dist *d_neighborsDists;
    Idx *d_neighborsAux;
    Dist *d_neighborsDistsAux;
};

template<typename Idx, typename Dist>
void allocateGreedySearchBuffersFast(GreedySearchBuffersFast<Idx, Dist> *bufs, uint64_t batchSize) {
    gpuErrchk(cudaMalloc(&bufs->d_bloomFilters, batchSize * BF_MEMORY * sizeof(bool)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetIdxs, batchSize * MAX_PARENTS_PERQUERY * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetDists, batchSize * MAX_PARENTS_PERQUERY * sizeof(Dist)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetCount, batchSize * sizeof(Idx)));
}

template<typename Idx, typename Dist>
void freeGreedySearchBuffersFast(GreedySearchBuffersFast<Idx, Dist> *bufs) {
    gpuErrchk(cudaFree(bufs->d_bloomFilters));
    gpuErrchk(cudaFree(bufs->d_visitedSetIdxs));
    gpuErrchk(cudaFree(bufs->d_visitedSetDists));
    gpuErrchk(cudaFree(bufs->d_visitedSetCount));
}

template<typename Idx, typename Dist>
void allocateOutNeighborsBuffersFast(OutNeighborsBuffersFast<Idx, Dist> *bufs, uint64_t batchSize) {
    gpuErrchk(cudaMalloc(&bufs->d_visitedSets, batchSize * MAX_PARENTS_PERQUERY * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetCount, batchSize * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetDists, batchSize * MAX_PARENTS_PERQUERY * sizeof(Dist)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetDistsAux, batchSize * MAX_PARENTS_PERQUERY * sizeof(Dist)));
    gpuErrchk(cudaMalloc(&bufs->d_visitedSetStatus, batchSize * MAX_PARENTS_PERQUERY * sizeof(NodeState)));
    gpuErrchk(cudaMalloc(&bufs->d_neighbors, batchSize * (R+1) * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_neighborsCount, batchSize * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_neighborsDists, batchSize * (R+1) * sizeof(Dist)));
    gpuErrchk(cudaMalloc(&bufs->d_neighborsAux, batchSize * (R+1) * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&bufs->d_neighborsDistsAux, batchSize * (R+1) * sizeof(Dist)));
}

template<typename Idx, typename Dist>
void freeOutNeighborsBuffersFast(OutNeighborsBuffersFast<Idx, Dist> *bufs) {
    gpuErrchk(cudaFree(bufs->d_visitedSets));
    gpuErrchk(cudaFree(bufs->d_visitedSetCount));
    gpuErrchk(cudaFree(bufs->d_visitedSetDists));
    gpuErrchk(cudaFree(bufs->d_visitedSetAux));
    gpuErrchk(cudaFree(bufs->d_visitedSetDistsAux));
    gpuErrchk(cudaFree(bufs->d_visitedSetStatus));
    gpuErrchk(cudaFree(bufs->d_neighbors));
    gpuErrchk(cudaFree(bufs->d_neighborsCount));
    gpuErrchk(cudaFree(bufs->d_neighborsDists));
    gpuErrchk(cudaFree(bufs->d_neighborsAux));
    gpuErrchk(cudaFree(bufs->d_neighborsDistsAux));
}

// ===== OPTIMIZED FUSED VAMANA INNER (uses fused kernels with pre-allocated buffers) =====

template<typename Idx, typename Vec, typename Dist>
void vamanaInnerFused(uint8_t *d_graph,
                      Vec *d_queryVecs,
                      float alpha,
                      GreedySearchBuffersFast<Idx, Dist> *gs_bufs,
                      OutNeighborsBuffersFast<Idx, Dist> *on_bufs,
                      uint64_t batchStart,
                      uint64_t batchSize) {

    Idx h_reverseEdgeQueryCount;
    Idx *d_reverseEdgeQueries;
    Idx *d_reverseEdgeIdxs;
    Idx *d_reverseEdgeCount;
    Dist *d_reverseEdgeDists;

    CPUTimer cputimer;

    // Reset bloom filters and visited set counts
    gpuErrchk(cudaMemset(gs_bufs->d_bloomFilters, 0, batchSize * BF_MEMORY * sizeof(bool)));
    gpuErrchk(cudaMemset(on_bufs->d_visitedSetCount, 0, batchSize * sizeof(Idx)));

    cputimer.Start();
    // Use fused greedy search kernel. nullptr => read each query vector in place
    // from graph node (batchStart + blockIdx.x); no duplicate vector array on GPU.
    greedySearchFusedKernel<Idx, Vec, Dist><<<batchSize, 64>>>(
        d_graph, (Vec*)nullptr, gs_bufs->d_bloomFilters,
        on_bufs->d_visitedSetCount, on_bufs->d_visitedSets, on_bufs->d_visitedSetDists,
        batchStart);
    gpuErrchk(cudaGetLastError());  // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize());  // Check for kernel execution errors
    cputimer.Stop();
    printf("greedySearch (fused): %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    // Compute out-neighbors using fused kernel
    // NOTE: This kernel uses queryID = bid + batchStart internally, so pass full d_queryVecs (not offset)
    gpuErrchk(cudaMemset(on_bufs->d_neighborsCount, 0, batchSize * sizeof(Idx)));
    computeOutNeighborsFusedKernel<Idx, Vec, Dist><<<batchSize, 128>>>(
        d_graph, (Vec*)nullptr,  // nullptr: vectors read in place from graph entries
        on_bufs->d_visitedSetCount, on_bufs->d_visitedSets, on_bufs->d_visitedSetDists,
        on_bufs->d_neighborsCount, on_bufs->d_neighbors, on_bufs->d_neighborsDists,
        alpha, batchStart);
    gpuErrchk(cudaGetLastError());  // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize());  // Check for kernel execution errors
    cputimer.Stop();
    printf("computeOutNeighbors (fused): %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    // Build sparse reverse index using the sparse index kernels
    Idx *d_reverseEdgeCountDense;
    Idx *d_reverseEdgeSlots;
    unsigned *d_reverseEdgeQueryCountDevice;

    gpuErrchk(cudaMalloc(&d_reverseEdgeCountDense, N * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeSlots, N * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeQueryCountDevice, sizeof(unsigned)));
    gpuErrchk(cudaMemset(d_reverseEdgeCountDense, 0, N * sizeof(Idx)));
    gpuErrchk(cudaMemset(d_reverseEdgeQueryCountDevice, 0, sizeof(unsigned)));

    // Count in-degrees
    countInDegree<Idx><<<(batchSize * R + 255) / 256, 256>>>(
        batchStart, batchSize,
        on_bufs->d_neighbors, on_bufs->d_neighborsCount,
        d_reverseEdgeCountDense);
    cudaDeviceSynchronize();

    // Compute node slots and query list
    gpuErrchk(cudaMalloc(&d_reverseEdgeQueries, N * sizeof(Idx)));
    computeNodeSlots<Idx><<<(N + 255) / 256, 256>>>(
        d_reverseEdgeCountDense, d_reverseEdgeSlots,
        d_reverseEdgeQueries, d_reverseEdgeQueryCountDevice);
    cudaDeviceSynchronize();

    gpuErrchk(cudaMemcpy(&h_reverseEdgeQueryCount, d_reverseEdgeQueryCountDevice,
                         sizeof(unsigned), cudaMemcpyDeviceToHost));

    // Allocate sparse reverse edge buffers
    gpuErrchk(cudaMalloc(&d_reverseEdgeIdxs, h_reverseEdgeQueryCount * MAX_REVERSE_INDEX_ENTRIES * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeCount, h_reverseEdgeQueryCount * sizeof(Idx)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeDists, h_reverseEdgeQueryCount * MAX_REVERSE_INDEX_ENTRIES * sizeof(Dist)));
    gpuErrchk(cudaMemset(d_reverseEdgeCount, 0, h_reverseEdgeQueryCount * sizeof(Idx)));

    // Transpose index
    transposeIndex<Idx, Dist><<<(batchSize * R + 255) / 256, 256>>>(
        batchStart, batchSize,
        on_bufs->d_neighbors, on_bufs->d_neighborsCount, on_bufs->d_neighborsDists,
        d_reverseEdgeSlots, d_reverseEdgeIdxs, d_reverseEdgeCount, d_reverseEdgeDists);
    cudaDeviceSynchronize();

    gpuErrchk(cudaFree(d_reverseEdgeCountDense));
    gpuErrchk(cudaFree(d_reverseEdgeSlots));
    gpuErrchk(cudaFree(d_reverseEdgeQueryCountDevice));
    cputimer.Stop();
    printf("sparse reverse index: %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    // Compute reverse edges using fused kernel
    // NOTE: Pass 0 as batchStart because d_reverseEdgeQueries is indexed from 0 (local to this batch)
    // The queryID is looked up from d_reverseEdgeQueries which contains absolute graph indices
    computeReverseEdgesFusedKernel<Idx, Vec, Dist><<<h_reverseEdgeQueryCount, 128>>>(
        d_graph, (Vec*)nullptr, d_reverseEdgeQueries,
        d_reverseEdgeCount, d_reverseEdgeIdxs, d_reverseEdgeDists,
        alpha, 0);  // batchStart = 0 for sparse query list
    cudaDeviceSynchronize();
    cputimer.Stop();
    printf("computeReverseEdges (fused): %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    gpuErrchk(cudaFree(d_reverseEdgeQueries));
    gpuErrchk(cudaFree(d_reverseEdgeIdxs));
    gpuErrchk(cudaFree(d_reverseEdgeDists));
    gpuErrchk(cudaFree(d_reverseEdgeCount));
    cputimer.Stop();
    printf("vamanaInner frees: %f sec\n", cputimer.Elapsed());
}

// ===== OPTIMIZED FUSED VAMANA OUTER =====

template<typename Idx, typename Vec, typename Dist>
void vamanaOuterFused(uint8_t *graph, Vec *h_queryVecs, float alpha) {
    uint64_t maxBatchSize = 10000;  // Batch size limited by bloom filter memory (~4GB per 10K queries)

    // Pre-allocate buffers ONCE (critical for performance)
    GreedySearchBuffersFast<Idx, Dist> gs_bufs;
    OutNeighborsBuffersFast<Idx, Dist> on_bufs;
    allocateGreedySearchBuffersFast(&gs_bufs, maxBatchSize);
    allocateOutNeighborsBuffersFast(&on_bufs, maxBatchSize);

    uint8_t *d_graph;
    gpuErrchk(cudaMalloc(&d_graph, (size_t)N * graphEntrySize * sizeof(uint8_t)));
    gpuErrchk(cudaMemcpy(d_graph, graph, (size_t)N * graphEntrySize * sizeof(uint8_t), cudaMemcpyHostToDevice));

    // No d_queryVecs: each entry of d_graph already holds its own coordinates, so a
    // second N*D array on the device is pure duplication. Dropping it cuts the
    // footprint from N*(graphEntrySize + D*sizeof(Vec)) to N*graphEntrySize, which
    // raises the buildable N on an 80 GB card from ~60M to ~95M at D=128/float.
    (void)h_queryVecs;

    // Exponential batch growth for optimal performance
    unsigned long long batchSize = max(NUM_QUERIES, 1);
    for (unsigned long long batchStart = 0; batchStart < N; batchStart += batchSize, batchSize *= 2) {
        if (batchSize > maxBatchSize) batchSize = maxBatchSize;
        if (batchStart + batchSize > N) batchSize = N - batchStart;
        printf("Starting iteration: %llu to %llu.\n", batchStart, batchStart + batchSize - 1);

        vamanaInnerFused<Idx, Vec, Dist>(d_graph, (Vec*)nullptr, alpha, &gs_bufs, &on_bufs, batchStart, batchSize);
    }

    // Copy graph back to CPU
    gpuErrchk(cudaMemcpy(graph, d_graph, (size_t)N * graphEntrySize * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    cudaFree(d_graph);
    freeGreedySearchBuffersFast(&gs_bufs);
    freeOutNeighborsBuffersFast(&on_bufs);
}

// ===== LEGACY NON-FUSED VERSION (kept for compatibility with dynamic/ folder) =====

void vamanaInner(uint8_t *d_graph,
                 float *d_queryVecs,
                 float alpha,
                 unsigned batchStart,
                 unsigned batchSize) {

    unsigned *d_visitedSets;
    unsigned *d_visitedSetCount;
    uint8_t *d_reverseEdgeIndex;

    CPUTimer cputimer;

    cputimer.Start();
    gpuErrchk(cudaMalloc(&d_visitedSets, batchSize * MAX_PARENTS_PERQUERY * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_visitedSetCount, batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&d_reverseEdgeIndex, N * reverseIndexEntrySize * sizeof(uint8_t)));
    gpuErrchk(cudaMemset(d_visitedSetCount, 0, batchSize * sizeof(unsigned)));
    cputimer.Stop();
    printf("vamanaInner mallocs: %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    greedySearch(d_graph,
                 d_queryVecs,
                 d_visitedSets,
                 d_visitedSetCount,
                 batchStart,
                 batchSize,
                 L); // searchL = L (default)
    cputimer.Stop();
    printf("greedySearch: %f sec\n", cputimer.Elapsed());

    cputimer.Start();

    computeOutNeighbors(d_graph,
                        d_queryVecs,
                        d_visitedSets,
                        d_visitedSetCount,
                        alpha,
                        d_reverseEdgeIndex,
                        batchStart,
                        batchSize);
    cputimer.Stop();
    printf("computeOutNeighbors: %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    computeReverseEdges(d_graph,
                        d_reverseEdgeIndex,
                        alpha);
    cputimer.Stop();
    printf("computeReverseEdges: %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    gpuErrchk(cudaFree(d_visitedSets));
    gpuErrchk(cudaFree(d_visitedSetCount));
    gpuErrchk(cudaFree(d_reverseEdgeIndex));
    cputimer.Stop();
    printf("vamanaInner frees: %f sec\n", cputimer.Elapsed());
}

void vamanaOuter(uint8_t *graph, float alpha) {
    int batchSize = 10000;

    uint8_t *d_graph;
    float *queryVecs;
    float *d_queryVecs;

    gpuErrchk(cudaMalloc(&d_graph, (size_t)N * graphEntrySize * sizeof(uint8_t)));
    gpuErrchk(cudaMalloc(&d_queryVecs, batchSize * D * sizeof(float)));
    queryVecs = (float*)malloc(batchSize * D * sizeof(float));
    gpuErrchk(cudaMemcpy(d_graph, graph, (size_t)N * graphEntrySize * sizeof(uint8_t), cudaMemcpyHostToDevice));


    for (int batchStart = 0; batchStart < N; batchStart += batchSize) {
        if (batchStart + batchSize > N) batchSize = N - batchStart;
        printf("Starting iteration: %d to %d.\n", batchStart, batchStart + batchSize - 1);

        // Load query vectors
        for (int i = 0; i < batchSize; i++) {
            float *queryVec = (float*)(graph + (batchStart + i)*graphEntrySize);
            for (int j = 0; j < D; j++) {
                queryVecs[i*D + j] = queryVec[j];
            }
        }
        // Copy query vectors to GPU
        gpuErrchk(cudaMemcpy(d_queryVecs, queryVecs, batchSize * D * sizeof(float), cudaMemcpyHostToDevice));
        vamanaInner(d_graph, d_queryVecs, alpha, batchStart, batchSize);
    }

    // Copy graph back onto CPU
    gpuErrchk(cudaMemcpy(graph, d_graph, (size_t)N * graphEntrySize * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    cudaFree(d_graph);
    cudaFree(d_queryVecs);
}


// ===== HELPER FUNCTIONS FOR AUTO-DETECTION =====

static size_t getFileSize(const char* filename) {
    struct stat st;
    if (stat(filename, &st) != 0) return 0;
    return st.st_size;
}

static unsigned detectDimsFromFvecs(const char* fvecsFilePath) {
    FILE* file = fopen(fvecsFilePath, "rb");
    if (!file) return 0;
    unsigned dims = 0;
    if (fread(&dims, sizeof(unsigned), 1, file) != 1) dims = 0;
    fclose(file);
    return dims;
}

static unsigned detectNumPointsFromFvecs(const char* fvecsFilePath, unsigned dims) {
    size_t fileSize = getFileSize(fvecsFilePath);
    if (fileSize == 0 || dims == 0) return 0;
    unsigned vecSize = sizeof(unsigned) + dims * sizeof(float);
    return fileSize / vecSize;
}

// ===== OPTIMIZED DRIVER FUNCTION (uses fused kernels) =====

template<typename Idx, typename Vec, typename Dist>
void driverFnFused(char *graphFilePath, char *basePointsPath, char *outFilePath, Dist alpha) {
    CPUTimer cputimer;
    cputimer.Start();

    // Auto-detect number of points from the base file.
    // The binary format written by vecs_to_binary.py has a 2×uint32 header: [N][D].
    // Reading the first 4 bytes gives N directly (1,000,000 for SIFT1M).
    // Fall back to fvecs detection if the file doesn't look like the binary format.
    unsigned detectedPoints = 0;
    {
        FILE *tmp = fopen(basePointsPath, "rb");
        if (tmp) {
            unsigned hdr[2] = {0, 0};
            if (fread(hdr, sizeof(unsigned), 2, tmp) == 2 && hdr[1] == D) {
                // Binary format: hdr[0]=N, hdr[1]=D (sanity-check D matches compile-time D)
                detectedPoints = hdr[0];
            }
            fclose(tmp);
        }
        if (detectedPoints == 0) {
            // Fall back: assume fvecs format (each vector prefixed by 4-byte dim)
            detectedPoints = detectNumPointsFromFvecs(basePointsPath, D);
        }
    }
    if (detectedPoints > 0) {
        g_numPoints = detectedPoints;
        g_medoid = g_numPoints / 2;
        // Sync runtime values to device so kernels can read them via d_numPoints / d_medoid
        gpuErrchk(cudaMemcpyToSymbol(d_numPoints, &g_numPoints, sizeof(unsigned)));
        gpuErrchk(cudaMemcpyToSymbol(d_medoid, &g_medoid, sizeof(unsigned)));
    }

    printf("\n=== Configuration ===\n");
    printf("N (points):    %u\n", g_numPoints);
    printf("D (dims):      %u (compile-time)\n", D);
    printf("R (degree):    %u (compile-time)\n", R);
    printf("Alpha:         %.2f\n", alpha);
    printf("MEDOID:        %u\n", g_medoid);
    printf("Entry size:    %u bytes\n", graphEntrySize);
    printf("Graph size:    %.2f MB\n\n", (double)g_numPoints * graphEntrySize / (1024*1024));

    uint8_t *graph = (uint8_t*)malloc((size_t)g_numPoints * graphEntrySize);
    if (!graph) {
        printf("Could not allocate memory for graph.\n");
        return;
    }
    memset(graph, 0, (size_t)g_numPoints * graphEntrySize);

    // Read initial graph entries (if file exists and has content)
    FILE *graphFile = fopen(graphFilePath, "rb");
    if (graphFile) {
        size_t graphFileSize = getFileSize(graphFilePath);
        unsigned graphEntries = graphFileSize / graphEntrySize;
        g_numQueries = (graphEntries > 0) ? graphEntries : g_numPoints / 10;
        size_t n = fread(graph, graphEntrySize, g_numQueries, graphFile);
        fclose(graphFile);
        printf("Read %zu initial graph entries\n", n);
    } else {
        g_numQueries = g_numPoints / 10;  // Default: 10% batch
        printf("No initial graph file, using batch size %u\n", g_numQueries);
    }

    // Read ALL basepoints
    Vec *basePoints = (Vec*)malloc((size_t)g_numPoints * D * sizeof(Vec));
    FILE *basePointsFile = fopen(basePointsPath, "rb");
    if (!basePointsFile) {
        printf("Could not open basepoints file.\n");
        free(graph);
        return;
    }
    fseek(basePointsFile, 8, SEEK_CUR); // Skip header
    size_t n2 = fread(basePoints, D * sizeof(Vec), g_numPoints, basePointsFile);
    fclose(basePointsFile);
    printf("Read %zu basepoints\n", n2);

    cputimer.Stop();
    printf("Reading data: %f sec\n", cputimer.Elapsed());

    cputimer.Start();

    // Copy coordinates to ALL graph entries.
    // The random-graph file may have zero-filled coordinate fields (as produced by the
    // run_1m.sh Python generator), so we ALWAYS overwrite with the real base vectors.
    // When g_numQueries == g_numPoints the original loop [g_numQueries, N) was empty,
    // leaving all coordinates at zero → zero distances → crash in GPU kernel.
    for (unsigned i = 0; i < g_numPoints; i++) {
        Vec *queryVec = (Vec*)(graph + (size_t)i * graphEntrySize);
        for (unsigned j = 0; j < D; j++) {
            queryVec[j] = basePoints[(size_t)i * D + j];
        }
    }

    cputimer.Stop();
    printf("Copying vectors: %f sec\n", cputimer.Elapsed());

    // Coordinates now live in the graph entries, so the separate basePoints array is
    // dead weight: free it before construction to halve peak host RAM (25.6 GB at
    // N=50M, D=128) instead of holding it for a device copy we no longer make.
    free(basePoints);
    basePoints = nullptr;

    cputimer.Start();
    // Use fused path (sparse reverse index — scales to N=50M+).
    // vamanaOuter (dense reverse index) requires N*reverseIndexEntrySize bytes on GPU
    // which overflows for N > ~5M and is outright OOM for N=50M (102 GB).
    vamanaOuterFused<unsigned, float, float>(graph, (float*)nullptr, alpha);
    cputimer.Stop();
    printf("Vamana: %f sec\n", cputimer.Elapsed());

    cputimer.Start();

    FILE *outFile = fopen(outFilePath, "wb");
    if (!outFile) {
        printf("Could not open output file.\n");
        free(graph);
        free(basePoints);
        return;
    }

    fwrite(graph, graphEntrySize, g_numPoints, outFile);

    cputimer.Stop();
    printf("Writing graph: %f sec\n", cputimer.Elapsed());
    fclose(outFile);

    printf("\n=== Graph Construction Complete ===\n");
    printf("Output: %s\n", outFilePath);
    printf("Points: %u, Dims: %u, Degree: %u\n", g_numPoints, D, R);

    free(graph);
    if (basePoints) free(basePoints);
}

// ===== LEGACY DRIVER FUNCTION (kept for compatibility) =====

void driverFn(char *graphFilePath, char *basePointsPath, char *outFilePath) {

    CPUTimer cputimer;
    cputimer.Start();

    uint8_t *graph = (uint8_t*)malloc((size_t)N * graphEntrySize);
    if (!graph) {
        printf("Could not allocate memory for graph.\n");
        return;
    }
    memset(graph, 0, (size_t)N * graphEntrySize); // Zero out the graph

    // Read graph from file
    FILE *graphFile = fopen(graphFilePath, "rb");
    if (!graphFile) {
        printf("Could not open graph file.\n");
        return;
    }
    fread(graph, graphEntrySize, NUM_QUERIES, graphFile);
    fclose(graphFile);

    // Read basepoints
    unsigned numBasePoints = N - NUM_QUERIES;
    float *basePoints = (float*)malloc(numBasePoints * D * sizeof(float));
    FILE *basePointsFile = fopen(basePointsPath, "rb");
    if (!basePointsFile) {
        printf("Could not open basepoints file.\n");
        return;
    }
    fseek(basePointsFile, 8, SEEK_CUR); // SKip first 8 bytes
    fread(basePoints, D * sizeof(float), numBasePoints, basePointsFile);
    fclose(basePointsFile);

    cputimer.Stop();
    printf("Reading graph and basepoints: %f sec\n", cputimer.Elapsed());

    cputimer.Start();

    // Copy coordinates to graph
    for (int i = NUM_QUERIES; i < N; i++) {
        float *queryVec = (float*)(graph + i*graphEntrySize);
        for (int j = 0; j < D; j++) {
            queryVec[j] = basePoints[i*D + j];
        }
    }

    cputimer.Stop();
    printf("Copying query vectors: %f sec\n", cputimer.Elapsed());

    cputimer.Start();
    vamanaOuter(graph, 1.2);
    cputimer.Stop();
    printf("Vamana: %f sec\n", cputimer.Elapsed());

    cputimer.Start();

    FILE *outFile = fopen(outFilePath, "wb");
    if (!outFile) {
        printf("Could not open output file.\n");
        return;
    }

    fwrite(graph, graphEntrySize, N, outFile);

    cputimer.Stop();
    printf("Writing graph to file: %f sec\n", cputimer.Elapsed());
    fclose(outFile);
}

void printUsage(const char* prog) {
    printf("Usage: %s <init_graph> <basepoints.fvecs> <output> [--alpha VALUE]\n\n", prog);
    printf("Build a Vamana graph. Number of points auto-detected from fvecs file.\n\n");
    printf("Compile-time settings (change in vamana.h and recompile):\n");
    printf("  D = %u (vector dimensions)\n", D);
    printf("  R = %u (max out-degree)\n\n", R);
    printf("Options:\n");
    printf("  --alpha <value>   Pruning parameter (default: 1.2)\n\n");
    printf("Examples:\n");
    printf("  %s init.bin sift1m.fvecs graph.out\n", prog);
    printf("  %s init.bin sift1m.fvecs graph.out --alpha 1.5\n", prog);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printUsage(argv[0]);
        return 1;
    }

    // Default values
    float alpha = 1.2f;

    // Parse optional arguments
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) {
            alpha = atof(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        }
    }

    printf("\n╔════════════════════════════════════════════╗\n");
    printf("║   Vamana Graph Construction (Fused)       ║\n");
    printf("╚════════════════════════════════════════════╝\n");

    // Use OPTIMIZED fused version
    driverFnFused<unsigned, float, float>(argv[1], argv[2], argv[3], alpha);
    return 0;
}
