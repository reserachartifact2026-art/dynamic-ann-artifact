#ifndef VAMANA_H
#define VAMANA_H

#include <stdint.h>
#include <stdio.h>
#include "timer.h"

#define BF_ENTRIES 399887U   	 // per query, max entries in BF, (prime number)
const unsigned BF_MEMORY = (BF_ENTRIES & 0xFFFFFFFC) + sizeof(unsigned); // 4-byte mem aligned size for actual allocation

typedef enum { INIT, PRUNED, NEIGHBOR } NodeState;

// ============================================================================
// COMPILE-TIME CONSTANTS (must recompile to change D and R)
// ============================================================================
// Vector dimensions - change and recompile for different datasets
#define D 128
// Maximum degree of a vertex
#define R 64
// Worklist size for graph construction
#define L 150
// Maximum L for dynamic search (static array sizing)
#define MAX_L 512

#define MAX_PARENTS_PERQUERY 512  // Must be a power of 2 (bitonicSortFused requires this)
#define MAX_REVERSE_INDEX_ENTRIES 512
#define VISITED_NODES_SIZE 10000

// ============================================================================
// RUNTIME CONFIGURABLE PARAMETERS (no recompile needed)
// ============================================================================
extern unsigned g_numPoints;      // Number of points (auto-detected from file)
extern unsigned g_medoid;         // Starting node for search (typically N/2)
extern unsigned g_numQueries;     // Batch size for construction

// Legacy macros for N
#define GRAPH_N g_numPoints
#define NUM_QUERIES g_numQueries

// Device-side copies of runtime parameters.
// The defining TU (vamana.cu or concurrent_main.cu) sets SINGLE_TU_BUILD
// before including this header so that the extern declarations are skipped
// there (CUDA rejects extern __device__ + __device__ definition in same TU).
// All other separately-compiled TUs get the extern declarations automatically.
#ifndef SINGLE_TU_BUILD
extern __device__ unsigned d_numPoints;
extern __device__ unsigned d_medoid;
#endif

// Macros that resolve to the correct variable in host vs. device code.
// __CUDA_ARCH__ is defined only during device-code compilation passes.
#ifdef __CUDA_ARCH__
#define N d_numPoints
#define MEDOID d_medoid
#else
#define N g_numPoints
#define MEDOID g_medoid
#endif

// ============================================================================
// GRAPH ENTRY SIZES (compile-time constants based on D and R)
// ============================================================================
const size_t graphEntrySize = D*sizeof(float) + sizeof(unsigned) + R*sizeof(unsigned);
const size_t reverseIndexEntrySize = (MAX_REVERSE_INDEX_ENTRIES + 1) * sizeof(unsigned);

// MACRO for graph entry size - works in both host and device code
#define GRAPH_ENTRY_SIZE_BYTES (D*sizeof(float) + sizeof(unsigned) + R*sizeof(unsigned))

// Template-based graph entry size for fused kernels (enables true generic type support)
// Use graphEntrySzT<Idx,Vec> in device code that is templated on Idx and Vec types.
// The GRAPH_ENTRY_SIZE_BYTES macro remains for legacy non-templated kernels.
template<typename Idx, typename Vec>
const size_t graphEntrySzT = D*sizeof(Vec) + sizeof(Idx) + R*sizeof(Idx);

// Vector of a graph node, read in place from its own entry. Every entry already
// stores its coordinates, so construction needs no second full copy of the
// dataset on the GPU: passing d_queryVecs == nullptr to the fused kernels makes
// them read vectors from here instead. That halves the device footprint and is
// what lets large N (>~60M at D=128) fit at all.
template<typename Idx, typename Vec>
__device__ __forceinline__ const Vec* nodeVecPtr(const uint8_t *graph, uint64_t id) {
    return reinterpret_cast<const Vec*>(graph + id * graphEntrySzT<Idx, Vec>);
}

// Bloom Filter
__device__ unsigned bf_hashFn1(unsigned x);
__device__ unsigned bf_hashFn2(unsigned x);
__device__ bool bf_check(bool *bf, unsigned x);
__device__ void bf_set(bool *bf, unsigned x);

void generateRandomGraph(uint8_t *graph, unsigned batchStart, unsigned batchSize);

// Greedy Search
__global__ void filterNeighbors(uint8_t *d_graph,
                                bool *d_hasParent,
                                unsigned *d_parents,
                                bool *d_bloomFilters,
                                unsigned *d_neighbors,
                                unsigned *d_neighborsCount,
                                unsigned *d_visitedSet,
                                unsigned *d_visitedSetCount);

__global__ void computeNeighborDists(uint8_t *d_graph,
                                     unsigned *d_neighbors,
                                     unsigned *d_neighborsCount,
                                     float *d_queryVecs,
                                     float *d_neighborDists);

__global__ void sortNeighborDists(unsigned *d_neighbors,
                                  unsigned *d_neighborsCount,
                                  float *d_neighborsDist,
                                  unsigned *d_neighborsAux,
                                  float *d_neighborsDistAux);

// Binary search helpers — templated for generic numeric types (float, half, double, etc.)
// lowerBound: returns index of first element >= target  (equivalent to std::lower_bound)
// upperBound: returns index of first element >  target  (equivalent to std::upper_bound)
template<typename Dist>
__device__ unsigned lowerBound(Dist *arr, unsigned lo, unsigned hi, Dist target) {
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template<typename Dist>
__device__ unsigned upperBound(Dist *arr, unsigned lo, unsigned hi, Dist target) {
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (arr[mid] <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void mergeIntoWorklist(unsigned *d_worklistCount,
                                  unsigned *d_worklist,
                                  float *d_worklistDist,
                                  unsigned *d_worklistVisited,

                                  unsigned d_neighborsCount,
                                  unsigned *d_neighbors,
                                  float *d_neighborsDist,

                                  bool *d_hasParent,
                                  unsigned *d_parents,
                                  bool *d_nextIter);


// Out Neighbor Computation
// d_pointIds: if non-null, extendedQueryID = d_pointIds[blockIdx.x] (for non-consecutive IDs)
//             if null,     extendedQueryID = batchStart + blockIdx.x (legacy behavior)
__global__ void getNeighbors(uint8_t *d_graph,
                             unsigned batchStart,
                             unsigned *d_pointIds,
                             unsigned *d_neighbors,
                             unsigned *d_neighborsCount);

__global__ void computeVisitedSetDists(uint8_t *d_graph,
                                       unsigned *d_visitedSet,
                                       unsigned *d_visitedSetCount,
                                       float *d_queryVecs,
                                       float *d_visitedSetDists);
  
__global__ void sortVisitedSets(unsigned *d_visitedSet,
                                unsigned *d_visitedSetCount,
                                float *d_visitedSetDists,
                                unsigned *d_visitedSetAux,
                                float *d_visitedSetDistsAux);

__global__ void mergeNeighborsIntoVisitedSet(unsigned *d_visitedSetCount,
                                             unsigned *d_visitedSet,
                                             float *d_visitedSetDists,

                                             unsigned *d_neighborsCount,
                                             unsigned *d_neighbors,
                                             float *d_neighborsDist);


__global__ void pruneOutNeighbors(uint8_t *d_graph,
                                    unsigned batchStart,
                                    unsigned *d_pointIds,
                                    unsigned *d_visitedSet,
                                    unsigned *d_visitedSetCount,
                                    float *d_visitedSetDists,
                                    NodeState *d_visitedSetStatus,

                                    float *d_queryVecs,
                                    uint8_t *d_reverseEdgeIndex,
                                    float alpha,
                                    unsigned iter,
                                    bool *d_nextIter);

void greedySearch(uint8_t *d_graph,
                  float *d_queryVecs,
                  unsigned *d_visitedSets,
                  unsigned *d_visitedSetCount,
                  unsigned batchStart,
                  unsigned batchSize,
                  unsigned searchL,
                  unsigned int *d_deleted = nullptr);

// Version-based greedy search for concurrent safety
void greedySearchVersioned(uint8_t *d_graph,
                           unsigned *d_versions,
                           float *d_queryVecs,
                           unsigned *d_visitedSets,
                           unsigned *d_visitedSetCount,
                           unsigned batchStart,
                           unsigned batchSize,
                           unsigned searchL,
                           unsigned int *d_deleted = nullptr);

// Pre-allocated buffers for greedySearchVersioned to avoid per-query cudaMalloc
struct GreedySearchBuffers {
    bool *d_hasParent;
    unsigned *d_parents;
    bool *d_bloomFilters;
    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborDists;
    unsigned *d_neighborsAux;
    float *d_neighborDistsAux;
    unsigned *d_worklist;
    unsigned *d_worklistCount;
    float *d_worklistDist;
    bool *d_worklistVisited;
    bool *d_nextIter;
    bool *h_nextIter;    // Pinned host memory for async copy
    unsigned batchSize;  // Size these were allocated for
};

// Pre-allocated buffers for computeOutNeighbors to avoid cudaMalloc overhead
struct OutNeighborsBuffers {
    float *d_visitedSetDists;
    unsigned *d_visitedSetAux;
    float *d_visitedSetDistsAux;
    NodeState *d_visitedSetStatus;
    unsigned *d_neighbors;
    unsigned *d_neighborsCount;
    float *d_neighborsDists;
    unsigned *d_neighborsAux;
    float *d_neighborsDistsAux;
    unsigned batchSize;  // Size these were allocated for
};

// Allocate/free pre-allocated buffers (call once at startup per stream)
void allocateGreedySearchBuffers(GreedySearchBuffers* buffers, unsigned batchSize);
void freeGreedySearchBuffers(GreedySearchBuffers* buffers);

// Version using pre-allocated buffers (much faster for repeated queries).
// d_seedPointIds: if non-null, warm-start worklist from each point's graph out-neighbors
//                 instead of MEDOID (pass 2 insert optimization — ~5x fewer iterations).
// checkInterval:  convergence check frequency; lower = fewer wasted iters after convergence
//                 (default 50 for queries, use 20 for warm-started insert pass 2).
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
                                    cudaStream_t stream = 0,
                                    unsigned* d_seedPointIds = nullptr,
                                    int checkInterval = 50,
                                    int maxIterations = -1);


// Fused greedy search for the insert pipeline.
// Single kernel launch (all L iterations inside one kernel) — replaces the
// 5-kernel-per-iteration loop in greedySearchVersionedPrealloc (~535 launches).
// Uses pre-allocated buffers; no version-check (safe for sequential inserts).
void greedySearchFusedForInsert(uint8_t*     d_graph,
                                 float*       d_queryVecs,
                                 unsigned*    d_visitedSets,
                                 unsigned*    d_visitedSetCount,
                                 float*       d_visitedSetDists,
                                 bool*        d_bloomFilters,
                                 unsigned     batchSize,
                                 cudaStream_t stream = 0);

void computeOutNeighbors(uint8_t *d_graph,
                         float *d_queryVecs,
                         unsigned *d_visitedSets,
                         unsigned *d_visitedSetCount,
                         float alpha,
                         uint8_t *d_reverseEdgeIndex,
                         unsigned batchStart,
                         unsigned batchSize,
                         unsigned *d_pointIds = nullptr);

// Allocate/free OutNeighbors buffers
void allocateOutNeighborsBuffers(OutNeighborsBuffers* buffers, unsigned batchSize);
void freeOutNeighborsBuffers(OutNeighborsBuffers* buffers);

// Pre-allocated version (much faster - no cudaMalloc overhead)
// d_pointIds: if non-null, each query i uses graph entry d_pointIds[i] instead of batchStart+i.
//             Pass nullptr to use legacy batchStart+queryID behavior.
void computeOutNeighborsPrealloc(uint8_t *d_graph,
                                  float *d_queryVecs,
                                  unsigned *d_visitedSets,
                                  unsigned *d_visitedSetCount,
                                  float alpha,
                                  uint8_t *d_reverseEdgeIndex,
                                  unsigned batchStart,
                                  unsigned batchSize,
                                  OutNeighborsBuffers* buffers,
                                  cudaStream_t stream = 0,
                                  unsigned *d_pointIds = nullptr);


void computeReverseEdges(uint8_t *d_graph,
                         uint8_t *d_reverseEdgeIndex,
                         float alpha);

__global__ void computeDists(uint8_t *d_graph,
                             unsigned *d_nodes,
                             unsigned *d_nodeCount,
                             float *d_queryVecs,
                             float *d_dists,
                             unsigned rowSize);


__global__ void sortByDistance(unsigned *d_items,
                               unsigned *d_itemCount,
                               float *d_dists,
                               unsigned *d_itemsAux,
                               float *d_distsAux,
                               unsigned rowSize);

// ===== FUSED KERNEL DECLARATIONS (from dev version) =====

// Template-based fused greedy search kernel
template<typename Idx, typename Vec, typename Dist>
__global__ void greedySearchFusedKernel(uint8_t *d_graph,
                                        Vec *d_queryVecs,
                                        bool *d_bloomFilters,
                                        Idx *d_visitedSetCount,
                                        Idx *d_visitedSetIdxs,
                                        Dist *d_visitedSetDists,
                                        uint64_t vecBase = 0);

// Template-based fused out-neighbors computation kernel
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
                                               unsigned batchStart);

// Template-based fused reverse edges computation kernel
template<typename Idx, typename Vec, typename Dist>
__global__ void computeReverseEdgesFusedKernel(uint8_t *d_graph,
                                               Vec *d_queryVecs,
                                               Idx *d_queryIDs,
                                               Idx *d_reverseEdgeCount,
                                               Idx *d_reverseEdgeIdxs,
                                               Dist *d_reverseEdgeDists,
                                               float alpha,
                                               unsigned batchStart);

// Sparse reverse index kernels
template<typename Idx>
__global__ void countInDegree(uint64_t batchStart, uint64_t batchSize,
                              Idx *d_neighbors, Idx *d_neighborsCount,
                              Idx *d_reverseEdgeCountDense);

template<typename Idx>
__global__ void computeNodeSlots(Idx *d_reverseEdgeCountDense,
                                 Idx *d_reverseEdgeSlots,
                                 Idx *d_reverseEdgeQueries,
                                 unsigned *d_reverseEdgeQueryCount);

template<typename Idx, typename Dist>
__global__ void transposeIndex(uint64_t batchStart,
                               uint64_t batchSize,
                               Idx *d_neighbors,
                               Idx *d_neighborsCount,
                               Dist *d_neighborDists,
                               Idx *d_reverseEdgeSlots,
                               Idx *d_reverseEdgeIdxs,
                               Idx *d_reverseEdgeCount,
                               Dist *d_reverseEdgeDists);

// Templated buffer structures for fused operations
template<typename Idx, typename Dist>
struct GreedySearchBuffersFused {
    bool *d_bloomFilters;
    Idx *d_visitedSetIdxs;
    Dist *d_visitedSetDists;
    Idx *d_visitedSetCount;
};

template<typename Idx, typename Dist>
struct OutNeighborsBuffersFused {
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

#define gpuErrchk(ans) {gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort=true) {
    if(code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

#endif // VAMANA_H
