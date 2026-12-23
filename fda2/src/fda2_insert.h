#ifndef FDA2_INSERT_H
#define FDA2_INSERT_H

#include <cuda_runtime.h>
#include "fda2_graph.h"
#include "fda2_reverse_csr.h"
#include "../baseline_src/vamana.h"

namespace fda2 {

// ============================================================================
// Pre-allocated buffers reused by every insert batch.
// ============================================================================
struct InsertBuffers {
    GVEC*     h_vectors;          // pinned [maxBatch × D]
    unsigned* h_pointIds;         // pinned [maxBatch]
    GVEC*     d_vectors;          // [maxBatch × D]
    unsigned* d_pointIds;         // [maxBatch] — global slot IDs of new nodes
    unsigned* d_visitedSets;      // [maxBatch × MAX_PARENTS_PERQUERY]
    unsigned* d_visitedCounts;    // [maxBatch]
    unsigned* d_revSrc;           // [maxBatch × R] reverse-edge target (the NN)
    unsigned* d_revDst;           // [maxBatch × R] reverse-edge source (new node)
    unsigned* d_revCount;         // single uint
    unsigned* h_revCount;         // pinned mirror of d_revCount
    unsigned* d_revSrcSorted;     // [maxBatch × R] targets, sorted
    unsigned* d_revDstSorted;     // [maxBatch × R] sources, grouped by target
    unsigned* d_runLen;           // [maxBatch × R] candidates per dirty target (≤ P_EXTRA)
    unsigned* d_runOff;           // [maxBatch × R] first candidate of each dirty target
    void*     d_cubTmp;
    size_t    cubTmpBytes;
    GreedySearchBuffers gsBuffers;
    unsigned  maxBatch;
    bool      allocated;
};

// greedyBatch: batch size the greedy-search buffers must also serve (the query
// batch; the search phase shares them).
void allocateInsertBuffers(InsertBuffers* b, unsigned maxBatch, unsigned greedyBatch);
void freeInsertBuffers(InsertBuffers* b);

// ============================================================================
// Insert a batch of new nodes into the unified graph.
//
// Spec "Insert Kernel":
//   1. Each thread-block searches for R NNs for its new node (greedy search).
//   2. Establish forward edges new → NNs (RobustPrune the visited set to R).
//   3. Group the reverse edges NN → new by NN (sort + run-length encode); each
//      NN gets up to P of them as candidates (batch-local, not per-node scratch).
//   4. If an adjacency list grows beyond R, RobustPrune it back to R.
//
// `h_newIds` are the global slot IDs assigned to the new nodes (must be in
// [g->numPoints_before, capacity)). The caller advances g->numPoints.
//
// `rcsr` (compressed reverse graph mode, --reverse-graph csr) is kept in sync
// with every forward edge the batch adds or removes; nullptr in naive mode.
// ============================================================================
unsigned insertBatch(UnifiedGraph* g,
                     const float*    h_newVectors,   // [batchSize × D]
                     const unsigned* h_newIds,       // [batchSize]
                     unsigned        batchSize,
                     unsigned        searchL,
                     float           alpha,
                     InsertBuffers*  bufs,
                     cudaStream_t    stream,
                     ReverseCsr*     rcsr = nullptr);

} // namespace fda2

#endif // FDA2_INSERT_H
