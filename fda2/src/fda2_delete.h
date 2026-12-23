#ifndef FDA2_DELETE_H
#define FDA2_DELETE_H

#include <cuda_runtime.h>

#include "fda2_graph.h"
#include "../baseline_src/vamana.h"

namespace fda2 {

// ============================================================================
// Pre-allocated buffers reused by every delete batch.
// ============================================================================

struct DeleteBuffers {
    unsigned* h_delIds;
    unsigned* d_delIds;

    unsigned* d_visitedSets;
    unsigned* d_visitedCounts;

    GreedySearchBuffers gsBuffers;

    // Section 11.4 exact reverse CSR.
    // The edge array is allocated exactly after pass 1 for each batch.
    unsigned* d_reverseEdges;
    unsigned* d_reverseOffsets;
    unsigned* d_reverseDegrees;
    unsigned* d_reverseCounts;
    unsigned* d_fillOverflow;

    // Current logical node count. Allocation capacity for metadata is stored
    // separately because g->numPoints changes as inserts happen.
    unsigned numNodes;
    unsigned reverseMetaCapacity;

    // Section 11.4 statistics.
    unsigned long long* d_totalMissed;
    unsigned long long* d_totalNin;
    unsigned* d_maxMissed;
    unsigned* d_maxNin;

    unsigned maxBatch;
    bool allocated;
};

void allocateDeleteBuffers(DeleteBuffers* b,
                           unsigned maxBatch,
                           unsigned numNodes);

void freeDeleteBuffers(DeleteBuffers* b);

unsigned deleteBatch(UnifiedGraph* g,
                     const unsigned* h_delIds,
                     unsigned batchSize,
                     unsigned searchL,
                     float alpha,
                     DeleteBuffers* bufs,
                     cudaStream_t stream);

} // namespace fda2

#endif // FDA2_DELETE_H
