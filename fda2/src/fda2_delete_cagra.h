#ifndef FDA2_DELETE_CAGRA_H
#define FDA2_DELETE_CAGRA_H

#include <cuda_runtime.h>

#include "fda2_graph.h"

namespace fda2 {

// Workspace for the CAGRA delete path, a port of launch_cuvs_bang_delete_kernel
// (grand_cagra/cuvs_bang_kernel.cu).  As in the reference, the reverse graph is a
// [capacity x R] slot buffer (reverse_graph_col_scale = 1.0) allocated once and
// rebuilt from the forward graph before every delete batch.
struct CagraDeleteBuffers {
    unsigned* d_reverseGraph;              // [capacity * R]  CSR payload (reference: reverse_graph)
    unsigned long long* d_reverseRowPtr;   // [capacity + 1]  64-bit: capacity*R exceeds 2^32 at ~67M nodes
    unsigned* d_reverseCounts;             // [capacity]      in-degree per node
    unsigned* d_pickMisses;                // edges left unchanged (reference prints a warning per edge)

    unsigned capacity;
    bool allocated;
};

void allocateCagraDeleteBuffers(CagraDeleteBuffers* b,
                                unsigned maxBatch,
                                unsigned capacity);
void freeCagraDeleteBuffers(CagraDeleteBuffers* b);

// CAGRA delete: rebuild the reverse graph, mark the batch deleted, then for each
// deleted p replace every edge u->p with p's neighbour in the same column, else
// p's first live neighbour, else u's first live neighbour.
unsigned cagraDeleteBatch(UnifiedGraph* g,
                          const unsigned* h_delIds,
                          unsigned batchSize,
                          CagraDeleteBuffers* bufs,
                          cudaStream_t stream);

} // namespace fda2

#endif // FDA2_DELETE_CAGRA_H
