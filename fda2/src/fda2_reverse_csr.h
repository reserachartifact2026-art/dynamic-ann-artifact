#ifndef FDA2_REVERSE_CSR_H
#define FDA2_REVERSE_CSR_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#include "fda2_graph.h"

// ============================================================================
// Compressed (reduced) reverse graph — the 100M-scale replacement for the naive
// [capacity x R] reverse graph of the CAGRA delete (fda2_delete_cagra.cu).
//
// Port of the ReverseStage in grand_cagra/cuvs_bang_reverse_stage.cu (approach 2,
// "reduced CSR"). IN(r) is the union of
//   * the valid entries of r in a base CSR holding only unique, live,
//     NON-reciprocal in-edges, plus zero or more destination-sorted delta CSRs
//     appended by insert/delete batches, and
//   * the forward neighbours w of r whose own row contains r (reciprocal edges
//     are represented by the forward graph, not duplicated in the CSR).
// The base is built once from the loaded graph and maintained incrementally;
// it is rebuilt (deltas folded in) every kMaxDeltas batches.
//
// Adaptations to fda2 relative to the reference:
//   * degree 64: one 64-bit dirty mask per row; the warp-per-row dedupe/link
//     kernels cover R slots per row (2 per lane) through shared memory;
//   * 64-bit base row pointers (rows * R exceeds 2^32 at ~67M x 64);
//   * an unlinked entry keeps its value with bit 31 set (the reference overwrites
//     it with UINT32_MAX), so sorted rows stay sorted; delta rows and base rows
//     longer than 128 entries are sorted by source and unlinking in them is a
//     binary search (at 100M the linear scan of hub in-lists made the insert-side
//     unlink ~0.6 s per 10K batch); shorter base rows are scanned, so a build
//     needs sort scratch only for the long rows;
//   * an fda2 adjacency is the first deg(u) <= R slots of the graph entry; a
//     slot at or past the degree reads as the reference's invalid id;
//   * the graph grows by insert: buffers are sized by capacity, the base covers
//     all capacity rows (rows added after a build have an empty base range);
//   * the reference's per-row reciprocal bitmask (a construction aid only) is a
//     64-bit "keep" mask set by the count pass, so the fill pass skips the
//     reciprocity scan; it borrows the dirty bits (all zero between batches)
//     instead of a separate capacity x 8 B buffer;
//   * the insert path is fda2's RobustPrune insert (P-scratch kept), not the
//     CAGRA one: the rows the reverse-edge prune will rewrite are copied before
//     the prune; after it, every changed entry goes through the reference's
//     unlink helper and the rest of the pipeline (update out-edges, dedupe,
//     link, delta commit), as reverse_stage_insert does;
//   * RAFT/RMM are replaced by plain CUDA, state is per index (owned by the
//     executor), and all work runs on the caller's stream.
// ============================================================================

namespace fda2 {

// Grow-only device buffer (reference: DevBuf). reserve() drops the old contents.
template <typename T>
struct RcsrBuf {
    T*     p = nullptr;
    size_t n = 0;
    T* reserve(size_t need) {
        if (need > n) {
            if (p) gpuErrchk(cudaFree(p));
            p = nullptr;
            gpuErrchk(cudaMalloc(&p, need * sizeof(T)));
            n = need;
        }
        return p;
    }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
    }
};

struct RcsrDelta {
    RcsrBuf<unsigned> keys;   // destination (sorted)
    RcsrBuf<unsigned> vals;   // source; dead bit (1 << 31) set once unlinked
    unsigned long long numEdges = 0;
};

// Validation against a naive full reverse CSR rebuilt from the forward graph
// (needs that CSR's memory; for testing at small scale). FDA2_RCSR_VALIDATE env:
enum class RcsrValidation : int {
    kDisabled = 0,   // default
    kBatch    = 1,   // rows of each batch: delete ids before marking, inserted ids after commit
    kAllRows  = 2    // every live row after every commit (and before every delete)
};

struct ReverseCsr {
    unsigned capacity = 0;

    // Base CSR.
    unsigned long long* d_baseRowPtr = nullptr;   // [capacity + 1]
    unsigned*           d_baseCounts = nullptr;   // [capacity] count pass, then fill cursors
    RcsrBuf<unsigned>   baseVals;                 // [edges + headroom]
    unsigned long long  baseEdges = 0;
    bool                baseReady = false;

    std::vector<RcsrDelta> deltas;

    // Per-batch dirty state; all zero between batches.
    unsigned long long* d_dirtyBits = nullptr;    // [capacity] bit c = forward slot c pending
    uint8_t*            d_dirtyRows = nullptr;    // [capacity]

    // Per-batch scratch (grow-only).
    RcsrBuf<unsigned long long> counters;
    RcsrBuf<unsigned> tmpRow, tmpCol, tmpVal;     // staged forward-slot writes
    RcsrBuf<unsigned> bufSrc, bufDst;             // candidate in-edges src -> dst
    RcsrBuf<unsigned long long> edgeKeys, edgeKeysSorted;   // (dst << 32 | src)
    RcsrBuf<unsigned long long> numSelected;
    RcsrBuf<uint8_t>  cubTmp;
    RcsrBuf<uint8_t>  views;                      // device RcsrView[numViews]
    int               numViews = 0;

    // Insert: pre-prune adjacency of every row the reverse-edge prune may
    // rewrite, [maxDirty x (1 + R)] = degree then R slots.
    RcsrBuf<unsigned> oldRows;
    RcsrBuf<unsigned> newRows;   // the pruned rows, same layout, while the old ones are restored
    unsigned          maxDirty = 0;

    RcsrValidation validation = RcsrValidation::kDisabled;
    bool           allocated  = false;
};

// Allocates the capacity-sized state and builds the base from g's current
// graph; must run before the first insert or delete batch.
void rcsrInit(ReverseCsr* rc, UnifiedGraph* g, unsigned maxInsertBatch, cudaStream_t stream);
void rcsrFree(ReverseCsr* rc);

// Insert hooks, called by insertBatch in this order on its stream:
//   rcsrInsertBegin   — before the batch mutates the graph (rebuilds the base
//                       once kMaxDeltas deltas have accumulated);
//   rcsrInsertSnapshot— after the dirty list is final, before the prune;
//   rcsrInsertCommit  — after the prune; numRows includes the new rows.
void rcsrInsertBegin(ReverseCsr* rc, UnifiedGraph* g, cudaStream_t stream);
void rcsrInsertSnapshot(ReverseCsr* rc, UnifiedGraph* g, unsigned maxDirty, cudaStream_t stream);
void rcsrInsertCommit(ReverseCsr* rc, UnifiedGraph* g,
                      const unsigned* d_newIds, unsigned batchSize, unsigned numRows,
                      unsigned maxDirty, cudaStream_t stream);

// Delete (reference: reverse_stage_delete): mark the batch deleted, repair every
// edge into it from the reduced CSR, unlink the deleted rows, commit a delta.
// Deleted rows are then emptied (degree 0), as the other fda2 delete paths do.
unsigned rcsrDeleteBatch(UnifiedGraph* g, const unsigned* h_delIds, unsigned batchSize,
                         ReverseCsr* rc, cudaStream_t stream);

// Device bytes held by the reverse graph right now (base + deltas + state).
size_t rcsrDeviceBytes(const ReverseCsr* rc);

} // namespace fda2

#endif // FDA2_REVERSE_CSR_H
