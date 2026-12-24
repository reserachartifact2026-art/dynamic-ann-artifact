// CUB must come before vamana.h (pulled in via fda2_graph.h): vamana.h #defines N, D and R.
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>   // CUDA 11-13 (cub::TransformInputIterator was removed in CUDA 13)

#include "fda2_reverse_csr.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Port of grand_cagra/cuvs_bang_reverse_stage.cu (see fda2_reverse_csr.h for the
// list of adaptations). Kernel names map to the reference as
//   countBaseKernel/fillBaseKernel        reverse_stage_{count,fill}_base_csr_kernel
//   rcsrUnlinkInEdge                      reverse_stage_unlink_in_edge
//   updateOutEdgesKernel                  reverse_stage_update_out_edges_kernel
//   dedupeDirtyRowsKernel                 reverse_stage_dedupe_dirty_rows_kernel
//   linkInEdgesKernel                     reverse_stage_link_in_edges_kernel
//   filterEdgesKernel                     reverse_stage_filter_edges_kernel
//   deleteRepairKernel                    reverse_stage_delete_repair_kernel
//   unlinkDeletedRowsKernel               reverse_stage_unlink_deleted_rows_kernel
//   validateInNodesKernel                 reverse_stage_validate_in_nodes_kernel
// insertUnlinkKernel takes the place of reverse_stage_insert_edges_kernel: fda2
// keeps its RobustPrune insert, and every entry the reverse-edge prune changes
// goes through the same unlink helper (see rcsrInsertCommit).

static_assert(R <= 64, "reverse CSR dirty masks hold one 64-bit word per row");

namespace fda2 {

namespace {

constexpr unsigned kRcsrInvalid = 0xFFFFFFFFu;
// An unlinked CSR entry keeps its value with this bit set (ids stay below 2^31,
// checked in rcsrInit, so a dead entry is always >= rows), so a sorted row stays
// sorted. Delta rows and base rows longer than kSortedRowMin are sorted by source
// and unlinking in them is a binary search: a linear scan of hub in-lists
// dominated the insert at 100M. Shorter base rows are scanned; leaving them
// unsorted means the build needs sort scratch for the long rows only.
constexpr unsigned kDeadBit = 0x80000000u;
constexpr unsigned long long kSortedRowMin = 128;
constexpr size_t   kMaxDeltas   = 32;
constexpr unsigned kFullWarp    = 0xFFFFFFFFu;
constexpr unsigned kSlotsPerLane = (R + 31) / 32;
constexpr unsigned long long kAllSlots = (R >= 64) ? ~0ull : ((1ull << (R % 64)) - 1ull);
enum Counter : int { kTmpCount = 0, kBufCount, kOverflow, kUnresolved, kKept, kNumCounters };

struct RcsrView {
    const unsigned long long* rowPtr;   // null for delta CSRs, which are sorted by key instead
    const unsigned* keys;
    unsigned* vals;
    unsigned long long numEdges;
};

struct RcsrCtx {
    uint8_t* graph;
    unsigned rows;                      // ids >= rows are invalid
    const unsigned* deleted;
    unsigned long long* dirtyBits;
    uint8_t* dirtyRows;
    const RcsrView* views;
    int numViews;
    unsigned* tmpRow;
    unsigned* tmpCol;
    unsigned* tmpVal;
    unsigned long long tmpCap;
    unsigned* bufSrc;
    unsigned* bufDst;
    unsigned long long bufCap;
    unsigned long long* counters;
};

// ---------------------------------------------------------------------------
// fda2 adjacency access: slot c of row u is valid iff c < deg(u).
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned* rowDegPtr(uint8_t* graph, unsigned u) {
    return reinterpret_cast<unsigned*>(graph + (size_t)u * graphEntrySize + D * sizeof(GVEC));
}

__device__ __forceinline__ const unsigned* rowNbrs(const uint8_t* graph, unsigned u, unsigned* deg) {
    const unsigned* p = reinterpret_cast<const unsigned*>(graph + (size_t)u * graphEntrySize + D * sizeof(GVEC));
    *deg = p[0] > (unsigned)R ? (unsigned)R : p[0];
    return p + 1;
}

__device__ __forceinline__ unsigned rowSlot(const uint8_t* graph, unsigned u, unsigned c) {
    unsigned deg;
    const unsigned* nbr = rowNbrs(graph, u, &deg);
    return c < deg ? nbr[c] : kRcsrInvalid;
}

__device__ __forceinline__ bool rowContains(const uint8_t* graph, unsigned u, unsigned value) {
    unsigned deg;
    const unsigned* nbr = rowNbrs(graph, u, &deg);
    for (unsigned c = 0; c < deg; ++c) {
        if (nbr[c] == value) return true;
    }
    return false;
}

__device__ __forceinline__ bool isDeleted(const unsigned* deleted, unsigned u) {
    return deleted && deleted[u] == 1u;
}

// ---------------------------------------------------------------------------
// Base CSR build.
// ---------------------------------------------------------------------------
// The count pass marks every slot it keeps (live, unique, non-reciprocal) in a
// per-row 64-bit mask, so the fill pass skips the reciprocity scan of the
// destination's row (reference: bitmask_csr). The mask borrows the dirty bits,
// which are all zero between batches; buildBase clears them again.
__global__ void countBaseKernel(const uint8_t* graph, unsigned rows, const unsigned* deleted,
                                unsigned* counts, unsigned long long* keepMask) {
    for (unsigned src = blockIdx.x; src < rows; src += gridDim.x) {
        if (isDeleted(deleted, src)) continue;
        unsigned deg;
        const unsigned* nbr = rowNbrs(graph, src, &deg);
        for (unsigned col = threadIdx.x; col < deg; col += blockDim.x) {
            const unsigned dst = nbr[col];
            if (dst >= rows || isDeleted(deleted, dst)) continue;
            if (rowContains(graph, dst, src)) continue;            // reciprocal: kept in the forward graph
            bool seen = false;
            for (unsigned prev = 0; prev < col; ++prev) {
                if (nbr[prev] == dst) { seen = true; break; }
            }
            if (seen) continue;
            atomicAdd(counts + dst, 1u);
            atomicOr(keepMask + src, 1ull << col);
        }
    }
}

__global__ void fillBaseKernel(const uint8_t* graph, unsigned rows, const unsigned long long* keepMask,
                               const unsigned long long* rowPtr, unsigned* cursors, unsigned* vals) {
    for (unsigned src = blockIdx.x; src < rows; src += gridDim.x) {
        const unsigned long long keep = keepMask[src];
        if (!keep) continue;
        unsigned deg;
        const unsigned* nbr = rowNbrs(graph, src, &deg);
        for (unsigned col = threadIdx.x; col < deg; col += blockDim.x) {
            if (!((keep >> col) & 1ull)) continue;
            const unsigned dst = nbr[col];
            vals[rowPtr[dst] + atomicAdd(cursors + dst, 1u)] = src;
        }
    }
}

// Long base rows (> kSortedRowMin entries) are gathered into a compact buffer,
// segment-sorted there and scattered back.
__global__ void collectLongRowsKernel(const unsigned long long* rowPtr, unsigned rows,
                                      unsigned* longRows, unsigned long long* longLens, unsigned* numLong) {
    for (unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
        const unsigned long long len = rowPtr[r + 1] - rowPtr[r];
        if (len <= kSortedRowMin) continue;
        const unsigned i = atomicAdd(numLong, 1u);
        longRows[i] = r;
        longLens[i] = len;
    }
}

template <bool kGather>
__global__ void moveLongRowsKernel(unsigned* vals, const unsigned long long* rowPtr, const unsigned* longRows,
                                   const unsigned long long* compactOff, unsigned numLong, unsigned* compact) {
    for (unsigned i = blockIdx.x; i < numLong; i += gridDim.x) {
        const unsigned long long begin = rowPtr[longRows[i]];
        const unsigned long long len = compactOff[i + 1] - compactOff[i];
        for (unsigned long long j = threadIdx.x; j < len; j += blockDim.x) {
            if (kGather) compact[compactOff[i] + j] = vals[begin + j];
            else         vals[begin + j] = compact[compactOff[i] + j];
        }
    }
}

// Naive full reverse CSR (every live edge), the validation baseline.
__global__ void countFullKernel(const uint8_t* graph, unsigned rows, const unsigned* deleted,
                                unsigned* counts) {
    for (unsigned src = blockIdx.x; src < rows; src += gridDim.x) {
        if (isDeleted(deleted, src)) continue;
        unsigned deg;
        const unsigned* nbr = rowNbrs(graph, src, &deg);
        for (unsigned col = threadIdx.x; col < deg; col += blockDim.x) {
            const unsigned dst = nbr[col];
            if (dst < rows && !isDeleted(deleted, dst)) atomicAdd(counts + dst, 1u);
        }
    }
}

__global__ void fillFullKernel(const uint8_t* graph, unsigned rows, const unsigned* deleted,
                               const unsigned long long* rowPtr, unsigned* cursors, unsigned* vals) {
    for (unsigned src = blockIdx.x; src < rows; src += gridDim.x) {
        if (isDeleted(deleted, src)) continue;
        unsigned deg;
        const unsigned* nbr = rowNbrs(graph, src, &deg);
        for (unsigned col = threadIdx.x; col < deg; col += blockDim.x) {
            const unsigned dst = nbr[col];
            if (dst < rows && !isDeleted(deleted, dst))
                vals[rowPtr[dst] + atomicAdd(cursors + dst, 1u)] = src;
        }
    }
}

// ---------------------------------------------------------------------------
// Views and edge staging.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void csrRange(const RcsrView& view, unsigned row,
                                         unsigned long long& begin, unsigned long long& end) {
    if (view.rowPtr) {
        begin = view.rowPtr[row];
        end   = view.rowPtr[row + 1];
        return;
    }
    unsigned long long lo = 0, hi = view.numEdges;
    while (lo < hi) {
        const unsigned long long mid = (lo + hi) >> 1;
        if (view.keys[mid] < row) lo = mid + 1; else hi = mid;
    }
    begin = lo;
    hi = view.numEdges;
    while (lo < hi) {
        const unsigned long long mid = (lo + hi) >> 1;
        if (view.keys[mid] <= row) lo = mid + 1; else hi = mid;
    }
    end = lo;
}

__device__ __forceinline__ void invalidateInEdge(const RcsrCtx& ctx, unsigned dst, unsigned src) {
    for (int k = 0; k < ctx.numViews; ++k) {
        unsigned long long begin, end;
        csrRange(ctx.views[k], dst, begin, end);
        unsigned* vals = ctx.views[k].vals;
        if (ctx.views[k].rowPtr && end - begin <= kSortedRowMin) {
            for (unsigned long long i = begin; i < end; ++i) {
                if (vals[i] == src) { vals[i] = src | kDeadBit; break; }
            }
            continue;
        }
        unsigned long long lo = begin, hi = end;
        while (lo < hi) {
            const unsigned long long mid = (lo + hi) >> 1;
            if ((vals[mid] & ~kDeadBit) < src) lo = mid + 1; else hi = mid;
        }
        // Entries are unique per (dst, src) within a view.
        if (lo < end && vals[lo] == src) vals[lo] = src | kDeadBit;
    }
}

__device__ __forceinline__ void appendEdge(const RcsrCtx& ctx, unsigned src, unsigned dst) {
    const unsigned long long idx = atomicAdd(ctx.counters + kBufCount, 1ull);
    if (idx < ctx.bufCap) {
        ctx.bufSrc[idx] = src;
        ctx.bufDst[idx] = dst;
    } else {
        atomicAdd(ctx.counters + kOverflow, 1ull);
    }
}

__device__ __forceinline__ void stageSlotWrite(const RcsrCtx& ctx, unsigned u, unsigned pos, unsigned newValue) {
    const unsigned long long idx = atomicAdd(ctx.counters + kTmpCount, 1ull);
    if (idx < ctx.tmpCap) {
        ctx.tmpRow[idx] = u;
        ctx.tmpCol[idx] = pos;
        ctx.tmpVal[idx] = newValue;
    } else {
        atomicAdd(ctx.counters + kOverflow, 1ull);
    }
}

// Stages U[pos] = newValue; returns false if (U, pos) already has a pending update.
__device__ bool rcsrUnlinkInEdge(const RcsrCtx& ctx, unsigned u, unsigned pos, unsigned newValue) {
    const unsigned long long bit = 1ull << pos;
    if (atomicOr(ctx.dirtyBits + u, bit) & bit) return false;
    ctx.dirtyRows[u] = 1;

    const unsigned v = rowSlot(ctx.graph, u, pos);
    if (v < ctx.rows && !isDeleted(ctx.deleted, v) && v != u) {
        invalidateInEdge(ctx, v, u);
        unsigned long long occ = 0;
        unsigned degV;
        const unsigned* nbrV = rowNbrs(ctx.graph, v, &degV);
        for (unsigned c = 0; c < degV; ++c) {
            if (nbrV[c] == u) occ |= 1ull << c;
        }
        // Claim every slot of U in V; if all were already pending, V->U is being removed too.
        if (occ && (atomicOr(ctx.dirtyBits + v, occ) & occ) != occ) appendEdge(ctx, v, u);
    }
    stageSlotWrite(ctx, u, pos, newValue);
    return true;
}

__global__ void updateOutEdgesKernel(RcsrCtx ctx, unsigned long long n) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        // Slots at or past the new degree of a pruned row get kRcsrInvalid; the degree
        // itself is written afterwards (setPrunedDegreesKernel).
        rowDegPtr(ctx.graph, ctx.tmpRow[i])[1 + ctx.tmpCol[i]] = ctx.tmpVal[i];
    }
}

// ---------------------------------------------------------------------------
// Warp-per-row kernels. The reference keeps one slot per lane with full-warp
// match/ballot; with R = 64 a lane owns slots lane and lane + 32, the row is
// staged in shared memory, and peer masks are 64-bit scans over that copy, so
// duplicates across the two halves are found like any other.
// ---------------------------------------------------------------------------
constexpr unsigned kRowWarpsPerBlock = 8;
constexpr unsigned kRowThreads       = kRowWarpsPerBlock * 32;

__device__ __forceinline__ unsigned long long peerMask(const unsigned* sv, unsigned value) {
    unsigned long long m = 0;
    for (unsigned t = 0; t < (unsigned)R; ++t) {
        if (sv[t] == value) m |= 1ull << t;
    }
    return m;
}

__device__ __forceinline__ void loadRow(const RcsrCtx& ctx, unsigned row, unsigned* sv, unsigned lane) {
    unsigned deg;
    const unsigned* nbr = rowNbrs(ctx.graph, row, &deg);
    for (unsigned s = lane; s < (unsigned)R; s += 32) sv[s] = s < deg ? nbr[s] : kRcsrInvalid;
    __syncwarp();
}

// One warp per dirty row; replaces dirty duplicates/self-loops with neighbours of the duplicate.
__global__ void dedupeDirtyRowsKernel(RcsrCtx ctx) {
    __shared__ unsigned svAll[kRowWarpsPerBlock][R];
    const unsigned lane = threadIdx.x & 31u;
    unsigned* sv = svAll[threadIdx.x >> 5];
    const unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned long long numWarps = ((unsigned long long)gridDim.x * blockDim.x) >> 5;

    for (unsigned long long r = warp; r < ctx.rows; r += numWarps) {
        const unsigned row = (unsigned)r;
        if (ctx.dirtyRows[row] == 0 || isDeleted(ctx.deleted, row)) continue;
        loadRow(ctx, row, sv, lane);
        const unsigned long long dirtyMask = ctx.dirtyBits[row] & kAllSlots;

        unsigned long long badMask = 0;
        for (unsigned j = 0; j < kSlotsPerLane; ++j) {
            const unsigned s = lane + 32 * j;
            bool bad = false;
            if (s < (unsigned)R) {
                const unsigned v = sv[s];
                const bool valid = v < ctx.rows;
                const bool dirty = (dirtyMask >> s) & 1ull;
                if (dirty && valid) {
                    const unsigned long long peers = peerMask(sv, v);
                    const unsigned long long keepers = (peers & ~dirtyMask) ? (peers & ~dirtyMask) : peers;
                    bad = (v == row) || (s != (unsigned)(__ffsll((long long)keepers) - 1));
                }
            }
            badMask |= (unsigned long long)__ballot_sync(kFullWarp, bad) << (32 * j);
        }

        unsigned long long changed = 0;
        while (badMask) {
            const unsigned target = (unsigned)(__ffsll((long long)badMask) - 1);
            badMask &= badMask - 1;
            const unsigned dup = sv[target];
            unsigned found = kRcsrInvalid;
            for (int hubSlot = -1; hubSlot < R && found == kRcsrInvalid; ++hubSlot) {
                const unsigned hub = hubSlot < 0 ? dup : sv[hubSlot];
                if (hub >= ctx.rows || (hubSlot >= 0 && hub == dup)) continue;
                unsigned long long okMask = 0;
                for (unsigned j = 0; j < kSlotsPerLane; ++j) {
                    const unsigned s = lane + 32 * j;
                    const unsigned cand = s < (unsigned)R ? rowSlot(ctx.graph, hub, s) : kRcsrInvalid;
                    bool ok = cand < ctx.rows && cand != row && !isDeleted(ctx.deleted, cand);
                    if (ok && peerMask(sv, cand)) ok = false;
                    okMask |= (unsigned long long)__ballot_sync(kFullWarp, ok) << (32 * j);
                }
                if (okMask) found = rowSlot(ctx.graph, hub, (unsigned)(__ffsll((long long)okMask) - 1));
            }
            if (found == kRcsrInvalid) {
                if (lane == 0) atomicAdd(ctx.counters + kUnresolved, 1ull);
            } else {
                if (lane == 0) sv[target] = found;
                changed |= 1ull << target;
            }
            __syncwarp();
        }
        if (changed) {
            unsigned* nbr = rowDegPtr(ctx.graph, row) + 1;
            for (unsigned s = lane; s < (unsigned)R; s += 32) {
                if ((changed >> s) & 1ull) nbr[s] = sv[s];
            }
        }
        __syncwarp();
    }
}

__global__ void linkInEdgesKernel(RcsrCtx ctx) {
    __shared__ unsigned svAll[kRowWarpsPerBlock][R];
    const unsigned lane = threadIdx.x & 31u;
    unsigned* sv = svAll[threadIdx.x >> 5];
    const unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned long long numWarps = ((unsigned long long)gridDim.x * blockDim.x) >> 5;

    for (unsigned long long r = warp; r < ctx.rows; r += numWarps) {
        const unsigned row = (unsigned)r;
        if (ctx.dirtyRows[row] == 0 || isDeleted(ctx.deleted, row)) continue;
        loadRow(ctx, row, sv, lane);
        const unsigned long long dirtyMask = ctx.dirtyBits[row] & kAllSlots;
        for (unsigned s = lane; s < (unsigned)R; s += 32) {
            const unsigned v = sv[s];
            const bool valid = v < ctx.rows && v != row && !isDeleted(ctx.deleted, v);
            const bool dirty = (dirtyMask >> s) & 1ull;
            if (!dirty || !valid) continue;
            const unsigned long long peers = peerMask(sv, v);
            // A clean slot with the same value means the edge is already represented.
            const bool firstNew = (peers & ~dirtyMask) == 0 && s == (unsigned)(__ffsll((long long)peers) - 1);
            if (firstNew && !rowContains(ctx.graph, v, row)) appendEdge(ctx, row, v);
        }
        __syncwarp();
    }
}

// Keeps only edges that still exist and are still non-reciprocal after the batch.
__global__ void filterEdgesKernel(RcsrCtx ctx, unsigned long long n, unsigned long long* keys) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned src = ctx.bufSrc[i];
        const unsigned dst = ctx.bufDst[i];
        if (src >= ctx.rows || dst >= ctx.rows || src == dst ||
            isDeleted(ctx.deleted, src) || isDeleted(ctx.deleted, dst)) continue;
        if (!rowContains(ctx.graph, src, dst) || rowContains(ctx.graph, dst, src)) continue;
        const unsigned long long idx = atomicAdd(ctx.counters + kKept, 1ull);
        keys[idx] = ((unsigned long long)dst << 32) | src;
    }
}

__global__ void splitEdgeKeysKernel(const unsigned long long* keys, unsigned long long n,
                                    unsigned* dst, unsigned* src) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        dst[i] = (unsigned)(keys[i] >> 32);
        src[i] = (unsigned)(keys[i] & 0xFFFFFFFFull);
    }
}

// ---------------------------------------------------------------------------
// Insert (follows the GrAND-CAGRA reverse-stage recipe, adapted to fda2's RobustPrune insert; the P-scratch stays):
//   1. copy the adjacency of every row the reverse-edge prune may rewrite;
//   2. run the prune (pruneAddScratchKernel, unchanged);
//   3. compare each pruned row with its copy and send every changed entry
//      through the unlink helper, then the rest of the pipeline: apply the staged
//      writes, dedupe, link, commit a delta CSR.
// ---------------------------------------------------------------------------
__global__ void snapshotRowsKernel(const uint8_t* graph, const unsigned* dirtyList,
                                   const unsigned* dirtyCount, unsigned maxDirty, unsigned* oldRows) {
    const unsigned b = blockIdx.x;
    const unsigned n = *dirtyCount < maxDirty ? *dirtyCount : maxDirty;
    if (b >= n) return;
    const unsigned* src = reinterpret_cast<const unsigned*>(
        graph + (size_t)dirtyList[b] * graphEntrySize + D * sizeof(GVEC));
    unsigned* dst = oldRows + (size_t)b * (1 + R);
    for (unsigned i = threadIdx.x; i < 1u + R; i += blockDim.x) dst[i] = src[i];
}

// After the prune: stash each rewritten row (degree + R slots) and put the
// pre-prune copy back, so the unlink pass reads the old adjacency from the graph
// as reverse_stage_unlink_in_edge expects; the new values are applied by
// updateOutEdgesKernel and setPrunedDegreesKernel.
__global__ void swapPrunedRowsKernel(uint8_t* graph, const unsigned* dirtyList, const unsigned* dirtyCount,
                                     unsigned maxDirty, const unsigned* oldRows, unsigned* newRows) {
    const unsigned b = blockIdx.x;
    const unsigned n = *dirtyCount < maxDirty ? *dirtyCount : maxDirty;
    if (b >= n) return;
    unsigned* row = rowDegPtr(graph, dirtyList[b]);
    const unsigned* old = oldRows + (size_t)b * (1 + R);
    unsigned* stash = newRows + (size_t)b * (1 + R);
    for (unsigned i = threadIdx.x; i < 1u + R; i += blockDim.x) {
        stash[i] = row[i];
        row[i] = old[i];
    }
}

// Compares the pruned row with the old one; every changed entry goes through the
// unlink helper, which stages the new value (reference: the unlink calls of
// reverse_stage_insert_edges_kernel). The reference insert moves on to another
// slot when unlink returns false; a pruned row has no alternative slot, so the
// write is staged anyway. That is the case where the old neighbour v's own
// unlink already claimed this slot (v drops u in this batch too), so no
// reciprocal edge needs staging, but U may still sit in IN(v) as a redundant
// entry from when the edge was one-way: it is invalidated here.
// kCountOnly sizes the staging buffers.
template <bool kCountOnly>
__global__ void insertUnlinkKernel(RcsrCtx ctx, const unsigned* dirtyList, const unsigned* dirtyCount,
                                   unsigned maxDirty, const unsigned* newRows) {
    const unsigned b = blockIdx.x;
    const unsigned n = *dirtyCount < maxDirty ? *dirtyCount : maxDirty;
    if (b >= n) return;
    const unsigned u = dirtyList[b];
    if (u >= ctx.rows || isDeleted(ctx.deleted, u)) return;
    const unsigned* stash = newRows + (size_t)b * (1 + R);
    const unsigned newDeg = stash[0] > (unsigned)R ? (unsigned)R : stash[0];

    unsigned long long local = 0;
    for (unsigned c = threadIdx.x; c < (unsigned)R; c += blockDim.x) {
        const unsigned oldValue = rowSlot(ctx.graph, u, c);
        const unsigned newValue = c < newDeg ? stash[1 + c] : kRcsrInvalid;
        if (oldValue == newValue) continue;
        if (kCountOnly) { ++local; continue; }
        if (!rcsrUnlinkInEdge(ctx, u, c, newValue)) {
            if (oldValue < ctx.rows && oldValue != u && !isDeleted(ctx.deleted, oldValue))
                invalidateInEdge(ctx, oldValue, u);
            stageSlotWrite(ctx, u, c, newValue);
        }
    }
    if (kCountOnly && local) atomicAdd(ctx.counters + kTmpCount, local);
}

__global__ void setPrunedDegreesKernel(uint8_t* graph, const unsigned* deleted, const unsigned* dirtyList,
                                       const unsigned* dirtyCount, unsigned maxDirty, const unsigned* newRows) {
    const unsigned n = *dirtyCount < maxDirty ? *dirtyCount : maxDirty;
    for (unsigned b = blockIdx.x * blockDim.x + threadIdx.x; b < n; b += gridDim.x * blockDim.x) {
        const unsigned u = dirtyList[b];
        if (!isDeleted(deleted, u)) *rowDegPtr(graph, u) = newRows[(size_t)b * (1 + R)];
    }
}

// New rows: every forward slot is a new out-edge.
__global__ void markNewRowsKernel(RcsrCtx ctx, const unsigned* ids, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned u = ids[i];
    if (u >= ctx.rows) return;
    ctx.dirtyRows[u] = 1;
    ctx.dirtyBits[u] = kAllSlots;
}

// ---------------------------------------------------------------------------
// Delete.
// ---------------------------------------------------------------------------
__global__ void rcsrMarkDeletedKernel(const unsigned* ids, unsigned n, unsigned rows, unsigned* deleted) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ids[i] < rows) deleted[ids[i]] = 1u;
}

// One block per deleted row d. kCountOnly sizes the staging buffer; otherwise stages repairs.
template <bool kCountOnly>
__global__ void deleteRepairKernel(RcsrCtx ctx, const unsigned* ids, unsigned numIds) {
    if (blockIdx.x >= numIds) return;
    const unsigned dead = ids[blockIdx.x];
    if (dead >= ctx.rows || !isDeleted(ctx.deleted, dead)) return;

    __shared__ unsigned rhs[R];
    __shared__ unsigned rhsN;
    if (!kCountOnly && threadIdx.x == 0) {
        unsigned n = 0;
        auto tryAdd = [&](unsigned w) {
            if (w >= ctx.rows || w == dead || isDeleted(ctx.deleted, w)) return;
            for (unsigned i = 0; i < n; ++i) {
                if (rhs[i] == w) return;
            }
            rhs[n++] = w;
        };
        unsigned degD;
        const unsigned* nbrD = rowNbrs(ctx.graph, dead, &degD);
        for (unsigned c = 0; c < degD && n < (unsigned)R; ++c) tryAdd(nbrD[c]);
        const unsigned direct = n;
        for (unsigned i = 0; i < direct && n < (unsigned)R; ++i) {
            unsigned degH;
            const unsigned* nbrH = rowNbrs(ctx.graph, rhs[i], &degH);
            for (unsigned c = 0; c < degH && n < (unsigned)R; ++c) tryAdd(nbrH[c]);
        }
        rhsN = n;
    }
    __syncthreads();

    unsigned long long local = 0;
    auto process = [&](unsigned x) {
        if (x >= ctx.rows || x == dead || isDeleted(ctx.deleted, x)) return;
        unsigned degX;
        const unsigned* nbrX = rowNbrs(ctx.graph, x, &degX);
        for (unsigned c = 0; c < degX; ++c) {
            if (nbrX[c] != dead) continue;
            if (kCountOnly) { ++local; continue; }
            unsigned replacement = kRcsrInvalid;
            if (rhsN > 0) {
                replacement = rhs[c % rhsN];
            } else {
                for (unsigned k = 0; k < degX; ++k) {
                    const unsigned w = nbrX[k];
                    if (w < ctx.rows && w != dead && w != x && !isDeleted(ctx.deleted, w)) { replacement = w; break; }
                }
            }
            if (replacement == kRcsrInvalid) {
                atomicAdd(ctx.counters + kUnresolved, 1ull);
                continue;
            }
            rcsrUnlinkInEdge(ctx, x, c, replacement);
        }
    };

    for (int k = 0; k < ctx.numViews; ++k) {
        unsigned long long begin, end;
        csrRange(ctx.views[k], dead, begin, end);
        for (unsigned long long i = begin + threadIdx.x; i < end; i += blockDim.x) process(ctx.views[k].vals[i]);
    }
    unsigned degD;
    const unsigned* nbrD = rowNbrs(ctx.graph, dead, &degD);
    for (unsigned c = threadIdx.x; c < degD; c += blockDim.x) {
        const unsigned x = nbrD[c];
        if (x < ctx.rows && rowContains(ctx.graph, x, dead)) process(x);
    }
    if (kCountOnly && local) atomicAdd(ctx.counters + kTmpCount, local);
}

__global__ void unlinkDeletedRowsKernel(RcsrCtx ctx, const unsigned* ids, unsigned numIds) {
    if (blockIdx.x >= numIds) return;
    const unsigned dead = ids[blockIdx.x];
    if (dead >= ctx.rows || !isDeleted(ctx.deleted, dead)) return;
    for (int k = 0; k < ctx.numViews; ++k) {
        unsigned long long begin, end;
        csrRange(ctx.views[k], dead, begin, end);
        for (unsigned long long i = begin + threadIdx.x; i < end; i += blockDim.x) ctx.views[k].vals[i] |= kDeadBit;
    }
    unsigned degD;
    const unsigned* nbrD = rowNbrs(ctx.graph, dead, &degD);
    for (unsigned c = threadIdx.x; c < degD; c += blockDim.x) {
        const unsigned x = nbrD[c];
        if (x >= ctx.rows || x == dead) continue;
        invalidateInEdge(ctx, x, dead);
    }
}

// fda2 bookkeeping (as in the other delete paths): empty the deleted rows.
__global__ void tombstoneKernel(uint8_t* graph, const unsigned* ids, unsigned n, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ids[i] < rows) *rowDegPtr(graph, ids[i]) = 0;
}

// ---------------------------------------------------------------------------
// Validation: two-way set comparison of IN(row) against the naive baseline CSR.
// ids == nullptr checks all rows.
// ---------------------------------------------------------------------------
__global__ void validateInNodesKernel(const unsigned* ids, unsigned numRows, RcsrCtx ctx,
                                      const unsigned* baseline, const unsigned long long* baselineRowPtr,
                                      unsigned long long* error) {
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < numRows; idx += gridDim.x * blockDim.x) {
        const unsigned row = ids ? ids[idx] : idx;
        if (row >= ctx.rows || isDeleted(ctx.deleted, row)) continue;

        auto inBaseline = [&](unsigned src) {
            for (unsigned long long i = baselineRowPtr[row]; i < baselineRowPtr[row + 1]; ++i) {
                if (baseline[i] == src) return true;
            }
            return false;
        };
        auto inCsrs = [&](unsigned src) {
            for (int k = 0; k < ctx.numViews; ++k) {
                unsigned long long begin, end;
                csrRange(ctx.views[k], row, begin, end);
                for (unsigned long long i = begin; i < end; ++i) {
                    if (ctx.views[k].vals[i] == src) return true;
                }
            }
            return false;
        };
        auto forwardIn = [&](unsigned src) {
            return rowContains(ctx.graph, row, src) && rowContains(ctx.graph, src, row);
        };
        auto report = [&](unsigned src, unsigned long long reason) {
            if (atomicCAS(error, ~0ull, (unsigned long long)row) == ~0ull) {
                error[1] = src;
                error[2] = reason;
            }
        };

        bool ok = true;
        for (unsigned long long i = baselineRowPtr[row]; ok && i < baselineRowPtr[row + 1]; ++i) {
            const unsigned src = baseline[i];
            if (src >= ctx.rows || isDeleted(ctx.deleted, src)) continue;
            if (!inCsrs(src) && !forwardIn(src)) { report(src, 1); ok = false; }
        }
        for (int k = 0; ok && k < ctx.numViews; ++k) {
            unsigned long long begin, end;
            csrRange(ctx.views[k], row, begin, end);
            for (unsigned long long i = begin; ok && i < end; ++i) {
                const unsigned src = ctx.views[k].vals[i];
                if (!(src & kDeadBit) && !inBaseline(src)) { report(src, 2); ok = false; }
            }
        }
        unsigned deg;
        const unsigned* nbr = rowNbrs(ctx.graph, row, &deg);
        for (unsigned c = 0; ok && c < deg; ++c) {
            const unsigned src = nbr[c];
            if (src >= ctx.rows || isDeleted(ctx.deleted, src)) continue;
            if (rowContains(ctx.graph, src, row) && !inBaseline(src)) { report(src, 3); ok = false; }
        }
    }
}

// ---------------------------------------------------------------------------
// Host side.
// ---------------------------------------------------------------------------
unsigned gridFor(unsigned long long work, unsigned perBlock) {
    const unsigned long long blocks = (work + perBlock - 1) / perBlock;
    return (unsigned)(blocks < 1 ? 1 : (blocks > 8192 ? 8192 : blocks));
}

unsigned rowGrid(unsigned rows) {
    constexpr unsigned kMaxBlocks = 10000;
    return rows == 0 ? 1 : (rows < kMaxBlocks ? rows : kMaxBlocks);
}

struct ToU64 {
    __host__ __device__ unsigned long long operator()(unsigned v) const { return v; }
};

// rowPtr[0] = 0, rowPtr[i+1] = sum(counts[0..i]) over all capacity rows; returns rowPtr[n].
unsigned long long scanRowPtr(ReverseCsr* rc, const unsigned* counts, unsigned long long* rowPtr,
                              unsigned n, cudaStream_t stream) {
    gpuErrchk(cudaMemsetAsync(rowPtr, 0, sizeof(unsigned long long), stream));
    auto counts64 = thrust::make_transform_iterator(counts, ToU64());
    size_t bytes = 0;
    gpuErrchk(cub::DeviceScan::InclusiveSum(nullptr, bytes, counts64, rowPtr + 1, (int)n, stream));
    gpuErrchk(cub::DeviceScan::InclusiveSum(rc->cubTmp.reserve(bytes + 1), bytes, counts64, rowPtr + 1,
                                            (int)n, stream));
    unsigned long long total = 0;
    gpuErrchk(cudaMemcpyAsync(&total, rowPtr + n, sizeof(total), cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    return total;
}

void releaseDeltas(ReverseCsr* rc) {
    for (auto& delta : rc->deltas) {
        delta.keys.release();
        delta.vals.release();
    }
    rc->deltas.clear();
}

// Sorts every base row longer than kSortedRowMin by source (see kDeadBit).
void sortLongRows(ReverseCsr* rc, unsigned rows, unsigned long long used, cudaStream_t stream) {
    // Reuse d_baseCounts (free after the fill) for the long-row list.
    unsigned* longRows = rc->d_baseCounts;
    unsigned* d_numLong = nullptr;
    unsigned long long* longLens = nullptr;   // then compact offsets [numLong + 1]
    gpuErrchk(cudaMalloc(&d_numLong, sizeof(unsigned)));
    gpuErrchk(cudaMemsetAsync(d_numLong, 0, sizeof(unsigned), stream));
    const size_t maxLong = used / (kSortedRowMin + 1) + 1;   // rows with > kSortedRowMin entries
    gpuErrchk(cudaMalloc(&longLens, (maxLong + 1) * sizeof(unsigned long long)));
    collectLongRowsKernel<<<gridFor(rows, 256), 256, 0, stream>>>(rc->d_baseRowPtr, rows, longRows, longLens,
                                                                   d_numLong);
    gpuErrchk(cudaGetLastError());
    unsigned numLong = 0;
    gpuErrchk(cudaMemcpyAsync(&numLong, d_numLong, sizeof(numLong), cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    unsigned long long longEdges = 0;
    if (numLong > 0) {
        // compactOff[0] = 0, compactOff[i+1] = sum(longLens[0..i]), computed in place.
        unsigned long long* compactOff = nullptr;
        gpuErrchk(cudaMalloc(&compactOff, ((size_t)numLong + 1) * sizeof(unsigned long long)));
        gpuErrchk(cudaMemsetAsync(compactOff, 0, sizeof(unsigned long long), stream));
        size_t bytes = 0;
        gpuErrchk(cub::DeviceScan::InclusiveSum(nullptr, bytes, longLens, compactOff + 1, (int)numLong, stream));
        gpuErrchk(cub::DeviceScan::InclusiveSum(rc->cubTmp.reserve(bytes + 1), bytes, longLens, compactOff + 1,
                                                (int)numLong, stream));
        gpuErrchk(cudaMemcpyAsync(&longEdges, compactOff + numLong, sizeof(longEdges), cudaMemcpyDeviceToHost,
                                  stream));
        gpuErrchk(cudaStreamSynchronize(stream));
        if (longEdges > (unsigned long long)INT_MAX) {
            std::fprintf(stderr, "[rcsr] %llu edges in long base rows; the per-row sort takes at most %d\n",
                         longEdges, INT_MAX);
            std::fflush(stdout);
            std::abort();
        }
        unsigned *bufA = nullptr, *bufB = nullptr;
        gpuErrchk(cudaMalloc(&bufA, longEdges * sizeof(unsigned)));
        gpuErrchk(cudaMalloc(&bufB, longEdges * sizeof(unsigned)));
        const unsigned blocks = numLong < 8192 ? numLong : 8192;
        moveLongRowsKernel<true><<<blocks, 256, 0, stream>>>(rc->baseVals.p, rc->d_baseRowPtr, longRows, compactOff,
                                                             numLong, bufA);
        gpuErrchk(cudaGetLastError());
        cub::DoubleBuffer<unsigned> keys(bufA, bufB);
        bytes = 0;
        gpuErrchk(cub::DeviceSegmentedSort::SortKeys(nullptr, bytes, keys, (int)longEdges, (int)numLong,
                                                     compactOff, compactOff + 1, stream));
        void* sortTmp = nullptr;
        gpuErrchk(cudaMalloc(&sortTmp, bytes + 1));
        size_t freeBytes = 0, totalBytes = 0;
        gpuErrchk(cudaMemGetInfo(&freeBytes, &totalBytes));
        gpuErrchk(cub::DeviceSegmentedSort::SortKeys(sortTmp, bytes, keys, (int)longEdges, (int)numLong,
                                                     compactOff, compactOff + 1, stream));
        moveLongRowsKernel<false><<<blocks, 256, 0, stream>>>(rc->baseVals.p, rc->d_baseRowPtr, longRows,
                                                              compactOff, numLong, keys.Current());
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaStreamSynchronize(stream));
#if 0  // debug-only output, disabled for benchmark runs
        std::printf("[rcsr][base_csr] sorted %u long rows (%llu edges); build peak gpu_free_mb=%zu\n", numLong,
                    longEdges, freeBytes >> 20);
#endif
        gpuErrchk(cudaFree(sortTmp));
        gpuErrchk(cudaFree(bufA));
        gpuErrchk(cudaFree(bufB));
        gpuErrchk(cudaFree(compactOff));
    }
    gpuErrchk(cudaFree(longLens));
    gpuErrchk(cudaFree(d_numLong));
}

// Consolidates all deltas by rebuilding the base CSR from the forward graph.
void buildBase(ReverseCsr* rc, UnifiedGraph* g, cudaStream_t stream) {
    releaseDeltas(rc);
    const unsigned rows = g->numPoints;
    gpuErrchk(cudaMemsetAsync(rc->d_baseCounts, 0, (size_t)rc->capacity * sizeof(unsigned), stream));
    countBaseKernel<<<rowGrid(rows), R, 0, stream>>>(g->d_graph, rows, g->d_deleted, rc->d_baseCounts,
                                                     rc->d_dirtyBits);
    gpuErrchk(cudaGetLastError());
    const unsigned long long used = scanRowPtr(rc, rc->d_baseCounts, rc->d_baseRowPtr, rc->capacity, stream);
#if 0  // debug-only output, disabled for benchmark runs
    std::printf("[rcsr][base_csr] used=%llu slots (%llu bytes)\n", used,
                used * (unsigned long long)sizeof(unsigned));
#endif
    // Headroom so consolidation rebuilds rarely free and reallocate the base.
    if (rc->baseVals.n < used + 1) rc->baseVals.reserve(used + used / 8 + 1);
    if (used > 0) {
        gpuErrchk(cudaMemsetAsync(rc->d_baseCounts, 0, (size_t)rc->capacity * sizeof(unsigned), stream));
        fillBaseKernel<<<rowGrid(rows), R, 0, stream>>>(g->d_graph, rows, rc->d_dirtyBits, rc->d_baseRowPtr,
                                                        rc->d_baseCounts, rc->baseVals.p);
        gpuErrchk(cudaGetLastError());
        sortLongRows(rc, rows, used, stream);
    }
    // Return the borrowed keep mask to the all-zero dirty state.
    gpuErrchk(cudaMemsetAsync(rc->d_dirtyBits, 0, (size_t)rows * sizeof(unsigned long long), stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    rc->baseEdges = used;
    rc->baseReady = true;
}

void uploadViews(ReverseCsr* rc, cudaStream_t stream) {
    std::vector<RcsrView> host;
    if (rc->baseReady) host.push_back({rc->d_baseRowPtr, nullptr, rc->baseVals.p, rc->baseEdges});
    for (auto& delta : rc->deltas) host.push_back({nullptr, delta.keys.p, delta.vals.p, delta.numEdges});
    if (!host.empty()) {
        gpuErrchk(cudaMemcpyAsync(rc->views.reserve(host.size() * sizeof(RcsrView)), host.data(),
                                  host.size() * sizeof(RcsrView), cudaMemcpyHostToDevice, stream));
        gpuErrchk(cudaStreamSynchronize(stream));
    }
    rc->numViews = (int)host.size();
}

// Rebuild once the delta log is full, then publish the views for this batch.
void prepareBatch(ReverseCsr* rc, UnifiedGraph* g, cudaStream_t stream) {
    if (!rc->baseReady || rc->deltas.size() >= kMaxDeltas) buildBase(rc, g, stream);
    uploadViews(rc, stream);
}

RcsrCtx beginBatch(ReverseCsr* rc, UnifiedGraph* g, unsigned rows,
                   unsigned long long tmpCap, unsigned long long bufCap, cudaStream_t stream) {
    rc->tmpRow.reserve(tmpCap + 1);
    rc->tmpCol.reserve(tmpCap + 1);
    rc->tmpVal.reserve(tmpCap + 1);
    rc->bufSrc.reserve(bufCap + 1);
    rc->bufDst.reserve(bufCap + 1);
    gpuErrchk(cudaMemsetAsync(rc->counters.p, 0, kNumCounters * sizeof(unsigned long long), stream));
    return RcsrCtx{g->d_graph, rows, g->d_deleted, rc->d_dirtyBits, rc->d_dirtyRows,
                   reinterpret_cast<const RcsrView*>(rc->views.p), rc->numViews,
                   rc->tmpRow.p, rc->tmpCol.p, rc->tmpVal.p, tmpCap,
                   rc->bufSrc.p, rc->bufDst.p, bufCap, rc->counters.p};
}

void readCounters(ReverseCsr* rc, unsigned long long* out, cudaStream_t stream) {
    gpuErrchk(cudaMemcpyAsync(out, rc->counters.p, kNumCounters * sizeof(unsigned long long),
                              cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
}

// UpdateOUTEdge -> dedupe -> linkINEdges.
void applyStagedWrites(ReverseCsr* rc, const RcsrCtx& ctx, cudaStream_t stream) {
    unsigned long long counters[kNumCounters];
    readCounters(rc, counters, stream);
    const unsigned long long n = counters[kTmpCount] < ctx.tmpCap ? counters[kTmpCount] : ctx.tmpCap;
    if (n > 0) updateOutEdgesKernel<<<gridFor(n, 256), 256, 0, stream>>>(ctx, n);
    gpuErrchk(cudaGetLastError());
}

void dedupeAndLink(const RcsrCtx& ctx, cudaStream_t stream) {
    const unsigned rowBlocks = gridFor(ctx.rows, kRowWarpsPerBlock);
    dedupeDirtyRowsKernel<<<rowBlocks, kRowThreads, 0, stream>>>(ctx);
    linkInEdgesKernel<<<rowBlocks, kRowThreads, 0, stream>>>(ctx);
    gpuErrchk(cudaGetLastError());
}

void applyUpdates(ReverseCsr* rc, const RcsrCtx& ctx, cudaStream_t stream) {
    applyStagedWrites(rc, ctx, stream);
    dedupeAndLink(ctx, stream);
}

// Builds a delta CSR from the candidate in-edges and clears the dirty state.
void commitBatch(ReverseCsr* rc, const RcsrCtx& ctx, const char* tag, cudaStream_t stream) {
    unsigned long long counters[kNumCounters];
    readCounters(rc, counters, stream);
    gpuErrchk(cudaMemsetAsync(rc->d_dirtyBits, 0, (size_t)ctx.rows * sizeof(unsigned long long), stream));
    gpuErrchk(cudaMemsetAsync(rc->d_dirtyRows, 0, (size_t)ctx.rows * sizeof(uint8_t), stream));
    if (counters[kOverflow] > 0) {
        std::fprintf(stderr, "[rcsr][%s] buffer overflow: staged=%llu/%llu edges=%llu/%llu\n", tag,
                     counters[kTmpCount], ctx.tmpCap, counters[kBufCount], ctx.bufCap);
        std::fflush(stdout);
        std::abort();
    }

    unsigned long long kept = 0;
    const unsigned long long buffered = counters[kBufCount];
    if (buffered > 0) {
        filterEdgesKernel<<<gridFor(buffered, 256), 256, 0, stream>>>(ctx, buffered,
                                                                       rc->edgeKeys.reserve(buffered));
        gpuErrchk(cudaGetLastError());
        readCounters(rc, counters, stream);
        kept = counters[kKept];
    }
    unsigned long long deltaEdges = 0;
    if (kept > 0) {
        // Sort by (dst, src) and drop duplicates: an edge can be staged both by an
        // unlink and by the link pass.
        size_t bytes = 0;
        gpuErrchk(cub::DeviceRadixSort::SortKeys(nullptr, bytes, rc->edgeKeys.p,
                                                 rc->edgeKeysSorted.reserve(kept), (int)kept, 0, 64, stream));
        gpuErrchk(cub::DeviceRadixSort::SortKeys(rc->cubTmp.reserve(bytes + 1), bytes, rc->edgeKeys.p,
                                                 rc->edgeKeysSorted.p, (int)kept, 0, 64, stream));
        unsigned long long* d_numSel = rc->numSelected.reserve(1);
        bytes = 0;
        gpuErrchk(cub::DeviceSelect::Unique(nullptr, bytes, rc->edgeKeysSorted.p, rc->edgeKeys.p, d_numSel,
                                            (int)kept, stream));
        gpuErrchk(cub::DeviceSelect::Unique(rc->cubTmp.reserve(bytes + 1), bytes, rc->edgeKeysSorted.p,
                                            rc->edgeKeys.p, d_numSel, (int)kept, stream));
        gpuErrchk(cudaMemcpyAsync(&deltaEdges, d_numSel, sizeof(deltaEdges), cudaMemcpyDeviceToHost, stream));
        gpuErrchk(cudaStreamSynchronize(stream));

        RcsrDelta delta;
        delta.numEdges = deltaEdges;
        delta.keys.reserve(deltaEdges);
        delta.vals.reserve(deltaEdges);
        splitEdgeKeysKernel<<<gridFor(deltaEdges, 256), 256, 0, stream>>>(rc->edgeKeys.p, deltaEdges,
                                                                           delta.keys.p, delta.vals.p);
        gpuErrchk(cudaGetLastError());
        rc->deltas.push_back(delta);
    }
    gpuErrchk(cudaStreamSynchronize(stream));
    size_t freeBytes = 0, totalBytes = 0;
    gpuErrchk(cudaMemGetInfo(&freeBytes, &totalBytes));
#if 0  // debug-only output, disabled for benchmark runs
    std::printf("[rcsr][%s] staged=%llu buffered=%llu delta_edges=%llu deltas=%zu unresolved=%llu "
                "rcsr_mb=%zu gpu_free_mb=%zu\n",
                tag, counters[kTmpCount], buffered, deltaEdges, rc->deltas.size(), counters[kUnresolved],
                rcsrDeviceBytes(rc) >> 20, freeBytes >> 20);
#endif
}

void validate(ReverseCsr* rc, UnifiedGraph* g, unsigned rows, const unsigned* d_ids, unsigned numIds,
              bool allRows, const char* tag, cudaStream_t stream) {
    uploadViews(rc, stream);
    // Naive full reverse CSR of the current graph (temporary).
    unsigned* counts = nullptr;
    unsigned long long* rowPtr = nullptr;
    gpuErrchk(cudaMalloc(&counts, (size_t)rc->capacity * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&rowPtr, ((size_t)rc->capacity + 1) * sizeof(unsigned long long)));
    gpuErrchk(cudaMemsetAsync(counts, 0, (size_t)rc->capacity * sizeof(unsigned), stream));
    countFullKernel<<<rowGrid(rows), R, 0, stream>>>(g->d_graph, rows, g->d_deleted, counts);
    gpuErrchk(cudaGetLastError());
    const unsigned long long total = scanRowPtr(rc, counts, rowPtr, rc->capacity, stream);
    unsigned* vals = nullptr;
    gpuErrchk(cudaMalloc(&vals, (total + 1) * sizeof(unsigned)));
    gpuErrchk(cudaMemsetAsync(counts, 0, (size_t)rc->capacity * sizeof(unsigned), stream));
    fillFullKernel<<<rowGrid(rows), R, 0, stream>>>(g->d_graph, rows, g->d_deleted, rowPtr, counts, vals);
    gpuErrchk(cudaGetLastError());

    unsigned long long* error = nullptr;
    gpuErrchk(cudaMalloc(&error, 3 * sizeof(unsigned long long)));
    gpuErrchk(cudaMemsetAsync(error, 0xFF, 3 * sizeof(unsigned long long), stream));
    const RcsrCtx ctx = beginBatch(rc, g, rows, 0, 0, stream);
    const unsigned checkRows = allRows ? rows : numIds;
    validateInNodesKernel<<<gridFor(checkRows, 128), 128, 0, stream>>>(allRows ? nullptr : d_ids, checkRows,
                                                                        ctx, vals, rowPtr, error);
    gpuErrchk(cudaGetLastError());
    unsigned long long result[3];
    gpuErrchk(cudaMemcpyAsync(result, error, sizeof(result), cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    cudaFree(error);
    cudaFree(vals);
    cudaFree(rowPtr);
    cudaFree(counts);
    if (result[0] != ~0ull) {
        const char* reason = result[2] == 1 ? "missing from CSRs and verified forward scan"
                           : result[2] == 2 ? "CSR has extra neighbor"
                                            : "forward scan has extra neighbor";
        std::fprintf(stderr, "[rcsr][validate][%s] IN-neighbor mismatch: row=%llu neighbor=%llu reason=%s\n",
                     tag, result[0], result[1], reason);
        std::fflush(stdout);
        std::abort();
    }
    std::printf("[rcsr][validate][%s] ok (%u rows checked)\n", tag, checkRows);
}

} // namespace

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------
size_t rcsrDeviceBytes(const ReverseCsr* rc) {
    size_t bytes = ((size_t)rc->capacity + 1) * sizeof(unsigned long long)    // base row ptr
                 + (size_t)rc->capacity * sizeof(unsigned)                     // base counts
                 + (size_t)rc->capacity * (sizeof(unsigned long long) + 1)     // dirty bits + rows
                 + rc->baseVals.n * sizeof(unsigned)
                 + (rc->oldRows.n + rc->newRows.n) * sizeof(unsigned);
    for (const auto& d : rc->deltas) bytes += (d.keys.n + d.vals.n) * sizeof(unsigned);
    bytes += (rc->tmpRow.n + rc->tmpCol.n + rc->tmpVal.n + rc->bufSrc.n + rc->bufDst.n) * sizeof(unsigned);
    bytes += (rc->edgeKeys.n + rc->edgeKeysSorted.n) * sizeof(unsigned long long) + rc->cubTmp.n;
    return bytes;
}

void rcsrInit(ReverseCsr* rc, UnifiedGraph* g, unsigned maxInsertBatch, cudaStream_t stream) {
    if (g->capacity > kDeadBit) {
        std::fprintf(stderr, "[rcsr] capacity %u exceeds 2^31 (ids must leave the dead bit free)\n", g->capacity);
        std::abort();
    }
    rc->capacity = g->capacity;
    gpuErrchk(cudaMalloc(&rc->d_baseRowPtr, ((size_t)rc->capacity + 1) * sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&rc->d_baseCounts, (size_t)rc->capacity * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&rc->d_dirtyBits, (size_t)rc->capacity * sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&rc->d_dirtyRows, (size_t)rc->capacity * sizeof(uint8_t)));
    gpuErrchk(cudaMemset(rc->d_dirtyBits, 0, (size_t)rc->capacity * sizeof(unsigned long long)));
    gpuErrchk(cudaMemset(rc->d_dirtyRows, 0, (size_t)rc->capacity * sizeof(uint8_t)));
    rc->counters.reserve(kNumCounters);

    unsigned long long maxDirty = (unsigned long long)maxInsertBatch * R;
    if (maxDirty > g->dirtyCap) maxDirty = g->dirtyCap;
    rc->maxDirty = (unsigned)maxDirty;
    rc->oldRows.reserve((size_t)rc->maxDirty * (1 + R));
    rc->newRows.reserve((size_t)rc->maxDirty * (1 + R));

    if (const char* v = std::getenv("FDA2_RCSR_VALIDATE")) {
        const int mode = std::atoi(v);
        rc->validation = mode >= 2 ? RcsrValidation::kAllRows
                       : mode == 1 ? RcsrValidation::kBatch : RcsrValidation::kDisabled;
    }
    rc->allocated = true;

    // The base must describe the graph before the first monitored mutation, and
    // inserts can come before any delete.
    buildBase(rc, g, stream);
    std::printf("[rcsr] compressed reverse graph ready: capacity=%u base_edges=%llu device_mb=%zu "
                "(naive reverse graph would be %zu MB) validate=%d\n",
                rc->capacity, rc->baseEdges, rcsrDeviceBytes(rc) >> 20,
                ((size_t)rc->capacity * R * sizeof(unsigned) +
                 ((size_t)rc->capacity + 1) * sizeof(unsigned long long) +
                 (size_t)rc->capacity * sizeof(unsigned)) >> 20,
                (int)rc->validation);
    if (rc->validation == RcsrValidation::kAllRows) validate(rc, g, g->numPoints, nullptr, 0, true, "init", stream);
}

void rcsrFree(ReverseCsr* rc) {
    if (!rc->allocated) return;
    releaseDeltas(rc);
    cudaFree(rc->d_baseRowPtr);
    cudaFree(rc->d_baseCounts);
    cudaFree(rc->d_dirtyBits);
    cudaFree(rc->d_dirtyRows);
    rc->baseVals.release();
    rc->counters.release();
    rc->tmpRow.release(); rc->tmpCol.release(); rc->tmpVal.release();
    rc->bufSrc.release(); rc->bufDst.release();
    rc->edgeKeys.release(); rc->edgeKeysSorted.release(); rc->numSelected.release();
    rc->cubTmp.release();
    rc->views.release();
    rc->oldRows.release();
    rc->newRows.release();
    rc->allocated = false;
}

void rcsrInsertBegin(ReverseCsr* rc, UnifiedGraph* g, cudaStream_t stream) {
    gpuErrchk(cudaStreamSynchronize(stream));
    prepareBatch(rc, g, stream);
}

void rcsrInsertSnapshot(ReverseCsr* rc, UnifiedGraph* g, unsigned maxDirty, cudaStream_t stream) {
    if (maxDirty > rc->maxDirty) {
        std::fprintf(stderr, "[rcsr] insert dirty bound %u exceeds snapshot capacity %u\n", maxDirty, rc->maxDirty);
        std::fflush(stdout);
        std::abort();
    }
    snapshotRowsKernel<<<maxDirty, 128, 0, stream>>>(g->d_graph, g->d_dirtyList, g->d_dirtyCount, maxDirty,
                                                    rc->oldRows.p);
    gpuErrchk(cudaGetLastError());
}

void rcsrInsertCommit(ReverseCsr* rc, UnifiedGraph* g, const unsigned* d_newIds, unsigned batchSize,
                      unsigned numRows, unsigned maxDirty, cudaStream_t stream) {
    swapPrunedRowsKernel<<<maxDirty, 128, 0, stream>>>(g->d_graph, g->d_dirtyList, g->d_dirtyCount, maxDirty,
                                                      rc->oldRows.p, rc->newRows.p);
    gpuErrchk(cudaGetLastError());

    // Count pass sizes the staged writes; candidate in-edges as in the reference
    // insert (4 per staged slot) plus the new rows' R out-edges each.
    RcsrCtx countCtx = beginBatch(rc, g, numRows, 0, 0, stream);
    insertUnlinkKernel<true><<<maxDirty, R, 0, stream>>>(countCtx, g->d_dirtyList, g->d_dirtyCount, maxDirty,
                                                         rc->newRows.p);
    gpuErrchk(cudaGetLastError());
    unsigned long long counters[kNumCounters];
    readCounters(rc, counters, stream);
    const unsigned long long slots = counters[kTmpCount];

    RcsrCtx ctx = beginBatch(rc, g, numRows, slots, 4 * slots + (unsigned long long)batchSize * R, stream);
    insertUnlinkKernel<false><<<maxDirty, R, 0, stream>>>(ctx, g->d_dirtyList, g->d_dirtyCount, maxDirty,
                                                          rc->newRows.p);
    markNewRowsKernel<<<(batchSize + 255) / 256, 256, 0, stream>>>(ctx, d_newIds, batchSize);
    gpuErrchk(cudaGetLastError());
    applyStagedWrites(rc, ctx, stream);
    setPrunedDegreesKernel<<<gridFor(maxDirty, 256), 256, 0, stream>>>(g->d_graph, g->d_deleted, g->d_dirtyList,
                                                                        g->d_dirtyCount, maxDirty, rc->newRows.p);
    gpuErrchk(cudaGetLastError());
    dedupeAndLink(ctx, stream);
    commitBatch(rc, ctx, "insert", stream);
    if (rc->validation != RcsrValidation::kDisabled) {
        const bool all = rc->validation == RcsrValidation::kAllRows;
        validate(rc, g, numRows, d_newIds, batchSize, all, "insert", stream);
    }
}

unsigned rcsrDeleteBatch(UnifiedGraph* g, const unsigned* h_delIds, unsigned batchSize,
                         ReverseCsr* rc, cudaStream_t stream) {
    if (batchSize == 0) return 0;
    const unsigned rows = g->numPoints;
    if (rows == 0) return 0;
    gpuErrchk(cudaStreamSynchronize(stream));

    unsigned* d_ids = nullptr;
    gpuErrchk(cudaMalloc(&d_ids, (size_t)batchSize * sizeof(unsigned)));
    gpuErrchk(cudaMemcpyAsync(d_ids, h_delIds, (size_t)batchSize * sizeof(unsigned), cudaMemcpyHostToDevice,
                              stream));

    prepareBatch(rc, g, stream);
    if (rc->validation != RcsrValidation::kDisabled) {
        const bool all = rc->validation == RcsrValidation::kAllRows;
        validate(rc, g, rows, d_ids, batchSize, all, "pre-delete", stream);
    }

    rcsrMarkDeletedKernel<<<(batchSize + 255) / 256, 256, 0, stream>>>(d_ids, batchSize, rows, g->d_deleted);
    gpuErrchk(cudaGetLastError());

    constexpr unsigned kRepairThreads = 128;
    RcsrCtx countCtx = beginBatch(rc, g, rows, 0, 0, stream);
    deleteRepairKernel<true><<<batchSize, kRepairThreads, 0, stream>>>(countCtx, d_ids, batchSize);
    gpuErrchk(cudaGetLastError());
    unsigned long long counters[kNumCounters];
    readCounters(rc, counters, stream);
    const unsigned long long slots = counters[kTmpCount];

    RcsrCtx ctx = beginBatch(rc, g, rows, slots, 3 * slots, stream);
    deleteRepairKernel<false><<<batchSize, kRepairThreads, 0, stream>>>(ctx, d_ids, batchSize);
    gpuErrchk(cudaGetLastError());
    applyUpdates(rc, ctx, stream);
    unlinkDeletedRowsKernel<<<batchSize, kRepairThreads, 0, stream>>>(ctx, d_ids, batchSize);
    gpuErrchk(cudaGetLastError());
    commitBatch(rc, ctx, "delete", stream);

    tombstoneKernel<<<(batchSize + 255) / 256, 256, 0, stream>>>(g->d_graph, d_ids, batchSize, rows);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
    if (rc->validation == RcsrValidation::kAllRows) {
        validate(rc, g, rows, nullptr, 0, true, "delete", stream);
    }
    gpuErrchk(cudaFree(d_ids));
    return batchSize;
}

} // namespace fda2
