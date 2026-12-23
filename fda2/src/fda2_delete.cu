#include "fda2_delete.h"

#include "fda2_prune.cuh"
#include "fda2_locks.cuh"

#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fda2 {

#ifndef DEL_LD
#define DEL_LD 128
#endif

#ifndef DEL_K
#define DEL_K 50
#endif

#ifndef DEL_C
#define DEL_C 2
#endif

#ifndef DEL_MERGE_GRID
#define DEL_MERGE_GRID 16384u
#endif

// ============================================================================
// Delete buffers
// ============================================================================

void allocateDeleteBuffers(DeleteBuffers* b,
                           unsigned maxBatch,
                           unsigned numNodes) {
    std::memset(b, 0, sizeof(DeleteBuffers));
    b->maxBatch = maxBatch;
    b->reverseMetaCapacity = numNodes;

    gpuErrchk(cudaMallocHost(&b->h_delIds,
                             (size_t)maxBatch * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_delIds,
                         (size_t)maxBatch * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_visitedSets,
                         (size_t)maxBatch * MAX_PARENTS_PERQUERY * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_visitedCounts,
                         (size_t)maxBatch * sizeof(unsigned)));

    allocateGreedySearchBuffers(&b->gsBuffers, maxBatch);

    b->d_reverseEdges = nullptr;

    // Reverse-CSR metadata serves the Section 11.4 diagnostic only (see
    // sec114DiagEnabled below), so it is allocated only when that is on: these
    // three arrays are 3*numNodes*4B = 1.2 GB at numNodes=100M.
    if (getenv("FDA2_SEC114_DIAG")) {
        gpuErrchk(cudaMalloc(&b->d_reverseOffsets,
                             (size_t)(numNodes + 1) * sizeof(unsigned)));
        gpuErrchk(cudaMalloc(&b->d_reverseDegrees,
                             (size_t)numNodes * sizeof(unsigned)));
        gpuErrchk(cudaMalloc(&b->d_reverseCounts,
                             (size_t)numNodes * sizeof(unsigned)));
        gpuErrchk(cudaMalloc(&b->d_fillOverflow,
                             sizeof(unsigned)));
    } else {
        b->d_reverseOffsets = nullptr;
        b->d_reverseDegrees = nullptr;
        b->d_reverseCounts  = nullptr;
        b->d_fillOverflow   = nullptr;
    }

    gpuErrchk(cudaMalloc(&b->d_totalMissed,
                         sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&b->d_totalNin,
                         sizeof(unsigned long long)));
    gpuErrchk(cudaMalloc(&b->d_maxMissed,
                         sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_maxNin,
                         sizeof(unsigned)));

    b->numNodes = 0;
    b->allocated = true;
}

void freeDeleteBuffers(DeleteBuffers* b) {
    if (!b->allocated) return;

    cudaFreeHost(b->h_delIds);
    cudaFree(b->d_delIds);
    cudaFree(b->d_visitedSets);
    cudaFree(b->d_visitedCounts);

    if (b->d_reverseEdges)   cudaFree(b->d_reverseEdges);
    if (b->d_reverseOffsets) cudaFree(b->d_reverseOffsets);
    if (b->d_reverseDegrees) cudaFree(b->d_reverseDegrees);
    if (b->d_reverseCounts)  cudaFree(b->d_reverseCounts);
    if (b->d_fillOverflow)   cudaFree(b->d_fillOverflow);

    cudaFree(b->d_totalMissed);
    cudaFree(b->d_totalNin);
    cudaFree(b->d_maxMissed);
    cudaFree(b->d_maxNin);

    freeGreedySearchBuffers(&b->gsBuffers);
    std::memset(b, 0, sizeof(DeleteBuffers));
}

// ============================================================================
// Section 11.4: exact reverse graph, two-pass CSR
// ============================================================================

__global__ void sec114CountIncomingKernel(
    const uint8_t* d_graph,
    const unsigned* d_deleted,
    unsigned* d_degrees,
    unsigned numNodes) {

    const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= numNodes) return;
    if (d_deleted && d_deleted[u]) return;

    const uint8_t* entry = d_graph + (size_t)u * graphEntrySize;
    const unsigned* degreePtr =
        reinterpret_cast<const unsigned*>(entry + D * sizeof(GVEC));
    const unsigned* nbrPtr = degreePtr + 1;

    unsigned degree = *degreePtr;
    if (degree > R) degree = R;

    for (unsigned j = 0; j < degree; ++j) {
        const unsigned v = nbrPtr[j];
        if (v >= numNodes || v == u) continue;
        atomicAdd(&d_degrees[v], 1u);
    }
}

__global__ void sec114FillIncomingKernel(
    const uint8_t* d_graph,
    const unsigned* d_deleted,
    const unsigned* d_offsets,
    const unsigned* d_degrees,
    unsigned* d_writePos,
    unsigned* d_reverseEdges,
    unsigned* d_fillOverflow,
    unsigned numNodes) {

    const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= numNodes) return;
    if (d_deleted && d_deleted[u]) return;

    const uint8_t* entry = d_graph + (size_t)u * graphEntrySize;
    const unsigned* degreePtr =
        reinterpret_cast<const unsigned*>(entry + D * sizeof(GVEC));
    const unsigned* nbrPtr = degreePtr + 1;

    unsigned degree = *degreePtr;
    if (degree > R) degree = R;

    for (unsigned j = 0; j < degree; ++j) {
        const unsigned v = nbrPtr[j];
        if (v >= numNodes || v == u) continue;

        const unsigned pos = atomicAdd(&d_writePos[v], 1u);
        if (pos >= d_degrees[v]) {
            atomicAdd(d_fillOverflow, 1u);
            continue;
        }

        d_reverseEdges[(size_t)d_offsets[v] + pos] = u;
    }
}

// Section 11.4 is INSTRUMENTATION, not part of the delete. It rebuilds the exact
// reverse graph over ALL nodes so sec114CompareIncomingKernel can report how many
// true in-neighbours GreedySearch missed; the repair itself (inNeighborRepairKernel)
// reads only d_visitedSets. Enable with FDA2_SEC114_DIAG=1.
//
// Off by default because at 100M it is both ruinous and unsafe:
//   * d_reverseEdges is sum(degree)*4B ~= 20 GB on top of the graph -> OOM on 80 GB
//     (this was the deep-100m failure at fda2_delete.cu:224), and
//   * the CSR offsets are 32-bit, so ~5e9 edges wrap past UINT_MAX and the fill
//     kernel writes out of bounds (this was the sift-100m illegal memory access).
static bool sec114DiagEnabled() {
    static const bool on = (getenv("FDA2_SEC114_DIAG") != nullptr);
    return on;
}

static void buildSection114ReverseCSR(UnifiedGraph* g,
                                      DeleteBuffers* bufs,
                                      cudaStream_t stream) {
    const unsigned n = g->numPoints;
    bufs->numNodes = n;
    if (n == 0) return;

    constexpr unsigned BLOCK = 256;
    const unsigned GRID = (n + BLOCK - 1) / BLOCK;

    // Pass 1: exact IN-degree counts.
    gpuErrchk(cudaMemsetAsync(bufs->d_reverseDegrees,
                              0,
                              (size_t)n * sizeof(unsigned),
                              stream));

    sec114CountIncomingKernel<<<GRID, BLOCK, 0, stream>>>(
        g->d_graph,
        g->d_deleted,
        bufs->d_reverseDegrees,
        n);

    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaStreamSynchronize(stream));

    // CPU prefix scan -> CSR offsets.
    std::vector<unsigned> h_degrees(n);
    std::vector<unsigned> h_offsets((size_t)n + 1);

    gpuErrchk(cudaMemcpy(h_degrees.data(),
                         bufs->d_reverseDegrees,
                         (size_t)n * sizeof(unsigned),
                         cudaMemcpyDeviceToHost));

    // Accumulate in 64-bit: sum(degree) exceeds UINT_MAX past ~86M nodes at R=64.
    uint64_t running = 0;
    for (unsigned v = 0; v < n; ++v) running += h_degrees[v];
    if (running > 0xFFFFFFFFull) {
        std::fprintf(stderr,
                     "[Section 11.4] %llu reverse edges exceeds the 32-bit CSR offset "
                     "range; skipping the diagnostic for this batch (n=%u)\n",
                     (unsigned long long)running, n);
        bufs->numNodes = 0;
        return;
    }

    h_offsets[0] = 0;
    for (unsigned v = 0; v < n; ++v) {
        h_offsets[(size_t)v + 1] = h_offsets[v] + h_degrees[v];
    }

    const size_t totalEdges = (size_t)h_offsets[n];
    const size_t maxEdges = (size_t)n * (size_t)R;

    if (totalEdges > maxEdges) {
        std::fprintf(stderr,
                     "[Section 11.4] invalid CSR size: totalEdges=%zu bound=%zu\n",
                     totalEdges, maxEdges);
        std::abort();
    }

    gpuErrchk(cudaMemcpy(bufs->d_reverseOffsets,
                         h_offsets.data(),
                         ((size_t)n + 1) * sizeof(unsigned),
                         cudaMemcpyHostToDevice));

    // Allocate exact contiguous CSR edge storage for this batch.
    if (bufs->d_reverseEdges) {
        gpuErrchk(cudaFree(bufs->d_reverseEdges));
        bufs->d_reverseEdges = nullptr;
    }

    if (totalEdges > 0) {
        gpuErrchk(cudaMalloc(&bufs->d_reverseEdges,
                             totalEdges * sizeof(unsigned)));
    }

    // Pass 2: fill exact CSR.
    gpuErrchk(cudaMemsetAsync(bufs->d_reverseCounts,
                              0,
                              (size_t)n * sizeof(unsigned),
                              stream));
    gpuErrchk(cudaMemsetAsync(bufs->d_fillOverflow,
                              0,
                              sizeof(unsigned),
                              stream));

    if (totalEdges > 0) {
        sec114FillIncomingKernel<<<GRID, BLOCK, 0, stream>>>(
            g->d_graph,
            g->d_deleted,
            bufs->d_reverseOffsets,
            bufs->d_reverseDegrees,
            bufs->d_reverseCounts,
            bufs->d_reverseEdges,
            bufs->d_fillOverflow,
            n);

        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaStreamSynchronize(stream));

        unsigned h_overflow = 0;
        gpuErrchk(cudaMemcpy(&h_overflow,
                             bufs->d_fillOverflow,
                             sizeof(unsigned),
                             cudaMemcpyDeviceToHost));
        if (h_overflow != 0) {
            std::fprintf(stderr,
                         "[Section 11.4] CSR fill overflow: %u\n",
                         h_overflow);
            std::abort();
        }
    }
}

// ============================================================================
// Section 11.4 comparison: exact N_in vs GreedySearch N'_in
// ============================================================================

__global__ void sec114CompareIncomingKernel(
    const unsigned* d_reverseEdges,
    const unsigned* d_reverseOffsets,
    const unsigned* d_reverseDegrees,
    const unsigned* d_visitedSets,
    const unsigned* d_visitedCounts,
    const unsigned* d_delIds,
    unsigned batchSize,
    unsigned numNodes,
    unsigned long long* d_totalMissed,
    unsigned long long* d_totalNin,
    unsigned* d_maxMissed,
    unsigned* d_maxNin) {

    const unsigned b = blockIdx.x;
    if (b >= batchSize || threadIdx.x != 0) return;

    const unsigned p = d_delIds[b];
    if (p >= numNodes) return;

    const unsigned begin = d_reverseOffsets[p];
    const unsigned nin = d_reverseDegrees[p];

    unsigned visited = d_visitedCounts[b];
    if (visited > MAX_PARENTS_PERQUERY)
        visited = MAX_PARENTS_PERQUERY;

    const unsigned* visitedSet =
        d_visitedSets + (size_t)b * MAX_PARENTS_PERQUERY;

    unsigned missed = 0;

    for (unsigned i = 0; i < nin; ++i) {
        const unsigned u = d_reverseEdges[(size_t)begin + i];
        bool found = false;

        for (unsigned j = 0; j < visited; ++j) {
            if (visitedSet[j] == u) {
                found = true;
                break;
            }
        }

        if (!found) ++missed;
    }

    atomicAdd(d_totalMissed, (unsigned long long)missed);
    atomicAdd(d_totalNin, (unsigned long long)nin);
    atomicMax(d_maxMissed, missed);
    atomicMax(d_maxNin, nin);
}

// ============================================================================
// Existing Algorithm 5 device helpers
// ============================================================================

__device__ __forceinline__
void closestCCandidates(const uint8_t* d_graph,
                        const GVEC* xv,
                        const unsigned* cands,
                        unsigned nCands,
                        const unsigned* d_deleted,
                        unsigned excl1,
                        unsigned excl2,
                        unsigned* out,
                        unsigned* outN) {

    float bD[DEL_C];
    unsigned bI[DEL_C];
    unsigned n = 0;

    for (unsigned j = 0; j < nCands; ++j) {
        const unsigned cid = cands[j];
        if (cid == 0xFFFFFFFFu || cid == excl1 || cid == excl2) continue;
        if (d_deleted && d_deleted[cid]) continue;

        const GVEC* cv = reinterpret_cast<const GVEC*>(
            d_graph + (size_t)cid * graphEntrySize);

        float d = 0.0f;
        for (unsigned t = 0; t < D; ++t) {
            const float df = xv[t] - cv[t];
            d += df * df;
        }

        if (n < DEL_C) {
            unsigned pos = n;
            while (pos > 0 && bD[pos - 1] > d) {
                bD[pos] = bD[pos - 1];
                bI[pos] = bI[pos - 1];
                --pos;
            }
            bD[pos] = d;
            bI[pos] = cid;
            ++n;
        } else if (d < bD[DEL_C - 1]) {
            unsigned pos = DEL_C - 1;
            while (pos > 0 && bD[pos - 1] > d) {
                bD[pos] = bD[pos - 1];
                bI[pos] = bI[pos - 1];
                --pos;
            }
            bD[pos] = d;
            bI[pos] = cid;
        }
    }

    for (unsigned i = 0; i < n; ++i) out[i] = bI[i];
    *outN = n;
}

__device__ __forceinline__
void markDirty(unsigned v,
              uint8_t* d_dirtyMark,
              unsigned* d_dirtyList,
              unsigned* d_dirtyCount,
              unsigned dirtyCap) {

    if (atomicCAS_u8(&d_dirtyMark[v], 0u, 1u) == 0u) {
        const unsigned idx = atomicAdd(d_dirtyCount, 1u);
        if (idx < dirtyCap) d_dirtyList[idx] = v;
        else atomicSub(d_dirtyCount, 1u);
    }
}

__device__ __forceinline__
void appendAddition(unsigned v,
                    unsigned addId,
                    unsigned* d_addScratch,
                    unsigned* d_addScratchCount,
                    uint8_t* d_dirtyMark,
                    unsigned* d_dirtyList,
                    unsigned* d_dirtyCount,
                    unsigned dirtyCap) {

    if (v == addId) return;

    const unsigned slot = atomicAdd(&d_addScratchCount[v], 1u);
    if (slot < P_EXTRA)
        d_addScratch[(size_t)v * P_EXTRA + slot] = addId;
    else
        atomicSub(&d_addScratchCount[v], 1u);

    markDirty(v, d_dirtyMark, d_dirtyList, d_dirtyCount, dirtyCap);
}

__device__ __forceinline__
void appendAdditions(unsigned v,
                     const unsigned* adds,
                     unsigned n,
                     unsigned* d_addScratch,
                     unsigned* d_addScratchCount,
                     uint8_t* d_dirtyMark,
                     unsigned* d_dirtyList,
                     unsigned* d_dirtyCount,
                     unsigned dirtyCap) {

    unsigned m = 0;
    unsigned tmp[DEL_C];

    for (unsigned i = 0; i < n; ++i)
        if (adds[i] != v) tmp[m++] = adds[i];

    if (m == 0) return;

    const unsigned base = atomicAdd(&d_addScratchCount[v], m);
    unsigned wrote = 0;

    for (unsigned i = 0;
         i < m && base + i < P_EXTRA;
         ++i) {
        d_addScratch[(size_t)v * P_EXTRA + base + i] = tmp[i];
        ++wrote;
    }

    if (wrote < m)
        atomicSub(&d_addScratchCount[v], m - wrote);

    markDirty(v, d_dirtyMark, d_dirtyList, d_dirtyCount, dirtyCap);
}

// ============================================================================
// Existing Algorithm 5 repair kernels
// ============================================================================

__global__ void inNeighborRepairKernel(
    uint8_t* d_graph,
    const unsigned* d_deleted,
    const unsigned* d_visitedSets,
    const unsigned* d_visitedCounts,
    const unsigned* d_worklist,
    const unsigned* d_worklistCount,
    unsigned worklistStride,
    const unsigned* d_delIds,
    unsigned batchSize,
    unsigned* d_addScratch,
    unsigned* d_addScratchCount,
    uint8_t* d_dirtyMark,
    unsigned* d_dirtyList,
    unsigned* d_dirtyCount,
    unsigned dirtyCap) {

    const unsigned bIdx = blockIdx.x;
    if (bIdx >= batchSize) return;

    const unsigned p = d_delIds[bIdx];
    unsigned nC = d_worklistCount[bIdx];
    if (nC > DEL_K) nC = DEL_K;

    const unsigned* cands =
        d_worklist + (size_t)bIdx * worklistStride;

    unsigned visited = d_visitedCounts[bIdx];
    if (visited > MAX_PARENTS_PERQUERY)
        visited = MAX_PARENTS_PERQUERY;

    for (unsigned vi = threadIdx.x;
         vi < visited;
         vi += blockDim.x) {

        const unsigned z =
            d_visitedSets[(size_t)bIdx * MAX_PARENTS_PERQUERY + vi];

        if (z == p) continue;
        if (d_deleted && d_deleted[z]) continue;

        unsigned* degPtr = reinterpret_cast<unsigned*>(
            d_graph + (size_t)z * graphEntrySize + D * sizeof(GVEC));
        unsigned* nbrPtr = degPtr + 1;

        unsigned dz = *degPtr;
        if (dz > R) dz = R;

        bool isIn = false;
        for (unsigned i = 0; i < dz; ++i) {
            if (nbrPtr[i] == p) {
                isIn = true;
                break;
            }
        }
        if (!isIn) continue;

        const GVEC* xz = reinterpret_cast<const GVEC*>(
            d_graph + (size_t)z * graphEntrySize);

        unsigned cz[DEL_C];
        unsigned ncz = 0;

        closestCCandidates(d_graph, xz, cands, nC,
                           d_deleted, p, z, cz, &ncz);

        appendAdditions(z, cz, ncz,
                        d_addScratch, d_addScratchCount,
                        d_dirtyMark, d_dirtyList,
                        d_dirtyCount, dirtyCap);

        // z must be merged even if ncz == 0, so p is removed from N_out(z).
        markDirty(z, d_dirtyMark, d_dirtyList,
                  d_dirtyCount, dirtyCap);
    }
}

__global__ void outNeighborRepairKernel(
    uint8_t* d_graph,
    const unsigned* d_deleted,
    const unsigned* d_worklist,
    const unsigned* d_worklistCount,
    unsigned worklistStride,
    const unsigned* d_delIds,
    unsigned batchSize,
    unsigned* d_addScratch,
    unsigned* d_addScratchCount,
    uint8_t* d_dirtyMark,
    unsigned* d_dirtyList,
    unsigned* d_dirtyCount,
    unsigned dirtyCap) {

    const unsigned bIdx = blockIdx.x;
    if (bIdx >= batchSize) return;

    const unsigned p = d_delIds[bIdx];
    unsigned nC = d_worklistCount[bIdx];
    if (nC > DEL_K) nC = DEL_K;

    const unsigned* cands =
        d_worklist + (size_t)bIdx * worklistStride;

    unsigned* pDeg = reinterpret_cast<unsigned*>(
        d_graph + (size_t)p * graphEntrySize + D * sizeof(GVEC));
    unsigned* pNbr = pDeg + 1;

    unsigned dp = *pDeg;
    if (dp > R) dp = R;

    for (unsigned wi = threadIdx.x;
         wi < dp;
         wi += blockDim.x) {

        const unsigned w = pNbr[wi];
        if (w == p) continue;
        if (d_deleted && d_deleted[w]) continue;

        const GVEC* xw = reinterpret_cast<const GVEC*>(
            d_graph + (size_t)w * graphEntrySize);

        unsigned cw[DEL_C];
        unsigned ncw = 0;

        closestCCandidates(d_graph, xw, cands, nC,
                           d_deleted, p, w, cw, &ncw);

        for (unsigned i = 0; i < ncw; ++i) {
            appendAddition(cw[i], w,
                           d_addScratch, d_addScratchCount,
                           d_dirtyMark, d_dirtyList,
                           d_dirtyCount, dirtyCap);
        }
    }
}

__global__ void pruneUpdatedKernel(
    uint8_t* d_graph,
    const unsigned* d_deleted,
    unsigned* d_addScratch,
    unsigned* d_addScratchCount,
    uint8_t* d_dirtyMark,
    const unsigned* d_dirtyList,
    const unsigned* d_dirtyCount,
    float alpha) {

    constexpr unsigned MAX_C = R + P_EXTRA;
    constexpr unsigned SORT_CAP = fda2NextPow2(MAX_C);

    __shared__ unsigned cands[SORT_CAP];
    __shared__ float dists[SORT_CAP];
    __shared__ unsigned nCands;
    __shared__ unsigned selected[R];
    __shared__ unsigned nSel;
    __shared__ float anchorVec[D];
    __shared__ bool reject;

    const unsigned totalDirty = *d_dirtyCount;

    for (unsigned b = blockIdx.x;
         b < totalDirty;
         b += gridDim.x) {

        const unsigned v = d_dirtyList[b];

        if (d_deleted && d_deleted[v]) {
            if (threadIdx.x == 0) {
                d_addScratchCount[v] = 0;
                d_dirtyMark[v] = 0;
            }
            __syncthreads();
            continue;
        }

        uint8_t* entry = d_graph + (size_t)v * graphEntrySize;
        const GVEC* vVec = reinterpret_cast<const GVEC*>(entry);
        unsigned* degPtr = reinterpret_cast<unsigned*>(
            entry + D * sizeof(GVEC));
        unsigned* nbrPtr = degPtr + 1;

        unsigned dv = *degPtr;
        if (dv > R) dv = R;

        unsigned addN = d_addScratchCount[v];
        if (addN > P_EXTRA) addN = P_EXTRA;

        for (unsigned i = threadIdx.x;
             i < D;
             i += blockDim.x) {
            anchorVec[i] = vVec[i];
        }

        if (threadIdx.x == 0) {
            nCands = 0;

            for (unsigned i = 0; i < dv; ++i) {
                const unsigned nb = nbrPtr[i];
                if (nb == v) continue;
                if (d_deleted && d_deleted[nb]) continue;

                bool dup = false;
                for (unsigned c = 0; c < nCands; ++c) {
                    if (cands[c] == nb) {
                        dup = true;
                        break;
                    }
                }

                if (!dup && nCands < MAX_C)
                    cands[nCands++] = nb;
            }

            for (unsigned i = 0; i < addN; ++i) {
                const unsigned m =
                    d_addScratch[(size_t)v * P_EXTRA + i];
                if (m == v) continue;
                if (d_deleted && d_deleted[m]) continue;

                bool dup = false;
                for (unsigned c = 0; c < nCands; ++c) {
                    if (cands[c] == m) {
                        dup = true;
                        break;
                    }
                }

                if (!dup && nCands < MAX_C)
                    cands[nCands++] = m;
            }
        }

        __syncthreads();

        const unsigned total =
            nCands > MAX_C ? MAX_C : nCands;

        if (total <= R) {
            if (threadIdx.x == 0)
                *degPtr = total;

            __syncthreads();

            for (unsigned i = threadIdx.x;
                 i < total;
                 i += blockDim.x) {
                nbrPtr[i] = cands[i];
            }
        } else {
            robustPruneBANG<SORT_CAP>(
                d_graph,
                anchorVec,
                cands,
                dists,
                total,
                alpha,
                R,
                selected,
                &nSel,
                &reject);

            if (threadIdx.x == 0)
                *degPtr = nSel;

            __syncthreads();

            for (unsigned i = threadIdx.x;
                 i < nSel;
                 i += blockDim.x) {
                nbrPtr[i] = selected[i];
            }
        }

        __syncthreads();

        if (threadIdx.x == 0) {
            d_addScratchCount[v] = 0;
            d_dirtyMark[v] = 0;
        }

        __syncthreads();
    }
}

__global__ void tombstoneDeletedKernel(
    uint8_t* d_graph,
    const unsigned* d_delIds,
    unsigned batchSize) {

    const unsigned i =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= batchSize) return;

    const unsigned p = d_delIds[i];

    unsigned* degPtr = reinterpret_cast<unsigned*>(
        d_graph + (size_t)p * graphEntrySize + D * sizeof(GVEC));

    *degPtr = 0;
}

// ============================================================================
// Driver
// ============================================================================

unsigned deleteBatch(UnifiedGraph* g,
                     const unsigned* h_delIds,
                     unsigned batchSize,
                     unsigned searchL,
                     float alpha,
                     DeleteBuffers* bufs,
                     cudaStream_t stream) {

    if (batchSize == 0) return 0;
    (void)searchL;

    setRuntimeMedoid(g->medoid, stream);

    for (unsigned i = 0; i < batchSize; ++i)
        bufs->h_delIds[i] = h_delIds[i];

    gpuErrchk(cudaMemcpyAsync(
        bufs->d_delIds,
        bufs->h_delIds,
        (size_t)batchSize * sizeof(unsigned),
        cudaMemcpyHostToDevice,
        stream));

    // Section 11.4: exact reverse graph at the beginning of this delete batch
    // (diagnostic only -- see sec114DiagEnabled).
    if (sec114DiagEnabled())
        buildSection114ReverseCSR(g, bufs, stream);

    // Existing Algorithm 5 ordering starts here.
    markDeletedBatch(
        g,
        bufs->d_delIds,
        batchSize,
        stream);

    gpuErrchk(cudaMemsetAsync(
        bufs->d_visitedCounts,
        0,
        (size_t)batchSize * sizeof(unsigned),
        stream));

    greedySearchNoSyncPrealloc(
        g->d_graph,
        nullptr,
        bufs->d_visitedSets,
        bufs->d_visitedCounts,
        0,
        batchSize,
        DEL_LD,
        g->d_deleted,
        &bufs->gsBuffers,
        stream,
        bufs->d_delIds);

    // Section 11.4 comparison (diagnostic only; needs the full reverse CSR).
    if (sec114DiagEnabled() && bufs->numNodes > 0) {
    gpuErrchk(cudaMemsetAsync(
        bufs->d_totalMissed,
        0,
        sizeof(unsigned long long),
        stream));
    gpuErrchk(cudaMemsetAsync(
        bufs->d_totalNin,
        0,
        sizeof(unsigned long long),
        stream));
    gpuErrchk(cudaMemsetAsync(
        bufs->d_maxMissed,
        0,
        sizeof(unsigned),
        stream));
    gpuErrchk(cudaMemsetAsync(
        bufs->d_maxNin,
        0,
        sizeof(unsigned),
        stream));

    sec114CompareIncomingKernel<<<batchSize, 1, 0, stream>>>(
        bufs->d_reverseEdges,
        bufs->d_reverseOffsets,
        bufs->d_reverseDegrees,
        bufs->d_visitedSets,
        bufs->d_visitedCounts,
        bufs->d_delIds,
        batchSize,
        bufs->numNodes,
        bufs->d_totalMissed,
        bufs->d_totalNin,
        bufs->d_maxMissed,
        bufs->d_maxNin);

    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
    }

    // Existing repair path.
    gpuErrchk(cudaMemsetAsync(
        g->d_dirtyCount,
        0,
        sizeof(unsigned),
        stream));

    inNeighborRepairKernel<<<batchSize, 128, 0, stream>>>(
        g->d_graph,
        g->d_deleted,
        bufs->d_visitedSets,
        bufs->d_visitedCounts,
        bufs->gsBuffers.d_worklist,
        bufs->gsBuffers.d_worklistCount,
        DEL_LD,
        bufs->d_delIds,
        batchSize,
        g->d_addScratch,
        g->d_addScratchCount,
        g->d_dirtyMark,
        g->d_dirtyList,
        g->d_dirtyCount,
        g->dirtyCap);

    outNeighborRepairKernel<<<batchSize, 64, 0, stream>>>(
        g->d_graph,
        g->d_deleted,
        bufs->gsBuffers.d_worklist,
        bufs->gsBuffers.d_worklistCount,
        DEL_LD,
        bufs->d_delIds,
        batchSize,
        g->d_addScratch,
        g->d_addScratchCount,
        g->d_dirtyMark,
        g->d_dirtyList,
        g->d_dirtyCount,
        g->dirtyCap);

    pruneUpdatedKernel<<<DEL_MERGE_GRID, 128, 0, stream>>>(
        g->d_graph,
        g->d_deleted,
        g->d_addScratch,
        g->d_addScratchCount,
        g->d_dirtyMark,
        g->d_dirtyList,
        g->d_dirtyCount,
        alpha);

    {
        const unsigned threads = 256;
        const unsigned blocks =
            (batchSize + threads - 1) / threads;

        tombstoneDeletedKernel<<<blocks, threads, 0, stream>>>(
            g->d_graph,
            bufs->d_delIds,
            batchSize);
    }

    gpuErrchk(cudaMemsetAsync(
        g->d_dirtyMark,
        0,
        (size_t)g->capacity * sizeof(uint8_t),
        stream));

    gpuErrchk(cudaGetLastError());

    // Copy Section 11.4 statistics to host.
    unsigned long long h_totalMissed = 0;
    unsigned long long h_totalNin = 0;
    unsigned h_maxMissed = 0;
    unsigned h_maxNin = 0;

    gpuErrchk(cudaMemcpyAsync(
        &h_totalMissed,
        bufs->d_totalMissed,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost,
        stream));

    gpuErrchk(cudaMemcpyAsync(
        &h_totalNin,
        bufs->d_totalNin,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost,
        stream));

    gpuErrchk(cudaMemcpyAsync(
        &h_maxMissed,
        bufs->d_maxMissed,
        sizeof(unsigned),
        cudaMemcpyDeviceToHost,
        stream));

    gpuErrchk(cudaMemcpyAsync(
        &h_maxNin,
        bufs->d_maxNin,
        sizeof(unsigned),
        cudaMemcpyDeviceToHost,
        stream));

    gpuErrchk(cudaStreamSynchronize(stream));

    const double avgMissed =
        batchSize ? (double)h_totalMissed / (double)batchSize : 0.0;
    const double avgNin =
        batchSize ? (double)h_totalNin / (double)batchSize : 0.0;
    const double missRate =
        h_totalNin ? (double)h_totalMissed / (double)h_totalNin : 0.0;

    std::printf(
        "\n[Delete / Section 11.4 exact reverse-graph statistics]\n"
        "  Batch size       : %u\n"
        "  Total #missed    : %llu\n"
        "  Avg #missed      : %.6f\n"
        "  Max #missed      : %u\n"
        "  Avg N_in         : %.6f\n"
        "  Max N_in         : %u\n"
        "  Miss rate        : %.6f (%.2f%%)\n",
        batchSize,
        h_totalMissed,
        avgMissed,
        h_maxMissed,
        avgNin,
        h_maxNin,
        missRate,
        100.0 * missRate);

    // Variable-sized CSR edge storage is used only for this delete batch.
    if (bufs->d_reverseEdges) {
        gpuErrchk(cudaFree(bufs->d_reverseEdges));
        bufs->d_reverseEdges = nullptr;
    }

    return batchSize;
}

} // namespace fda2
