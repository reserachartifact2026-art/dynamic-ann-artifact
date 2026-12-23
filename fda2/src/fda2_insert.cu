// CUB must come before vamana.h (pulled in via fda2_insert.h): vamana.h #defines N, D and R.
#include <cub/cub.cuh>

#include "fda2_insert.h"
#include "fda2_prune.cuh"
#include <cstring>
#include <cstdio>

extern int g_greedyTag;   // DEBUG: defined (global scope) in baseline_src/greedySearch.cu

namespace fda2 {

// ============================================================================
// Buffers
// ============================================================================
void allocateInsertBuffers(InsertBuffers* b, unsigned maxBatch, unsigned greedyBatch) {
    b->maxBatch = maxBatch;
    gpuErrchk(cudaMallocHost(&b->h_vectors,  (size_t)maxBatch * D * sizeof(GVEC)));
    gpuErrchk(cudaMallocHost(&b->h_pointIds, (size_t)maxBatch * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_vectors,  (size_t)maxBatch * D * sizeof(GVEC)));
    gpuErrchk(cudaMalloc(&b->d_pointIds, (size_t)maxBatch * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_visitedSets,
                          (size_t)maxBatch * MAX_PARENTS_PERQUERY * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_visitedCounts, (size_t)maxBatch * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_revSrc, (size_t)maxBatch * R * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_revDst, (size_t)maxBatch * R * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_revCount, sizeof(unsigned)));
    // Batch-local reverse-edge candidates: the (target, source) pairs sorted by
    // target, one run per dirty target (replaces a capacity x P scratch).
    const size_t maxPairs = (size_t)maxBatch * R;
    gpuErrchk(cudaMalloc(&b->d_revSrcSorted, maxPairs * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_revDstSorted, maxPairs * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_runLen, maxPairs * sizeof(unsigned)));
    gpuErrchk(cudaMalloc(&b->d_runOff, maxPairs * sizeof(unsigned)));
    size_t sortBytes = 0, rleBytes = 0, scanBytes = 0;
    gpuErrchk(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, b->d_revSrc, b->d_revSrcSorted,
                                              b->d_revDst, b->d_revDstSorted, (int)maxPairs));
    gpuErrchk(cub::DeviceRunLengthEncode::Encode(nullptr, rleBytes, b->d_revSrcSorted, b->d_revSrc,
                                                 b->d_runLen, b->d_revCount, (int)maxPairs));
    gpuErrchk(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, b->d_runLen, b->d_runOff, (int)maxPairs));
    b->cubTmpBytes = sortBytes > rleBytes ? sortBytes : rleBytes;
    if (scanBytes > b->cubTmpBytes) b->cubTmpBytes = scanBytes;
    gpuErrchk(cudaMalloc(&b->d_cubTmp, b->cubTmpBytes + 1));
    gpuErrchk(cudaMallocHost(&b->h_revCount, sizeof(unsigned)));
    // Sized for the larger of the insert and query batches: the search phase
    // borrows these (see allocateSearchBuffers), as the phases never overlap.
    allocateGreedySearchBuffers(&b->gsBuffers, greedyBatch > maxBatch ? greedyBatch : maxBatch);
    b->allocated = true;
}

void freeInsertBuffers(InsertBuffers* b) {
    if (!b->allocated) return;
    cudaFreeHost(b->h_vectors);
    cudaFreeHost(b->h_pointIds);
    cudaFree(b->d_vectors);
    cudaFree(b->d_pointIds);
    cudaFree(b->d_visitedSets);
    cudaFree(b->d_visitedCounts);
    cudaFree(b->d_revSrc);
    cudaFree(b->d_revDst);
    cudaFree(b->d_revCount);
    cudaFree(b->d_revSrcSorted);
    cudaFree(b->d_revDstSorted);
    cudaFree(b->d_runLen);
    cudaFree(b->d_runOff);
    cudaFree(b->d_cubTmp);
    cudaFreeHost(b->h_revCount);
    freeGreedySearchBuffers(&b->gsBuffers);
    b->allocated = false;
}

// ============================================================================
// Kernel: write each new node's vector into its slot, zero its degree.
// ============================================================================
__global__ void writeNewVectorsKernel(uint8_t* d_graph,
                                       const GVEC*     d_vectors,
                                       const unsigned* d_pointIds,
                                       unsigned batchSize)
{
    unsigned i = blockIdx.x;
    if (i >= batchSize) return;
    unsigned slot = d_pointIds[i];
    GVEC* dst = (GVEC*)(d_graph + (size_t)slot * graphEntrySize);
    const GVEC* src = d_vectors + (size_t)i * D;
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
    if (threadIdx.x == 0) {
        unsigned* deg = (unsigned*)(d_graph + (size_t)slot * graphEntrySize
                                     + D*sizeof(GVEC));
        *deg = 0;
    }
}

// ============================================================================
// Step 1+2: forward-edge selection. One block per new node.
// Gather the greedy visited set → sort by distance → single common RobustPrune
// (blockAlphaRNG) → write the new node's R forward neighbors.
// ============================================================================
__global__ void robustPruneForwardKernel(
    uint8_t*        d_graph,
    const unsigned* d_deleted,
    const GVEC*     d_newVectors,     // [B × D]
    const unsigned* d_visitedSets,    // [B × MAX_PARENTS_PERQUERY]
    const unsigned* d_visitedCounts,  // [B]
    const unsigned* d_pointIds,       // [B]
    unsigned B, float alpha)
{
    unsigned i = blockIdx.x;
    if (i >= B) return;

    unsigned slot = d_pointIds[i];
    const GVEC* myVec = d_newVectors + (size_t)i * D;
    unsigned visited = d_visitedCounts[i];
    if (visited > MAX_PARENTS_PERQUERY) visited = MAX_PARENTS_PERQUERY;

    __shared__ float    anchorVec[D];
    __shared__ unsigned cands[MAX_PARENTS_PERQUERY];
    __shared__ float    dists[MAX_PARENTS_PERQUERY];
    __shared__ unsigned nCands;
    __shared__ unsigned selected[R];
    __shared__ unsigned nSel;
    __shared__ bool     reject;

    if (threadIdx.x == 0) { nCands = 0; nSel = 0; }
    // Cache the anchor (new node) vector in shared mem for the BANG distances.
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) anchorVec[d] = myVec[d];
    __syncthreads();

    // Collect visited set (drop self, sentinels, deleted).
    for (unsigned ix = threadIdx.x; ix < visited; ix += blockDim.x) {
        unsigned c = d_visitedSets[(size_t)i * MAX_PARENTS_PERQUERY + ix];
        if (c == slot || c == 0xFFFFFFFFu) continue;
        if (d_deleted && d_deleted[c]) continue;
        unsigned s = atomicAdd(&nCands, 1u);
        if (s < MAX_PARENTS_PERQUERY) cands[s] = c;
    }
    __syncthreads();
    unsigned total = nCands;
    if (total > MAX_PARENTS_PERQUERY) total = MAX_PARENTS_PERQUERY;

    // Single common RobustPrune (BANG exact-distance style: dists + sort + α-RNG).
    // MAX_PARENTS_PERQUERY is already required power-of-2 (see vamana.h), so
    // it's used directly as the bitonic sort's padded capacity.
    robustPruneBANG<MAX_PARENTS_PERQUERY>(d_graph, anchorVec, cands, dists, total, alpha, R,
                    selected, &nSel, &reject);

    // Write forward adjacency.
    unsigned* degPtr = (unsigned*)(d_graph + (size_t)slot * graphEntrySize
                                    + D*sizeof(GVEC));
    unsigned* nbrPtr = degPtr + 1;
    if (threadIdx.x == 0) *degPtr = nSel;
    __syncthreads();
    for (unsigned ix = threadIdx.x; ix < nSel; ix += blockDim.x) nbrPtr[ix] = selected[ix];
}

// ============================================================================
// Step 3a: collect (target = NN, source = new node) reverse-edge pairs from
// each new node's freshly-written forward adjacency.
// ============================================================================
__global__ void collectReverseEdgesKernel(uint8_t* d_graph,
                                          const unsigned* d_pointIds,
                                          unsigned batchSize,
                                          unsigned* d_revSrc,
                                          unsigned* d_revDst,
                                          unsigned* d_revCount)
{
    unsigned i = blockIdx.x;
    if (i >= batchSize) return;
    unsigned newId = d_pointIds[i];
    unsigned* degPtr = (unsigned*)(d_graph + (size_t)newId * graphEntrySize
                                    + D*sizeof(GVEC));
    unsigned* nbrPtr = degPtr + 1;
    unsigned degree = *degPtr;
    if (threadIdx.x < degree) {
        unsigned target = nbrPtr[threadIdx.x];
        unsigned idx = atomicAdd(d_revCount, 1u);
        d_revSrc[idx] = target;     // NN (reverse-edge target)
        d_revDst[idx] = newId;      // new node (reverse-edge source)
    }
}

// ============================================================================
// Step 3b: group the reverse-edge candidates by target (host side, insertBatch):
// sort the (target, source) pairs by target, run-length encode the targets into
// the dirty list, prefix-sum the run lengths into candidate offsets. Each dirty
// target is pruned once, with up to P_EXTRA of its candidates (the first ones in
// the stable sort order), as with the former capacity x P scratch.
// ============================================================================

__global__ void capCandidatesKernel(unsigned* d_runLen, const unsigned* d_numRuns) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < *d_numRuns && d_runLen[i] > P_EXTRA) d_runLen[i] = P_EXTRA;
}

// ============================================================================
// Step 4: prune affected adjacency lists back to R. One block per dirty node u.
//   candidate set = u's existing ≤R neighbors  ∪  u's ≤P scratch candidates
//   if |candidates| ≤ R → keep all (no prune)
//   else                → sort by dist(u, c) ascending, single common
//                         RobustPrune → R
// ============================================================================
__global__ void pruneAddScratchKernel(
    uint8_t*  d_graph,
    const unsigned* d_deleted,
    const unsigned* d_candSrc,     // sources, grouped by target
    const unsigned* d_candOff,     // [dirty] first candidate of dirty target b
    const unsigned* d_candLen,     // [dirty] number of candidates of dirty target b
    const unsigned* d_dirtyList,
    const unsigned* d_dirtyCount,
    float alpha)
{
    unsigned b = blockIdx.x;
    if (b >= *d_dirtyCount) return;
    unsigned u = d_dirtyList[b];

    // Defensive: a deleted node needs no maintenance.
    if (d_deleted && d_deleted[u]) return;

    uint8_t* entry = d_graph + (size_t)u * graphEntrySize;
    const GVEC* uVec = (const GVEC*)entry;
    unsigned* degPtr = (unsigned*)(entry + D*sizeof(GVEC));
    unsigned* nbrPtr = degPtr + 1;
    unsigned degU = *degPtr;
    if (degU > R) degU = R;

    const unsigned* scratch = d_candSrc + d_candOff[b];
    unsigned scratchN = d_candLen[b];
    if (scratchN > P_EXTRA) scratchN = P_EXTRA;

    constexpr unsigned MAX_C = R + P_EXTRA;
    // SORT_CAP: bitonic sort needs a power-of-two-sized scratch >= MAX_C; for
    // the default config (R=64, P_EXTRA=64) MAX_C is already 128 (a power of
    // two), so this adds no shared-memory cost. Only a non-default P_EXTRA
    // that leaves MAX_C non-power-of-two grows the arrays (still safe).
    constexpr unsigned SORT_CAP = fda2NextPow2(MAX_C);
    __shared__ unsigned cands[SORT_CAP];
    __shared__ float    dists[SORT_CAP];
    __shared__ unsigned nCands;
    __shared__ unsigned selected[R];
    __shared__ unsigned nSel;
    __shared__ float    anchorVec[D];
    __shared__ bool     reject;

    if (threadIdx.x == 0) nCands = 0;
    __syncthreads();

    // Existing neighbors first (preserve them; they are never deleted-targets
    // because the new node's greedy skipped deleted nodes).
    for (unsigned i = threadIdx.x; i < degU; i += blockDim.x) {
        unsigned s = atomicAdd(&nCands, 1u);
        if (s < MAX_C) cands[s] = nbrPtr[i];
    }
    __syncthreads();
    unsigned baseCount = nCands;
    if (baseCount > MAX_C) baseCount = MAX_C;

    // Append scratch candidates, deduped against existing + each other.
    // Single-thread dedup loop — small (≤ P_EXTRA).
    if (threadIdx.x == 0) {
        for (unsigned i = 0; i < scratchN; i++) {
            unsigned src = scratch[i];
            if (src == u) continue;
            bool dup = false;
            for (unsigned c = 0; c < nCands && c < MAX_C; c++) {
                if (cands[c] == src) { dup = true; break; }
            }
            if (!dup && nCands < MAX_C) { cands[nCands] = src; nCands++; }
        }
    }
    __syncthreads();
    unsigned total = nCands;
    if (total > MAX_C) total = MAX_C;

    if (total <= R) {
        // Keep all — no prune needed (adjacency did not grow beyond R).
        if (threadIdx.x == 0) *degPtr = total;
        __syncthreads();
        for (unsigned i = threadIdx.x; i < total; i += blockDim.x) nbrPtr[i] = cands[i];
        return;
    }

    // Cache u's vector, then single common RobustPrune → R (BANG style).
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) anchorVec[d] = uVec[d];
    __syncthreads();
    robustPruneBANG<SORT_CAP>(d_graph, anchorVec, cands, dists, total, alpha, R,
                    selected, &nSel, &reject);

    if (threadIdx.x == 0) *degPtr = nSel;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < nSel; i += blockDim.x) nbrPtr[i] = selected[i];
}

// ============================================================================
// Driver
// ============================================================================
unsigned insertBatch(UnifiedGraph* g,
                     const float*    h_newVectors,
                     const unsigned* h_newIds,
                     unsigned        batchSize,
                     unsigned        searchL,
                     float           alpha,
                     InsertBuffers*  bufs,
                     cudaStream_t    stream,
                     ReverseCsr*     rcsr)
{
    if (batchSize == 0) return 0;

    // The reverse graph must describe the graph before this batch touches it.
    if (rcsr) rcsrInsertBegin(rcsr, g, stream);

    // Greedy entry point: always the current (live) medoid.
    setRuntimeMedoid(g->medoid, stream);

    // Pack host buffers.
    for (size_t _i=0;_i<(size_t)batchSize*D;_i++) bufs->h_vectors[_i]=(GVEC)h_newVectors[_i];
    for (unsigned i = 0; i < batchSize; i++) bufs->h_pointIds[i] = h_newIds[i];

    gpuErrchk(cudaMemcpyAsync(bufs->d_vectors, bufs->h_vectors,
                              (size_t)batchSize * D * sizeof(GVEC),
                              cudaMemcpyHostToDevice, stream));
    gpuErrchk(cudaMemcpyAsync(bufs->d_pointIds, bufs->h_pointIds,
                              (size_t)batchSize * sizeof(unsigned),
                              cudaMemcpyHostToDevice, stream));

    // Step 0: materialize new nodes (vector + degree 0).
    writeNewVectorsKernel<<<batchSize, BLOCK_D, 0, stream>>>(
        g->d_graph, bufs->d_vectors, bufs->d_pointIds, batchSize);

    // Step 1: greedy search for each new node (lock-free; phased — no concurrent
    // writers during the insert greedy). Skips deleted nodes via g->d_deleted.
    gpuErrchk(cudaMemsetAsync(bufs->d_visitedCounts, 0,
                              (size_t)batchSize * sizeof(unsigned), stream));
    g_greedyTag = 0;   // DEBUG: tag insert greedy
    greedySearchNoSyncPrealloc(
        g->d_graph, bufs->d_vectors,
        bufs->d_visitedSets, bufs->d_visitedCounts,
        /*batchStart*/ 0, batchSize, searchL,
        g->d_deleted, &bufs->gsBuffers, stream);

    // Step 2: forward edges (RobustPrune the visited set → R).
    robustPruneForwardKernel<<<batchSize, BLOCK_D, 0, stream>>>(
        g->d_graph, g->d_deleted, bufs->d_vectors,
        bufs->d_visitedSets, bufs->d_visitedCounts, bufs->d_pointIds,
        batchSize, alpha);

    // Step 3a: collect reverse-edge pairs.
    gpuErrchk(cudaMemsetAsync(bufs->d_revCount, 0, sizeof(unsigned), stream));
    collectReverseEdgesKernel<<<batchSize, R, 0, stream>>>(
        g->d_graph, bufs->d_pointIds, batchSize,
        bufs->d_revSrc, bufs->d_revDst, bufs->d_revCount);

    // Step 3b: group the candidates by target; the targets become the dirty list.
    gpuErrchk(cudaMemcpyAsync(bufs->h_revCount, bufs->d_revCount, sizeof(unsigned),
                              cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    const int nPairs = (int)*bufs->h_revCount;
    gpuErrchk(cudaMemsetAsync(g->d_dirtyCount, 0, sizeof(unsigned), stream));
    if (nPairs > 0) {
        size_t bytes = bufs->cubTmpBytes;
        gpuErrchk(cub::DeviceRadixSort::SortPairs(bufs->d_cubTmp, bytes, bufs->d_revSrc, bufs->d_revSrcSorted,
                                                  bufs->d_revDst, bufs->d_revDstSorted, nPairs, 0,
                                                  (int)(sizeof(unsigned) * 8), stream));
        bytes = bufs->cubTmpBytes;
        gpuErrchk(cub::DeviceRunLengthEncode::Encode(bufs->d_cubTmp, bytes, bufs->d_revSrcSorted, g->d_dirtyList,
                                                     bufs->d_runLen, g->d_dirtyCount, nPairs, stream));
        bytes = bufs->cubTmpBytes;
        gpuErrchk(cub::DeviceScan::ExclusiveSum(bufs->d_cubTmp, bytes, bufs->d_runLen, bufs->d_runOff, nPairs,
                                                stream));
        // At most P_EXTRA candidates per target, as with the former per-node scratch.
        capCandidatesKernel<<<(nPairs + 255) / 256, 256, 0, stream>>>(bufs->d_runLen, g->d_dirtyCount);
    }

    // Step 4: prune affected adjacency lists R+P → R (one block per dirty node).
    // dirtyCount ≤ batchSize × R; launch that many blocks (kernel self-guards
    // against b ≥ *d_dirtyCount, so an upper-bound launch is safe).
    unsigned maxDirty = batchSize * R;
    if (maxDirty > g->dirtyCap) maxDirty = g->dirtyCap;
    // Compressed reverse graph: copy the rows the prune may rewrite (step 1 of the unlink flow).
    if (rcsr) rcsrInsertSnapshot(rcsr, g, maxDirty, stream);
    pruneAddScratchKernel<<<maxDirty, BLOCK_D, 0, stream>>>(
        g->d_graph, g->d_deleted,
        bufs->d_revDstSorted, bufs->d_runOff, bufs->d_runLen,
        g->d_dirtyList, g->d_dirtyCount,
        alpha);
    gpuErrchk(cudaGetLastError());

    // Step 5 (compressed reverse graph only): compare the pruned rows with the copy,
    // unlink every changed entry, then apply/dedupe/link and commit a delta CSR.
    if (rcsr) rcsrInsertCommit(rcsr, g, bufs->d_pointIds, batchSize, g->numPoints + batchSize, maxDirty, stream);

    return batchSize;
}

} // namespace fda2
