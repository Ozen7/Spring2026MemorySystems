#pragma once
#include "pim_common.cuh"
#include "expand_rowwise.cuh"
#include "expand_outer.cuh"

// ═══════════════════════════════════════════════════════════════════════════
// D2H streaming benchmarks
//
// Three modes:
//   a) Bulk:         kernel finishes, then cudaMemcpy entire buffer
//   b) Pipelined:    double-buffered async D2H overlapped with chunked kernel
//   c) Fine-grained: small-batch transfers overlapped with kernel (outer only)
// ═══════════════════════════════════════════════════════════════════════════

struct StreamingResult {
    float elapsed_ms;
    double bw_gbps;
};

// ── (a) Bulk D2H transfer ──
// Simply copies a device buffer to pinned host memory after kernel is done.

inline StreamingResult benchmark_bulk_d2h(void *d_src, size_t total_bytes) {
    StreamingResult res = {};
    if (total_bytes == 0) return res;

    void *h_dst;
    CHECK_CUDA(cudaMallocHost(&h_dst, total_bytes));

    GpuTimer timer;
    timer.Start();
    CHECK_CUDA(cudaMemcpy(h_dst, d_src, total_bytes, cudaMemcpyDeviceToHost));
    timer.Stop();

    res.elapsed_ms = timer.ElapsedMs();
    res.bw_gbps = (total_bytes / 1e9) / (res.elapsed_ms / 1e3);

    CHECK_CUDA(cudaFreeHost(h_dst));
    return res;
}

// ── Helper: compute total output bytes for row-wise ──

inline size_t rowwise_output_bytes(long long total_count) {
    return (size_t)total_count * (sizeof(index_t) + sizeof(value_t));
}

// ── Helper: compute total output bytes for outer product ──

inline size_t outer_output_bytes(long long total_count) {
    return (size_t)total_count * (2 * sizeof(index_t) + sizeof(value_t));
}

// ── (b) Pipelined D2H: row-wise strategy ──
// Double-buffered: while kernel writes chunk N to buf[0], D2H copies chunk N-1
// from buf[1], then swap.

inline StreamingResult benchmark_pipelined_rowwise(
    const NHC_CSR *A, const NHC_CSR *B,
    const index_t *d_expand_offsets,    // precomputed offsets
    int M,
    int num_chunks)
{
    StreamingResult res = {};
    if (M == 0) return res;
    if (num_chunks < 2) num_chunks = 2;

    int rows_per_chunk = (M + num_chunks - 1) / num_chunks;

    // Read all offsets to host for chunk sizing
    index_t *h_offsets = new index_t[M + 1];
    CHECK_CUDA(cudaMemcpy(h_offsets, d_expand_offsets, (M + 1) * sizeof(index_t),
                          cudaMemcpyDeviceToHost));

    // Find max chunk size for buffer allocation
    index_t max_chunk_elems = 0;
    for (int c = 0; c < num_chunks; c++) {
        int r0 = c * rows_per_chunk;
        int r1 = min(r0 + rows_per_chunk, M);
        if (r0 >= M) break;
        index_t chunk_elems = h_offsets[r1] - h_offsets[r0];
        if (chunk_elems > max_chunk_elems) max_chunk_elems = chunk_elems;
    }

    size_t buf_col_bytes = (size_t)max_chunk_elems * sizeof(index_t);
    size_t buf_val_bytes = (size_t)max_chunk_elems * sizeof(value_t);

    // Allocate double buffers (device + pinned host)
    index_t *d_buf_col[2];
    value_t *d_buf_val[2];
    void *h_buf_col[2], *h_buf_val[2];
    cudaStream_t streams[2];

    for (int i = 0; i < 2; i++) {
        CHECK_CUDA(cudaMalloc(&d_buf_col[i], buf_col_bytes));
        CHECK_CUDA(cudaMalloc(&d_buf_val[i], buf_val_bytes));
        CHECK_CUDA(cudaMallocHost(&h_buf_col[i], buf_col_bytes));
        CHECK_CUDA(cudaMallocHost(&h_buf_val[i], buf_val_bytes));
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }

    int warps_per_block = 8;
    int threads_per_block = warps_per_block * 32;

    GpuTimer timer;
    timer.Start();

    for (int c = 0; c < num_chunks; c++) {
        int buf = c & 1;
        int r0 = c * rows_per_chunk;
        int r1 = min(r0 + rows_per_chunk, M);
        if (r0 >= M) break;

        index_t chunk_elems = h_offsets[r1] - h_offsets[r0];
        if (chunk_elems == 0) continue;

        int chunk_rows = r1 - r0;
        int nblocks = (chunk_rows + warps_per_block - 1) / warps_per_block;

        // Launch kernel for this chunk
        rowwise_expand_kernel_chunked<<<nblocks, threads_per_block, 0, streams[buf]>>>(
            A->d_ptr, A->d_col, A->d_val,
            r0, r1,
            B->d_ptr, B->d_col, B->d_val,
            d_expand_offsets, h_offsets[r0],
            d_buf_col[buf], d_buf_val[buf]);

        // Async D2H copy on the same stream (will wait for kernel)
        size_t col_bytes = (size_t)chunk_elems * sizeof(index_t);
        size_t val_bytes = (size_t)chunk_elems * sizeof(value_t);
        CHECK_CUDA(cudaMemcpyAsync(h_buf_col[buf], d_buf_col[buf], col_bytes,
                                   cudaMemcpyDeviceToHost, streams[buf]));
        CHECK_CUDA(cudaMemcpyAsync(h_buf_val[buf], d_buf_val[buf], val_bytes,
                                   cudaMemcpyDeviceToHost, streams[buf]));
    }

    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaStreamSynchronize(streams[1]));
    timer.Stop();

    long long total_elems = (long long)h_offsets[M];
    size_t total_bytes = rowwise_output_bytes(total_elems);
    res.elapsed_ms = timer.ElapsedMs();
    res.bw_gbps = (total_bytes / 1e9) / (res.elapsed_ms / 1e3);

    // Cleanup
    for (int i = 0; i < 2; i++) {
        cudaFree(d_buf_col[i]);
        cudaFree(d_buf_val[i]);
        cudaFreeHost(h_buf_col[i]);
        cudaFreeHost(h_buf_val[i]);
        cudaStreamDestroy(streams[i]);
    }
    delete[] h_offsets;

    return res;
}

// ── (b) Pipelined D2H: outer-product strategy ──

inline StreamingResult benchmark_pipelined_outer(
    const NHC_CSR *B,
    const DeviceCSC *csc,
    const index_t *d_k_offsets,
    int K,
    int num_chunks)
{
    StreamingResult res = {};
    if (K == 0) return res;
    if (num_chunks < 2) num_chunks = 2;

    int k_per_chunk = (K + num_chunks - 1) / num_chunks;

    // Read all offsets to host
    index_t *h_offsets = new index_t[K + 1];
    CHECK_CUDA(cudaMemcpy(h_offsets, d_k_offsets, (K + 1) * sizeof(index_t),
                          cudaMemcpyDeviceToHost));

    // Find max chunk size
    index_t max_chunk_elems = 0;
    for (int c = 0; c < num_chunks; c++) {
        int k0 = c * k_per_chunk;
        int k1 = min(k0 + k_per_chunk, K);
        if (k0 >= K) break;
        index_t chunk_elems = h_offsets[k1] - h_offsets[k0];
        if (chunk_elems > max_chunk_elems) max_chunk_elems = chunk_elems;
    }

    size_t buf_row_bytes = (size_t)max_chunk_elems * sizeof(index_t);
    size_t buf_col_bytes = (size_t)max_chunk_elems * sizeof(index_t);
    size_t buf_val_bytes = (size_t)max_chunk_elems * sizeof(value_t);

    // Double buffers
    index_t *d_buf_row[2], *d_buf_col[2];
    value_t *d_buf_val[2];
    void *h_buf_row[2], *h_buf_col[2], *h_buf_val[2];
    cudaStream_t streams[2];

    for (int i = 0; i < 2; i++) {
        CHECK_CUDA(cudaMalloc(&d_buf_row[i], buf_row_bytes));
        CHECK_CUDA(cudaMalloc(&d_buf_col[i], buf_col_bytes));
        CHECK_CUDA(cudaMalloc(&d_buf_val[i], buf_val_bytes));
        CHECK_CUDA(cudaMallocHost(&h_buf_row[i], buf_row_bytes));
        CHECK_CUDA(cudaMallocHost(&h_buf_col[i], buf_col_bytes));
        CHECK_CUDA(cudaMallocHost(&h_buf_val[i], buf_val_bytes));
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }

    int expand_threads = 256;

    GpuTimer timer;
    timer.Start();

    for (int c = 0; c < num_chunks; c++) {
        int buf = c & 1;
        int k0 = c * k_per_chunk;
        int k1 = min(k0 + k_per_chunk, K);
        if (k0 >= K) break;

        index_t chunk_elems = h_offsets[k1] - h_offsets[k0];
        if (chunk_elems == 0) continue;

        int chunk_k = k1 - k0;

        // Launch chunked outer expand
        outer_expand_kernel_chunked<<<chunk_k, expand_threads, 0, streams[buf]>>>(
            csc->d_colPtr, csc->d_rowIdx, csc->d_val,
            B->d_ptr, B->d_col, B->d_val,
            k0, k1,
            d_k_offsets, h_offsets[k0],
            d_buf_row[buf], d_buf_col[buf], d_buf_val[buf]);

        // Async D2H
        size_t row_bytes = (size_t)chunk_elems * sizeof(index_t);
        size_t col_bytes = (size_t)chunk_elems * sizeof(index_t);
        size_t val_bytes = (size_t)chunk_elems * sizeof(value_t);
        CHECK_CUDA(cudaMemcpyAsync(h_buf_row[buf], d_buf_row[buf], row_bytes,
                                   cudaMemcpyDeviceToHost, streams[buf]));
        CHECK_CUDA(cudaMemcpyAsync(h_buf_col[buf], d_buf_col[buf], col_bytes,
                                   cudaMemcpyDeviceToHost, streams[buf]));
        CHECK_CUDA(cudaMemcpyAsync(h_buf_val[buf], d_buf_val[buf], val_bytes,
                                   cudaMemcpyDeviceToHost, streams[buf]));
    }

    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaStreamSynchronize(streams[1]));
    timer.Stop();

    long long total_elems = (long long)h_offsets[K];
    size_t total_bytes = outer_output_bytes(total_elems);
    res.elapsed_ms = timer.ElapsedMs();
    res.bw_gbps = (total_bytes / 1e9) / (res.elapsed_ms / 1e3);

    // Cleanup
    for (int i = 0; i < 2; i++) {
        cudaFree(d_buf_row[i]);
        cudaFree(d_buf_col[i]);
        cudaFree(d_buf_val[i]);
        cudaFreeHost(h_buf_row[i]);
        cudaFreeHost(h_buf_col[i]);
        cudaFreeHost(h_buf_val[i]);
        cudaStreamDestroy(streams[i]);
    }
    delete[] h_offsets;

    return res;
}

// ── (c) Fine-grained D2H: outer-product with small batches ──
// Same structure as pipelined but with many small batches to test
// whether small PCIe transfers kill efficiency.

inline StreamingResult benchmark_finegrained_outer(
    const NHC_CSR *B,
    const DeviceCSC *csc,
    const index_t *d_k_offsets,
    int K,
    int batch_size)    // e.g., 64 or 256 k-values per batch
{
    if (batch_size <= 0) batch_size = 64;
    int num_batches = (K + batch_size - 1) / batch_size;

    // Delegate to pipelined with many small chunks
    return benchmark_pipelined_outer(B, csc, d_k_offsets, K, num_batches);
}
