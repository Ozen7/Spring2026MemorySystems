#pragma once
#include "pim_common.cuh"

// ═══════════════════════════════════════════════════════════════════════════
// Row-wise expand: CSR(A) × CSR(B), no accumulation
//
// For each row i of A, for each nonzero a_ik, for each b_kj in row k of B:
//   emit (col_j, a_ik * b_kj) into row i's output region.
//
// Output is CSR-like: (expand_offsets[0..M], out_col, out_val)
// where expand_offsets is the prefix sum of per-row intermediate counts.
// ═══════════════════════════════════════════════════════════════════════════

// ── Kernel 1: count intermediates per row ──
// One warp per row. Each warp sums B_rowPtr[k+1]-B_rowPtr[k] for all a_ik.

__global__ void rowwise_count_kernel(
    const index_t *__restrict__ A_rowPtr,
    const index_t *__restrict__ A_col,
    int M,
    const index_t *__restrict__ B_rowPtr,
    index_t *__restrict__ row_counts)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x & 31;

    if (warp_id >= M) return;

    int row_start = A_rowPtr[warp_id];
    int row_end   = A_rowPtr[warp_id + 1];

    long long sum = 0;
    for (int p = row_start + lane; p < row_end; p += 32) {
        int k = A_col[p];
        sum += (long long)(B_rowPtr[k + 1] - B_rowPtr[k]);
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    if (lane == 0)
        row_counts[warp_id] = (index_t)sum;
}

// ── Kernel 2: expand partial products (warp-per-row) ──
// Each warp handles one row of A. For each a_ik, lanes cooperatively
// iterate over row k of B and write (col, val) pairs.

__global__ void rowwise_expand_kernel(
    const index_t *__restrict__ A_rowPtr,
    const index_t *__restrict__ A_col,
    const value_t *__restrict__ A_val,
    int M,
    const index_t *__restrict__ B_rowPtr,
    const index_t *__restrict__ B_col,
    const value_t *__restrict__ B_val,
    const index_t *__restrict__ expand_offsets,
    index_t *__restrict__ out_col,
    value_t *__restrict__ out_val)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x & 31;

    if (warp_id >= M) return;

    int a_start = A_rowPtr[warp_id];
    int a_end   = A_rowPtr[warp_id + 1];
    index_t write_base = expand_offsets[warp_id];

    index_t running = 0;
    for (int p = a_start; p < a_end; p++) {
        int k        = A_col[p];
        value_t aval = A_val[p];
        int b_start  = B_rowPtr[k];
        int b_end    = B_rowPtr[k + 1];
        int b_len    = b_end - b_start;

        for (int j = lane; j < b_len; j += 32) {
            index_t out_idx = write_base + running + j;
            out_col[out_idx] = B_col[b_start + j];
            out_val[out_idx] = aval * B_val[b_start + j];
        }
        running += b_len;
    }
}

// ── Kernel 2b: chunked variant for pipelined streaming ──
// Same as above but only processes rows in [row_begin, row_end).
// Output is written starting at offset 0 of the provided buffers.

__global__ void rowwise_expand_kernel_chunked(
    const index_t *__restrict__ A_rowPtr,
    const index_t *__restrict__ A_col,
    const value_t *__restrict__ A_val,
    int row_begin,
    int row_end,
    const index_t *__restrict__ B_rowPtr,
    const index_t *__restrict__ B_col,
    const value_t *__restrict__ B_val,
    const index_t *__restrict__ expand_offsets,  // full offsets array
    index_t chunk_base_offset,                   // = expand_offsets[row_begin]
    index_t *__restrict__ out_col,
    value_t *__restrict__ out_val)
{
    int num_rows = row_end - row_begin;
    int warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane     = threadIdx.x & 31;

    if (warp_id >= num_rows) return;

    int row = row_begin + warp_id;
    int a_start = A_rowPtr[row];
    int a_end   = A_rowPtr[row + 1];
    index_t write_base = expand_offsets[row] - chunk_base_offset;

    index_t running = 0;
    for (int p = a_start; p < a_end; p++) {
        int k        = A_col[p];
        value_t aval = A_val[p];
        int b_start  = B_rowPtr[k];
        int b_end    = B_rowPtr[k + 1];
        int b_len    = b_end - b_start;

        for (int j = lane; j < b_len; j += 32) {
            index_t out_idx = write_base + running + j;
            out_col[out_idx] = B_col[b_start + j];
            out_val[out_idx] = aval * B_val[b_start + j];
        }
        running += b_len;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Host orchestration
// ═══════════════════════════════════════════════════════════════════════════

struct RowwiseExpandResult {
    index_t *d_out_col;
    value_t *d_out_val;
    index_t *d_expand_offsets;   // size M+1
    long long total_count;
    float count_ms;
    float expand_ms;
};

inline RowwiseExpandResult run_rowwise_expand(const NHC_CSR *A, const NHC_CSR *B) {
    RowwiseExpandResult res = {};
    int M = A->M;

    // ── Phase 1: count intermediates per row ──
    index_t *d_row_counts;
    CHECK_CUDA(cudaMalloc(&d_row_counts, (M + 1) * sizeof(index_t)));
    CHECK_CUDA(cudaMemset(d_row_counts, 0, (M + 1) * sizeof(index_t)));

    int warps_per_block = 8;  // 256 threads per block
    int threads_per_block = warps_per_block * 32;
    int num_blocks = (M + warps_per_block - 1) / warps_per_block;

    GpuTimer timer;
    timer.Start();
    rowwise_count_kernel<<<num_blocks, threads_per_block>>>(
        A->d_ptr, A->d_col, M, B->d_ptr, d_row_counts);
    timer.Stop();
    res.count_ms = timer.ElapsedMs();

    // ── Phase 2: prefix sum → expand_offsets ──
    index_t *d_expand_offsets;
    CHECK_CUDA(cudaMalloc(&d_expand_offsets, (M + 1) * sizeof(index_t)));

    void *d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_row_counts, d_expand_offsets, M + 1);
    CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_row_counts, d_expand_offsets, M + 1);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(d_temp));
    CHECK_CUDA(cudaFree(d_row_counts));

    // Read total count from offsets[M]
    index_t total;
    CHECK_CUDA(cudaMemcpy(&total, d_expand_offsets + M, sizeof(index_t), cudaMemcpyDeviceToHost));
    res.total_count = (long long)total;

    // ── Phase 3: allocate output buffers ──
    index_t *d_out_col;
    value_t *d_out_val;
    CHECK_CUDA(cudaMalloc(&d_out_col, (size_t)total * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc(&d_out_val, (size_t)total * sizeof(value_t)));

    // ── Phase 4: expand ──
    timer.Start();
    rowwise_expand_kernel<<<num_blocks, threads_per_block>>>(
        A->d_ptr, A->d_col, A->d_val, M,
        B->d_ptr, B->d_col, B->d_val,
        d_expand_offsets, d_out_col, d_out_val);
    timer.Stop();
    res.expand_ms = timer.ElapsedMs();

    res.d_out_col = d_out_col;
    res.d_out_val = d_out_val;
    res.d_expand_offsets = d_expand_offsets;
    return res;
}

inline void free_rowwise_result(RowwiseExpandResult *r) {
    if (r->d_out_col) cudaFree(r->d_out_col);
    if (r->d_out_val) cudaFree(r->d_out_val);
    if (r->d_expand_offsets) cudaFree(r->d_expand_offsets);
    r->d_out_col = nullptr;
    r->d_out_val = nullptr;
    r->d_expand_offsets = nullptr;
}
