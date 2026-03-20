#pragma once
#include "pim_common.cuh"

// ═══════════════════════════════════════════════════════════════════════════
// Outer-product expand: CSC(A) × CSR(B), no accumulation
//
// For each k where column k of A and row k of B are both non-empty:
//   for each a_ik in column k of A (from CSC):
//     for each b_kj in row k of B (from CSR):
//       emit (row_i, col_j, a_ik * b_kj) into output buffer
//
// Output: flat (row, col, val) triples with per-k offsets.
// ═══════════════════════════════════════════════════════════════════════════

// ── CSC representation (device side) ──

struct DeviceCSC {
    index_t *d_colPtr;   // size N+1
    index_t *d_rowIdx;   // size nnz
    value_t *d_val;      // size nnz
    int N;               // number of columns
    index_t nnz;
};

// ── Device CSR→CSC conversion via cuSPARSE ──

inline float device_csr2csc(
    const NHC_CSR *A,   // CSR on device (d_ptr, d_col, d_val)
    DeviceCSC *csc)     // output: allocated device CSC arrays
{
    csc->N   = A->N;
    csc->nnz = A->nnz;

    CHECK_CUDA(cudaMalloc(&csc->d_colPtr, (A->N + 1) * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc(&csc->d_rowIdx, A->nnz * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc(&csc->d_val,    A->nnz * sizeof(value_t)));

    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    size_t bufferSize = 0;
    CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(
        handle, A->M, A->N, A->nnz,
        A->d_val, A->d_ptr, A->d_col,
        csc->d_val, csc->d_colPtr, csc->d_rowIdx,
        CUDA_R_64F,
        CUSPARSE_ACTION_NUMERIC,
        CUSPARSE_INDEX_BASE_ZERO,
        CUSPARSE_CSR2CSC_ALG1,
        &bufferSize));

    void *d_buffer = nullptr;
    CHECK_CUDA(cudaMalloc(&d_buffer, bufferSize));

    GpuTimer timer;
    timer.Start();
    CHECK_CUSPARSE(cusparseCsr2cscEx2(
        handle, A->M, A->N, A->nnz,
        A->d_val, A->d_ptr, A->d_col,
        csc->d_val, csc->d_colPtr, csc->d_rowIdx,
        CUDA_R_64F,
        CUSPARSE_ACTION_NUMERIC,
        CUSPARSE_INDEX_BASE_ZERO,
        CUSPARSE_CSR2CSC_ALG1,
        d_buffer));
    timer.Stop();

    CHECK_CUDA(cudaFree(d_buffer));
    CHECK_CUSPARSE(cusparseDestroy(handle));

    return timer.ElapsedMs();
}

inline void free_device_csc(DeviceCSC *csc) {
    if (csc->d_colPtr) cudaFree(csc->d_colPtr);
    if (csc->d_rowIdx) cudaFree(csc->d_rowIdx);
    if (csc->d_val)    cudaFree(csc->d_val);
    csc->d_colPtr = nullptr;
    csc->d_rowIdx = nullptr;
    csc->d_val    = nullptr;
}

// ── Kernel 1: count products per k ──
// One thread per k: count[k] = nnz_col_k(A) * nnz_row_k(B)

__global__ void outer_count_kernel(
    const index_t *__restrict__ A_cscColPtr,
    const index_t *__restrict__ B_rowPtr,
    int K,
    index_t *__restrict__ k_counts)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;

    long long col_nnz = (long long)(A_cscColPtr[k + 1] - A_cscColPtr[k]);
    long long row_nnz = (long long)(B_rowPtr[k + 1] - B_rowPtr[k]);
    k_counts[k] = (index_t)(col_nnz * row_nnz);
}

// ── Kernel 2: outer-product expand with work-stealing ──
// Persistent blocks: each block atomically claims the next k from a global
// counter, then cooperatively computes the rank-1 product for that k.

__global__ void outer_expand_kernel(
    const index_t *__restrict__ A_cscColPtr,
    const index_t *__restrict__ A_cscRowIdx,
    const value_t *__restrict__ A_cscVal,
    const index_t *__restrict__ B_rowPtr,
    const index_t *__restrict__ B_col,
    const value_t *__restrict__ B_val,
    int K,
    const index_t *__restrict__ k_offsets,
    index_t *__restrict__ out_row,
    index_t *__restrict__ out_col,
    value_t *__restrict__ out_val,
    int *__restrict__ work_counter)     // global atomic counter, init to 0
{
    while (true) {
        // Work-stealing: claim next k
        int k;
        if (threadIdx.x == 0) {
            k = atomicAdd(work_counter, 1);
        }
        k = __shfl_sync(0xFFFFFFFF, k, 0);
        // Broadcast to full block (not just warp 0)
        __shared__ int shared_k;
        if (threadIdx.x == 0) shared_k = k;
        __syncthreads();
        k = shared_k;

        if (k >= K) return;

        int a_start = A_cscColPtr[k];
        int a_end   = A_cscColPtr[k + 1];
        int b_start = B_rowPtr[k];
        int b_end   = B_rowPtr[k + 1];

        int col_nnz = a_end - a_start;
        int row_nnz = b_end - b_start;
        int total_pairs = col_nnz * row_nnz;

        if (total_pairs == 0) continue;

        index_t base = k_offsets[k];

        for (int pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
            int i_idx = pair / row_nnz;
            int j_idx = pair % row_nnz;

            int a_pos = a_start + i_idx;
            int b_pos = b_start + j_idx;

            index_t out_idx = base + pair;
            out_row[out_idx] = A_cscRowIdx[a_pos];
            out_col[out_idx] = B_col[b_pos];
            out_val[out_idx] = A_cscVal[a_pos] * B_val[b_pos];
        }
        __syncthreads();
    }
}

// ── Kernel 2b: chunked variant for pipelined streaming ──
// Processes only k-values in [k_begin, k_end).
// Output is written relative to the chunk's base offset.

__global__ void outer_expand_kernel_chunked(
    const index_t *__restrict__ A_cscColPtr,
    const index_t *__restrict__ A_cscRowIdx,
    const value_t *__restrict__ A_cscVal,
    const index_t *__restrict__ B_rowPtr,
    const index_t *__restrict__ B_col,
    const value_t *__restrict__ B_val,
    int k_begin,
    int k_end,
    const index_t *__restrict__ k_offsets,
    index_t chunk_base_offset,
    index_t *__restrict__ out_row,
    index_t *__restrict__ out_col,
    value_t *__restrict__ out_val)
{
    int num_k = k_end - k_begin;
    int block_k = blockIdx.x;

    if (block_k >= num_k) return;

    int k = k_begin + block_k;

    int a_start = A_cscColPtr[k];
    int a_end   = A_cscColPtr[k + 1];
    int b_start = B_rowPtr[k];
    int b_end   = B_rowPtr[k + 1];

    int col_nnz = a_end - a_start;
    int row_nnz = b_end - b_start;
    int total_pairs = col_nnz * row_nnz;

    if (total_pairs == 0) return;

    index_t base = k_offsets[k] - chunk_base_offset;

    for (int pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
        int i_idx = pair / row_nnz;
        int j_idx = pair % row_nnz;

        int a_pos = a_start + i_idx;
        int b_pos = b_start + j_idx;

        index_t out_idx = base + pair;
        out_row[out_idx] = A_cscRowIdx[a_pos];
        out_col[out_idx] = B_col[b_pos];
        out_val[out_idx] = A_cscVal[a_pos] * B_val[b_pos];
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Host orchestration
// ═══════════════════════════════════════════════════════════════════════════

struct OuterExpandResult {
    index_t *d_out_row;
    index_t *d_out_col;
    value_t *d_out_val;
    index_t *d_k_offsets;   // size K+1
    long long total_count;
    float csr2csc_ms;
    float count_ms;
    float expand_ms;
    DeviceCSC csc;          // kept alive for streaming benchmarks
};

inline OuterExpandResult run_outer_expand(const NHC_CSR *A, const NHC_CSR *B) {
    OuterExpandResult res = {};

    // K = inner dimension (A.N should equal B.M for A*B)
    int K = A->N;

    // ── CSR → CSC conversion ──
    res.csr2csc_ms = device_csr2csc(A, &res.csc);

    // ── Phase 1: count products per k ──
    index_t *d_k_counts;
    CHECK_CUDA(cudaMalloc(&d_k_counts, (K + 1) * sizeof(index_t)));
    CHECK_CUDA(cudaMemset(d_k_counts, 0, (K + 1) * sizeof(index_t)));

    int threads = 256;
    int blocks  = (K + threads - 1) / threads;

    GpuTimer timer;
    timer.Start();
    outer_count_kernel<<<blocks, threads>>>(
        res.csc.d_colPtr, B->d_ptr, K, d_k_counts);
    timer.Stop();
    res.count_ms = timer.ElapsedMs();

    // ── Phase 2: prefix sum → k_offsets ──
    index_t *d_k_offsets;
    CHECK_CUDA(cudaMalloc(&d_k_offsets, (K + 1) * sizeof(index_t)));

    void *d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_k_counts, d_k_offsets, K + 1);
    CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_k_counts, d_k_offsets, K + 1);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(d_temp));
    CHECK_CUDA(cudaFree(d_k_counts));

    // Read total count
    index_t total;
    CHECK_CUDA(cudaMemcpy(&total, d_k_offsets + K, sizeof(index_t), cudaMemcpyDeviceToHost));
    res.total_count = (long long)total;

    // ── Phase 3: allocate output ──
    index_t *d_out_row, *d_out_col;
    value_t *d_out_val;
    CHECK_CUDA(cudaMalloc(&d_out_row, (size_t)total * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc(&d_out_col, (size_t)total * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc(&d_out_val, (size_t)total * sizeof(value_t)));

    // ── Phase 4: expand with work-stealing ──
    int *d_work_counter;
    CHECK_CUDA(cudaMalloc(&d_work_counter, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_work_counter, 0, sizeof(int)));

    // Launch persistent blocks: use ~4x SM count for occupancy
    int expand_blocks = num_of_SM * 4;
    int expand_threads = 256;

    timer.Start();
    outer_expand_kernel<<<expand_blocks, expand_threads>>>(
        res.csc.d_colPtr, res.csc.d_rowIdx, res.csc.d_val,
        B->d_ptr, B->d_col, B->d_val,
        K, d_k_offsets,
        d_out_row, d_out_col, d_out_val,
        d_work_counter);
    timer.Stop();
    res.expand_ms = timer.ElapsedMs();

    CHECK_CUDA(cudaFree(d_work_counter));

    res.d_out_row = d_out_row;
    res.d_out_col = d_out_col;
    res.d_out_val = d_out_val;
    res.d_k_offsets = d_k_offsets;
    return res;
}

inline void free_outer_result(OuterExpandResult *r) {
    if (r->d_out_row) cudaFree(r->d_out_row);
    if (r->d_out_col) cudaFree(r->d_out_col);
    if (r->d_out_val) cudaFree(r->d_out_val);
    if (r->d_k_offsets) cudaFree(r->d_k_offsets);
    free_device_csc(&r->csc);
    r->d_out_row = nullptr;
    r->d_out_col = nullptr;
    r->d_out_val = nullptr;
    r->d_k_offsets = nullptr;
}
