// ═══════════════════════════════════════════════════════════════════════════
// PIM-SpGEMM Feasibility Benchmark
//
// Measures two multiply-only strategies (row-wise, outer-product) and D2H
// streaming to evaluate whether offloading SpGEMM accumulation to PIM on
// DRAM is feasible.
//
// Usage: ./pim_benchmark matrix.mtx [--dram-bw <GB/s>] [--num-chunks <N>]
//                                   [--fine-batch <B>] [--skip-baseline]
// ═══════════════════════════════════════════════════════════════════════════

#include "pim_common.cuh"
#include "expand_rowwise.cuh"
#include "expand_outer.cuh"
#include "streaming.cuh"

#include <cstring>
#include <cstdlib>

#include "nhc_baseline.h"

// ═══════════════════════════════════════════════════════════════════════════

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Usage: %s matrix.mtx [--dram-bw <GB/s>] [--num-chunks <N>] "
               "[--fine-batch <B>] [--skip-baseline]\n", argv[0]);
        return 0;
    }

    // ── Parse arguments ──
    char *filename = argv[1];
    double dram_bw_gbps = 25.6;    // DDR4-3200 default
    int num_chunks = 32;
    int fine_batch = 64;
    bool skip_baseline = false;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dram-bw") == 0 && i + 1 < argc)
            dram_bw_gbps = atof(argv[++i]);
        else if (strcmp(argv[i], "--num-chunks") == 0 && i + 1 < argc)
            num_chunks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fine-batch") == 0 && i + 1 < argc)
            fine_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--skip-baseline") == 0)
            skip_baseline = true;
    }

    // ── Extract matrix name ──
    char matrix_name[256];
    extract_matrix_name(filename, matrix_name, sizeof(matrix_name));
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("PIM-SpGEMM Feasibility Benchmark\n");
    printf("Matrix: %s\n", matrix_name);
    printf("═══════════════════════════════════════════════════════════════\n\n");

    // ── Load matrix ──
    NHC_CSR A, B;
    printf("[1/8] Loading matrix...\n");
    mmio_allinone(&A.M, &A.N, &A.nnz, &A.isSymmetric, &A.rowPtr, &A.col, &A.val, filename);
    A.matrix_name = filename;

    // A*A (squaring): B = A
    B.M = A.M; B.N = A.N; B.nnz = A.nnz;
    B.rowPtr = A.rowPtr; B.col = A.col; B.val = A.val;
    B.isSymmetric = A.isSymmetric;

    printf("  A: %d x %d, nnz = %d\n", A.M, A.N, A.nnz);

    // ── Transfer to GPU ──
    printf("[2/8] Transferring to GPU...\n");
    HtD_value_col_ptr(&A);
    // For squaring: B shares the same device arrays
    B.d_ptr = A.d_ptr; B.d_col = A.d_col; B.d_val = A.d_val;

    // ── Compute intermediate count on host ──
    long long intermediate_count = compute_intermediate_count(&A, &B);
    printf("  Intermediate products: %lld\n", intermediate_count);

    // ── Check GPU memory ──
    size_t free_mem = get_free_gpu_memory();
    size_t rw_bytes_needed = (size_t)intermediate_count * (sizeof(index_t) + sizeof(value_t));
    size_t op_bytes_needed = (size_t)intermediate_count * (2 * sizeof(index_t) + sizeof(value_t));
    printf("  GPU free memory: %.2f GB\n", free_mem / 1e9);
    printf("  Row-wise output: %.2f GB\n", rw_bytes_needed / 1e9);
    printf("  Outer-product output: %.2f GB\n\n", op_bytes_needed / 1e9);

    bool rw_fits = rw_bytes_needed < (size_t)(free_mem * 0.8);
    bool op_fits = op_bytes_needed < (size_t)(free_mem * 0.8);

    // ══════════════════════════════════════════════════════════════════════
    // Row-wise expand
    // ══════════════════════════════════════════════════════════════════════

    float rw_expand_ms = -1, rw_count_ms = -1;
    double rw_gbps = 0;
    StreamingResult rw_bulk = {}, rw_pipe = {};

    if (rw_fits) {
        printf("[3/8] Row-wise expand (multiply only)...\n");
        RowwiseExpandResult rw = run_rowwise_expand(&A, &B);
        rw_count_ms = rw.count_ms;
        rw_expand_ms = rw.expand_ms;

        size_t rw_out_bytes = rowwise_output_bytes(rw.total_count);
        rw_gbps = (rw_out_bytes / 1e9) / (rw_expand_ms / 1e3);

        printf("  Count: %.3f ms\n", rw_count_ms);
        printf("  Expand: %.3f ms\n", rw_expand_ms);
        printf("  Output: %lld products, %.2f GB\n", rw.total_count, rw_out_bytes / 1e9);
        printf("  Throughput: %.2f GB/s\n\n", rw_gbps);

        // D2H bulk (combine col+val into a single contiguous measurement)
        printf("[4/8] Row-wise D2H streaming...\n");
        rw_bulk = benchmark_bulk_d2h(rw.d_out_col, rw_out_bytes);
        printf("  Bulk D2H: %.3f ms, %.2f GB/s\n", rw_bulk.elapsed_ms, rw_bulk.bw_gbps);

        // D2H pipelined
        rw_pipe = benchmark_pipelined_rowwise(&A, &B, rw.d_expand_offsets, A.M, num_chunks);
        printf("  Pipelined D2H (%d chunks): %.3f ms, %.2f GB/s\n\n",
               num_chunks, rw_pipe.elapsed_ms, rw_pipe.bw_gbps);

        free_rowwise_result(&rw);
    } else {
        printf("[3/8] Row-wise expand: SKIPPED (output %.2f GB > 80%% GPU memory)\n\n",
               rw_bytes_needed / 1e9);

        // Run pipelined-only (streaming, bounded buffers)
        printf("[4/8] Row-wise D2H streaming (pipelined only)...\n");

        // Need to compute offsets first
        index_t *d_row_counts;
        CHECK_CUDA(cudaMalloc(&d_row_counts, (A.M + 1) * sizeof(index_t)));
        int warps_per_block = 8;
        int threads_per_block = warps_per_block * 32;
        int nblocks = (A.M + warps_per_block - 1) / warps_per_block;
        rowwise_count_kernel<<<nblocks, threads_per_block>>>(
            A.d_ptr, A.d_col, A.M, B.d_ptr, d_row_counts);
        index_t *d_offsets;
        CHECK_CUDA(cudaMalloc(&d_offsets, (A.M + 1) * sizeof(index_t)));
        void *d_temp = nullptr; size_t temp_bytes = 0;
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_row_counts, d_offsets, A.M + 1);
        CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_row_counts, d_offsets, A.M + 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaFree(d_temp));
        CHECK_CUDA(cudaFree(d_row_counts));

        rw_pipe = benchmark_pipelined_rowwise(&A, &B, d_offsets, A.M, num_chunks);
        printf("  Pipelined D2H (%d chunks): %.3f ms, %.2f GB/s\n\n",
               num_chunks, rw_pipe.elapsed_ms, rw_pipe.bw_gbps);
        CHECK_CUDA(cudaFree(d_offsets));
    }

    // ══════════════════════════════════════════════════════════════════════
    // Outer-product expand
    // ══════════════════════════════════════════════════════════════════════

    float op_expand_ms = -1, op_count_ms = -1, csr2csc_ms = -1;
    double op_gbps = 0;
    StreamingResult op_bulk = {}, op_pipe = {}, op_fine = {};

    if (op_fits) {
        printf("[5/8] Outer-product expand (multiply only)...\n");
        OuterExpandResult op = run_outer_expand(&A, &B);
        csr2csc_ms = op.csr2csc_ms;
        op_count_ms = op.count_ms;
        op_expand_ms = op.expand_ms;

        size_t op_out_bytes = outer_output_bytes(op.total_count);
        op_gbps = (op_out_bytes / 1e9) / (op_expand_ms / 1e3);

        printf("  CSR→CSC: %.3f ms\n", csr2csc_ms);
        printf("  Count: %.3f ms\n", op_count_ms);
        printf("  Expand: %.3f ms\n", op_expand_ms);
        printf("  Output: %lld products, %.2f GB\n", op.total_count, op_out_bytes / 1e9);
        printf("  Throughput: %.2f GB/s\n\n", op_gbps);

        // D2H bulk
        printf("[6/8] Outer-product D2H streaming...\n");
        op_bulk = benchmark_bulk_d2h(op.d_out_row, op_out_bytes);
        printf("  Bulk D2H: %.3f ms, %.2f GB/s\n", op_bulk.elapsed_ms, op_bulk.bw_gbps);

        // D2H pipelined
        op_pipe = benchmark_pipelined_outer(&B, &op.csc, op.d_k_offsets, A.N, num_chunks);
        printf("  Pipelined D2H (%d chunks): %.3f ms, %.2f GB/s\n",
               num_chunks, op_pipe.elapsed_ms, op_pipe.bw_gbps);

        // D2H fine-grained
        op_fine = benchmark_finegrained_outer(&B, &op.csc, op.d_k_offsets, A.N, fine_batch);
        printf("  Fine-grained D2H (batch=%d): %.3f ms, %.2f GB/s\n\n",
               fine_batch, op_fine.elapsed_ms, op_fine.bw_gbps);

        free_outer_result(&op);
    } else {
        printf("[5/8] Outer-product expand: SKIPPED (output %.2f GB > 80%% GPU memory)\n",
               op_bytes_needed / 1e9);

        // Run CSR→CSC + pipelined-only
        printf("[6/8] Outer-product D2H streaming (pipelined only)...\n");
        DeviceCSC csc;
        csr2csc_ms = device_csr2csc(&A, &csc);
        printf("  CSR→CSC: %.3f ms\n", csr2csc_ms);

        // Count + offsets
        int K = A.N;
        index_t *d_k_counts;
        CHECK_CUDA(cudaMalloc(&d_k_counts, (K + 1) * sizeof(index_t)));
        CHECK_CUDA(cudaMemset(d_k_counts, 0, (K + 1) * sizeof(index_t)));
        int threads = 256, blocks = (K + threads - 1) / threads;
        outer_count_kernel<<<blocks, threads>>>(csc.d_colPtr, B.d_ptr, K, d_k_counts);
        index_t *d_k_offsets;
        CHECK_CUDA(cudaMalloc(&d_k_offsets, (K + 1) * sizeof(index_t)));
        void *d_temp = nullptr; size_t temp_bytes = 0;
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_k_counts, d_k_offsets, K + 1);
        CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_k_counts, d_k_offsets, K + 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaFree(d_temp));
        CHECK_CUDA(cudaFree(d_k_counts));

        op_pipe = benchmark_pipelined_outer(&B, &csc, d_k_offsets, K, num_chunks);
        printf("  Pipelined D2H (%d chunks): %.3f ms, %.2f GB/s\n",
               num_chunks, op_pipe.elapsed_ms, op_pipe.bw_gbps);

        op_fine = benchmark_finegrained_outer(&B, &csc, d_k_offsets, K, fine_batch);
        printf("  Fine-grained D2H (batch=%d): %.3f ms, %.2f GB/s\n\n",
               fine_batch, op_fine.elapsed_ms, op_fine.bw_gbps);

        CHECK_CUDA(cudaFree(d_k_offsets));
        free_device_csc(&csc);
    }

    // ══════════════════════════════════════════════════════════════════════
    // NHC Baseline
    // ══════════════════════════════════════════════════════════════════════

    float nhc_total_ms = -1, nhc_sym_ms = -1, nhc_num_ms = -1;
    long long nnz_C = 0;

    if (!skip_baseline) {
        printf("[7/8] Running NHC baseline (full SpGEMM with accumulation)...\n");

        // B shares device arrays with A for squaring; NHC baseline may need
        // its own copy since it modifies tile structures.
        // Re-upload B's device arrays so baseline has clean state.
        NHC_CSR B_copy;
        B_copy.M = B.M; B_copy.N = B.N; B_copy.nnz = B.nnz;
        B_copy.rowPtr = B.rowPtr; B_copy.col = B.col; B_copy.val = B.val;
        B_copy.isSymmetric = B.isSymmetric;
        B_copy.matrix_name = B.matrix_name;
        HtD_value_col_ptr(&B_copy);

        NHCBaselineResult nhc = run_nhc_baseline(&A, &B_copy);
        nhc_total_ms = nhc.total_ms;
        nhc_sym_ms   = nhc.symbolic_ms;
        nhc_num_ms   = nhc.numeric_ms;
        nnz_C        = nhc.nnz_C;

        printf("  Symbolic: %.3f ms\n", nhc_sym_ms);
        printf("  Numeric (accumulation): %.3f ms\n", nhc_num_ms);
        printf("  Total: %.3f ms\n", nhc_total_ms);
        printf("  C: nnz = %lld\n\n", nnz_C);

        // Free B_copy device arrays (B_copy.rowPtr etc are shared, only free device)
        cudaFree(B_copy.d_ptr);
        cudaFree(B_copy.d_col);
        cudaFree(B_copy.d_val);
    } else {
        printf("[7/8] NHC baseline: SKIPPED\n\n");
    }

    // ══════════════════════════════════════════════════════════════════════
    // Output
    // ══════════════════════════════════════════════════════════════════════

    printf("[8/8] Results\n\n");

    double compression_ratio = (nnz_C > 0) ?
        (double)intermediate_count / nnz_C : 0;

    // ── CSV output ──
    printf("--- CSV ---\n");
    printf("matrix_name,M,N,nnz_A,nnz_C,num_intermediate_products,compression_ratio,"
           "rowwise_expand_ms,rowwise_GB_s,outer_expand_ms,outer_GB_s,csr_to_csc_ms,"
           "bulk_d2h_rw_GB_s,pipe_d2h_rw_GB_s,bulk_d2h_op_GB_s,pipe_d2h_op_GB_s,"
           "fine_d2h_op_GB_s,"
           "hsmu_total_ms,hsmu_symbolic_ms,hsmu_numeric_ms,gpu_accumulation_cost_ms\n");
    printf("%s,%d,%d,%d,%lld,%lld,%.4f,"
           "%.4f,%.4f,%.4f,%.4f,%.4f,"
           "%.4f,%.4f,%.4f,%.4f,%.4f,"
           "%.4f,%.4f,%.4f,%.4f\n",
           matrix_name, A.M, A.N, A.nnz, nnz_C, intermediate_count, compression_ratio,
           rw_expand_ms, rw_gbps, op_expand_ms, op_gbps, csr2csc_ms,
           rw_bulk.bw_gbps, rw_pipe.bw_gbps, op_bulk.bw_gbps, op_pipe.bw_gbps,
           op_fine.bw_gbps,
           nhc_total_ms, nhc_sym_ms, nhc_num_ms, nhc_num_ms);
    printf("--- END CSV ---\n\n");

    // ── Feasibility summary ──
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("FEASIBILITY SUMMARY\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");

    // Best achieved pipelined BW
    double best_pipe_bw = (rw_pipe.bw_gbps > op_pipe.bw_gbps) ?
        rw_pipe.bw_gbps : op_pipe.bw_gbps;

    printf("PCIe bottleneck rate (best pipelined D2H):  %.2f GB/s\n", best_pipe_bw);
    printf("Required PIM accumulation rate:             %.2f GB/s\n", best_pipe_bw);
    printf("  (PIM only needs to keep up with PCIe arrival rate)\n\n");

    printf("DRAM-internal bandwidth (configured):       %.1f GB/s\n", dram_bw_gbps);
    double headroom = (best_pipe_bw > 0) ? dram_bw_gbps / best_pipe_bw : 0;
    printf("Headroom ratio (DRAM BW / PCIe rate):       %.2fx\n", headroom);
    if (headroom > 2.0)
        printf("  -> PIM is COMFORTABLY feasible (>2x headroom)\n");
    else if (headroom > 1.0)
        printf("  -> PIM is FEASIBLE but tight (1-2x headroom)\n");
    else
        printf("  -> PIM is NOT feasible (PCIe exceeds DRAM internal BW)\n");

    printf("\n");

    if (nhc_num_ms > 0) {
        printf("GPU accumulation cost (NHC numeric phase): %.3f ms\n", nhc_num_ms);
        printf("  This is the GPU time saved by offloading to PIM.\n");

        if (rw_expand_ms > 0) {
            float rw_total = rw_expand_ms + rw_pipe.elapsed_ms;
            printf("\nRow-wise strategy total (expand + pipelined D2H):  %.3f ms\n", rw_total);
            printf("  vs NHC total:                                     %.3f ms\n", nhc_total_ms);
            printf("  Speedup:                                          %.2fx\n",
                   nhc_total_ms / rw_total);
        }
        if (op_expand_ms > 0) {
            float op_total = csr2csc_ms + op_expand_ms + op_pipe.elapsed_ms;
            printf("\nOuter-product strategy total (csc + expand + pipe): %.3f ms\n", op_total);
            printf("  vs NHC total:                                     %.3f ms\n", nhc_total_ms);
            printf("  Speedup:                                          %.2fx\n",
                   nhc_total_ms / op_total);
        }
    }

    // ── Partial product streaming analysis ──
    printf("\n");
    size_t rw_total_bytes = rowwise_output_bytes(intermediate_count);
    size_t op_total_bytes = outer_output_bytes(intermediate_count);
    printf("Streaming grain analysis:\n");
    printf("  Row-wise:       %zu bytes/product, %.2f GB total\n",
           sizeof(index_t) + sizeof(value_t), rw_total_bytes / 1e9);
    printf("  Outer-product:  %zu bytes/product, %.2f GB total\n",
           2 * sizeof(index_t) + sizeof(value_t), op_total_bytes / 1e9);
    if (nnz_C > 0) {
        printf("  Compression ratio: %.4f (intermediates/nnz_C)\n", compression_ratio);
        printf("  Redundancy: %.2f%% of intermediates are duplicates\n",
               (1.0 - 1.0 / compression_ratio) * 100.0);
    }

    printf("\n═══════════════════════════════════════════════════════════════\n");

    // ── Cleanup ──
    // A and B share host arrays; B shares device arrays with A
    cudaFree(A.d_ptr);
    cudaFree(A.d_col);
    cudaFree(A.d_val);
    delete[] A.rowPtr;
    delete[] A.col;
    delete[] A.val;

    return 0;
}
