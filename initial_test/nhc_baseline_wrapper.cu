// ═══════════════════════════════════════════════════════════════════════════
// NHC Baseline Wrapper
//
// Compiled as a SEPARATE translation unit to avoid pulling all NHC kernel
// code into benchmark.cu. Includes the full NHC include chain and exposes
// a single timing-extraction function.
// ═══════════════════════════════════════════════════════════════════════════

#include "hsmu/inc/cuda_comm.h"
#include "hsmu/src/mmio_highlevel.h"
#include "hsmu/src/loading.cuh"
#include "hsmu/src/NHC_spgemm.cuh"

#include "nhc_baseline.h"

// ── Small-scale path (B->N < 4096) ──
// Replicates small_scale_NHC_spgemm flow with explicit per-phase timing.

static NHCBaselineResult run_nhc_small(NHC_CSR *A, NHC_CSR *B, NHC_CSR *C) {
    NHCBaselineResult res = {};
    NHC_bin c_bin;
    NHC_mask_matrix mask_matrixB;

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);
    float ms;

    // ── Mask initialization (not counted in total, it's a setup cost) ──
    matrixB_partion_for_mask(B->rowPtr, &c_bin, B->M);
    Initialize_mask_matrix(&mask_matrixB, B, &c_bin);
    cudaDeviceSynchronize();

    // ── Symbolic phase ──
    float sym_total = 0;

    // Form_Cptr
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    Form_Cptr(A, &mask_matrixB, C, c_bin.d_max_nnz_in_onerow);
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Allocate C arrays
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    C->rowPtr = new index_t[A->M + 1]();
    cudaMemcpy(C->rowPtr, C->d_ptr, (A->M + 1) * sizeof(index_t), cudaMemcpyDeviceToHost);
    C->nnz = C->rowPtr[A->M];
    cudaMalloc((void **)&(C->d_col), (C->nnz) * sizeof(int));
    cudaMalloc((void **)&(C->d_val), (C->nnz) * sizeof(value_t));
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Form_Ccol
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    Form_Ccol(C, &mask_matrixB, A, &c_bin);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Matrix partitioning for numeric
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    matrix_partion_for_numeric_compute(C->rowPtr, &c_bin, A->M);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    res.symbolic_ms = sym_total;

    // ── Numeric phase ──
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    numeric_compute(&c_bin, A, B, C);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    res.numeric_ms = ms;

    res.total_ms = res.symbolic_ms + res.numeric_ms;
    res.nnz_C = C->nnz;

    // Compute intermediate product count
    long long ip = 0;
    for (int i = 0; i < A->nnz; i++) {
        int k = A->col[i];
        ip += (long long)(B->rowPtr[k + 1] - B->rowPtr[k]);
    }
    res.intermediate_count = ip;

    // Cleanup
    free_C_matrix(C);
    free_mask_matrix(&mask_matrixB);
    free_bin(&c_bin);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    return res;
}

// ── Compressed path (B->N >= 4096) ──
// Replicates compressed_NHC_spgemm flow with explicit per-phase timing.

static NHCBaselineResult run_nhc_compressed(NHC_CSR *A, NHC_CSR *B, NHC_CSR *C) {
    NHCBaselineResult res = {};
    NHC_bin c_bin;
    compressed_bin comp_bin;

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);
    float ms;

    // Setup allocations
    setup(A, B, C, &comp_bin);
    cudaDeviceSynchronize();

    float sym_total = 0;

    // Mask initialization
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    Initialize_compressed_mask64_matrix(A, B, C, &c_bin);
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    // mask init is a setup cost, included in symbolic for fair comparison
    sym_total += ms;

    // Form tile Cptr
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    compressed_Form_tileCptr(&comp_bin, A, B, C);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Tile OR for Cptr
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    h_compress_tileOR_for_Cptr(&comp_bin, A, B, C);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Allocate C col/val
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    cudaMalloc((void **)&(C->d_col), (C->nnz) * sizeof(int));
    cudaMalloc((void **)&(C->d_val), (C->nnz) * sizeof(value_t));
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    // Get Ccol from Ctile
    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    h_get_Ccol_from_Ctile(&comp_bin, C);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    sym_total += ms;

    res.symbolic_ms = sym_total;

    // ── Numeric phase ──
    typedef HashMapNoValue<1> GlobalMapRowOffsets;
    GlobalMapRowOffsets *rowOffsetMaps = nullptr;
    index_t rowOffsetMapCount = 0;

    cudaEventRecord(ev_start); cudaEventSynchronize(ev_start);
    h_form_cval_with_dense_accumulator<GlobalMapRowOffsets>(
        &comp_bin, A, B, C, rowOffsetMaps, rowOffsetMapCount);
    cudaDeviceSynchronize();
    cudaEventRecord(ev_stop); cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    res.numeric_ms = ms;

    res.total_ms = res.symbolic_ms + res.numeric_ms;
    res.nnz_C = C->nnz;

    // Compute intermediate count
    long long ip = 0;
    for (int i = 0; i < A->nnz; i++) {
        int k = A->col[i];
        ip += (long long)(B->rowPtr[k + 1] - B->rowPtr[k]);
    }
    res.intermediate_count = ip;

    // Cleanup
    free_C_matrix(C);
    realse_NHC_tile(B);
    realse_NHC_tile(C);
    realse_compressed_bin(&comp_bin);
    free_bin(&c_bin);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    return res;
}

// ── Public API ──

NHCBaselineResult run_nhc_baseline(NHC_CSR *A, NHC_CSR *B) {
    NHC_CSR C;
    C.M = A->M;
    C.N = B->N;

    if (B->N < threshold_value_selected) {
        // Small-scale path needs d_ptr and d_tem_ptr for C
        cudaMalloc((void **)&C.d_ptr, (A->M + 1) * sizeof(index_t));
        cudaMalloc((void **)&C.d_tem_ptr, (A->M + 1) * sizeof(index_t));
        return run_nhc_small(A, B, &C);
    } else {
        // setup() handles C allocation for compressed path
        return run_nhc_compressed(A, B, &C);
    }
}
