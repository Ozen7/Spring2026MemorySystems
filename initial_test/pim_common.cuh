#pragma once

// ── Guard-wrapped includes of existing HSMU headers ──
// These headers lack include guards, so we wrap them ourselves.

#ifndef PIM_NHC_SPGEMM_H_INCLUDED
#define PIM_NHC_SPGEMM_H_INCLUDED
#include "hsmu/inc/NHC_spgemm.h"
#endif

// cuda_comm.h has its own guard (_Z_COMMON_)
#include "hsmu/inc/cuda_comm.h"

#ifndef PIM_MMIO_HIGHLEVEL_H_INCLUDED
#define PIM_MMIO_HIGHLEVEL_H_INCLUDED
#include "hsmu/src/mmio_highlevel.h"
#endif

#ifndef PIM_LOADING_CUH_INCLUDED
#define PIM_LOADING_CUH_INCLUDED
#include "hsmu/src/loading.cuh"
#endif

#include <cub/cub.cuh>
#include <cusparse.h>

// ── CUDA event-based GPU timer ──

struct GpuTimer {
    cudaEvent_t start, stop;

    GpuTimer() {
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
    }
    ~GpuTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void Start(cudaStream_t s = 0) { CHECK_CUDA(cudaEventRecord(start, s)); }

    void Stop(cudaStream_t s = 0) {
        CHECK_CUDA(cudaEventRecord(stop, s));
        CHECK_CUDA(cudaEventSynchronize(stop));
    }

    float ElapsedMs() {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// ── Host-side intermediate product count ──

inline long long compute_intermediate_count(const NHC_CSR *A, const NHC_CSR *B) {
    long long count = 0;
    for (index_t i = 0; i < A->M; i++) {
        for (index_t p = A->rowPtr[i]; p < A->rowPtr[i + 1]; p++) {
            index_t k = A->col[p];
            count += (long long)(B->rowPtr[k + 1] - B->rowPtr[k]);
        }
    }
    return count;
}

// ── GPU memory query ──

inline size_t get_free_gpu_memory() {
    size_t free_bytes, total_bytes;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// ── Extract matrix base name from path ──

inline void extract_matrix_name(const char *path, char *out, size_t out_size) {
    const char *last_slash = strrchr(path, '/');
    const char *name_start = last_slash ? last_slash + 1 : path;
    const char *last_dot = strrchr(name_start, '.');
    size_t len = last_dot ? (size_t)(last_dot - name_start) : strlen(name_start);
    if (len >= out_size) len = out_size - 1;
    strncpy(out, name_start, len);
    out[len] = '\0';
}
