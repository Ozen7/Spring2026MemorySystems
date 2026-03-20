#pragma once

// Forward-declaration header for the NHC baseline wrapper.
// Included by both benchmark.cu and nhc_baseline_wrapper.cu.

#ifndef PIM_NHC_SPGEMM_H_INCLUDED
#define PIM_NHC_SPGEMM_H_INCLUDED
#include "hsmu/inc/NHC_spgemm.h"
#endif

struct NHCBaselineResult {
    float total_ms;
    float symbolic_ms;
    float numeric_ms;
    long long nnz_C;
    long long intermediate_count;
};

NHCBaselineResult run_nhc_baseline(NHC_CSR *A, NHC_CSR *B);
