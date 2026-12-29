#pragma once

#include "common-context.cuh"
#include "ggml.h"

// 1-token 64-column register-resident lane-dot dense GEMV for RDNA2/RDNA4
// (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS). Defined in mmvq-moe.cu so mmvq.cu never recompiles.
// Optional F32 bias (`x_bias != nullptr`, length == dst->ne[0]) is fused in the epilogue.
bool ggml_cuda_try_mul_mat_vec_q_dense_lane(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        bool                        allow_q8_1_cache,
        const float *               x_bias = nullptr);

// 1-token same-type 2- or 3-way row_concat dense lane-dot GEMV (replaces ksplit row_concat
// on e.g. Qwen4-35B GDN 8192+512+512 Q8_0 K=2048). Returns skipped node count (>0) or 0.
int ggml_cuda_try_mul_mat_vec_q_dense_lane_row_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        int                         i);

// 1-token dense gate + up + GLU -> optional inline Q8_1 emission via LDS (zero global atomics).
bool ggml_cuda_try_mul_mat_vec_q_dense_lane_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         up_w,
        const ggml_tensor *         gate_w,
        const ggml_tensor *         src1,
        ggml_tensor *               glu_dst,
        ggml_glu_op                 glu_op,
        float                       glu_limit);
