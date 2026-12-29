#pragma once

#include "common-context.cuh"
#include "ggml.h"

// 1-token 64-column register-resident lane-dot dense GEMV for RDNA2/RDNA4
// (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS). Defined in mmvq-moe.cu so mmvq.cu never recompiles.
// Returns true if handled, false to fall back to ggml_cuda_mul_mat_vec_q.
bool ggml_cuda_try_mul_mat_vec_q_dense_lane(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        bool                        allow_q8_1_cache);
