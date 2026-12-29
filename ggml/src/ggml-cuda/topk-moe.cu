#include "common-math.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "mmvf.cuh"
#include "mmb.cuh"
#include "common-rdna-host.cuh"

#include <cmath>
#include <initializer_list>
#include <map>
#include <mutex>
#include <tuple>

#include "topk-moe-dev.cuh"

// Multi-row F32 1-token router + top-k kernel (self-contained in topk-moe.cu so topk-moe-dev.cuh /
// topk-moe-body.inc / topk-moe.cuh stay untouched and mmvq.cu does not recompile).
// router_rpb rows per 256-thread block share y in registers and cut global atomicAdd contention on r_cnt
// and y loads by router_rpb x (e.g. 256 -> 32 blocks on 256-expert models).
template <int n_experts, int router_rpb>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_router_rpb_cuda(const float *         logits,
                                         float *               weights,
                                         int32_t *             ids,
                                         const int             n_expert_used,
                                         const float           clamp_val,
                                         const float           scale_val,
                                         const topk_moe_config config,
                                         const float *         r_x,
                                         const float *         r_y,
                                         const int             r_ncols2,
                                         const int64_t         r_stride_row,
                                         int *                 r_cnt) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE == 256, "the router row is mul_mat_vec_f's 256-thread block");
    static_assert(router_rpb >= 2 && router_rpb <= TOPK_MOE_ROWS_PER_BLOCK && (n_experts % router_rpb == 0),
                  "router_rpb must divide n_experts and fit in warps per block");

    ggml_cuda_pdl_sync();
    constexpr int block_size = TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE;
    const int tid  = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int row0 = (int) blockIdx.x * router_rpb;
    __shared__ float buf_iw[router_rpb][TOPK_MOE_ROWS_PER_BLOCK];
    __shared__ int   s_last;

    const float2 * y2 = (const float2 *) r_y;
    float sumf[router_rpb];
#pragma unroll
    for (int rr = 0; rr < router_rpb; ++rr) {
        sumf[rr] = 0.0f;
    }
#pragma unroll 4
    for (int col2 = tid; col2 < r_ncols2; col2 += block_size) {
        const float2 tmpy = y2[col2];
#pragma unroll
        for (int rr = 0; rr < router_rpb; ++rr) {
            const float2 * x2 = (const float2 *) (r_x + (int64_t) (row0 + rr) * r_stride_row);
            const float2 tmpx = x2[col2];
            ggml_cuda_mad(sumf[rr], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[rr], tmpx.y, tmpy.y);
        }
    }
#pragma unroll
    for (int rr = 0; rr < router_rpb; ++rr) {
        const float ws = warp_reduce_sum<WARP_SIZE>(sumf[rr]);
        if (threadIdx.x == 0) {
            buf_iw[rr][threadIdx.y] = ws;
        }
    }
    __syncthreads();
    if (threadIdx.y < router_rpb) {
        float v = threadIdx.x < TOPK_MOE_ROWS_PER_BLOCK ? buf_iw[threadIdx.y][threadIdx.x] : 0.0f;
        v = warp_reduce_sum<TOPK_MOE_ROWS_PER_BLOCK>(v);
        if (threadIdx.x == 0) {
            ((float *) logits)[row0 + threadIdx.y] = v;
            __threadfence();
        }
    }
    __syncthreads();
    if (tid == 0) {
        s_last = atomicAdd(r_cnt, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    if (tid == 0) {
        *r_cnt = 0;
    }
    if (threadIdx.y != 0) {
        return;
    }

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ?
            GGML_CUDA_NT_LOAD(logits + expert) : -INFINITY;
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
            softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    if (config.n_groups > 0) {
        group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
    }

    float wt_sum = 0.f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();

    constexpr bool sorted_ok = experts_per_thread >= 2 && n_experts % WARP_SIZE == 0 &&
                               (experts_per_thread & (experts_per_thread - 1)) == 0;
    const bool use_sorted = sorted_ok && config.sorted && !config.delayed_softmax;
    if constexpr (sorted_ok) {
        if (use_sorted) {
            uint64_t key[experts_per_thread];
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                key[i] = topk_moe_key(wt[i], threadIdx.x + i * WARP_SIZE);
            }
            topk_moe_sort_keys<experts_per_thread>(key);

            for (int k = 0; k < n_expert_used; k++) {
                static_assert(WARP_SIZE == 32, "five butterfly stages");
                uint64_t best = key[0];
                best = topk_moe_key_max_stage<16>(best);
                best = topk_moe_key_max_stage<8>(best);
                best = topk_moe_key_max_stage<4>(best);
                best = topk_moe_key_max_stage<2>(best);
                best = topk_moe_key_max_stage<1>(best);

                if (key[0] == best) {
#pragma unroll
                    for (int i = 0; i < experts_per_thread - 1; i++) {
                        key[i] = key[i + 1];
                    }
                    key[experts_per_thread - 1] = 0;
                }

                const float max_val    = topk_moe_key_val(best);
                const int   max_expert = topk_moe_key_expert(best);

                if ((k & (WARP_SIZE - 1)) == threadIdx.x) {
                    output_weights[k / WARP_SIZE] = max_val;
                }

                if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                    ids[k] = max_expert;
                    if (config.with_norm) {
                        wt_sum += max_val;
                    }
                }
            }
        }
    }

    for (int k = 0; k < (use_sorted ? 0 : n_expert_used); k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

#pragma unroll
        for (int i = 1; i < experts_per_thread; i++) {
            const int expert = threadIdx.x + i * warp_size;
            if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }

        static_assert(WARP_SIZE == 32, "five butterfly stages");
        topk_moe_argmax_stage<16>(max_val, max_expert);
        topk_moe_argmax_stage<8>(max_val, max_expert);
        topk_moe_argmax_stage<4>(max_val, max_expert);
        topk_moe_argmax_stage<2>(max_val, max_expert);
        topk_moe_argmax_stage<1>(max_val, max_expert);

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            wt[max_expert / warp_size] = -INFINITY;
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        if (n_expert_used <= TOPK_MOE_SUM_ROWS_SHORT_NCOLS) {
            float seq = 0.0f;
            for (int j = 0; j < n_expert_used; j++) {
                seq += ggml_cuda_shfl(output_weights[0], j, warp_size);
            }
            wt_sum = seq;
        } else if (n_expert_used <= WARP_SIZE) {
            wt_sum = warp_reduce_sum(threadIdx.x < n_expert_used ? output_weights[0] : 0.f);
        } else {
            wt_sum = warp_reduce_sum(wt_sum);
        }
        wt_sum = max(wt_sum, clamp_val) + config.norm_bias;
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            float w = output_weights[i];
            if (config.with_norm) {
                w = w / wt_sum;
            }
            weights[idx] = w * scale_val;
        }
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config,
                (const float *) nullptr, (const float *) nullptr, 0, (int64_t) 0, (int *) nullptr);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per class when the fold LAUNCHES.  A gate has to be
// able to tell "the fused router ran" from "the matcher stopped firing": both read the same logit number on a
// comparison arm, which is how a change that silently disabled this fold was nearly shipped (WORKLOG.md 261211.015).
static void topk_moe_trace(const bool router, const ggml_tensor * logits, const ggml_tensor * denom,
                           const ggml_cuda_topk_moe_args & args) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    static bool seen[2] = { false, false };
    if (!on || seen[router ? 1 : 0]) {
        return;
    }
    seen[router ? 1 : 0] = true;
    GGML_LOG_WARN("FUSE_TRACE topk-moe FIRE router=%d experts=%d n_rows=%d norm=%d groups=%d used=%d\n",
                  (int) router, (int) logits->ne[0], (int) logits->ne[1], (int) (denom != nullptr),
                  args.n_groups, args.n_group_used);
}

// denom is the node that turns the weight sum into the normalisation divisor: CLAMP (the sum clamped
// from below, op param 0) or, since upstream 51ab45e3c, SCALE with scale 1 whose bias is ADDED
// (DeepSeek-V4.1 / Inkling 2).  Both are read here, so the fused kernel's denominator is the unfused
// chain's.
static topk_moe_config topk_moe_make_config(const ggml_cuda_topk_moe_args & args, const ggml_tensor * denom, float & clamp_val) {
    float norm_bias = 0.0f;
    if (denom) {
        if (denom->op == GGML_OP_SCALE) {
            norm_bias = ggml_get_op_params_f32(denom, 1);
        } else {
            clamp_val = ggml_get_op_params_f32(denom, 0);
        }
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;
    // GGML_CUDA_TOPK_SORTED=0: the per-round scan of every candidate (same result)
    static const bool sorted = [] { const char * e = getenv("GGML_CUDA_TOPK_SORTED"); return !e || atoi(e) != 0; }();
    config.sorted            = sorted;
    return config;
}

// GGML_CUDA_ROUTER_TOPK_LOG=1: a census of the topk-moe launches, folded with the router MUL_MAT or plain, per device,
// expert count, token count and router weight type; one plain stderr line (the server's default log level drops INFO)
// each time a count reaches a power of two.  It counts graph builds and captures, not CUDA-graph replays.  Never set it
// in hash runs of llama-cli (stderr mixes into the text).
static void topk_moe_census(const int device, const bool folded, const int n_experts, const int n_rows,
                            const ggml_type type, const bool padded) {
    static const bool log = getenv("GGML_CUDA_ROUTER_TOPK_LOG") != nullptr;
    if (!log) {
        return;
    }
    static std::mutex mtx;
    static std::map<std::tuple<int, bool, int, int, int>, uint64_t> counts;
    std::lock_guard<std::mutex> lock(mtx);
    const uint64_t n = ++counts[std::make_tuple(device, folded, n_experts, n_rows, (int) type)];
    if ((n & (n - 1)) == 0) {
        fprintf(stderr, "router_topk_moe census: device %d n_experts %d T %d %s: %s x %llu%s\n", device, n_experts, n_rows,
                      folded ? ggml_type_name(type) : "-", folded ? "folded" : "plain topk", (unsigned long long) n,
                      folded ? (padded ? " (padded)" : " (not padded)") : "");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    float clamp_val = -INFINITY;
    const topk_moe_config config = topk_moe_make_config(args, denom, clamp_val);

    topk_moe_trace(false, logits, denom, args);
    topk_moe_census(ctx.device, false, n_experts, n_rows, GGML_TYPE_COUNT, false);

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

// Router MUL_MAT (1..4 token columns) + topk-moe in one launch (see topk_moe_cuda's router mode): only where the unfused
// router is mul_mat_vec_f with a 256-thread block, so every logit keeps its bits, and the topk has no bias and no delayed
// softmax.  F32 weights with 64/128/256 experts and 1 token on every 32-wide arch, and 2..4 token columns on RDNA3_0 too;
// BF16 weights, 512 experts and the 2..4-token verify columns (MTP) on RDNA4.
// The predicate re-checks the dispatcher's route in its own order (ggml_cuda_mul_mat): a Hadamard-hinted MUL_MAT takes
// the FWHT path there and a compute-buffer src0 with padding is cleared through cuBLAS, so neither may fold here.
// GGML_CUDA_ROUTER_TOPK=0: off; =2: on also where the RDNA4 gate declines (A/B).
bool ggml_cuda_router_topk_moe_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * router, const ggml_tensor * logits,
                                  const ggml_tensor * bias, const ggml_cuda_topk_moe_args & args) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK"); return e == nullptr || atoi(e) != 0; }();
    // GGML_CUDA_ROUTER_TOPK=2: also on RDNA4 with 256 experts (A/B of the gate below)
    static const bool force = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK"); return e != nullptr && atoi(e) == 2; }();
    const ggml_tensor * x = router->src[0];
    const ggml_tensor * y = router->src[1];
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    if (!on || router->op != GGML_OP_MUL_MAT || router != logits || bias != nullptr || args.delayed_softmax ||
            ggml_get_op_params_i32(router, 1) == GGML_HINT_SRC0_IS_HADAMARD || bad_padding_clear ||
            ggml_cuda_mm_scaled(router) ||   // its weight-scale post-pass would be lost
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) ||
            (y->type != GGML_TYPE_F32 && !(y->type == GGML_TYPE_BF16 && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16))) ||
            router->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_matrix(x) || x->ne[0] % 2 != 0 || !ggml_is_contiguous(y) ||
            !ggml_is_contiguous(router) || y->ne[1] < 1 || y->ne[1] > 4 || y->ne[2] != 1 || y->ne[3] != 1 ||
            (x->ne[1] != 64 && x->ne[1] != 128 && x->ne[1] != 256 && x->ne[1] != 512)) {
        return false;
    }
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ctx.device];
    // the dispatcher takes MMB ahead of mul_mat_vec_f where it supports the shape
    // (the dispatcher asks ggml_cuda_should_use_mmvf with ne11 = 1 for every column count of the decode/verify band)
    if (dev.warp_size != 32 || ggml_cuda_mmb_supported_mm(x, y, router) ||
            !ggml_cuda_should_use_mmvf(x, y->type, dev.cc, dev.warp_size, 1, /*mul_mat_id =*/ false)) {
        return false;
    }
    // the BF16 router, 512 experts and 2..4 token columns: RDNA4, and the 2..4 token columns of an F32 router with up to
    // 256 experts on RDNA3_0 (every other arch keeps the F32 1-token fold)
    // GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0: RDNA3_0 keeps the 1-token fold only
    static const bool rdna3_verify_on = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const bool rdna3_verify = rdna3_verify_on && GGML_CUDA_CC_IS_RDNA3_0(dev.cc) && x->type == GGML_TYPE_F32 && x->ne[1] <= 256;
    if (!GGML_CUDA_CC_IS_RDNA4(dev.cc) && !rdna3_verify && (x->type != GGML_TYPE_F32 || x->ne[1] > 256 || y->ne[1] > 1)) {
        return false;
    }
    // RDNA4, 256 experts: the unpadded one launch (256 blocks of 256 threads, the gfx1201 grid-stall shape) was slower
    // than the two (Qwen3.6-35B-A3B tg128 about -1 % on R9700).  Padded past the stall (ggml_cuda_op_router_topk_moe) it
    // wins (Qwen4-35B-A3B Q4_K_M, 2 x R9700 -sm tensor, tg128 +0.5..1.0 %), so it stays off only where the launch would
    // not pad (GGML_CUDA_GRID_STALL_PAD=0).
    static const bool router_topk_rdna4 = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_RDNA4"); return e == nullptr || atoi(e) != 0; }();
    if (GGML_CUDA_CC_IS_RDNA4(dev.cc) && x->ne[1] > 128 && !force && !router_topk_rdna4 &&
            !ggml_cuda_grid_stall_pad(dim3((unsigned) x->ne[1], 1, 1), dim3(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1),
                                      nullptr, 1, /*quiet =*/ true)) {
        return false;
    }
    // mul_mat_vec_f's block size choice (mmvf.cu): the fewest K iterations, the smallest block on a tie
    const int64_t max_block_size = dev.cc > GGML_CUDA_CC_OFFSET_AMD && dev.cc < GGML_CUDA_CC_RDNA1 ? 128 : 256;
    int64_t block_size_best = dev.warp_size;
    int64_t niter_best      = (x->ne[0] + 2*dev.warp_size - 1) / (2*dev.warp_size);
    for (int64_t block_size = 2*dev.warp_size; block_size <= max_block_size; block_size += dev.warp_size) {
        const int64_t niter = (x->ne[0] + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best == TOPK_MOE_ROWS_PER_BLOCK * 32;
}

template <typename T> struct topk_moe_type_tag { using type = T; };   // the router weight type, as a value

void ggml_cuda_router_topk_moe_prepare(ggml_backend_cuda_context &     ctx,
                                       const ggml_tensor *             router,
                                       ggml_tensor *                   weights,
                                       ggml_tensor *                   ids,
                                       const ggml_tensor *             denom,
                                       const ggml_tensor *             scale,
                                       const ggml_cuda_topk_moe_args & args,
                                       ggml_cuda_router_topk_launch &  L) {
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    const ggml_tensor * x = router->src[0];
    const int n_experts = x->ne[1];
    const int n_tokens  = router->ne[1];   // token columns: logits [n_experts, n_tokens], one selection row each
    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= 4 && ggml_nrows(router) == n_tokens);
    L.n_expert_used = weights->ne[1];
    L.scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    L.clamp_val = -INFINITY;
    L.config = topk_moe_make_config(args, denom, L.clamp_val);

    topk_moe_trace(true, router, denom, args);

    // the last slot of the MoE reduction counters: the down + reduction fold uses at most GGML_CUDA_MOE_RED_CNT - 1
    L.cnt = ctx.moe_red_counters() + GGML_CUDA_MOE_RED_CNT - 1;
    // 256 experts x 256 threads is the gfx1201 dispatch-stall shape (a multiple of 256 blocks): one empty block more
    dim3 grid(n_experts, 1, 1);
    const dim3 block(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "router_topk_moe")) {
        grid.x++;   // the kernel returns at once for blockIdx.x >= n_experts
    }
    topk_moe_census(ctx.device, true, n_experts, n_tokens, x->type, grid.x > (unsigned) n_experts);
    L.grid_x     = grid.x;
    L.n_experts  = n_experts;
    L.n_tokens   = n_tokens;
    L.logits     = (const float *) router->data;
    L.weights    = (float *) weights->data;
    L.ids        = (int32_t *) ids->data;
    L.x          = x->data;
    L.x_type     = x->type;
    L.y          = router->src[1]->data;
    L.y_type     = router->src[1]->type;
    L.ncols2     = (int) (x->ne[0] / 2);
    L.stride_row = (int64_t) (x->nb[1] / ggml_type_size(x->type));   // = nb[1] / sizeof(x_t)
}

void ggml_cuda_router_topk_moe_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_router_topk_launch & L) {
    if (L.n_tokens == 1 && L.x_type == GGML_TYPE_F32 && L.y_type == GGML_TYPE_F32) {
        // Multi-row router blocks (GGML_CUDA_ROUTER_TOPK_RPB=1|4|8, default 8 on RDNA2/RDNA4):
        // cuts global atomicAdd contention on r_cnt and y loads by 8x (256->32 blocks on 256-expert models).
        static const int rpb_env = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_RPB"); return e ? atoi(e) : -1; }();
        const int cc_rt = ggml_cuda_info().devices[ctx.device].cc;
        int rpb = (rpb_env == 1 || rpb_env == 4 || rpb_env == 8)
            ? rpb_env
            : ((GGML_CUDA_CC_IS_RDNA2(cc_rt) || GGML_CUDA_CC_IS_RDNA4(cc_rt)) && L.n_experts >= 64 ? 8 : 1);
        if (L.n_experts % rpb != 0) {
            rpb = 1;
        }
        if (rpb == 4 || rpb == 8) {
            const dim3 grid_rpb((unsigned) (L.n_experts / rpb), 1, 1);
            const dim3 block_rpb(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1);
            const ggml_cuda_kernel_launch_params lp_rpb = ggml_cuda_kernel_launch_params(grid_rpb, block_rpb, 0, ctx.stream());
            const auto launch_rpb = [&](auto ne_c, auto rpb_c) {
                constexpr int NE  = decltype(ne_c)::value;
                constexpr int RPB = decltype(rpb_c)::value;
                ggml_cuda_kernel_launch(topk_moe_router_rpb_cuda<NE, RPB>, lp_rpb,
                    L.logits, L.weights, L.ids,
                    L.n_expert_used, L.clamp_val, L.scale_val, L.config,
                    (const float *) L.x, (const float *) L.y, L.ncols2, L.stride_row, L.cnt);
            };
            const auto dispatch_rpb = [&](auto ne_c) {
                if (rpb == 8) {
                    launch_rpb(ne_c, std::integral_constant<int, 8>{});
                } else {
                    launch_rpb(ne_c, std::integral_constant<int, 4>{});
                }
            };
            switch (L.n_experts) {
                case  64: dispatch_rpb(std::integral_constant<int,  64>{}); return;
                case 128: dispatch_rpb(std::integral_constant<int, 128>{}); return;
                case 256: dispatch_rpb(std::integral_constant<int, 256>{}); return;
                case 512: dispatch_rpb(std::integral_constant<int, 512>{}); return;
                default: break;
            }
        }
    }

    const dim3 grid(L.grid_x, 1, 1);
    const dim3 block(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    const auto launch_t = [&](auto ne_c, auto x_c, auto t_c, auto y_c) {
        constexpr int NE = decltype(ne_c)::value;
        constexpr int T  = decltype(t_c)::value;
        using x_t = typename decltype(x_c)::type;
        using y_t = typename decltype(y_c)::type;
        ggml_cuda_kernel_launch(topk_moe_cuda<NE, false, true, x_t, T, y_t>, launch_params,
            L.logits, L.weights, L.ids, (float *) nullptr, T,
            L.n_expert_used, L.clamp_val, L.scale_val, L.config,
            (const x_t *) L.x, (const y_t *) L.y, L.ncols2, L.stride_row, L.cnt);
    };
    const auto launch_xy = [&](auto ne_c, auto x_c, auto y_c) {
        switch (L.n_tokens) {
            case 1: launch_t(ne_c, x_c, std::integral_constant<int, 1>{}, y_c); break;
            case 2: launch_t(ne_c, x_c, std::integral_constant<int, 2>{}, y_c); break;
            case 3: launch_t(ne_c, x_c, std::integral_constant<int, 3>{}, y_c); break;
            case 4: launch_t(ne_c, x_c, std::integral_constant<int, 4>{}, y_c); break;
            default: GGML_ABORT("fatal error");
        }
    };
    const auto launch_x = [&](auto ne_c, auto x_c) {
        if (L.y_type == GGML_TYPE_BF16) {
            launch_xy(ne_c, x_c, topk_moe_type_tag<nv_bfloat16>{});
        } else {
            GGML_ASSERT(L.y_type == GGML_TYPE_F32);
            launch_xy(ne_c, x_c, topk_moe_type_tag<float>{});
        }
    };
    const auto launch = [&](auto ne_c) {
        if (L.x_type == GGML_TYPE_BF16) {
            launch_x(ne_c, topk_moe_type_tag<nv_bfloat16>{});
        } else {
            GGML_ASSERT(L.x_type == GGML_TYPE_F32);
            launch_x(ne_c, topk_moe_type_tag<float>{});
        }
    };
    switch (L.n_experts) {
        case  64: launch(std::integral_constant<int,  64>{}); break;
        case 128: launch(std::integral_constant<int, 128>{}); break;
        case 256: launch(std::integral_constant<int, 256>{}); break;
        case 512: launch(std::integral_constant<int, 512>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,   // CLAMP, or SCALE(sum + bias)
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args) {
    ggml_cuda_router_topk_launch L;
    ggml_cuda_router_topk_moe_prepare(ctx, router, weights, ids, denom, scale, args, L);
    ggml_cuda_router_topk_moe_launch(ctx, L);
}
