#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "gated_delta_net_chunked.cuh"
#include "common-rdna-host.cuh"
#include "gdn-norm-gate.cuh"
#include "unary.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/norm.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// NG: the last CTA of each (sequence, head) also computes the GDN output gated norm of its rows (gdn_ng_args)
// the scale of rms_norm_f32<T, 32, 1, true> for a row of 128 values, with the same order of the sums
template <typename T>
static __device__ __forceinline__ float gdn_rms_norm_scale(const T * row, const int lane, const float eps) {
    const float4 x = rms_norm_load4(row, lane % 32);
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool NG = false, bool prologue = false, bool vec4_col = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     int           beta_sigmoid,
                                     const int32_t * s_ids,
                                     int64_t       s_row_stride,
                                     const gdn_replay_args rep,
                                     const gdn_ng_args ng) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    // s_ids: the input state is read straight from the cache rows a deferred GET_ROWS would have gathered
    // (row s_ids[sequence], s_row_stride floats apart); the gather is a plain copy, so the values are the same
    if (s_ids != nullptr) {
        curr_state += (int64_t) s_ids[sequence] * s_row_stride + h_idx * S_v * S_v + col * S_v;
    } else {
        curr_state += state_in_offset + col * S_v;
    }
    if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
        const float4 s4 = ((const float4 *) curr_state)[lane_in_col];
        s_shard[0] = s4.x;
        s_shard[1] = s4.y;
        s_shard[2] = s4.z;
        s_shard[3] = s4.w;
    } else {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r]  = curr_state[i];
        }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
            if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
                const float4 k4 = ((const float4 *) k_t)[lane_in_col];
                k_reg[0] = k4.x;
                k_reg[1] = k4.y;
                k_reg[2] = k4.z;
                k_reg[3] = k4.w;
            } else {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
                }
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
            if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
                ((float4 *) (state + col * S_v))[lane_in_col] =
                    make_float4(s_shard[0], s_shard[1], s_shard[2], s_shard[3]);
            } else {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
                }
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        // beta_sigmoid: beta is the pre-sigmoid value (the UNARY(sigmoid) node was fused in); same expression as
        // unary.cu op_sigmoid.  A prologue launch carries the raw logits (beta_sigmoid false) and applies its own
        // sigmoid below.
        float beta_val = beta_sigmoid ? 1.0f / (1.0f + expf(-*beta_t)) : *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
            const float4 k4 = ((const float4 *) k_t)[lane_in_col];
            const float4 q4 = ((const float4 *) q_t)[lane_in_col];
            k_reg[0] = k4.x; k_reg[1] = k4.y; k_reg[2] = k4.z; k_reg[3] = k4.w;
            q_reg[0] = q4.x; q_reg[1] = q4.y; q_reg[2] = q4.z; q_reg[3] = q4.w;
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
                q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
            }
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for, to T
            const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = round_t(scale_k * k_reg[r]);
                k_reg[r] = round_t(k_reg[r] * rep.qk_scale);
                q_reg[r] = round_t(scale_q * q_reg[r]);
                q_reg[r] = round_t(q_reg[r] * rep.qk_scale);
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                    if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
                        ((float4 *) dk)[lane_in_col] = make_float4(k_reg[0], k_reg[1], k_reg[2], k_reg[3]);
                    } else {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                        }
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                if constexpr (NG) {
                    __hip_atomic_store(attn_data + col, attn_col * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    attn_data[col] = attn_col * scale;
                }
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                if constexpr (NG) {
                    __hip_atomic_store(attn_data + col, attn_col * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    attn_data[col] = attn_col * scale;
                }
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (NG) {
        // The head's 128 columns come from gridDim.z CTAs: the last to arrive (after every CTA's attn stores are
        // released) computes unary_gated_q8_1_norm_kernel's rows r = token*H + head from the stored values, in that
        // kernel's arithmetic (gdn-norm-gate.cuh) and its block_reduce<SUM, 256> order: lanes 0..3 the four warp sums
        // of the 128 terms, lanes 4..31 the +0.0 its other four warps and the sentinel give.  Then resets the counter.
        static_assert(S_v == 128 && !KDA && !keep_rs_t && cols_per_warp == 4, "the norm fold's shape");
        __shared__ int   s_ng_last;
        __shared__ float s_ng_sum[4];
        const int wid  = threadIdx.y;
        const int lid  = threadIdx.x;
        const int tcol = wid*32 + lid;
        __threadfence();
        __syncthreads();
        if (tcol == 0) {
            int * c = ng.ctr + (int64_t) sequence*H + h_idx;
            const int last = atomicAdd(c, 1) == (int) gridDim.z - 1;
            if (last) {
                *c = 0;
            }
            s_ng_last = last;
        }
        __syncthreads();
        if (s_ng_last) {
            __threadfence();
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int64_t r  = ((int64_t) sequence*n_tokens + t)*H + h_idx;
                // the other CTAs' columns: agent-scope loads, so no stale line of this CU's caches is read
                const float xi = __hip_atomic_load(dst + r*S_v + tcol, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                // the reference's exact shape (unary_gated_q8_1_norm_kernel: `tid < 128 ? sq : 0.0f` into the reduce): a plain
                // reduce(sq) compiles to a different FMA contraction around the first butterfly add and is 1 ulp off in
                // rare rows
                float sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tcol < 128 ? gdn_ng_sq(xi) : 0.0f);
                if (lid == 0) {
                    s_ng_sum[wid] = sum;
                }
                __syncthreads();
                sum = block_reduce_policy<block_reduce_method::SUM, float>::sentinel();
                if (lid < 4) {
                    sum = s_ng_sum[lid];
                }
                sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(sum);
                const float scale = gdn_ng_scale(sum, ng.eps);
                if (ng.silu) {
                    gdn_ng_q8_1<gdn_ng_silu>(xi, ng.z[t*ng.z_s2 + (int64_t) h_idx*ng.z_s1 + tcol], ng.w[tcol], scale,
                            ng.y, r*128 + tcol, ng.row_len, lid);
                } else {
                    gdn_ng_q8_1<gdn_ng_sigmoid>(xi, ng.z[t*ng.z_s2 + (int64_t) h_idx*ng.z_s1 + tcol], ng.w[tcol], scale,
                            ng.y, r*128 + tcol, ng.row_len, lid);
                }
                __syncthreads();   // s_ng_sum is rewritten for the next token
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        if constexpr (vec4_col && std::is_same_v<T, float> && rows_per_lane == 4) {
            ((float4 *) (state + col * S_v))[lane_in_col] =
                make_float4(s_shard[0], s_shard[1], s_shard[2], s_shard[3]);
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i          = r * lanes_per_col + lane_in_col;
                state[col * S_v + i] = s_shard[r];
            }
        }
    }
}

// 1-token F32 S_v=128 GDN decode + output gated RMSNorm->Q8_1 finisher:
//   CTA_PARTS == 1: 1 CTA/head (8 warps = 256 threads, grid = (H, 1, 1)), zero fences/atomics.
//   CTA_PARTS == 2: 2 CTAs/head (4 warps = 128 threads, grid = (H, 1, 2)), 2-CTA atomic barrier
//                   for balanced CU wave fill when H does not divide 2*nsm (e.g. H=48 on 32-CU GPUs).
// Both variants load q/k once into float4 registers, pipeline 2 coalesced 128-byte float4 state
// columns in flight per warp (2x MLP), and keep their own attn columns in LDS for the gdn_ng finisher.
template <bool prologue, int CTA_PARTS = 1>
__global__ void __launch_bounds__(CTA_PARTS == 1 ? 256 : 128, CTA_PARTS == 1 ? 2 : 4)
gated_delta_net_decode_lds_ng_cuda(const float * __restrict__ q,
                                   const float * __restrict__ k,
                                   const float * __restrict__ v,
                                   const float * __restrict__ g,
                                   const float * __restrict__ beta,
                                   const float * __restrict__ curr_state,
                                   float *       __restrict__ dst,
                                   float *       __restrict__ state,
                                   int64_t       H,
                                   int64_t       sq1,
                                   int64_t       sv1,
                                   int64_t       sb1,
                                   const uint3   neqk1_magic,
                                   float         scale,
                                   int           beta_sigmoid,
                                   const int32_t * s_ids,
                                   int64_t       s_row_stride,
                                   const gdn_replay_args rep,
                                   const gdn_ng_args ng) {
    static_assert(CTA_PARTS == 1 || CTA_PARTS == 2, "CTA_PARTS must be 1 or 2");
    constexpr int S_v          = 128;
    constexpr int NWARPS       = CTA_PARTS == 1 ? 8 : 4;
    constexpr int COLS_PER_CTA = S_v / CTA_PARTS; // 128 or 64
    constexpr int PAIRS_PER_W  = (COLS_PER_CTA / NWARPS) / 2; // 8 pairs = 16 cols/warp

    const uint32_t h_idx = blockIdx.x;
    const int part = CTA_PARTS == 1 ? 0 : (int) blockIdx.z;
    const int lane = threadIdx.x; // 0..31
    const int wid  = threadIdx.y; // 0..NWARPS-1
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    __shared__ float s_attn[COLS_PER_CTA];
    __shared__ float s_ng_sum[4];
    [[maybe_unused]] __shared__ int s_ng_last;

    ggml_cuda_pdl_sync();

    const float * q_t = q + iq1 * sq1;
    const float * k_t = k + iq1 * sq1;
    const float * v_t = v + h_idx * sv1;
    const float * beta_t = beta + h_idx * sb1;
    const float * g_t    = g    + h_idx * sb1;

    float4 k4 = ((const float4 *) k_t)[lane];
    float4 q4 = ((const float4 *) q_t)[lane];
    float beta_val = beta_sigmoid ? 1.0f / (1.0f + expf(-*beta_t)) : *beta_t;
    float g_log    = *g_t;

    if constexpr (prologue) {
        float tmp_k = 0.0f;
        tmp_k += k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w;
        const float scale_k = rsqrtf(warp_reduce_sum<32>(tmp_k) / 128 + rep.eps);
        float tmp_q = 0.0f;
        tmp_q += q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w;
        const float scale_q = rsqrtf(warp_reduce_sum<32>(tmp_q) / 128 + rep.eps);

        k4.x = (scale_k * k4.x) * rep.qk_scale;
        k4.y = (scale_k * k4.y) * rep.qk_scale;
        k4.z = (scale_k * k4.z) * rep.qk_scale;
        k4.w = (scale_k * k4.w) * rep.qk_scale;
        q4.x = (scale_q * q4.x) * rep.qk_scale;
        q4.y = (scale_q * q4.y) * rep.qk_scale;
        q4.z = (scale_q * q4.z) * rep.qk_scale;
        q4.w = (scale_q * q4.w) * rep.qk_scale;

        beta_val = 1.0f / (1.0f + expf(-beta_val));
        const float alpha = g_log + rep.dt[h_idx];
        g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
    }

    const float g_val = expf(g_log);

    const float * s_in_head = (s_ids != nullptr)
        ? (curr_state + (int64_t) s_ids[0] * s_row_stride + h_idx * S_v * S_v)
        : (curr_state + h_idx * S_v * S_v);
    float * s_out_head = state + h_idx * S_v * S_v;
    float * attn_head  = dst + h_idx * S_v;
    const int col_base = part * COLS_PER_CTA;

#pragma unroll 2
    for (int it = 0; it < PAIRS_PER_W; ++it) {
        const int lcol0 = wid + (2 * it) * NWARPS;
        const int lcol1 = wid + (2 * it + 1) * NWARPS;
        const int col0  = col_base + lcol0;
        const int col1  = col_base + lcol1;

        float4 s4_0 = ((const float4 *) (s_in_head + col0 * S_v))[lane];
        float4 s4_1 = ((const float4 *) (s_in_head + col1 * S_v))[lane];
        const float v0 = v_t[col0];
        const float v1 = v_t[col1];

        const float kv_s0 = s4_0.x * k4.x + s4_0.y * k4.y + s4_0.z * k4.z + s4_0.w * k4.w;
        const float kv_s1 = s4_1.x * k4.x + s4_1.y * k4.y + s4_1.z * k4.z + s4_1.w * k4.w;
        const float kv_c0 = warp_reduce_sum<32>(kv_s0);
        const float kv_c1 = warp_reduce_sum<32>(kv_s1);
        const float d0    = (v0 - g_val * kv_c0) * beta_val;
        const float d1    = (v1 - g_val * kv_c1) * beta_val;

        s4_0.x = g_val * s4_0.x + k4.x * d0;
        s4_0.y = g_val * s4_0.y + k4.y * d0;
        s4_0.z = g_val * s4_0.z + k4.z * d0;
        s4_0.w = g_val * s4_0.w + k4.w * d0;

        s4_1.x = g_val * s4_1.x + k4.x * d1;
        s4_1.y = g_val * s4_1.y + k4.y * d1;
        s4_1.z = g_val * s4_1.z + k4.z * d1;
        s4_1.w = g_val * s4_1.w + k4.w * d1;

        ((float4 *) (s_out_head + col0 * S_v))[lane] = s4_0;
        ((float4 *) (s_out_head + col1 * S_v))[lane] = s4_1;

        const float ap0 = s4_0.x * q4.x + s4_0.y * q4.y + s4_0.z * q4.z + s4_0.w * q4.w;
        const float ap1 = s4_1.x * q4.x + s4_1.y * q4.y + s4_1.z * q4.z + s4_1.w * q4.w;
        const float ac0 = warp_reduce_sum<32, true>(ap0);
        const float ac1 = warp_reduce_sum<32, true>(ap1);
        if (lane == 0) {
            const float a0 = ac0 * scale;
            const float a1 = ac1 * scale;
            s_attn[lcol0]   = a0;
            s_attn[lcol1]   = a1;
            attn_head[col0] = a0;
            attn_head[col1] = a1;
        }
    }

    ggml_cuda_pdl_lc();

    if constexpr (CTA_PARTS == 1) {
        __syncthreads();
        if (wid < 4) {
            const int tcol = wid * 32 + lane;
            const float xi = s_attn[tcol];
            float sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tcol < 128 ? gdn_ng_sq(xi) : 0.0f);
            if (lane == 0) {
                s_ng_sum[wid] = sum;
            }
            __syncthreads();
            sum = block_reduce_policy<block_reduce_method::SUM, float>::sentinel();
            if (lane < 4) {
                sum = s_ng_sum[lane];
            }
            sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(sum);
            const float ng_scale = gdn_ng_scale(sum, ng.eps);
            if (ng.silu) {
                gdn_ng_q8_1<gdn_ng_silu>(xi, ng.z[(int64_t) h_idx * ng.z_s1 + tcol], ng.w[tcol], ng_scale,
                        ng.y, (int64_t) h_idx * 128 + tcol, ng.row_len, lane);
            } else {
                gdn_ng_q8_1<gdn_ng_sigmoid>(xi, ng.z[(int64_t) h_idx * ng.z_s1 + tcol], ng.w[tcol], ng_scale,
                        ng.y, (int64_t) h_idx * 128 + tcol, ng.row_len, lane);
            }
        } else {
            __syncthreads();
        }
    } else {
        __threadfence();
        __syncthreads();
        if (wid == 0 && lane == 0) {
            int * c = ng.ctr + h_idx;
            const int last = atomicAdd(c, 1) == 1;
            if (last) {
                *c = 0;
            }
            s_ng_last = last;
        }
        __syncthreads();
        if (s_ng_last) {
            __threadfence();
            const int tcol = wid * 32 + lane;
            const float xi = (tcol >= col_base && tcol < col_base + COLS_PER_CTA)
                ? s_attn[tcol - col_base]
                : __hip_atomic_load(attn_head + tcol, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tcol < 128 ? gdn_ng_sq(xi) : 0.0f);
            if (lane == 0) {
                s_ng_sum[wid] = sum;
            }
            __syncthreads();
            sum = block_reduce_policy<block_reduce_method::SUM, float>::sentinel();
            if (lane < 4) {
                sum = s_ng_sum[lane];
            }
            sum = block_reduce_policy<block_reduce_method::SUM, float>::reduce(sum);
            const float ng_scale = gdn_ng_scale(sum, ng.eps);
            if (ng.silu) {
                gdn_ng_q8_1<gdn_ng_silu>(xi, ng.z[(int64_t) h_idx * ng.z_s1 + tcol], ng.w[tcol], ng_scale,
                        ng.y, (int64_t) h_idx * 128 + tcol, ng.row_len, lane);
            } else {
                gdn_ng_q8_1<gdn_ng_sigmoid>(xi, ng.z[(int64_t) h_idx * ng.z_s1 + tcol], ng.w[tcol], ng_scale,
                        ng.y, (int64_t) h_idx * 128 + tcol, ng.row_len, lane);
            }
        }
    }
    GGML_UNUSED(H);
}

template <int L, int C, bool only_lane0 = false>
static __device__ __forceinline__ void gdn_warp_reduce_sum_multi(float (&x)[C]) {
#if defined(GGML_USE_HIP) && defined(RDNA2)
    static_assert(L >= 2 && L <= 32 && (L & (L - 1)) == 0, "L must be a power of two in 2..32");
#pragma unroll
    for (int c = 0; c < C; c++) {
        x[c] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x[c]);
    }
    if constexpr (L >= 4) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            x[c] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x[c]);
        }
    }
    if constexpr (L >= 8) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            x[c] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x[c]);
        }
    }
    if constexpr (L >= 16) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            x[c] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x[c]);
        }
    }
    if constexpr (L == 32) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            x[c] += ggml_hip_permlanex16<only_lane0, true>(x[c]);
        }
    }
#else
#pragma unroll
    for (int c = 0; c < C; c++) {
        x[c] = warp_reduce_sum<L, only_lane0>(x[c]);
    }
#endif
}

// RDNA2 multi-column vec4 GATED_DELTA_NET prefill kernel (S_v = 128, F32, non-KDA, wave32).
// Single-warp CTAs: 4 groups of L=8 lanes per warp, each group owning C_VERT=4 contiguous state columns
// (16 columns/warp, 16 rows/lane via 4 coalesced float4 transactions, 0 permlanex16, 0 scratch).
template <int L, int C_VERT, bool replay, bool prologue>
__global__ void __launch_bounds__(32, 8)
gated_delta_net_rdna2_vec4_cuda(const float * __restrict__     q,
                                const float * __restrict__     k,
                                const float * __restrict__     v,
                                const float * __restrict__     g,
                                const float * __restrict__     beta,
                                const float * __restrict__     curr_state,
                                float * __restrict__           dst,
                                float * __restrict__           state,
                                int64_t                        H,
                                int64_t                        n_tokens,
                                int64_t                        n_seqs,
                                int64_t                        sq1,
                                int64_t                        sq2,
                                int64_t                        sq3,
                                int64_t                        sv1,
                                int64_t                        sv2,
                                int64_t                        sv3,
                                int64_t                        sb1,
                                int64_t                        sb2,
                                int64_t                        sb3,
                                const uint3                    neqk1_magic,
                                const uint3                    rq3_magic,
                                const uint32_t                 hg_ratio,
                                float                          scale,
                                int                            beta_sigmoid,
                                const int32_t * __restrict__   s_ids,
                                int64_t                        s_row_stride,
                                const gdn_replay_args          rep) {
    constexpr int S_v           = 128;
    constexpr int COLS_H        = 32 / L;
    constexpr int ROWS_PER_LANE = S_v / L;
    constexpr int ROWS_4        = ROWS_PER_LANE / 4;
    static_assert(S_v % L == 0 && ROWS_PER_LANE % 4 == 0, "invalid L for S_v=128 float4");

    const uint32_t H_k      = neqk1_magic.z;
    const uint32_t by       = blockIdx.y;
    const uint32_t h_idx    = (hg_ratio > 1) ? ((by % hg_ratio) * H_k + (by / hg_ratio)) : by;
    const uint32_t sequence = blockIdx.z;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / L;
    const int lane_in_col = lane % L;
    const int col0        = (blockIdx.x * COLS_H + col_in_warp) * C_VERT;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float dt_h = prologue ? rep.dt[h_idx] : 0.0f;
    const float a_h  = prologue ? rep.a[h_idx]  : 0.0f;

    float * __restrict__ attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    const int64_t state_in_offset  = (int64_t) sequence * H * S_v * S_v + (int64_t) h_idx * S_v * S_v;
    const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;

    const float * curr_state_base = (s_ids != nullptr)
        ? (curr_state + (int64_t) s_ids[sequence] * s_row_stride + (int64_t) h_idx * S_v * S_v)
        : (curr_state + state_in_offset);

    float s_shard[C_VERT][ROWS_PER_LANE];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int c = 0; c < C_VERT; c++) {
        const float4 * s_vec = (const float4 *) (curr_state_base + (col0 + c) * S_v);
#pragma unroll
        for (int j = 0; j < ROWS_4; j++) {
            const float4 s4 = s_vec[j * L + lane_in_col];
            s_shard[c][j * 4 + 0] = s4.x;
            s_shard[c][j * 4 + 1] = s4.y;
            s_shard[c][j * 4 + 2] = s4.z;
            s_shard[c][j * 4 + 3] = s4.w;
        }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float4 * k_vec   = (const float4 *) (pk + t * rep.sk2);
            const float *  v_t     = pv + t * rep.sv2;
            const float *  g_t     = pgb + t * rep.sg2;
            const float    beta_val = pgb[(rep.n_pend + t) * rep.sg2];
            const float    g_val    = expf(g_t[0]);

            float k_reg[ROWS_PER_LANE];
#pragma unroll
            for (int j = 0; j < ROWS_4; j++) {
                const float4 k4 = k_vec[j * L + lane_in_col];
                k_reg[j * 4 + 0] = k4.x;
                k_reg[j * 4 + 1] = k4.y;
                k_reg[j * 4 + 2] = k4.z;
                k_reg[j * 4 + 3] = k4.w;
            }

            float kv_shard[C_VERT];
#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                float acc = 0.0f;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    acc += s_shard[c][r] * k_reg[r];
                }
                kv_shard[c] = acc;
            }
            gdn_warp_reduce_sum_multi<L, C_VERT>(kv_shard);

#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                const float v_col     = v_t[col0 + c];
                const float delta_col = (v_col - g_val * kv_shard[c]) * beta_val;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                float4 * s_vec = (float4 *) (state + (col0 + c) * S_v);
#pragma unroll
                for (int j = 0; j < ROWS_4; j++) {
                    s_vec[j * L + lane_in_col] = make_float4(
                        s_shard[c][j * 4 + 0], s_shard[c][j * 4 + 1],
                        s_shard[c][j * 4 + 2], s_shard[c][j * 4 + 3]);
                }
            }
        }
    }

    const float * q_base  = q + iq3 * sq3 + iq1 * sq1;
    const float * k_base  = k + iq3 * sq3 + iq1 * sq1;
    const float * v_base  = v + sequence * sv3 + h_idx * sv1;
    const int64_t gb_base = sequence * sb3 + h_idx * sb1;

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q_base + t * sq2;
        const float * k_t = k_base + t * sq2;
        const float * v_t = v_base + t * sv2;

        const int64_t gb_offset = gb_base + t * sb2;
        const float * beta_t    = beta + gb_offset;
        const float * g_t       = g    + gb_offset;

        float beta_val = beta_sigmoid ? 1.0f / (1.0f + expf(-*beta_t)) : *beta_t;
        float g_log    = *g_t;

        float v_col[C_VERT];
        if constexpr (C_VERT == 4) {
            const float4 v4 = *(const float4 *) (v_t + col0);
            v_col[0] = v4.x; v_col[1] = v4.y; v_col[2] = v4.z; v_col[3] = v4.w;
        } else if constexpr (C_VERT == 8) {
            const float4 v4a = *(const float4 *) (v_t + col0);
            const float4 v4b = *(const float4 *) (v_t + col0 + 4);
            v_col[0] = v4a.x; v_col[1] = v4a.y; v_col[2] = v4a.z; v_col[3] = v4a.w;
            v_col[4] = v4b.x; v_col[5] = v4b.y; v_col[6] = v4b.z; v_col[7] = v4b.w;
        } else {
#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                v_col[c] = v_t[col0 + c];
            }
        }

        // Phase 1: k load + optional prologue + state update (scoped so k_reg and q_reg share VGPRs)
        {
            float k_reg[ROWS_PER_LANE];
            const float4 * k_vec = (const float4 *) k_t;
#pragma unroll
            for (int j = 0; j < ROWS_4; j++) {
                const float4 k4 = k_vec[j * L + lane_in_col];
                k_reg[j * 4 + 0] = k4.x;
                k_reg[j * 4 + 1] = k4.y;
                k_reg[j * 4 + 2] = k4.z;
                k_reg[j * 4 + 3] = k4.w;
            }

            if constexpr (prologue) {
                float norm_k[1] = { 0.0f };
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    norm_k[0] += k_reg[r] * k_reg[r];
                }
                gdn_warp_reduce_sum_multi<L, 1>(norm_k);
                const float scale_k = rsqrtf(norm_k[0] / 128 + rep.eps);
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    k_reg[r]  = scale_k * k_reg[r];
                    k_reg[r] *= rep.qk_scale;
                }
                beta_val = 1.0f / (1.0f + expf(-beta_val));
                const float alpha = g_log + dt_h;
                g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
            }

            if constexpr (replay) {
                if (rep.st[0] != nullptr) {
                    const bool first = (blockIdx.x == 0 && col_in_warp == 0);
                    if (first && h_idx < H_k) {
                        float4 * dk_vec = (float4 *) (rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v);
#pragma unroll
                        for (int j = 0; j < ROWS_4; j++) {
                            dk_vec[j * L + lane_in_col] = make_float4(
                                k_reg[j * 4 + 0], k_reg[j * 4 + 1],
                                k_reg[j * 4 + 2], k_reg[j * 4 + 3]);
                        }
                    }
                    if (lane_in_col == 0) {
#pragma unroll
                        for (int c = 0; c < C_VERT; c++) {
                            rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col0 + c] = v_col[c];
                        }
                        if (first) {
                            rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                            rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }
            }

            const float g_val = expf(g_log);

            float kv_shard[C_VERT];
#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                float acc = 0.0f;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    acc += s_shard[c][r] * k_reg[r];
                }
                kv_shard[c] = acc;
            }
            gdn_warp_reduce_sum_multi<L, C_VERT>(kv_shard);

#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                const float delta_col = (v_col[c] - g_val * kv_shard[c]) * beta_val;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }
            }
        }

        // Phase 2: q load + optional prologue + attention output
        {
            float q_reg[ROWS_PER_LANE];
            const float4 * q_vec = (const float4 *) q_t;
#pragma unroll
            for (int j = 0; j < ROWS_4; j++) {
                const float4 q4 = q_vec[j * L + lane_in_col];
                q_reg[j * 4 + 0] = q4.x;
                q_reg[j * 4 + 1] = q4.y;
                q_reg[j * 4 + 2] = q4.z;
                q_reg[j * 4 + 3] = q4.w;
            }

            if constexpr (prologue) {
                float norm_q[1] = { 0.0f };
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    norm_q[0] += q_reg[r] * q_reg[r];
                }
                gdn_warp_reduce_sum_multi<L, 1>(norm_q);
                const float scale_q = rsqrtf(norm_q[0] / 128 + rep.eps);
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    q_reg[r]  = scale_q * q_reg[r];
                    q_reg[r] *= rep.qk_scale;
                }
            }

            float attn_partial[C_VERT];
#pragma unroll
            for (int c = 0; c < C_VERT; c++) {
                float acc = 0.0f;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; r++) {
                    acc += s_shard[c][r] * q_reg[r];
                }
                attn_partial[c] = acc;
            }
            gdn_warp_reduce_sum_multi<L, C_VERT, true>(attn_partial);

            if (lane_in_col == 0) {
                if constexpr (C_VERT == 4) {
                    *(float4 *) (attn_data + col0) = make_float4(
                        attn_partial[0] * scale, attn_partial[1] * scale,
                        attn_partial[2] * scale, attn_partial[3] * scale);
                } else if constexpr (C_VERT == 8) {
                    *(float4 *) (attn_data + col0) = make_float4(
                        attn_partial[0] * scale, attn_partial[1] * scale,
                        attn_partial[2] * scale, attn_partial[3] * scale);
                    *(float4 *) (attn_data + col0 + 4) = make_float4(
                        attn_partial[4] * scale, attn_partial[5] * scale,
                        attn_partial[6] * scale, attn_partial[7] * scale);
                } else {
#pragma unroll
                    for (int c = 0; c < C_VERT; c++) {
                        attn_data[col0 + c] = attn_partial[c] * scale;
                    }
                }
            }
        }

        attn_data += S_v * H;
    }

    if (replay && rep.keep) {
        return;
    }
#pragma unroll
    for (int c = 0; c < C_VERT; c++) {
        float4 * s_vec = (float4 *) (state + (col0 + c) * S_v);
#pragma unroll
        for (int j = 0; j < ROWS_4; j++) {
            s_vec[j * L + lane_in_col] = make_float4(
                s_shard[c][j * 4 + 0], s_shard[c][j * 4 + 1],
                s_shard[c][j * 4 + 2], s_shard[c][j * 4 + 3]);
        }
    }
}

// the decode kernel's warps per CTA: four columns per warp, fewer warps when the wider CTA would leave SMs without one
static int gdn_num_warps(const int64_t S_v, const int64_t H, const int64_t n_seqs) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    return num_warps;
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, int beta_sigmoid,
        const int32_t * s_ids, int64_t s_row_stride, const gdn_replay_args & rep, cudaStream_t stream,
        const gdn_ng_args * ng = nullptr, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (ng == nullptr && n_tokens > 4) {
            static const bool rdna2_vec4_on = [] {
                const char * env = getenv("GGML_CUDA_RDNA2_GDN_VEC4");
                return env == nullptr || strcmp(env, "0") != 0;
            }();
            if (rdna2_vec4_on) {
                const int dev       = ggml_cuda_get_device();
                const int cc        = ggml_cuda_info().devices[dev].cc;
                const bool is_rdna2 = GGML_CUDA_CC_IS_RDNA2(cc);
                const bool can_vec4 = is_rdna2 && S_v == 128 && warp_size == 32 &&
                    ((uintptr_t(q_d) | uintptr_t(k_d) | uintptr_t(v_d) | uintptr_t(s_d) | uintptr_t(dst_d) | uintptr_t(state_d)) & 15) == 0 &&
                    (sq1 % 4 == 0) && (sq2 % 4 == 0) && (sq3 % 4 == 0) &&
                    (sv1 % 4 == 0) && (sv2 % 4 == 0) && (sv3 % 4 == 0) &&
                    (s_ids == nullptr || (s_row_stride % 4 == 0)) &&
                    (state_slot_stride % 4 == 0) &&
                    (!replay || (((uintptr_t(rep.pk) & 15) == 0) && (rep.sk1 % 4 == 0) && (rep.sk2 % 4 == 0) && (rep.sk3 % 4 == 0) &&
                        (rep.st[0] == nullptr || (((uintptr_t(rep.st[0]) & 15) == 0) && (rep.st2[0] % 4 == 0) && (rep.st3[0] % 4 == 0)))));
                if (can_vec4) {
                    constexpr int L_VAL = 8;
                    constexpr int C_VAL = 4;
                    constexpr int COLS_PER_WARP = (32 / L_VAL) * C_VAL; // 16
                    const uint32_t hg_ratio = (neqk1 > 0 && H % neqk1 == 0) ? (uint32_t) (H / neqk1) : 1u;
                    const dim3 grid_dims(S_v / COLS_PER_WARP, H, n_seqs);
                    const dim3 block_dims(warp_size, 1, 1);
                    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
                    const uint3 rq3_magic   = init_fastdiv_values(rq3);
                    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
                    if (prologue) {
                        ggml_cuda_kernel_launch(gated_delta_net_rdna2_vec4_cuda<L_VAL, C_VAL, replay, true>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, hg_ratio,
                            scale, beta_sigmoid, s_ids, s_row_stride, rep);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_rdna2_vec4_cuda<L_VAL, C_VAL, replay, false>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, hg_ratio,
                            scale, beta_sigmoid, s_ids, s_row_stride, rep);
                    }
                    return;
                }
            }
        }
        if (!prologue && ng == nullptr && n_tokens <= 4) {
            const int dev       = ggml_cuda_get_device();
            const int nsm       = ggml_cuda_info().devices[dev].nsm;
            const int cc        = ggml_cuda_info().devices[dev].cc;
            const bool is_rdna2 = GGML_CUDA_CC_IS_RDNA2(cc);
            const bool can_vec4 = is_rdna2 && S_v == 128 && warp_size == 32 &&
                ((uintptr_t(q_d) | uintptr_t(k_d) | uintptr_t(s_d) | uintptr_t(state_d)) & 15) == 0 &&
                (sq1 % 4 == 0) && (sq2 % 4 == 0) && (sq3 % 4 == 0) &&
                (s_ids == nullptr || (s_row_stride % 4 == 0)) &&
                (state_slot_stride % 4 == 0) &&
                (!replay || (((uintptr_t(rep.pk) & 15) == 0) && (rep.sk1 % 4 == 0) && (rep.sk2 % 4 == 0) && (rep.sk3 % 4 == 0) &&
                    (rep.st[0] == nullptr || (((uintptr_t(rep.st[0]) & 15) == 0) && (rep.st2[0] % 4 == 0) && (rep.st3[0] % 4 == 0)))));
            if (can_vec4) {
                const int target_cu = 2 * nsm;
                int num_warps = 4;
                while (num_warps > 1 && H * n_seqs * (S_v / num_warps) < target_cu) {
                    num_warps /= 2;
                }
                const dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
                const dim3 block_dims(warp_size, num_warps, 1);
                const uint3 neqk1_magic = init_fastdiv_values(neqk1);
                const uint3 rq3_magic   = init_fastdiv_values(rq3);
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, 1, false, false, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
                return;
            }
        }
    }
    // 1-token F32 S_v=128 GDN decode + output gated RMSNorm->Q8_1 with coalesced float4 state
    // loads/stores and 2-column pipelining (GGML_CUDA_GDN_LDS_NG: 0=off, 1=1-CTA/head zero-atomic,
    // 2=2-CTAs/head 4-warp; default auto: 1 CTA when H < 32, 2 CTAs when H >= 32 for CU balance).
    if constexpr (!KDA && !keep_rs_t && !replay && std::is_same_v<T, float>) {
        static const int gdn_lds_ng_mode = [] { const char * e = getenv("GGML_CUDA_GDN_LDS_NG"); return e ? atoi(e) : -1; }();
        if (gdn_lds_ng_mode != 0 && ng != nullptr && S_v == 128 && n_tokens == 1 && n_seqs == 1 && warp_size == 32) {
            const int dev = ggml_cuda_get_device();
            const int cc  = ggml_cuda_info().devices[dev].cc;
            const bool aligned = ((uintptr_t(q_d) | uintptr_t(k_d) | uintptr_t(s_d) | uintptr_t(state_d)) & 15) == 0 &&
                (sq1 % 4 == 0) && (s_ids == nullptr || (s_row_stride % 4 == 0));
            if (aligned && (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
                const int cta_parts = (gdn_lds_ng_mode == 1 || gdn_lds_ng_mode == 2)
                    ? gdn_lds_ng_mode
                    : (H >= 32 ? 2 : 1);
                const uint3 neqk1_magic = init_fastdiv_values(neqk1);
                if (cta_parts == 2) {
                    const dim3 lds_grid(H, 1, 2);
                    const dim3 lds_block(32, 4, 1);
                    const ggml_cuda_kernel_launch_params lds_params(lds_grid, lds_block, 0, stream);
                    if (prologue) {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_lds_ng_cuda<true, 2>, lds_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sv1, sb1, neqk1_magic, scale, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_lds_ng_cuda<false, 2>, lds_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sv1, sb1, neqk1_magic, scale, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
                    }
                } else {
                    const dim3 lds_grid(H, 1, 1);
                    const dim3 lds_block(32, 8, 1);
                    const ggml_cuda_kernel_launch_params lds_params(lds_grid, lds_block, 0, stream);
                    if (prologue) {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_lds_ng_cuda<true, 1>, lds_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sv1, sb1, neqk1_magic, scale, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_lds_ng_cuda<false, 1>, lds_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sv1, sb1, neqk1_magic, scale, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
                    }
                }
                return;
            }
        }
    }

    const int cols_per_warp = gdn_cols_per_warp;
    const int num_warps = gdn_num_warps(S_v, H, n_seqs);
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            if (ng != nullptr) {
                GGML_ASSERT(num_warps == 4);   // ggml_cuda_gdn_ng_take checked gdn_num_warps
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, false, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
            }
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
            break;
        }
        case 128: {
            if constexpr (!KDA && !keep_rs_t) {
                if (ng != nullptr) {
                    GGML_ASSERT(num_warps == 4);   // ggml_cuda_gdn_ng_take checked gdn_num_warps
                    ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true, false>, launch_params,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, *ng);
                    break;
                }
            }
            GGML_ASSERT(ng == nullptr);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, gdn_ng_args{});
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static thread_local bool g_gdn_ng_req_silu = false;
void ggml_cuda_gdn_ng_set_silu(bool silu) {
    g_gdn_ng_req_silu = silu;
}

// The armed GDN output gated norm (ggml_cuda_gdn_ng_request) for this launch: the shape the finisher handles, then the
// ssm_out matmul's Q8_1 cache entry (unwritten; claimed only here, after every other check, so a declined launch
// leaves the gate kernel its normal path).  Records the taken norm / gate nodes for the try-fuse.  Disarms.
static bool ggml_cuda_gdn_ng_take(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const int64_t S_v,
        const int64_t H, const int64_t n_tokens, const int64_t n_seqs, gdn_ng_args & ng) {
    const ggml_cuda_gdn_ng_request req = ctx.gdn_ng_req;
    const bool req_silu = g_gdn_ng_req_silu;
    ctx.gdn_ng_req = {};
    g_gdn_ng_req_silu = false;
    if (req.gdn != dst || S_v != 128 || n_seqs != 1 || n_tokens < 1 || n_tokens > 16 || H*n_seqs > GGML_CUDA_GDN_NG_CNT ||
            req.rn->src[0]->ne[2] != n_tokens ||   // the norm's rows are exactly this launch's tokens
            ggml_cuda_info().devices[ctx.device].warp_size != 32 || gdn_num_warps(S_v, H, n_seqs) != 4 ||
            !ctx.q8_1_src_range_ok(req.z, req.z->data) || !ctx.q8_1_src_range_ok(req.w, req.w->data)) {
        return false;
    }
    bool cached = false;
    void * y = ggml_cuda_mm_q8_1_entry(ctx, req.mm, cached);
    if (cached) {
        return false;   // written elsewhere already: nothing to produce (the gate node finds it too)
    }
    ng.ctr     = ctx.gdn_ng_counters();
    ng.z       = (const float *) req.z->data;
    ng.z_s1    = (int64_t) (req.z->nb[1] / sizeof(float));
    ng.z_s2    = (int64_t) (req.z->nb[2] / sizeof(float));
    ng.w       = (const float *) req.w->data;
    ng.eps     = req.eps;
    ng.y       = (block_q8_1 *) y;
    ng.row_len = req.mm->src[1]->ne[0];
    ng.silu    = req_silu;
    ctx.gdn_ng_rn        = req.rn;
    ctx.gdn_ng_gate_at   = req.gate_at;
    ctx.gdn_ng_gate_skip = req.gate_skip;
    {
        // GGML_CUDA_GDN_NG_LOG=1: one line the first time each band produces the norm
        static const bool on = getenv("GGML_CUDA_GDN_NG_LOG") != nullptr;
        static bool       seen[2] = { false, false };
        if (on && !seen[n_tokens > 1]) {
            seen[n_tokens > 1] = true;
            fprintf(stderr, "gdn_ng: %s tokens %d heads %d\n", dst->name, (int) n_tokens, (int) H);
        }
    }
    return true;
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    // the delivery's chunked prefill kernels take a long batch: the prologue folds the inputs into the
    // sequential kernel, so it must not fire where the chunked kernels would launch
    if (v->ne[2] > 16) {
        static const int chunked_env = [] {
            const char * env = getenv("GGML_CUDA_GDN_CHUNKED");
            if (env == nullptr) {
                return -1;
            }
            return strcmp(env, "0") != 0 ? 1 : 0;
        }();
        bool chunked_on = (chunked_env != 0);
#if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
        if (chunked_env < 0 && GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc)) {
            chunked_on = (v->ne[1] * v->ne[3] <= 4 && v->ne[2] > 256);
        }
#endif
        if (chunked_on) {
            return false;
        }
    }
    const auto mma_runs = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = cache.data;
        return ggml_cuda_gdn_mma_supported(device, args);
    };
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  return !mma_runs(float{});
        case GGML_TYPE_BF16: return !mma_runs(nv_bfloat16{});
        default:             return false;
    }
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_tensor * beta_presig = nullptr, const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const ggml_tensor * q_rows = pro ? pro->q : src_q;
    const ggml_tensor * k_rows = pro ? pro->k : src_k;
    GGML_ASSERT(q_rows->type == src_q->type && k_rows->type == src_q->type);
    const T *     q_d = (const T *) q_rows->data;
    const T *     k_d = (const T *) k_rows->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    // beta_presig: the input of a fused UNARY(sigmoid) beta node (contiguous, same element order as the contiguous beta,
    // so beta's strides index it); the sequential kernel applies the
    // sigmoid.  Only the decode/verify band uses it (n_seqs == 1, n_tokens <= 16 never takes the chunked path below).
    const int     beta_sigmoid = beta_presig != nullptr;
    const float * b_d = (const float *) (pro ? pro->beta : (beta_presig ? beta_presig->data : src_beta->data));
    GGML_ASSERT(!beta_sigmoid || (n_seqs == 1 && n_tokens <= 16 && ggml_is_contiguous(beta_presig) &&
                                  ggml_nelements(beta_presig) == ggml_nelements(src_beta)));
    GGML_ASSERT(pro == nullptr || beta_presig == nullptr);

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // the state's GET_ROWS was deferred by the graph loop (ggml_cuda_gdn_state_gather_deferrable): read the
    // cache rows it would have copied.  Decode/verify band only (checked there), so the sequential kernel runs.
    const int32_t * s_ids        = nullptr;
    int64_t         s_row_stride = 0;
    {
        const ggml_tensor * root = src_state;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) != ctx.gdn_deferred_gathers.end()) {
            GGML_ASSERT(n_seqs == 1 && n_tokens <= 16 && src_state->data == root->data);
            s_d          = (const float *) root->src[0]->data;
            s_ids        = (const int32_t *) root->src[1]->data;
            s_row_stride = root->src[0]->nb[1] / sizeof(float);
        }
    }

    GGML_ASSERT(ggml_is_contiguous_rows(q_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(k_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(q_rows, k_rows));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = q_rows->nb[1] / sizeof(T);
    const int64_t sq2 = q_rows->nb[2] / sizeof(T);
    const int64_t sq3 = q_rows->nb[3] / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    // WIP STEP 5 bit 1: op param 3 carries the real (unpadded) value width for the rectangular chunked
    // BF16 scan; 0 = the padded S_v path (default, delivery unchanged).
    const int64_t v_real = ggml_get_op_params_i32(dst, 3);
    const bool keep_rs = K > 1;

    // The replay form (upstream's `_ext`, op params 1 = n_pend and 2 = keep): the pending tokens of
    // the previous ubatch run before this batch's, so no snapshots are written and no snapshot is
    // restored.  Built here, above the chunked dispatch, because the chunked kernel neither replays
    // nor writes per-token states -- a replay op must take the sequential kernel.
    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        GGML_ASSERT(!keep_rs || cache != nullptr); // replay + keep is the fused cpy path only
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

    // Chunked prefill with a FIXED-D sequential tail.  The chunked kernel is not bit-exact with
    // the sequential kernel (the fp32 path differs only in rounding order; the bf16/WMMA path is
    // materially lossy -- issue #113) and computes NO per-token states, so a rollback into a batch
    // it served would restore a slot it never wrote (measured: logit NMSE 0.09-0.72).  One rule
    // handles both: a single-sequence batch always finishes with D = GDN_CHUNKED_MIN_TOKENS tokens
    // decoded by the SEQUENTIAL kernel, so slots 0..D-1 exist for every batch and the state handed
    // to the next batch is an fp32 sequential result.  D depends on K only above K > 16, never on
    // the draft depth inside the clamp: a K-dependent boundary would make
    // plain decode and MTP chunk a prefill differently, and the two post-prefill states would
    // disagree (greedy near-ties flipping between --spec-type none and draft-mtp).
    //
    // THE TAIL IS THE WHOLE CORRECTNESS ARGUMENT, AND n_rs_batch IS NOT PART OF IT.  A per-seq batch
    // can be partially rolled back only while its state's `rs_max` allows it, and upstream's
    // llama_memory_recurrent::prepare() sets
    //     cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
    // so a batch with more than K = n_rs_seq + 1 per-seq tokens cannot be rolled back at all: seq_rm
    // refuses (`rollback <= cell.rs_max` fails) and the caller must restore a full state checkpoint
    // instead (the tools do exactly that when a draft is deeper than n_rs_seq -- the server/cli's
    // `spec_ckpt_*`).  A batch that CAN be rolled back has n_seq_tokens <= K <= D, so it is at or
    // below the threshold and takes the sequential kernel, which writes every slot it may read.
    // Both halves therefore hold with D = the snapshot-set bound alone, and `n_rs_batch` is not a
    // kernel-selection input.
    //
    // WHY THE FLOOR AT `n_rs_batch` WAS THERE AND WHY IT IS GONE (issue #309).  The 2026-09-12
    // amendment that introduced `n_rs_batch` did so when the chunked path had NO sequential tail:
    // a whole-batch chunked run wrote no snapshots, so any rollback restored an unwritten plane
    // (test-recurrent-state-rollback: max diff 6.5366).  The fix of the day was to push every
    // possible verify batch onto the sequential kernel by flooring the threshold with n_rs_batch.
    // The fixed-D tail (r91) then made that floor redundant for the snapshots -- but it stayed, so
    // an n-gram speculator's default draft width (ngram-mod n_max = 64 => n_rs_batch = 65) moved
    // GDN_CHUNKED_MIN_TOKENS from the constant 16 to 65, the PREFILL was split at a different point
    // than in the same run without that speculator, and the two post-prefill states disagreed for
    // every following token: measured on qwen35 27B Q8_0 (Bartowski AND Unsloth, -sm tensor, 3
    // devices, -n 1200 --temp 0) `--spec-type draft-mtp-adaptive` and
    // `--spec-type draft-mtp-adaptive,ngram-mod` emitted different text, and identical text once
    // GGML_CUDA_GDN_CHUNKED=0 pinned one kernel.  A speculator must not change the model's own
    // greedy output, and the draft width is a throughput knob, so the floor is dropped: the tail
    // length is a function of the snapshot set only, and it is the same for a plain decode, an MTP
    // verify and an n-gram verify.
    //
    // The rollback bound is the memory module's pending count (`seq_rm`), i.e. n_rs_seq + 1 per-seq
    // tokens; the deleted snapshot engine's separate `n_rs_batch` op param went with it (TODO #401).
    //
    // What this does NOT claim: a verify batch WIDER than the threshold takes the chunked path, so
    // its rows are computed with a different reduction order than a W = 1 decode and a greedy
    // near-tie can flip inside that band.  That is the same documented trade as a verify above 8
    // rows (`GREEDY-PURITY.md` 11/19) and it is bounded by the draft width the user configured,
    // not by an unrelated knob.  The state itself is exact: the tail writes the slots, and rs_max
    // bounds what may be read.
    //
    // The tail also covers the non-speculator rewind case (server cancel / --cache-reuse into a
    // prefill batch) -- without it that case would read an unwritten slot.  Cost stays bounded: D
    // tokens per batch, not per token, no extra memory, no extra graph and no ubatch split (which
    // measured -13.7 % pp512; see archive/work/rs-rollback-boundary/).  GGML_CUDA_GDN_TAIL=0
    // restores whole-batch chunking.
    //
    // D must be a CONSTANT for K <= 16 or the two paths diverge again on short prompts; 16 covers
    // K <= 16 (n_max <= 15, including adaptive MTP's recommended n_max = 12).  K > 16 is only
    // reachable with LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0, and then D = K keeps a rollback-able batch at
    // or below the threshold as well.
    //
    // The fused GDN->cpy (cache != nullptr) is still honoured: the chunked kernel writes the new
    // state (slot 0) straight into the cache slot, so the cpy node can be skipped.  n_seqs > 1
    // keeps the whole-ubatch chunked path for K == 1 -- the chunked n_tokens override is also the
    // sequence stride, so only n_seqs == 1 may choose per-batch.  GGML_CUDA_GDN_CHUNKED=0 forces
    // the sequential kernel everywhere (the A/B switch, and the fully-snapshot-safe fallback).
    // The chunked ops report a synchronous launch rejection (ROCm: AQL dispatch refused, e.g. a
    // code object carrying a hidden hostcall buffer on a platform without PCIe atomics ->
    // hipErrorIllegalState, llama-cpp-rdna-boosts#2); a rejected launch has no side effects, so we
    // recompute with the sequential kernel below, bit-identical to GGML_CUDA_GDN_CHUNKED=0.  An
    // async fault inside a launched kernel is NOT caught here and surfaces at the next sync point.
    // The F32 chunked prefill kernels read F32 q/k/v; the RDNA4 bf16 chunked kernel also serves a
    // BF16-qkv graph (the chunked op widens exact BF16 rows into its fp32 scratch).  Other archs keep
    // the sequential/MMA path for BF16-qkv.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>) {
        if (!kda && n_tokens > 1 &&
            (S_v == 16 || S_v == 32 || S_v == 64 || S_v == 128)) {
            // read once as a value: a cached getenv() pointer is unsafe on Windows (the CRT buffer is reused)
            // -1 = auto (default), 0 = force sequential, 1 = force chunked
            static const int chunked_env = [] {
                const char * env = getenv("GGML_CUDA_GDN_CHUNKED");
                if (env == nullptr) {
                    return -1;
                }
                return strcmp(env, "0") != 0 ? 1 : 0;
            }();
            // RDNA2 ONLY (r334, PR #338 -> folded into block 10): gfx1030 has no BF16 WMMA, so the FP32 chunked
            // kernel only wins on a low-head long prefill there.  H is the value-head count (nev1) and the state
            // stride is H * S_v * S_v per sequence, so H * n_seqs is the concurrency the kernel really sees.
            // Measured on a V620 (Radeon Pro), idle card, sequential / chunked us per call, S_v = 128:
            //   H=4:  n=64 76/176, n=256 126/150, n=512 299/240, n=1024 589/462   -> chunked above 256 tokens
            //   H=8:  n=256 147/172, n=512 288/310, n=1024 569/607                -> sequential
            //   H=4 x 2 seqs: n=512 285/302; H=12: n=512 282/521; H=32: n=512 409/1126
            //   H=16 with v_repeat=3 (Qwen3.8-27B, H = 48 here): n=512 560/1374   -> sequential
            // H * n_seqs of 5..7 is unmeasured and takes the sequential kernel.
            // This does NOT reintroduce the issue-#309 impurity: n_seqs is a property of the batch, not of a
            // speculator (a draft/verify batch on one sequence keeps n_seqs == 1), and n_rs_batch is not read
            // here.  What it does do is make a multi-sequence ubatch take the sequential kernel where a
            // single-sequence one takes chunked -- the same batch-composition split `n_seqs > 1` already has.
            bool chunked_on = (chunked_env != 0);
    #if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
            if (chunked_env < 0 && GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                chunked_on = (H * n_seqs <= 4 && n_tokens > 256);
            }
    #endif
            // A replay op chunks too, now that the pending tokens are replayed INTO the state first: the
            // sequential kernel runs with n_tokens = 0 and keep = true (the pending loop only, which writes
            // the state after the replay), and the chunked kernel then reads that state
            // (state_in == state_d_ext, in place -- the same in-place contract the snapshot tail already
            // uses).  Only the plain replay form qualifies: a `keep` op must write its own inputs as
            // pending, and the fused-store form (rep.st[0]) has its inputs written by the sequential
            // kernel's pending loop only, so both stay on the sequential kernel.  A keep ubatch has 2..n_pend
            // tokens: at or below the chunk threshold for the model drafters (n_pend <= 16, the depth clamp in
            // common), and up to 64-65 rows for the deep n-gram replay depth (LLAMA_NGRAM_V2_REPLAY=1), which
            // then runs those verify rows on the sequential kernel too.  In that deep form only a verify keeps
            // (llama_rs_replay_keep: every token wants logits), so a prefill chunk of the same size stays chunked.  That is correct at any n_pend (the
            // pending and new-token loops have no bound); it only skips the chunked arithmetic for them.
            const bool replay_chunk = src_pend != nullptr && !rep.keep && rep.st[0] == nullptr;
            if (chunked_on && (src_pend == nullptr || replay_chunk)) {
                // Threshold for the chunked path: a batch above it is chunked on its first
                // n_tokens - D tokens and finished by the sequential tail.  D is the snapshot-set
                // bound only (a constant 16 for K <= 16) -- see the note above for why n_rs_batch is
                // not a factor and what that bought (issue #309).
                const int64_t GDN_CHUNKED_MIN_TOKENS = K > 16 ? (int64_t) K : 16;
                // GGML_CUDA_GDN_HILO=1 on RDNA4 takes the exact hi/lo bf16 chunked kernel before any of the below.
                // GGML_CUDA_GDN_CHUNKED_BF16 / arch selection: the bf16/WMMA chunked kernel is the
                // DEFAULT for S_v == 128 prefill on RDNA3/RDNA4 (opt out with `=0`).  It is
                // near-lossless, NOT bit-exact (bf16 operands, fp32 accumulation, ~1e-5 op NMSE);
                // the r29 default-off was a workaround for the n_seqs > 1 `A_sc` stride aliasing
                // bug (llama-cpp-rdna-boosts#113), fixed in r30.  The fp32 chunked kernel is the
                // opt-out and the non-RDNA fallback.  n_tokens_limit > 0 truncates to a single-seq
                // prefix.
                auto launch_chunked = [&](float * state_d_ext, int64_t n_tokens_limit) -> bool {
                    // a replay op: run the pending tokens of the previous ubatch into the state output first,
                    // then let the chunked kernel start from that state instead of the cache rows
                    if (replay_chunk && state_d_ext != nullptr) {
                        gdn_replay_args rep_only = rep;
                        rep_only.keep = true;
                        // the pending loop only (n_tokens = 0), writing the state after the replay into the
                        // state output; the GDN_LAUNCH_N macro is defined further down, so name the launcher
                        launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d_ext,
                            S_v, H, /*n_tokens=*/0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,
                            scale, /*state_slot_stride=*/0, /*K=*/1, beta_sigmoid, s_ids, s_row_stride, rep_only, stream);
                    }
    #if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
                    const int cc_c = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                    const bool bf16_rdna_c = GGML_CUDA_CC_IS_RDNA4(cc_c) || GGML_CUDA_CC_IS_RDNA3(cc_c);
                    static const bool bf16_env_on = [] {
                        const char * envb_c = getenv("GGML_CUDA_GDN_CHUNKED_BF16");
                        return envb_c == nullptr || strcmp(envb_c, "0") != 0;
                    }();
                    static const bool hilo_env_on = [] {
                        const char * envh_c = getenv("GGML_CUDA_GDN_HILO");
                        return envh_c != nullptr && strcmp(envh_c, "0") != 0;
                    }();
                    const bool want_bf16_c = bf16_rdna_c && S_v == 128 && bf16_env_on;
                    if constexpr (std::is_same_v<T, nv_bfloat16>) {
                        // BF16-qkv graph: only the RDNA4 bf16 chunked kernel serves it (its fp32 scratch
                        // widens exact BF16 rows); other archs fall back to the sequential kernel.
                        if (want_bf16_c && GGML_CUDA_CC_IS_RDNA4(cc_c)) {
                            return ggml_cuda_op_gated_delta_net_chunked_bf16(ctx, dst, state_d_ext, n_tokens_limit,
                                    replay_chunk ? state_d_ext : nullptr, v_real);
                        }
                        return false;
                    } else {
                        // the hi/lo kernel has no state_in: a replay op (which starts from the replayed state) stays on the kernels below
                        if (hilo_env_on && !replay_chunk && GGML_CUDA_CC_IS_RDNA4(cc_c) && S_v == 128 && ggml_cuda_gated_delta_net_chunked_hilo_supported(dst)) {
                            return ggml_cuda_op_gated_delta_net_chunked_hilo(ctx, dst, state_d_ext, n_tokens_limit);
                        }
                        if (want_bf16_c) {
                            if (GGML_CUDA_CC_IS_RDNA4(cc_c)) {
                                return ggml_cuda_op_gated_delta_net_chunked_bf16(ctx, dst, state_d_ext, n_tokens_limit,
                                        replay_chunk ? state_d_ext : nullptr, v_real);
                            }
                            return ggml_cuda_op_gated_delta_net_chunked_bf16_gfx11(ctx, dst, state_d_ext, n_tokens_limit,
                                    replay_chunk ? state_d_ext : nullptr);
                        }
                        return ggml_cuda_op_gated_delta_net_chunked(ctx, dst, state_d_ext, n_tokens_limit,
                                replay_chunk ? state_d_ext : nullptr);
                    }
    #else
                    if constexpr (std::is_same_v<T, nv_bfloat16>) {
                        return false;
                    } else {
                        return ggml_cuda_op_gated_delta_net_chunked(ctx, dst, state_d_ext, n_tokens_limit,
                                replay_chunk ? state_d_ext : nullptr);
                    }
    #endif
                };

                if (n_seqs == 1) {
                    if (n_tokens > GDN_CHUNKED_MIN_TOKENS) {
                        // The snapshot tail (see the long note above): chunk the PREFIX and run the
                        // sequential kernel on the last `D = GDN_CHUNKED_MIN_TOKENS` tokens, in the SAME
                        // launch.  The chunked kernel takes that prefix length directly
                        // (`n_tokens_limit`), and D is the batch size the sequential kernel is anyway used
                        // for, so slots 0..D-1 are written and a rollback of up to D tokens is always a
                        // restore of state this batch produced.  D is fixed (not K-dependent) so plain
                        // decode and MTP chunk a prefill identically -- `none == draft-mtp` needs that.
                        static const bool tail_on = [] {
                            const char * env = getenv("GGML_CUDA_GDN_TAIL");
                            return env == nullptr || strcmp(env, "0") != 0;
                        }();
                        const int64_t D = GDN_CHUNKED_MIN_TOKENS;
                        // the state after the prefix lands here: the fused cache slot when the GDN->cpy is
                        // fused, else the snapshot tail of the output (computed from the FULL n_tokens, which
                        // the chunked op would otherwise shrink to the limit)
                        float * const tail_base = cache ? cache->data : dst_d + S_v * H * n_tokens * n_seqs;
                        const int64_t n_head = tail_on ? n_tokens - D : 0;
                        if (launch_chunked(tail_base, n_head)) {
                            if (n_head > 0) {
                                // the tail: same kernel, last D tokens.  q/k/g/beta advance by sq2 per token,
                                // v by sv2, the attention scores by S_v*H (n_seqs == 1 here).  The input
                                // state is the prefix's final state (slot 0 of `tail_base`); the kernel reads
                                // the state into registers before writing any slot, so aliasing it with the
                                // slot output is safe, and slot 0 is written last.
                                const T * q_t = q_d + n_head * sq2;
                                const T * k_t = k_d + n_head * sq2;
                                const T * v_t = v_d + n_head * sv2;
                                const float * g_t = g_d + n_head * sb2;
                                const float * b_t = b_d + n_head * sb2;
                                float * const dst_t = dst_d + n_head * S_v * H;
                                const int64_t slot_stride = cache ? cache->slot_stride : S_v * S_v * H * n_seqs;
                                if (keep_rs) {
                                    launch_gated_delta_net<T, false, true>(q_t, k_t, v_t, g_t, b_t, tail_base,
                                        dst_t, tail_base, S_v, H, D, n_seqs,
                                        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,
                                        scale, slot_stride, K, beta_sigmoid, s_ids, s_row_stride, gdn_replay_args{}, stream);
                                } else {
                                    launch_gated_delta_net<T, false, false>(q_t, k_t, v_t, g_t, b_t, tail_base,
                                        dst_t, tail_base, S_v, H, D, n_seqs,
                                        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,
                                        scale, slot_stride, K, beta_sigmoid, s_ids, s_row_stride, gdn_replay_args{}, stream);
                                }
                            }
                            static bool logged_free = false;
                            if (!logged_free) {
                                GGML_LOG_INFO("%s: chunked GDN prefill n=%ld K=%d n_seqs=%ld%s (chunked %ld + "
                                              "sequential tail %ld; GGML_CUDA_GDN_TAIL=0 restores whole-batch chunking)\n",
                                              __func__, (long) n_tokens, K, (long) n_seqs,
                                              src_pend != nullptr ? " replay" : "",
                                              (long) n_head, (long) (n_head > 0 ? D : 0));
                                logged_free = true;
                            }
                            return;
                        }
                        GGML_LOG_WARN("%s: chunked GDN launch rejected by the driver; falling back to the sequential kernel (GGML_CUDA_GDN_CHUNKED=0 equivalent)\n", __func__);
                    }
                } else if (K == 1) {
                    // Multi-sequence ubatch: the kernel choice must not depend on how many sequences
                    // share the ubatch, or a sequence's logits depend on its neighbours.  Use the same
                    // per-token threshold as the single-sequence branch above; the whole-batch chunked
                    // path is then only taken for batches a solo decode would also chunk.
                    // A replay op needs the state output named (the replay step writes it, the chunk reads
                    // it); the output's default tail is exactly that address.
                    float * const state_out = cache ? cache->data : dst_d + S_v * H * n_tokens * n_seqs;
                    if (n_tokens > GDN_CHUNKED_MIN_TOKENS) {
                        if (launch_chunked(state_out, 0)) {
                            return;
                        }
                        GGML_LOG_WARN("%s: chunked GDN launch rejected by the driver; falling back to the sequential kernel (GGML_CUDA_GDN_CHUNKED=0 equivalent)\n", __func__);
                    }
                }
            }
        }

    }

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }


#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        // the delivery's GDN output gated norm armed for this node is produced by the same launch
        gdn_ng_args        ng{};
        const bool         take_ng = ggml_cuda_gdn_ng_take(ctx, dst, S_v, H, n_tokens, n_seqs, ng);
        const gdn_ng_args * ngp = take_ng ? &ng : nullptr;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, stream, ngp, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, stream, ngp, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else {
            // the GDN output gated norm armed for this node (ggml_cuda_gdn_ng_arm), produced by the last CTA of each head
            gdn_ng_args ng{};
            const bool take = ggml_cuda_gdn_ng_take(ctx, dst, S_v, H, n_tokens, n_seqs, ng);
            const gdn_ng_args * ngp = take ? &ng : nullptr;
            if (src_pend) {
                launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, stream, ngp);
            } else {
                launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, beta_sigmoid, s_ids, s_row_stride, rep, stream, ngp);
            }
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_tensor * beta_presig = nullptr, const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, beta_presig, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, beta_presig, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_beta_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * beta_presig,
                                               const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, beta_presig);
}


// moved out of ggml-cuda.cu (Phase-2 self-contained extraction; see PHASE2-REFACTOR.md)
int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay (upstream d35dc4d9e): the next 4 real nodes may store the k, v, g, beta inputs into the
    // pending rows.  Ported verbatim from upstream's ggml_cuda_try_gdn_cache_fusion; it is only reached
    // on a replay op (src[6] set), which the delivery runs behind LLAMA_RS_REPLAY=1 (D102/TODO #401).
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// UNARY(sigmoid) beta -> GATED_DELTA_NET (GGML_CUDA_FUSE_GDN_BETA_SIGMOID=0: off): the sequential
// GDN kernel applies the sigmoid to the beta it loads.  Decode/verify band only (single sequence,
// <= 16 tokens: never the chunked kernels).  GGML_CUDA_DISABLE_GDN_CPY=1 also disables the fused
// snapshot-copy scatter.
int ggml_cuda_gdn_beta_sigmoid_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_gdn_cpy = [] { const char * e = getenv("GGML_CUDA_DISABLE_GDN_CPY"); return e != nullptr && std::atoi(e); }();
    static const bool fuse_gdn_beta_sig = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_BETA_SIGMOID"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * node = cgraph->nodes[i];
    if (!fuse_gdn_beta_sig || node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID ||
            node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            !ggml_is_contiguous(node->src[0]) || !ggml_are_same_shape(node, node->src[0])) {
        return 0;
    }
    // view/no-op nodes that do not read the sigmoid may sit between it and the GDN (the state reshape does)
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) &&
           cgraph->nodes[j]->src[0] != node && cgraph->nodes[j]->view_src != node) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_GATED_DELTA_NET && cgraph->nodes[j]->src[4] == node &&
            cgraph->nodes[j]->src[2]->ne[2] <= 16 && cgraph->nodes[j]->src[2]->ne[3] == 1 &&
            ggml_node_get_use_count(cgraph, i) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        ggml_tensor * gdn = cgraph->nodes[j];
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = disable_gdn_cpy ? 0 : ggml_cuda_try_gdn_cache_fusion(cgraph, j, fused_state_cpy);
        ggml_cuda_op_gated_delta_net_beta_sigmoid(ctx, gdn, node->src[0], nodes_to_skip > 0 ? &fused_state_cpy : nullptr);
        return (j - i) + nodes_to_skip;
    }
    return 0;
}

// gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache.
int ggml_cuda_gdn_cache_cpy_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_gdn_cpy = [] { const char * e = getenv("GGML_CUDA_DISABLE_GDN_CPY"); return e != nullptr && std::atoi(e); }();
    const ggml_tensor * node = cgraph->nodes[i];
    if (disable_gdn_cpy || node->op != GGML_OP_GATED_DELTA_NET) {
        return 0;
    }
    ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
    const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
    if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
        GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                      __func__, node->name, nodes_to_skip);
#endif
        ggml_cuda_op_gated_delta_net_fused_cache(ctx, cgraph->nodes[i], fused_state_cpy);
        return nodes_to_skip;
    }
    return 0;
}


void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, nullptr, &pro);
}
