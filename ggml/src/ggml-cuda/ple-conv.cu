#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ple-conv.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
// See gdn-conv.cu: the direct conv kernel used to diverge from the reference under a multi-device
// tensor split, which is why this fusion was gated to single-device graphs.  That divergence no
// longer reproduces (r186: bit-identical post-prefill logits and greedy text on 1/2/3 devices,
// dense and MoE), so the fusion runs on every split.  GGML_CUDA_DISABLE_CONV_FUSION=1 is the off
// switch; GGML_CUDA_CONV_FUSION_MULTI is retired.
static bool ple_conv_enabled() {
    // Cache the switch: this runs once per conv launch, and getenv() is expensive on Windows.
    static const bool disabled = getenv("GGML_CUDA_DISABLE_CONV_FUSION") != nullptr;
    return !disabled;
}
#if defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ float ple_mul_rn(const float a, const float b) { float r; asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
static __device__ __forceinline__ float ple_add_rn(const float a, const float b) { float r; asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
#else
static __device__ __forceinline__ float ple_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float ple_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif

static __global__ void ple_concat_tail(const float * __restrict__ state, const float * __restrict__ x, float * __restrict__ out,
                                       const int C, const int T, const int H, const int tail_from, const int row_stride) {
    const int ncols = T + H - tail_from;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) C * ncols) return;
    const int c = (int) (idx / ncols), j = tail_from + (int) (idx % ncols);
    out[(size_t) c * row_stride + j] = (j < H) ? state[c * H + j] : x[(size_t) (j - H) * C + c];
}

// FROM_CC: the window comes from the concat ([T+H, C], row stride cc_rs), whose H head columns are the old state and the
// rest x; the bound past T+H reads +0.0 as the state / x form does
// FUSE_RESIDUAL: fold ADD(hidden, ADD(gated, silu(conv))) directly into the store
template <int K, int DIL, int TT, typename W, bool FROM_CC = false, bool FUSE_RESIDUAL = false>
static __global__ void __launch_bounds__(256) ple_conv_kernel(const float * __restrict__ state, const float * __restrict__ x,
        const W * __restrict__ w, float * __restrict__ y, const int C, const int T,
        const float * __restrict__ cc = nullptr, const int cc_rs = 0,
        const float * __restrict__ gated = nullptr, const float * __restrict__ hidden = nullptr) {
    constexpr int H = (K - 1) * DIL, WIN = H + 1;
    const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * TT;
    if (c >= C) return;
    float wr[K];
#pragma unroll
    for (int k = 0; k < K; ++k) wr[k] = ggml_cuda_cast<float>(w[c * K + k]);
    float win[WIN];
    auto ld = [&](int jp) -> float {
        if constexpr (FROM_CC) {
            return jp < H + T ? cc[(size_t) c * cc_rs + jp] : 0.0f;
        } else {
            return (jp < H) ? state[c * H + jp] : ((jp - H) < T ? x[(size_t) (jp - H) * C + c] : 0.0f);
        }
    };
#pragma unroll
    for (int k = 0; k < WIN; ++k) win[k] = ld(t0 + k);
    const int tend = min(T, t0 + TT);
    for (int t = t0; t < tend; ++t) {
        float s = ple_mul_rn(win[0], wr[0]);
#pragma unroll
        for (int k = 1; k < K; ++k) s = ple_add_rn(s, ple_mul_rn(win[k * DIL], wr[k]));
        const float val = ggml_cuda_op_silu_single(s);
        const size_t oidx = (size_t) t * C + c;
        if constexpr (FUSE_RESIDUAL) {
            y[oidx] = hidden[oidx] + (gated[oidx] + val);
        } else {
            y[oidx] = val;
        }
#pragma unroll
        for (int k = 0; k < WIN - 1; ++k) win[k] = win[k + 1];
        win[WIN - 1] = ld(t + WIN);
    }
}

static inline bool ple_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static __device__ __forceinline__ float ple_block_reduce_sum1(float val, float * smem) {
    constexpr int NWARPS = 256 / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float sum = 0.0f;
    if (warp == 0) {
        sum = lane < NWARPS ? smem[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) smem[0] = sum;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

template <bool REG_CACHE, bool WITH_CONV_NORM>
static __global__ void __launch_bounds__(256) ple_gate_norm_kernel(
        const float * __restrict__ key_normed,
        const float * __restrict__ query,
        const float * __restrict__ v_ptr,
        const float * __restrict__ w_query,
        const float * __restrict__ w_conv,
        float * __restrict__ gated_out,
        float * __restrict__ norm_out,
        const int n_embd,
        const int hc,
        const int v_t_stride,
        const int v_h_stride,
        const float eps_q,
        const float eps_c,
        const float dot_scale,
        const float clamp_min,
        const float clamp_max) {
    constexpr int NWARPS = 256 / WARP_SIZE;
    __shared__ float sm1[NWARPS];

    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const size_t row_off = ((size_t) t * hc + h) * n_embd;
    const size_t w_off   = (size_t) h * n_embd;
    const size_t v_off   = (size_t) t * v_t_stride + (size_t) h * v_h_stride;

    if constexpr (REG_CACHE) {
        constexpr int MAX_R = 8;
        float kr[MAX_R], qr[MAX_R], vr[MAX_R];
        float ss_q = 0.0f;
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            const int d = tid + r * 256;
            if (d < n_embd) {
                const float qv = query[row_off + d];
                kr[r] = key_normed[row_off + d];
                qr[r] = qv;
                vr[r] = v_ptr[v_off + d];
                ss_q += qv * qv;
            }
        }
        const float inv_q = rsqrtf(ple_block_reduce_sum1(ss_q, sm1) / (float) n_embd + eps_q);

        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            const int d = tid + r * 256;
            if (d < n_embd) {
                dot += kr[r] * ((qr[r] * inv_q) * w_query[w_off + d]);
            }
        }
        const float s       = ple_block_reduce_sum1(dot, sm1) * dot_scale;
        const float clamped = fminf(fmaxf(fabsf(s), clamp_min), clamp_max);
        const float mag     = sqrtf(clamped);
        const float sgn     = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float gate    = 1.0f / (1.0f + expf(-(sgn * mag)));

        if constexpr (WITH_CONV_NORM) {
            float ss_g = 0.0f;
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                const int d = tid + r * 256;
                if (d < n_embd) {
                    const float gv = vr[r] * gate;
                    vr[r] = gv;
                    gated_out[row_off + d] = gv;
                    ss_g += gv * gv;
                }
            }
            const float inv_c = rsqrtf(ple_block_reduce_sum1(ss_g, sm1) / (float) n_embd + eps_c);
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                const int d = tid + r * 256;
                if (d < n_embd) {
                    norm_out[row_off + d] = (vr[r] * inv_c) * w_conv[w_off + d];
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                const int d = tid + r * 256;
                if (d < n_embd) {
                    gated_out[row_off + d] = vr[r] * gate;
                }
            }
        }
    } else {
        float ss_q = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float qv = query[row_off + d];
            ss_q += qv * qv;
        }
        const float inv_q = rsqrtf(ple_block_reduce_sum1(ss_q, sm1) / (float) n_embd + eps_q);

        float dot = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            dot += key_normed[row_off + d] * ((query[row_off + d] * inv_q) * w_query[w_off + d]);
        }
        const float s       = ple_block_reduce_sum1(dot, sm1) * dot_scale;
        const float clamped = fminf(fmaxf(fabsf(s), clamp_min), clamp_max);
        const float mag     = sqrtf(clamped);
        const float sgn     = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float gate    = 1.0f / (1.0f + expf(-(sgn * mag)));

        if constexpr (WITH_CONV_NORM) {
            float ss_g = 0.0f;
            for (int d = tid; d < n_embd; d += 256) {
                const float gv = v_ptr[v_off + d] * gate;
                gated_out[row_off + d] = gv;
                ss_g += gv * gv;
            }
            const float inv_c = rsqrtf(ple_block_reduce_sum1(ss_g, sm1) / (float) n_embd + eps_c);
            for (int d = tid; d < n_embd; d += 256) {
                norm_out[row_off + d] = (gated_out[row_off + d] * inv_c) * w_conv[w_off + d];
            }
        } else {
            for (int d = tid; d < n_embd; d += 256) {
                gated_out[row_off + d] = v_ptr[v_off + d] * gate;
            }
        }
    }
}

// shortest ubatch the fused conv takes (GGML_CUDA_PLE_CONV_MIN_T, default 1: decode too; 256 = the r424 prefill-only
// limit, which had no correctness reason: the zero guard of the window covers T < H + 1)
static int64_t ple_conv_min_t() {
    static const int64_t v = [] { const char * e = getenv("GGML_CUDA_PLE_CONV_MIN_T"); return e ? (int64_t) std::max(1, std::atoi(e)) : (int64_t) 1; }();
    return v;
}
static bool ple_conv_check(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    if (!ple_conv_enabled() || i < 0 || i + 2 >= cgraph->n_nodes) return false;
    bool from_concat = false;
    const ggml_tensor * cc = cgraph->nodes[i];
    if ((cc->flags & GGML_TENSOR_FLAG_OUTPUT) || cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cc, 0) != 0) return false;
    const ggml_tensor * st = cc->src[0]; const ggml_tensor * tr = cc->src[1];
    if (!st || !tr || st->type != GGML_TYPE_F32 || tr->type != GGML_TYPE_F32 || tr->op != GGML_OP_TRANSPOSE || !tr->view_src) return false;
    const ggml_tensor * x = tr->view_src;
    // The delivery's grouped_norm emits a 3-D [n_embd, hc, T] MUL whose root is the transpose's
    // view_src (the reference's emits a 2-D [hc_dim, T]); the flat F32 buffer is the same [hc_dim, T]
    // row-major layout either way.  Derive C/T from the transpose and only require the root to be a
    // contiguous F32 buffer big enough for C*T elements.
    const int64_t C0 = tr->ne[1], T0 = tr->ne[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != C0 * T0) return false;
    const int64_t C = C0, T = T0, H = st->ne[0];
    if (H != 9 || st->ne[1] != C || st->ne[2] != 1 || !ggml_is_contiguous(st)) return false;
    if (tr->ne[0] != T || tr->ne[1] != C || tr->view_offs != 0) return false;
    if (cc->ne[0] != T + H || cc->ne[1] != C || cc->ne[2] != 1 || !ggml_is_contiguous(cc) || T < ple_conv_min_t() || C % 256 != 0) return false;
    if (cgraph->nodes[i + 1]->op != GGML_OP_VIEW || cgraph->nodes[i + 1]->view_src != cc) return false;
    int64_t tail_from = T + H; int first_tap = -1, ntaps = 0; const ggml_tensor * wroot = nullptr; const ggml_tensor * chain = nullptr; int silu = -1;
    const ggml_tensor * tap_out[4] = {nullptr,nullptr,nullptr,nullptr};
    std::vector<const ggml_tensor *> allowed_views, casts;
    int terms = 0, adds = 0;
    for (int n = i + 1; n < cgraph->n_nodes && n < i + 96; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && chain && t->src[0] == chain) { silu = n; break; }
        if (t->op == GGML_OP_VIEW && t->view_src == cc && t->ne[0] == H) {
            if (t->ne[1] != C || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[1] != cc->nb[1] || t->view_offs % sizeof(float) || t->view_offs / sizeof(float) + H > T + H) return false;
            allowed_views.push_back(t);
            tail_from = std::min(tail_from, (int64_t)(t->view_offs / sizeof(float))); continue; }
        if (t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == cc && t->src[0]->ne[0] == H) continue;
        if (t->op == GGML_OP_CPY) continue;
        if (t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_TRANSPOSE && t->src[0]->view_src == cc) {
            if (ntaps >= 4 || t->ne[0] != C || t->ne[1] != T) return false;
            m.starts[ntaps] = (int) (t->src[0]->view_offs / sizeof(float));
            if (m.starts[ntaps] != ntaps * 3) return false;
            allowed_views.push_back(t->src[0]);
            allowed_views.push_back(t->src[0]->src[0]);
            if (first_tap < 0) first_tap = n;
            tap_out[ntaps] = t; ++ntaps; continue;
        }
        if (t->op == GGML_OP_CONT || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE) continue;
        if (t->op == GGML_OP_MUL) {
            const ggml_tensor * a = t->src[0]; const ggml_tensor * b = t->src[1];
            int k = -1; for (int q = 0; q < ntaps; ++q) if (tap_out[q] == a || tap_out[q] == b) k = q;
            if (k != terms++) return false;
            const ggml_tensor * wk = (tap_out[k] == a) ? b : a;
            if (wk->type != GGML_TYPE_F32 || wk->ne[0] != C || ggml_nelements(wk) != C) return false;
            const ggml_tensor * src = wk;
            if (src->op == GGML_OP_CPY) { casts.push_back(src); src = src->src[0]; }
            while (src && (src->op == GGML_OP_RESHAPE || src->op == GGML_OP_VIEW)) src = src->src[0];
            if (!src || src->op != GGML_OP_CONT) return false;
            const ggml_tensor * wv = src->src[0]; if (!wv || wv->op != GGML_OP_VIEW || !wv->view_src) return false;
            const ggml_tensor * W = wv->view_src;
            if ((W->type != GGML_TYPE_F16 && W->type != GGML_TYPE_BF16 && W->type != GGML_TYPE_F32) || W->ne[0] != 4 || W->ne[1] != C || !ggml_is_contiguous(W)) return false;
            if (wv->view_offs != (size_t) k * ggml_type_size(W->type) || wv->nb[1] != W->nb[1]) return false;
            if (wroot && wroot != W) return false; wroot = W;
            if (k == 0) chain = t; else { /* add comes next */ }
            tap_out[k] = t;
            continue;
        }
        if (t->op == GGML_OP_ADD) {
            if (!chain) return false;
            const ggml_tensor * a = t->src[0]; const ggml_tensor * b = t->src[1];
            int k = -1; for (int q = 1; q < ntaps; ++q) if (tap_out[q] == b && a == chain) k = q;
            if (k != ++adds) return false;
            chain = t; continue;
        }
        return false;
    }
    if (silu < 0 || ntaps != 4 || terms != 4 || adds != 3 || !wroot || first_tap < 0) return false;
    const ggml_tensor * su = cgraph->nodes[silu];
    if (su->type != GGML_TYPE_F32 || !ggml_is_contiguous(su) || su->ne[0] != C || su->ne[1] != T) return false;
    for (int n = i + 1; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        bool reads_concat = t->view_src == cc;
        for (const auto * src : t->src) reads_concat |= src == cc;
        if (reads_concat && std::find(allowed_views.begin(), allowed_views.end(), t) == allowed_views.end()) return false;
        if (n < first_tap && t->op == GGML_OP_CPY && t->src[1]) {
            const auto * dst = t->src[1]->view_src ? t->src[1]->view_src : t->src[1];
            if (dst == (x->view_src ? x->view_src : x)) return false;
            // the state update writes the state the kernel would read: read the window from the concat instead
            // (GGML_CUDA_PLE_CONV_FROM_CONCAT=0: decline as before)
            if (dst == (st->view_src ? st->view_src : st)) {
                static const bool cc_on = [] { const char * e = getenv("GGML_CUDA_PLE_CONV_FROM_CONCAT"); return !e || std::atoi(e); }();
                if (!cc_on) return false;
                from_concat = true;
            }
        }
        if (n >= first_tap && n <= silu && t->op == GGML_OP_CPY && std::find(casts.begin(), casts.end(), t) == casts.end()) return false;
    }
    for (const auto * cast : casts) {
        if (cast->src[1] != cast || cast->view_src || (cast->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        for (int n = 0; n < cgraph->n_nodes; ++n) {
            if (n >= first_tap && n <= silu) continue;
            const auto * t = cgraph->nodes[n];
            if (t->view_src == cast) return false;
            for (const auto * src : t->src) if (src == cast) return false;
        }
    }
    std::vector<const ggml_tensor *> checkpoint_dsts;
    for (int n = i + 1; n < first_tap; ++n) {
        const auto * t = cgraph->nodes[n];
        if (t->op == GGML_OP_CPY && t->src[1]) checkpoint_dsts.push_back(t->src[1]);
    }
    std::vector<int> indices, outputs{silu};
    std::vector<ggml_op> ops;
    for (int n = i; n <= silu; ++n) {
        indices.push_back(n); ops.push_back(cgraph->nodes[n]->op);
        if ((n < first_tap && (cgraph->nodes[n]->op == GGML_OP_CPY ||
             std::find(checkpoint_dsts.begin(), checkpoint_dsts.end(), cgraph->nodes[n]) != checkpoint_dsts.end())) ||
            std::find(casts.begin(), casts.end(), cgraph->nodes[n]) != casts.end()) outputs.push_back(n);
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, indices.data(), (int) indices.size(), ops.data(), outputs.data(), (int) outputs.size())) return false;
    m.concat_idx = i; m.first_tap_idx = first_tap; m.silu_idx = silu; m.x = x; m.state = st; m.concat = cc; m.w = wroot; m.out = cgraph->nodes[silu];
    m.C = C; m.T = T; m.H = H; m.K = 4; m.dil = 3; m.tail_from = tail_from; m.from_concat = from_concat;
    m.add2_idx = -1; m.gated = nullptr; m.hidden = nullptr;

    // Optional trailing residual fold: ADD(hidden, ADD(gated, conv_out))
    int n_res = silu + 1;
    const ggml_tensor * conv_cur = cgraph->nodes[silu];
    std::vector<int> ext_indices = indices;
    std::vector<ggml_op> ext_ops = ops;
    while (n_res < cgraph->n_nodes) {
        const ggml_tensor * t = cgraph->nodes[n_res];
        if ((t->op == GGML_OP_CONT || t->op == GGML_OP_RESHAPE) &&
                t->src[0] == conv_cur && t->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(t) && ggml_nelements(t) == C * T) {
            ext_indices.push_back(n_res);
            ext_ops.push_back(t->op);
            conv_cur = t;
            ++n_res;
        } else {
            break;
        }
    }
    if (n_res + 1 < cgraph->n_nodes) {
        const ggml_tensor * add1 = cgraph->nodes[n_res];
        const ggml_tensor * add2 = cgraph->nodes[n_res + 1];
        if (add1->op == GGML_OP_ADD && add2->op == GGML_OP_ADD &&
                add1->type == GGML_TYPE_F32 && add2->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(add1) && ggml_is_contiguous(add2) &&
                ggml_nelements(add1) == C * T && ggml_nelements(add2) == C * T &&
                (add1->src[0] == conv_cur || add1->src[1] == conv_cur) &&
                (add2->src[0] == add1 || add2->src[1] == add1)) {
            const ggml_tensor * gated_t  = (add1->src[0] == conv_cur) ? add1->src[1] : add1->src[0];
            const ggml_tensor * hidden_t = (add2->src[0] == add1) ? add2->src[1] : add2->src[0];
            const bool inputs_ok = gated_t && hidden_t &&
                gated_t->type == GGML_TYPE_F32 && hidden_t->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(gated_t) && ggml_is_contiguous(hidden_t) &&
                ggml_nelements(gated_t) == C * T && ggml_nelements(hidden_t) == C * T;
            const bool no_alias = inputs_ok &&
                !ple_ranges_overlap(add2, st) &&
                !ple_ranges_overlap(add2, x) &&
                !ple_ranges_overlap(add2, cc) &&
                !ple_ranges_overlap(add2, wroot) &&
                !ple_ranges_overlap(add2, gated_t) &&
                (add2->data == hidden_t->data || !ple_ranges_overlap(add2, hidden_t));
            if (no_alias) {
                ext_indices.push_back(n_res);
                ext_ops.push_back(add1->op);
                ext_indices.push_back(n_res + 1);
                ext_ops.push_back(add2->op);
                std::vector<int> ext_outputs = outputs;
                ext_outputs[0] = n_res + 1; // replace silu with add2
                if (ggml_can_fuse_subgraph_ext(cgraph, ext_indices.data(), (int) ext_indices.size(),
                        ext_ops.data(), ext_outputs.data(), (int) ext_outputs.size())) {
                    m.add2_idx = n_res + 1;
                    m.gated    = gated_t;
                    m.hidden   = hidden_t;
                    m.out      = cgraph->nodes[n_res + 1];
                }
            }
        }
    }
    return true;
}
bool ggml_cuda_ple_conv_match_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) { return ple_conv_check(cgraph, i, m); }
bool ggml_cuda_ple_conv_match_at_tap(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    if (!ple_conv_enabled()) return false;
    const ggml_tensor * t = cgraph->nodes[i];
    if (t->op != GGML_OP_CONT || !t->src[0] || t->src[0]->op != GGML_OP_TRANSPOSE || !t->src[0]->view_src) return false;
    const ggml_tensor * cc = t->src[0]->view_src;
    for (int c = i - 1; c >= 0 && c >= i - 96; --c) if (cgraph->nodes[c] == cc) return ple_conv_check(cgraph, c, m) && m.first_tap_idx == i;
    return false;
}
void ggml_cuda_ple_conv_write_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m) {
    const int tail_from = m.from_concat ? 0 : (int) m.tail_from;   // from_concat: the whole concat, the conv reads it
    const int ncols = (int) (m.T + m.H - tail_from); if (ncols <= 0) return;
    const int64_t n = m.C * ncols;
    ple_concat_tail<<<(unsigned) ((n + 255) / 256), 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
        (float *) m.concat->data, (int) m.C, (int) m.T, (int) m.H, tail_from, (int) (m.concat->nb[1] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
}
void ggml_cuda_ple_conv_direct(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m) {
    static bool dbg = getenv("GGML_CUDA_CONV_DEBUG") != nullptr;
    if (dbg) { fprintf(stderr, "PLE_CONV_DIRECT C=%lld T=%lld H=%lld K=%lld dil=%lld tail_from=%lld fused_res=%d\n", (long long) m.C, (long long) m.T, (long long) m.H, (long long) m.K, (long long) m.dil, (long long) m.tail_from, (int) (m.add2_idx >= 0)); dbg = false; }
    constexpr int TT = 128;
    dim3 grid((unsigned) (m.C / 256), (unsigned) ((m.T + TT - 1) / TT));
    const float * gated_d  = m.add2_idx >= 0 ? (const float *) m.gated->data : nullptr;
    const float * hidden_d = m.add2_idx >= 0 ? (const float *) m.hidden->data : nullptr;
    const auto launch_w = [&](auto w_tag, auto cc_tag, auto res_tag) {
        using W = decltype(w_tag);
        constexpr bool FROM_CC = decltype(cc_tag)::value;
        constexpr bool FUSE_RES = decltype(res_tag)::value;
        const float * st_d = FROM_CC ? nullptr : (const float *) m.state->data;
        const float * x_d  = FROM_CC ? nullptr : (const float *) m.x->data;
        const float * cc_d = FROM_CC ? (const float *) m.concat->data : nullptr;
        const int     rs   = FROM_CC ? (int) (m.concat->nb[1] / sizeof(float)) : 0;
        ple_conv_kernel<4, 3, TT, W, FROM_CC, FUSE_RES><<<grid, 256, 0, ctx.stream()>>>(
            st_d, x_d, (const W *) m.w->data, (float *) m.out->data, (int) m.C, (int) m.T, cc_d, rs, gated_d, hidden_d);
    };
    const auto launch_cc = [&](auto cc_tag, auto res_tag) {
        if (m.w->type == GGML_TYPE_F32) {
            launch_w(float{}, cc_tag, res_tag);
        } else if (m.w->type == GGML_TYPE_BF16) {
            launch_w(nv_bfloat16{}, cc_tag, res_tag);
        } else {
            launch_w(half{}, cc_tag, res_tag);
        }
    };
    if (m.from_concat) {
        if (m.add2_idx >= 0) launch_cc(std::true_type{}, std::true_type{});
        else                 launch_cc(std::true_type{}, std::false_type{});
    } else {
        if (m.add2_idx >= 0) launch_cc(std::false_type{}, std::true_type{});
        else                 launch_cc(std::false_type{}, std::false_type{});
    }
    CUDA_CHECK(cudaGetLastError());
}

// Fuses the qwen4exp PLE gate+norm chain starting at query RMS_NORM:
//   key_normed (precomputed), RMS_NORM(query)*w_query,
//   dot -> scale -> signed sqrt -> sigmoid -> gate * value -> [RMS_NORM * w_conv]
// into a single kernel launch. Kill switch: GGML_CUDA_DISABLE_PLE_GATE_NORM=1.
int ggml_cuda_ple_gate_norm_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = [] { const char * e = getenv("GGML_CUDA_DISABLE_PLE_GATE_NORM"); return e != nullptr && std::atoi(e) != 0; }();
    if (disabled || i < 0 || i + 10 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rq = cgraph->nodes[i];
    if (rq->op != GGML_OP_RMS_NORM || (rq->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            rq->type != GGML_TYPE_F32 || !ggml_is_contiguous(rq) ||
            rq->ne[1] < 2 || rq->ne[1] > 16 || rq->ne[3] != 1 ||
            !rq->src[0] || rq->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rq->src[0])) {
        return 0;
    }
    const int64_t n_embd = rq->ne[0];
    const int64_t hc     = rq->ne[1];
    const int64_t T      = rq->ne[2];
    if (n_embd <= 0 || T <= 0 || n_embd > 65536 || T > 65535) {
        return 0;
    }
    if (rq->src[0]->ne[0] != n_embd || rq->src[0]->ne[1] != hc ||
            rq->src[0]->ne[2] != T || rq->src[0]->ne[3] != 1) {
        return 0;
    }
    const float eps_q = ggml_get_op_params_f32(rq, 0);

    const ggml_tensor * query_in = rq->src[0];
    const ggml_tensor * key_normed = nullptr, * qn = nullptr, * w_query = nullptr;
    const ggml_tensor * kq = nullptr, * sr = nullptr, * sc = nullptr;
    const ggml_tensor * sgn = nullptr, * ab = nullptr, * cl = nullptr, * sq = nullptr;
    const ggml_tensor * sm = nullptr, * gt = nullptr, * gv = nullptr, * v3 = nullptr, * rc = nullptr, * nm = nullptr, * w_conv = nullptr;
    const ggml_tensor * gv_view = nullptr;
    int gv_idx = -1, nm_idx = -1;
    float eps_c = 0.0f, dot_scale = 0.0f, clamp_min = 0.0f, clamp_max = 0.0f;

    auto is_hc_weight = [&](const ggml_tensor * w) {
        return w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
               w->ne[0] == n_embd && w->ne[1] == hc && w->ne[2] == 1 && w->ne[3] == 1;
    };
    auto is_hct = [&](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
               t->ne[0] == n_embd && t->ne[1] == hc && t->ne[2] == T && t->ne[3] == 1;
    };

    std::vector<int> indices;
    std::vector<ggml_op> ops;
    indices.reserve(24);
    ops.reserve(24);
    indices.push_back(i);
    ops.push_back(rq->op);

    static bool dbg_en = getenv("GGML_CUDA_PLE_GATE_NORM_DEBUG") != nullptr;
    static bool dbg_fired = dbg_en;
    static bool dbg_decl  = dbg_en;

    auto stop_after_gv = [&]() {
        const size_t gv_len = (size_t) (gv_idx - i + 1);
        indices.resize(gv_len);
        ops.resize(gv_len);
        rc = nullptr; nm = nullptr; w_conv = nullptr; nm_idx = -1;
    };

    const int n_end = std::min(cgraph->n_nodes, i + 26);
    for (int n = i + 1; n < n_end; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        indices.push_back(n);
        ops.push_back(t->op);

        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) {
            if (gv != nullptr && rc == nullptr && t->src[0] == gv_view &&
                    t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n_embd * hc * T) {
                gv_view = t;
            } else if (gv != nullptr) {
                stop_after_gv();
                break;
            }
            continue;
        }
        if (t->op == GGML_OP_REPEAT) {
            if (gv == nullptr && is_hct(t) && t->src[0] && t->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(t->src[0]) && t->src[0]->ne[0] == n_embd &&
                    t->src[0]->ne[1] == 1 && t->src[0]->ne[2] == T && t->src[0]->ne[3] == 1) {
                v3 = t;
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: REPEAT)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_RMS_NORM) {
            if (rc == nullptr && gv != nullptr && t->src[0] == gv_view && is_hct(t)) {
                rc    = t;
                eps_c = ggml_get_op_params_f32(t, 0);
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: RMS_NORM)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_MUL) {
            if (qn == nullptr && (t->src[0] == rq || t->src[1] == rq)) {
                const ggml_tensor * w = (t->src[0] == rq) ? t->src[1] : t->src[0];
                if (!is_hc_weight(w) || !is_hct(t)) return 0;
                qn      = t;
                w_query = w;
                continue;
            }
            if (kq == nullptr && qn != nullptr && (t->src[0] == qn || t->src[1] == qn)) {
                const ggml_tensor * kn_ext = (t->src[0] == qn) ? t->src[1] : t->src[0];
                if (!is_hct(kn_ext) || !is_hct(t)) return 0;
                key_normed = kn_ext;
                kq         = t;
                continue;
            }
            if (sm == nullptr && sgn != nullptr && sq != nullptr &&
                    ((t->src[0] == sgn && t->src[1] == sq) || (t->src[0] == sq && t->src[1] == sgn))) {
                sm = t;
                continue;
            }
            if (gv == nullptr && gt != nullptr && (t->src[0] == gt || t->src[1] == gt)) {
                const ggml_tensor * vs = (t->src[0] == gt) ? t->src[1] : t->src[0];
                if (!is_hct(vs) || !is_hct(t)) return 0;
                if (v3 != nullptr && vs != v3) return 0;
                v3      = vs;
                gv      = t;
                gv_view = t;
                gv_idx  = n;
                continue;
            }
            if (nm == nullptr && rc != nullptr && (t->src[0] == rc || t->src[1] == rc)) {
                const ggml_tensor * w = (t->src[0] == rc) ? t->src[1] : t->src[0];
                if (!is_hc_weight(w) || !is_hct(t)) { stop_after_gv(); break; }
                nm     = t;
                w_conv = w;
                nm_idx = n;
                break;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: MUL)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_SUM_ROWS) {
            if (sr == nullptr && kq != nullptr && t->src[0] == kq &&
                    t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                    t->ne[0] == 1 && t->ne[1] == hc && t->ne[2] == T && t->ne[3] == 1) {
                sr = t;
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            return 0;
        }
        if (t->op == GGML_OP_SCALE) {
            if (sc == nullptr && sr != nullptr && t->src[0] == sr &&
                    ggml_get_op_params_f32(t, 1) == 0.0f && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
                sc        = t;
                dot_scale = ggml_get_op_params_f32(t, 0);
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: SCALE)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_UNARY) {
            const ggml_unary_op uop = ggml_get_unary_op(t);
            if (uop == GGML_UNARY_OP_SGN && sgn == nullptr && sc != nullptr && t->src[0] == sc) {
                sgn = t;
                continue;
            }
            if (uop == GGML_UNARY_OP_ABS && ab == nullptr && sc != nullptr && t->src[0] == sc) {
                ab = t;
                continue;
            }
            if (uop == GGML_UNARY_OP_SIGMOID && gt == nullptr && sm != nullptr && t->src[0] == sm &&
                    t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                    t->ne[0] == 1 && t->ne[1] == hc && t->ne[2] == T && t->ne[3] == 1) {
                gt = t;
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: UNARY %d)\n", (int) t->op, n - i, (int) uop); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_CLAMP) {
            if (cl == nullptr && ab != nullptr && t->src[0] == ab) {
                cl        = t;
                clamp_min = ggml_get_op_params_f32(t, 0);
                clamp_max = ggml_get_op_params_f32(t, 1);
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: CLAMP)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (t->op == GGML_OP_SQRT) {
            if (sq == nullptr && cl != nullptr && t->src[0] == cl) {
                sq = t;
                continue;
            }
            if (gv != nullptr) { stop_after_gv(); break; }
            if (dbg_decl && sr != nullptr) { fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (after sr: SQRT)\n", (int) t->op, n - i); dbg_decl = false; }
            return 0;
        }
        if (gv != nullptr) {
            stop_after_gv();
            break;
        }
        if (dbg_decl && sr != nullptr) {
            fprintf(stderr, "PLE_GATE_NORM_DECLINE op=%d at=%d (name=%s)\n", (int) t->op, n - i, t->name);
            dbg_decl = false;
        }
        return 0;
    }

    if (gv_idx >= 0 && nm_idx < 0) {
        stop_after_gv();
    }

    if (gv_idx < 0 || !key_normed || !qn || !kq || !sr || !sc || !sgn || !ab || !cl || !sq || !sm || !gt || !gv || !v3) {
        if (dbg_decl && sr != nullptr) {
            fprintf(stderr, "PLE_GATE_NORM_DECLINE incomplete after loop (gv=%d kn=%d qn=%d kq=%d sr=%d sc=%d sgn=%d ab=%d cl=%d sq=%d sm=%d gt=%d)\n",
                    (int)(gv!=0), (int)(key_normed!=0), (int)(qn!=0), (int)(kq!=0), (int)(sr!=0), (int)(sc!=0),
                    (int)(sgn!=0), (int)(ab!=0), (int)(cl!=0), (int)(sq!=0), (int)(sm!=0), (int)(gt!=0));
            dbg_decl = false;
        }
        return 0;
    }

    const bool with_conv = (nm_idx >= 0 && rc != nullptr && nm != nullptr && w_conv != nullptr);
    const int end_idx = with_conv ? nm_idx : gv_idx;

    bool bcast_v = v3->op == GGML_OP_REPEAT && v3->src[0] &&
        v3->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(v3->src[0]) &&
        v3->src[0]->ne[0] == n_embd && v3->src[0]->ne[1] == 1 &&
        v3->src[0]->ne[2] == T && v3->src[0]->ne[3] == 1;
    if (bcast_v) {
        // Verify v3->src[0] is not overwritten between v3 and rq if v3 is external.
        int v3_pos = -1;
        for (int k = i - 1; k >= 0; --k) {
            if (cgraph->nodes[k] == v3) {
                v3_pos = k;
                break;
            }
        }
        if (v3_pos >= 0) {
            for (int k = v3_pos + 1; k < i; ++k) {
                const ggml_tensor * tk = cgraph->nodes[k];
                if (tk->op == GGML_OP_NONE || tk->op == GGML_OP_VIEW || tk->op == GGML_OP_RESHAPE ||
                        tk->op == GGML_OP_PERMUTE || tk->op == GGML_OP_TRANSPOSE) {
                    continue;
                }
                if (ple_ranges_overlap(tk, v3->src[0])) {
                    bcast_v = false;
                    break;
                }
            }
        }
    }
    const ggml_tensor * v_src = bcast_v ? v3->src[0] : v3;
    const int v_t_stride = bcast_v ? (int) n_embd : (int) (hc * n_embd);
    const int v_h_stride = bcast_v ? 0 : (int) n_embd;

    const int outputs[2] = { gv_idx, nm_idx };
    if (!ggml_can_fuse_subgraph_ext(cgraph, indices.data(), (int) indices.size(), ops.data(), outputs, with_conv ? 2 : 1)) {
        if (dbg_decl) {
            fprintf(stderr, "PLE_GATE_NORM_DECLINE can_fuse=0 with_conv=%d span=%d\n", (int) with_conv, end_idx - i);
            dbg_decl = false;
        }
        return 0;
    }

    // Ensure outputs do not alias each other or any input buffer (except safe exact in-place
    // reuse of key_normed / query_in / non-broadcast v_src, which are fully consumed before any
    // write to gv or nm within each independent (h, t) block).
    if (with_conv && ple_ranges_overlap(gv, nm)) {
        if (dbg_decl) { fprintf(stderr, "PLE_GATE_NORM_DECLINE alias=gv_nm\n"); dbg_decl = false; }
        return 0;
    }
    const ggml_tensor * ins[5] = { key_normed, query_in, v_src, w_query, w_conv };
    const int n_ins = with_conv ? 5 : 4;
    for (int k = 0; k < n_ins; ++k) {
        const ggml_tensor * in = ins[k];
        const bool allow_inplace = (k == 0 || k == 1 || (k == 2 && !bcast_v && n_embd <= 2048));
        const bool bad_gv = ple_ranges_overlap(gv, in) && !(allow_inplace && gv->data == in->data);
        const bool bad_nm = with_conv && ple_ranges_overlap(nm, in) && !(allow_inplace && nm->data == in->data);
        if (bad_gv || bad_nm) {
            if (dbg_decl) {
                fprintf(stderr, "PLE_GATE_NORM_DECLINE alias=in[%d] gv=%p nm=%p in=%p bad_gv=%d bad_nm=%d\n",
                        k, gv->data, with_conv ? nm->data : nullptr, in->data, (int) bad_gv, (int) bad_nm);
                dbg_decl = false;
            }
            return 0;
        }
    }

    if (dbg_fired) {
        fprintf(stderr, "PLE_GATE_NORM_FUSED n_embd=%lld hc=%lld T=%lld span=%d bcast_v=%d with_conv=%d alias_nm_kn=%d\n",
                (long long) n_embd, (long long) hc, (long long) T, end_idx - i, (int) bcast_v, (int) with_conv,
                (int)(with_conv && nm->data == key_normed->data));
        dbg_fired = false;
    }

    const dim3 grid((unsigned) hc, (unsigned) T);
    const float * w_conv_d = with_conv ? (const float *) w_conv->data : nullptr;
    float * nm_d = with_conv ? (float *) nm->data : nullptr;
    if (n_embd <= 2048) {
        if (with_conv) {
            ple_gate_norm_kernel<true, true><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) key_normed->data, (const float *) query_in->data, (const float *) v_src->data,
                (const float *) w_query->data, w_conv_d,
                (float *) gv->data, nm_d, (int) n_embd, (int) hc, v_t_stride, v_h_stride,
                eps_q, eps_c, dot_scale, clamp_min, clamp_max);
        } else {
            ple_gate_norm_kernel<true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) key_normed->data, (const float *) query_in->data, (const float *) v_src->data,
                (const float *) w_query->data, nullptr,
                (float *) gv->data, nullptr, (int) n_embd, (int) hc, v_t_stride, v_h_stride,
                eps_q, eps_c, dot_scale, clamp_min, clamp_max);
        }
    } else {
        if (with_conv) {
            ple_gate_norm_kernel<false, true><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) key_normed->data, (const float *) query_in->data, (const float *) v_src->data,
                (const float *) w_query->data, w_conv_d,
                (float *) gv->data, nm_d, (int) n_embd, (int) hc, v_t_stride, v_h_stride,
                eps_q, eps_c, dot_scale, clamp_min, clamp_max);
        } else {
            ple_gate_norm_kernel<false, false><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) key_normed->data, (const float *) query_in->data, (const float *) v_src->data,
                (const float *) w_query->data, nullptr,
                (float *) gv->data, nullptr, (int) n_embd, (int) hc, v_t_stride, v_h_stride,
                eps_q, eps_c, dot_scale, clamp_min, clamp_max);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return end_idx - i;
}

// Depthwise causal conv1d fusion entry point (PLE / qwen4exp).  Returns the number of graph
// nodes to skip when fused, 0 otherwise.  A/B / bisect kill switch: GGML_CUDA_DISABLE_CONV_FUSION=1.
int ggml_cuda_ple_conv_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    if (disable_conv_fusion) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_CONT) {
        return 0;
    }
    ggml_cuda_ple_conv_match pm;
    if (ggml_cuda_ple_conv_match_at_tap(cgraph, i, pm)) {
        // the CONCAT node runs normally: its vectorized CUDA kernel is much faster than the scalar
        // tail writer, and both the from_concat window read and the state-tail CPY read its output.
        ggml_cuda_ple_conv_direct(ctx, pm);
        return (pm.add2_idx >= 0 ? pm.add2_idx : pm.silu_idx) - i;
    }
    return 0;
}
