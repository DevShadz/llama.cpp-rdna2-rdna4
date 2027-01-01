#include "common-context.cuh"
#include "graph.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "mmvq-moe.cuh"
#include "mmvq-lane-dense.cuh"
#include "quantize.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "quantize-types.cuh"
#include "mmvq-vecdot.cuh"
#include "mmvq.cuh"
#include "moe-expert-cache.h"
#include "moe-cpu-pool.h"
#include "preshuffle.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

// ============================================================================
// Load-time in-place Wave32-coalesced SoA preshuffling for IQ4_XS MoE tensors
// ============================================================================
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
__launch_bounds__(32, 1)
static __global__ void ggml_cuda_iq4_xs_preshuffle_kernel(char * __restrict__ base, const int64_t n_strips) {
    const int64_t s = (int64_t) blockIdx.x;
    if (s >= n_strips) {
        return;
    }
    char * strip = base + s * GGML_CUDA_IQ4_XS_SOA_BYTES;
    const int lane = (int) threadIdx.x;
    const int blk  = lane >> 2;
    const int j    = lane & 3;
    const char * b = strip + blk * 136;

    // AoS block_iq4_xs is 136 B (8 B aligned, not always 16 B aligned): use memcpy for loads.
    uint4 lo, hi;
    __builtin_memcpy(&lo, b + 8 + j * 32, 16);
    __builtin_memcpy(&hi, b + 8 + j * 32 + 16, 16);
    uint2 hd;
    if (j == 0) {
        __builtin_memcpy(&hd, b, 8);
    }
    __syncthreads();

    *((uint4 *) (strip + lane * 16))       = lo;
    *((uint4 *) (strip + 512 + lane * 16)) = hi;
    if (j == 0) {
        *((uint2 *) (strip + 1024 + blk * 8)) = hd;
    }
}

__launch_bounds__(32, 1)
static __global__ void ggml_cuda_iq4_xs_unshuffle_copy_kernel(
        const char * __restrict__ src, char * __restrict__ dst, const int64_t n_strips) {
    const int64_t s = (int64_t) blockIdx.x;
    if (s >= n_strips) {
        return;
    }
    const char * s_strip = src + s * GGML_CUDA_IQ4_XS_SOA_BYTES;
    char *       d_strip = dst + s * GGML_CUDA_IQ4_XS_SOA_BYTES;
    const int lane = (int) threadIdx.x;
    const int blk  = lane >> 2;
    const int j    = lane & 3;
    char * db = d_strip + blk * 136;

    const uint4 lo = *((const uint4 *) (s_strip + lane * 16));
    const uint4 hi = *((const uint4 *) (s_strip + 512 + lane * 16));
    __builtin_memcpy(db + 8 + j * 32,      &lo, 16);
    __builtin_memcpy(db + 8 + j * 32 + 16, &hi, 16);
    if (j == 0) {
        const uint2 hd = *((const uint2 *) (s_strip + 1024 + blk * 8));
        __builtin_memcpy(db, &hd, 8);
    }
}

namespace {
struct preshuffle_registry {
    std::mutex mutex;
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges[GGML_CUDA_MAX_DEVICES];
    std::atomic<bool> any[GGML_CUDA_MAX_DEVICES] = {};
};
static preshuffle_registry g_iq4_xs_soa;

static void preshuffle_register(int device, const void * ptr, size_t nbytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ptr == nullptr || nbytes == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + nbytes;
    std::lock_guard<std::mutex> lock(g_iq4_xs_soa.mutex);
    auto & v = g_iq4_xs_soa.ranges[device];
    for (auto & r : v) {
        if (r.first == lo) {
            r.second = hi;
            g_iq4_xs_soa.any[device].store(true, std::memory_order_release);
            return;
        }
    }
    v.emplace_back(lo, hi);
    g_iq4_xs_soa.any[device].store(true, std::memory_order_release);
}

static void preshuffle_unregister_exact(int device, const void * ptr) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ptr == nullptr) {
        return;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    std::lock_guard<std::mutex> lock(g_iq4_xs_soa.mutex);
    auto & v = g_iq4_xs_soa.ranges[device];
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].first == lo) {
            v.erase(v.begin() + (ptrdiff_t) i);
            break;
        }
    }
    g_iq4_xs_soa.any[device].store(!v.empty(), std::memory_order_release);
}

static bool preshuffle_lookup(int device, const void * ptr, uintptr_t * out_lo = nullptr, uintptr_t * out_hi = nullptr) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ptr == nullptr) {
        return false;
    }
    if (!g_iq4_xs_soa.any[device].load(std::memory_order_acquire)) {
        return false;
    }
    const uintptr_t p = (uintptr_t) ptr;
    std::lock_guard<std::mutex> lock(g_iq4_xs_soa.mutex);
    for (const auto & r : g_iq4_xs_soa.ranges[device]) {
        if (p >= r.first && p < r.second) {
            if (out_lo) { *out_lo = r.first; }
            if (out_hi) { *out_hi = r.second; }
            return true;
        }
    }
    return false;
}
} // namespace

int ggml_cuda_weight_preshuffle_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_WEIGHT_PRESHUFFLE");
        return e ? atoi(e) : 1;
    }();
    return mode;
}

bool ggml_cuda_preshuffle_eligible(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor) {
    const int mode = ggml_cuda_weight_preshuffle_mode();
    if (mode <= 0 || buffer == nullptr || tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[device];
    if (dev.warp_size != 32 || (!GGML_CUDA_CC_IS_RDNA2(dev.cc) && !GGML_CUDA_CC_IS_RDNA4(dev.cc))) {
        return false;
    }
    const auto usage = ggml_backend_buffer_get_usage(buffer);
    const bool usage_ok = (usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ||
                          (mode >= 2 && usage == GGML_BACKEND_BUFFER_USAGE_ANY);
    if (!usage_ok) {
        return false;
    }
    if (tensor->type != GGML_TYPE_IQ4_XS || tensor->view_src != nullptr || tensor->ne[2] < 2) {
        return false;
    }
    if (tensor->ne[0] <= 0 || (size_t) tensor->ne[0] % GGML_CUDA_IQ4_XS_SOA_ELEMS != 0) {
        return false;
    }
    const size_t row_bytes = (size_t) (tensor->ne[0] / QK_K) * sizeof(block_iq4_xs);
    if (tensor->nb[0] != sizeof(block_iq4_xs) || tensor->nb[1] != row_bytes) {
        return false;
    }
    if ((size_t) tensor->nb[2] != row_bytes * (size_t) tensor->ne[1]) {
        return false;
    }
    const size_t total = ggml_nbytes(tensor);
    if (total == 0 || (total % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0 || ((uintptr_t) tensor->data & 15u) != 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_preshuffle_is_iq4_xs_soa(int device, const void * ptr) {
    if (ggml_cuda_weight_preshuffle_mode() <= 0) {
        return false;
    }
    return preshuffle_lookup(device, ptr);
}

void ggml_cuda_preshuffle_iq4_xs_repack(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                        size_t offset, size_t size, cudaStream_t stream) {
    if (size == 0 || !ggml_cuda_preshuffle_eligible(device, buffer, tensor)) {
        return;
    }
    if ((offset % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0 || (size % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0) {
        GGML_LOG_WARN("%s: unaligned IQ4_XS upload off=%zu size=%zu for %s; unregistering SoA\n",
                      __func__, offset, size, tensor->name);
        preshuffle_unregister_exact(device, tensor->data);
        return;
    }
    const int64_t n_strips = (int64_t) (size / GGML_CUDA_IQ4_XS_SOA_BYTES);
    ggml_cuda_set_device(device);
    ggml_cuda_iq4_xs_preshuffle_kernel<<<(unsigned) n_strips, 32, 0, stream>>>(
        (char *) tensor->data + offset, n_strips);
    CUDA_CHECK(cudaGetLastError());
    preshuffle_register(device, tensor->data, ggml_nbytes(tensor));
}

void ggml_cuda_preshuffle_iq4_xs_repack_2d(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                           size_t offset, size_t size, size_t n_copies, size_t stride_tensor,
                                           cudaStream_t stream) {
    if (size == 0 || n_copies == 0 || !ggml_cuda_preshuffle_eligible(device, buffer, tensor)) {
        return;
    }
    if (stride_tensor == size) {
        ggml_cuda_preshuffle_iq4_xs_repack(device, buffer, tensor, offset, size * n_copies, stream);
        return;
    }
    if ((offset % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0 ||
        (size % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0 ||
        (stride_tensor % GGML_CUDA_IQ4_XS_SOA_BYTES) != 0) {
        GGML_LOG_WARN("%s: unaligned IQ4_XS 2D upload off=%zu size=%zu stride=%zu for %s; unregistering SoA\n",
                      __func__, offset, size, stride_tensor, tensor->name);
        preshuffle_unregister_exact(device, tensor->data);
        return;
    }
    const int64_t n_strips = (int64_t) (size / GGML_CUDA_IQ4_XS_SOA_BYTES);
    ggml_cuda_set_device(device);
    for (size_t e = 0; e < n_copies; ++e) {
        ggml_cuda_iq4_xs_preshuffle_kernel<<<(unsigned) n_strips, 32, 0, stream>>>(
            (char *) tensor->data + offset + e * stride_tensor, n_strips);
    }
    CUDA_CHECK(cudaGetLastError());
    preshuffle_register(device, tensor->data, ggml_nbytes(tensor));
}

bool ggml_cuda_preshuffle_iq4_xs_get_unshuffled(int device, const ggml_tensor * tensor, void * host_dst,
                                                size_t offset, size_t size, cudaStream_t stream) {
    if (size == 0 || host_dst == nullptr || tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    uintptr_t lo = 0, hi = 0;
    if (!preshuffle_lookup(device, tensor->data, &lo, &hi)) {
        return false;
    }
    const size_t strip_lo = (offset / GGML_CUDA_IQ4_XS_SOA_BYTES) * GGML_CUDA_IQ4_XS_SOA_BYTES;
    const size_t strip_hi = ((offset + size + GGML_CUDA_IQ4_XS_SOA_BYTES - 1) / GGML_CUDA_IQ4_XS_SOA_BYTES) * GGML_CUDA_IQ4_XS_SOA_BYTES;
    const size_t span     = strip_hi - strip_lo;
    const int64_t n_strips = (int64_t) (span / GGML_CUDA_IQ4_XS_SOA_BYTES);

    ggml_cuda_set_device(device);
    void * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, span));
    ggml_cuda_iq4_xs_unshuffle_copy_kernel<<<(unsigned) n_strips, 32, 0, stream>>>(
        (const char *) lo + strip_lo, (char *) tmp, n_strips);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_dst, (const char *) tmp + (offset - strip_lo), size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    return true;
}

void ggml_cuda_preshuffle_invalidate_buffer(int device, const void * dev_ptr, size_t buf_size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || dev_ptr == nullptr || buf_size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) dev_ptr;
    const uintptr_t hi = lo + buf_size;
    std::lock_guard<std::mutex> lock(g_iq4_xs_soa.mutex);
    auto & v = g_iq4_xs_soa.ranges[device];
    v.erase(std::remove_if(v.begin(), v.end(), [&](const auto & r) {
        return r.first < hi && r.second > lo;
    }), v.end());
    g_iq4_xs_soa.any[device].store(!v.empty(), std::memory_order_release);
}
#else
int  ggml_cuda_weight_preshuffle_mode() { return 0; }
bool ggml_cuda_preshuffle_eligible(int, ggml_backend_buffer_t, const ggml_tensor *) { return false; }
bool ggml_cuda_preshuffle_is_iq4_xs_soa(int, const void *) { return false; }
void ggml_cuda_preshuffle_iq4_xs_repack(int, ggml_backend_buffer_t, const ggml_tensor *, size_t, size_t, cudaStream_t) {}
void ggml_cuda_preshuffle_iq4_xs_repack_2d(int, ggml_backend_buffer_t, const ggml_tensor *, size_t, size_t, size_t, size_t, cudaStream_t) {}
bool ggml_cuda_preshuffle_iq4_xs_get_unshuffled(int, const ggml_tensor *, void *, size_t, size_t, cudaStream_t) { return false; }
void ggml_cuda_preshuffle_invalidate_buffer(int, const void *, size_t) {}
#endif

static __device__ __forceinline__ void mul_mat_vec_q_moe_red_dst_step(
        const ggml_cuda_mm_fusion_args_device & fusion,
        const void * __restrict__               dst,
        const ggml_type                         dst_type,
        const uint32_t                          stride_channel_dst,
        const uint32_t                          nchannels_dst,
        const int                               row0,
        const int                               rows_valid) {
    int * cnt = fusion.red_cnt + blockIdx.x;
    __threadfence();
    int prev = 0;
    if (threadIdx.x == 0) {
        prev = atomicAdd(cnt, 1);
    }
    prev = ggml_cuda_shfl(prev, 0, 32);
    if (prev == (int) nchannels_dst - 1) {
        __threadfence();
        if ((int) threadIdx.x < rows_valid) {
            const int   r  = row0 + threadIdx.x;
            const float s0 = fusion.red_scale != nullptr ? fusion.red_scale[0] : 1.0f;
            const float * ws_e = fusion.red_wscale;
            const bool    ws_by_id = fusion.red_wscale_per_expert;
            auto wscale_at = [&](int e) -> float {
                if (ws_e == nullptr) return 1.0f;
                if (!ws_by_id) return ws_e[0];
                const int32_t id = fusion.red_ids[e*fusion.red_ids_stride];
                return id >= 0 ? ws_e[id] : 1.0f;
            };
            if (fusion.red_dst_type == GGML_TYPE_BF16) {
                // BF16 activation stream: the down matmul rounded its result to BF16 (dst), then the graph's MUL
                // rounds each expert product to BF16 and the ADD chain either sums in F32 with one final BF16
                // store (fused_add) or rounds after every add.
                auto term_at = [&](int e) -> float {
                    const float x = ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r);
                    return ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(x * fusion.red_w[e]));
                };
                float sum = term_at(0);
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float t = term_at(e);
                    sum = fusion.red_bf16_add_fused ? sum + t
                                                    : ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(sum + t));
                }
                ((nv_bfloat16 *) fusion.red_dst)[r] = ggml_cuda_cast<nv_bfloat16>(sum);
            } else if (!fusion.red_contract) {
#pragma clang fp contract(off)
                float sum = ((ggml_cuda_load_f32(dst, dst_type, r) * wscale_at(0)) * s0) * fusion.red_w[0];
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                    sum += ((ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r) * wscale_at(e)) * s) * fusion.red_w[e];
                }
                fusion.red_dst[r] = sum;
            } else {
                float sum = ((ggml_cuda_load_f32(dst, dst_type, r) * wscale_at(0)) * s0) * fusion.red_w[0];
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                    sum += ((ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r) * wscale_at(e)) * s) * fusion.red_w[e];
                }
                fusion.red_dst[r] = sum;
            }
        }
        if (threadIdx.x == 0) {
            *cnt = 0;
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// The block is (warp_size, ncols_dst) and ncols_dst spans the whole decode/verify band, and this
// kernel is the one that keeps the band on a single accumulation order (see the has_ids branch in
// mul_mat_vec_q_switch_ncols_dst), so its launch bound must cover the band rather than the per-type
// cap -- otherwise a launch with ncols_dst > cap fails outright.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(MMVQ_MOE_MAX_BATCH_SIZE*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        void * dst_ptr, const ggml_type type_dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride, const uint32_t nchannels_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride,
        const void * cold_gate_base, const uint32_t cold_gate_n_res,
        const uint32_t cold_gate_channel_stride, const uint32_t cold_gate_row_stride,
        const int32_t * __restrict__ cpu_up_ids,
        const int32_t * __restrict__ cpu_gate_ids,
        const uint32_t cpu_ids_stride,
        const uint32_t * __restrict__ cpu_fb_flag,
        const bool cpu_fb_up_pool_only = false,
        const bool cpu_fb_gate_pool_only = false,
        const bool vx_soa = false,
        const bool vgate_soa = false) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst_v = dst_ptr;
    float         * GGML_CUDA_RESTRICT dst = (float *) dst_ptr;
    ggml_type       dst_type_eff = type_dst;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (dst_type_eff) {
            case GGML_TYPE_F32:
                dst[idx] = v;
                break;
            case GGML_TYPE_BF16:
                ((nv_bfloat16 *) dst_v)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                break;
            default:
                __trap();
        }
    };

    // wip/moe-cpu-overlap B2 R2 (P3-1): conditional GPU true fallback mode. Primary launches pass
    // cpu_fb_flag == nullptr and take zero extra work; fallback launches read the device-local VRAM
    // flag ONCE per block with threadIdx.x == 0 (plain cached load) and broadcast it via __shared__
    // (zero PCIe traffic, zero system-scope atomics; wait_acc_kernel wrote the flag earlier on the
    // same stream so GPU stream ordering guarantees coherence). Healthy passes (flag == 0) return
    // immediately. Only the CPU-miss-pool qtypes can ever receive a non-null flag, so every other
    // type compiles the fallback branch out completely (zero extra code for those instantiations).
    constexpr bool kCpuPoolType = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                                  type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
                                  type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S ||
                                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL;
    bool fb_active = false;
    if constexpr (kCpuPoolType) {
        if (cpu_fb_flag != nullptr) {
            __shared__ uint32_t s_fb_flag;
            if (threadIdx.x == 0 && threadIdx.y == 0) {
                s_fb_flag = *cpu_fb_flag;
            }
            __syncthreads();
            if (s_fb_flag == 0u) {
                return;
            }
            fb_active = true;
        }
    }
    const bool fb_mode = kCpuPoolType && fb_active;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (float *) fusion.shared_dst;
        dst_v = fusion.shared_dst;
        dst_type_eff = fusion.shared_dst_type;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
        // Per-(expert, token) MoE scale (down x topk weights). Indexed by
        // channel_dst + token_idx*nchannels_dst, one scalar per (expert, token).
        if (fusion.x_scale_channel_dst) {
            x_scale = (const float *) fusion.x_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;   // the padding block of ggml_cuda_grid_stall_pad (never block 0)
    }
    const int      blocks_per_row_x = ncols_x / qk;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int rows_left  = row0 < (int) nrows_x ? (int) nrows_x - row0 : 0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;

    ggml_cuda_pdl_sync();

    // wip/moe-cpu-overlap B2: resolved per-lane weight table geometry for both the normal remap path
    // and the fault/timeout GPU true fallback path.
    const void *   vx_use               = nullptr;
    uint32_t       channel_x            = 0u;
    uint32_t       stride_channel_x_use = 0u;
    uint32_t       stride_row_x_use     = 0u;
    const void *   vgate_use            = nullptr;
    uint32_t       gate_channel_x       = 0u;
    uint32_t       gate_channel_x_st    = 0u;
    uint32_t       gate_row_x_st        = 0u;
    uint32_t       bias_channel_up      = 0u;
    uint32_t       bias_channel_gate    = 0u;

    if (fb_mode) {
        // wip/moe-cpu-overlap B2 R2 (P0-1/P2-3): only lanes delegated to the CPU pool (cpu_ids
        // entry >= 0 on either side) are recomputed on GPU. Lanes with negative entries on both
        // sides were already computed by the primary launch: return without touching dst,
        // fusion.red_cnt or fusion.glu_q8_cnt. Lane resolution is shared with the unit tests via
        // moe_cpu_fallback_resolve_glu_lane() in moe-cpu-pool-plan.h.
        if (shared_expert) {
            return;   // shared lane was already computed by the primary launch
        }
        if (cpu_up_ids == nullptr || cold_base == nullptr) {
            return;
        }
        if constexpr (has_fusion) {
            if (use_gate && cold_gate_base == nullptr) {
                return;
            }
        }
        const int32_t enc_up = cpu_up_ids[channel_dst + token_idx * cpu_ids_stride];
        int32_t enc_gate        = -1;
        int32_t primary_up_id   = -1;
        int32_t primary_gate_id = -1;
        if constexpr (has_fusion) {
            if (use_gate) {
                if (cpu_gate_ids == nullptr) {
                    return;
                }
                enc_gate = cpu_gate_ids[channel_dst + token_idx * cpu_ids_stride];
                if (enc_up >= 0 && enc_gate < 0) {
                    // Gate was not masked to -1: read its primary remapped id (>= 0).
                    primary_gate_id = ((const int32_t *) fusion.gate_ids)[channel_dst + token_idx * fusion.gate_ids_stride];
                }
            }
        }
        // Phase 2d safety guard: on a partial L2 pool-backed table where slow-link CPU delegation
        // may carry raw non-L2 expert ids (POOL_BIT == 0), never index cold_base with a raw id.
        if ((cpu_fb_up_pool_only && enc_up >= 0 && (enc_up & MOE_CPU_ID_POOL_BIT) == 0) ||
            (cpu_fb_gate_pool_only && use_gate && enc_gate >= 0 && (enc_gate & MOE_CPU_ID_POOL_BIT) == 0)) {
            return;
        }
        if constexpr (has_fusion) {
            if (use_gate && enc_up < 0 && enc_gate >= 0) {
                // Up was not masked to -1: read its primary remapped id (>= 0).
                primary_up_id = ids[channel_dst + token_idx * ids_stride];
            }
        }
        moe_cpu_fallback_lane_in lin{};
        lin.enc_up             = enc_up;
        lin.enc_gate           = enc_gate;
        lin.use_gate           = false;
        if constexpr (has_fusion) {
            lin.use_gate = use_gate;
        }
        lin.primary_up_id      = primary_up_id;
        lin.primary_gate_id    = primary_gate_id;
        lin.has_cold_base      = (cold_base != nullptr);
        lin.has_cold_gate_base = (cold_gate_base != nullptr);
        lin.n_res_cold         = n_res_cold;
        lin.cold_gate_n_res    = cold_gate_n_res;
        const moe_cpu_fallback_lane_out lo = moe_cpu_fallback_resolve_glu_lane(lin);
        if (!lo.active) {
            return;
        }
        vx_use               = lo.up_cold ? cold_base : vx;
        channel_x            = lo.up_idx;
        stride_channel_x_use = lo.up_cold ? cold_channel_stride : stride_channel_x;
        stride_row_x_use     = (lo.up_cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
        bias_channel_up      = lo.up_bias_idx;
        if constexpr (has_fusion) {
            if (use_gate) {
                vgate_use         = lo.gate_cold ? cold_gate_base : vgate;
                gate_channel_x    = lo.gate_idx;
                gate_channel_x_st = lo.gate_cold ? cold_gate_channel_stride : stride_channel_x;
                gate_row_x_st     = (lo.gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
                bias_channel_gate = lo.gate_bias_idx;
            }
        }
    } else {
    // The shared-expert lane reads its own table at channel 0; its routing id is not in `ids`,
    // so the cache slot lookup and the UVA cold seam apply to the routed lanes only.
    const int32_t raw_id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (raw_id < 0) {
        // A negative id skips the slot: its dst rows are zero and no expert table is read.
        // When red_dst is armed, still participate in the red_cnt barrier so *cnt reaches
        // nchannels_dst and resets to 0; wait_acc_kernel recomputes red_dst after CPU rows.
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, 0.0f);
        }
        if constexpr (has_fusion) {
            if (warp_size == 32 && fusion.red_dst != nullptr && !shared_expert) {
                mul_mat_vec_q_moe_red_dst_step(fusion, dst_v, dst_type_eff, stride_channel_dst, nchannels_dst, row0, rows_valid);
            }
        }
        return;
    }
    int32_t raw_gate_id = raw_id;
    if constexpr (has_fusion) {
        if (use_gate && !shared_expert) {
            raw_gate_id = ((const int32_t *) fusion.gate_ids)[channel_dst + token_idx * fusion.gate_ids_stride];
        }
        if (use_gate && raw_gate_id < 0) {
            // Symmetric invariant to raw_id < 0: return before the glu_q8 publish/counter update; the
            // fused delivery graph never emits a negative gate id while glu_q8 is armed.
            if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
                dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, 0.0f);
            }
            return;
        }
    }
    // The cache serves the routed lane through a materialized slot-remapped id (or the raw id for an
    // identity table); the shared-expert lane reads its own table at channel 0.
    const uint32_t channel_x_raw = (uint32_t) raw_id;
    // Phase 1b/3 UVA cold read.  An id >= n_res_cold is not a VRAM slot but host expert `id - n_res_cold`,
    // read in place from the pinned host alias.  The host geometry (per-expert stride `cold_channel_stride`,
    // per-row stride `cold_row_stride`) is returned by `moe_cache_get_cold`: for an unsplit or contiguous
    // axis-1 slice the row stride matches the arena (`cold_row_stride == 0`), while a strided axis-0 slice
    // uses the host pitch.  The default (cold_base == nullptr, n_res_cold == 0) leaves the resident-only
    // 1a contract untouched.
    const bool     cold      = !shared_expert && cold_base != nullptr && channel_x_raw >= n_res_cold;
    vx_use                  = cold ? cold_base : vx;
    channel_x               = shared_expert ? 0u : (cold ? (channel_x_raw - n_res_cold) : channel_x_raw);
    stride_channel_x_use    = cold ? cold_channel_stride : stride_channel_x;
    stride_row_x_use        = (cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
    bias_channel_up         = channel_x;
    // The fused gate lane is a separate expert table with its own remapped id, slot count, and host
    // geometry, so resolve it independently of the up lane.
    const uint32_t gate_channel_x_raw = (uint32_t) raw_gate_id;
    const bool     gate_cold        = !shared_expert && cold_gate_base != nullptr && gate_channel_x_raw >= cold_gate_n_res;
    vgate_use         = gate_cold ? cold_gate_base : vgate;
    gate_channel_x    = shared_expert ? 0u : (gate_cold ? (gate_channel_x_raw - cold_gate_n_res) : gate_channel_x_raw);
    gate_channel_x_st = gate_cold ? cold_gate_channel_stride : stride_channel_x;
    gate_row_x_st     = (gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
    if constexpr (has_fusion) {
        bias_channel_gate = bias_channel_up;
    }
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = (shared_expert && fusion.shared_y != nullptr)
        ? ((const block_q8_1 *) fusion.shared_y) + token_idx*fusion.shared_stride_col_y
        : ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset      = channel_x*stride_channel_x_use + row0*stride_row_x_use;
    const int kbx_offset_gate = gate_channel_x*gate_channel_x_st + row0*gate_row_x_st;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // split (row, kblock) items across the 8 thread groups: the K-split loop
    // leaves most groups idle on short-K MoE GEMMs (down K=512 -> 2 K-blocks)
    //
    // Row-loop clamp: the last row-block may hold fewer than `c_rows_per_block` valid rows, but the loop
    // below used to read all of them (only the write was guarded).  The dead loads walk `rpb - rem` rows
    // past the expert's last row -- into the next expert, and off the end of the tensor for the last
    // expert of the last host tensor (a cold read sources the pinned master in place).  Clamping the item
    // count skips them and leaves the valid-row accumulation order unchanged.
    const int n_items    = rows_valid * blocks_per_row_x;
    const int n_groups = warp_size / (qi/vdr);
    const int kqs      = vdr * (threadIdx.x % (qi/vdr));
#if defined(RDNA2) || defined(RDNA4)
    // RDNA2/RDNA4: the item loop below costs a divide per (row, K-block) item and keeps one dot product in flight.
    // Walk the K-blocks with the rows of the block side by side instead.  A thread group g takes the items
    // it == g (mod n_groups), so in row i it takes the K-blocks kbx == g - i*blocks_per_row_x (mod n_groups), in
    // rising order: each row's partial sum is built from the same K-blocks in the same order as the item loop
    // builds it, so the result is bit-identical.  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    const bool rows_abreast = fusion.moe_rows_abreast;
#else
    constexpr bool rows_abreast = false;
#endif
    static_assert((n_groups & (n_groups - 1)) == 0, "the thread group count must be a power of two");
    if constexpr (has_fusion) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qk_s = QK8_0;
            constexpr int qi_s = QI8_0;
            constexpr int vdr_s = VDR_Q8_0_Q8_1_MMVQ;
            const int blocks_per_row_s = ncols_x / qk_s;
            const int n_groups_s = warp_size / (qi_s / vdr_s);
            const int kqs_s = vdr_s * (threadIdx.x % (qi_s / vdr_s));
            const uint32_t srow_s = fusion.shared_stride_row_x;
            for (int kbx = threadIdx.x / (qi_s / vdr_s); kbx < blocks_per_row_s; kbx += n_groups_s) {
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    if (i < rows_valid) {
                        tmp[i] += vec_dot_q8_0_q8_1(vx_use, &y[kbx], (row0 + i)*srow_s + kbx, kqs_s);
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q8_0_q8_1(vgate_use, &y[kbx], (row0 + i)*srow_s + kbx, kqs_s);
                        }
                    }
                }
            }
            goto moe_dot_done;
        }
    }
    auto dot_x = [&](const int kby, const int kbx_i) __attribute__((always_inline)) -> float {
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            if (vx_soa && vx_use == vx_ptr) {
                return ggml_cuda_vec_dot_iq4_xs_soa_q8_1(vx_use, &y[kby], kbx_i, kqs);
            }
        }
        return vec_dot_q_cuda(vx_use, &y[kby], kbx_i, kqs);
    };
    auto dot_g = [&](const int kby, const int kbx_i) __attribute__((always_inline)) -> float {
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            if (vgate_soa && vgate_use == fusion.gate) {
                return ggml_cuda_vec_dot_iq4_xs_soa_q8_1(vgate_use, &y[kby], kbx_i, kqs);
            }
        }
        return vec_dot_q_cuda(vgate_use, &y[kby], kbx_i, kqs);
    };
    if (rows_abreast && blocks_per_row_x % n_groups == 0) {
        // every row keeps the same K-blocks: one y block serves all rows
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += n_groups) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i < rows_valid) {
                    tmp[i] += dot_x(kby, kbx_offset + i*stride_row_x_use + kbx);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += dot_g(kby, kbx_offset_gate + i*gate_row_x_st + kbx);
                        }
                    }
                }
            }
        }
    } else if (rows_abreast && type != GGML_TYPE_IQ2_XS) {
        // the group's first K-block shifts from row to row; a row past the last valid one gets none
        // (IQ2_XS stays on the item loop here: its two items in flight are faster, k=2560 n=1 15.6 vs 16.5 us)
        const int g = threadIdx.x / (qi/vdr);
        int kb0[c_rows_per_block];
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            kb0[i] = i < rows_valid ? ((g - i*blocks_per_row_x) & (n_groups - 1)) : blocks_per_row_x;
        }
        for (int k0 = 0; k0 < blocks_per_row_x; k0 += n_groups) {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int kbx = kb0[i] + k0;
                if (kbx < blocks_per_row_x) {
                    const int kby = kbx * (qk/QK8_1);
                    tmp[i] += dot_x(kby, kbx_offset + i*stride_row_x_use + kbx);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += dot_g(kby, kbx_offset_gate + i*gate_row_x_st + kbx);
                        }
                    }
                }
            }
        }
    } else {
    // IQ2_XS is ALU/latency bound here: two items in flight per thread (-9 %); the other types lose from it
#pragma unroll type == GGML_TYPE_IQ2_XS ? 2 : 1
    for (int it = threadIdx.x / (qi/vdr); it < n_items; it += n_groups) {
        const int i   = it / blocks_per_row_x;
        const int kbx = it % blocks_per_row_x;
        const int kby = kbx * (qk/QK8_1);
        tmp[i] += dot_x(kby, kbx_offset + i*stride_row_x_use + kbx);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] += dot_g(kby, kbx_offset_gate + i*gate_row_x_st + kbx);
            }
        }
    }
    }

moe_dot_done:
    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // upstream ec3dac264: row 0's sum is consumed by lane 0 only, rows > 0 by their own lane
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = bias_channel_up*stride_channel_dst + row0 + threadIdx.x;
            const uint32_t bias_idx_gate = bias_channel_gate*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (fusion.x_scale_channel_dst) {
                if (dst_type_eff == GGML_TYPE_BF16) {
                    result = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(result));
                }
                result *= x_scale[channel_dst + token_idx * nchannels_dst];
            }
            if (x_bias) {
                result += ggml_cuda_load_f32(fusion.x_bias, fusion.x_bias_type, bias_idx);
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx_gate];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, result);
    }

    // MoE down + weighted reduction (fusion.red_dst, 1 token, no shared lane): each expert lane of a row block counts in; the
    // last one sums the block's rows over the experts as moe_weighted_reduction does (same order, same expression).
    // B2 fallback mode skips the red_cnt barrier here (non-delegated lanes returned early); the host
    // launches moe_cpu_pool_fallback_red_dst right after a fallback launch instead.
    if constexpr (has_fusion) {
        if (!fb_mode && warp_size == 32 && fusion.red_dst != nullptr && !shared_expert) {
            mul_mat_vec_q_moe_red_dst_step(fusion, dst_v, dst_type_eff, stride_channel_dst, nchannels_dst, row0, rows_valid);
        }
    }

    // GLU output -> Q8_1 for the down projection (fusion.glu_q8, 1 token, routed lanes): the 32 rows of a Q8_1 block come from
    // 32/rpb blocks, so each block adds its rows to the (slot, group) counter and the block that completes the group quantizes
    // it with one warp exactly as quantize_q8_1 does (same 32-lane reductions and rounding), then resets the counter.
    if constexpr (has_fusion) {
        if (warp_size == 32 && use_gate && (shared_expert ? fusion.shared_glu_q8 != nullptr : fusion.glu_q8 != nullptr)) {
            const int g = row0 / QK8_1;
            // the shared lane counts after the routed lanes (its channel_dst is 0, like the first routed lane's)
            const uint32_t lane = shared_expert ? gridDim.y - 1 : channel_dst;
            int * cnt = fusion.glu_q8_cnt + lane*(nrows_x/QK8_1) + g;
            __threadfence();
            int prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(cnt, rows_valid);
            }
            prev = ggml_cuda_shfl(prev, 0, 32);
            if (prev + rows_valid == QK8_1) {
                __threadfence();
                if (threadIdx.x < QK8_1) {
                    const int64_t qidx = int64_t(channel_dst)*stride_channel_dst + int64_t(g)*QK8_1 + threadIdx.x;
                    const float xi = ggml_cuda_load_f32(dst_v, dst_type_eff, qidx);
                    float amax = fabsf(xi);
                    amax = warp_reduce_max<QK8_1>(amax);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    // d * (sum of the quantized values), as quantize_q8_1 stores it since upstream 8fc037672 (#31247)
                    const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
                    block_q8_1 * ybase  = shared_expert ? fusion.shared_glu_q8 : fusion.glu_q8 + channel_dst*fusion.glu_q8_stride_channel;
                    const uint32_t ystr = shared_expert ? fusion.shared_glu_q8_stride : fusion.glu_q8_stride_channel;
                    block_q8_1 * y = ybase + g;
                    y->qs[threadIdx.x] = q;
                    if (threadIdx.x == 0) {
                        y->ds = make_half2(d, sum);
                        *cnt = 0;
                    }
                    // The row's padding blocks (its length padded to MATRIX_ROW_PADDING) are written as zeros, exactly as
                    // quantize_q8_1 writes them: the cache arena is reused across graphs, so a padded-row reader must not
                    // find stale blocks.  Only the block that completes the row's last group does it, and it owns the row.
                    if (g == (int) (nrows_x/QK8_1) - 1 && ystr > nrows_x/QK8_1) {
                        char * pad0 = (char *) (ybase + nrows_x/QK8_1);
                        char * pad1 = (char *) (ybase + ystr);
                        for (char * p = pad0 + threadIdx.x; p < pad1; p += QK8_1) {
                            *p = 0;
                        }
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale,
                         bias_channel_up, bias_channel_gate);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// 1-token MoE down + weighted reduction fold (and optional folded shared-expert down lane) inside a
// single workgroup: warps 0..nchannels_dst-1 compute the routed experts for the same c_rows_per_block
// rows and store into LDS s_down[e][r]; optional warp nchannels_dst computes the shared expert; after
// one __syncthreads() warp 0 reduces s_down directly to fusion.red_dst. Eliminates all global
// __threadfence() + atomicAdd(cnt, 1) barriers and the dead global write/read-back of dst.
template <ggml_type type, int c_rows_per_block>
__launch_bounds__(16*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_down_mwr(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t nchannels_dst, const bool vx_soa = false) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, ncols_x, nchannels_y, nrows_x,
                         stride_row_x, stride_channel_x, stride_channel_y, nchannels_dst);
        NO_DEVICE_CODE;
        return;
    }

    const int row0 = c_rows_per_block * (int) blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

    const uint32_t e = threadIdx.y;
    const bool shared_expert = fusion.shared_up != nullptr && e == nchannels_dst;
    const int rows_left  = (int) nrows_x - row0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;

    __shared__ float s_down[15][c_rows_per_block];

    ggml_cuda_pdl_sync();

    if (shared_expert) {
        const void * GGML_CUDA_RESTRICT vx = fusion.shared_up;
        const block_q8_1 * y = fusion.shared_y != nullptr
            ? ((const block_q8_1 *) fusion.shared_y)
            : ((const block_q8_1 *) vy_ptr);
        float tmp[c_rows_per_block] = {0.0f};
        if (fusion.shared_q8_0) {
            constexpr int qk_s = QK8_0;
            constexpr int qi_s = QI8_0;
            constexpr int vdr_s = VDR_Q8_0_Q8_1_MMVQ;
            const int blocks_per_row_s = ncols_x / qk_s;
            const int n_groups_s = warp_size / (qi_s / vdr_s);
            const int kqs_s = vdr_s * (threadIdx.x % (qi_s / vdr_s));
            const uint32_t srow_s = fusion.shared_stride_row_x;
            for (int kbx = threadIdx.x / (qi_s / vdr_s); kbx < blocks_per_row_s; kbx += n_groups_s) {
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    if (i < rows_valid) {
                        tmp[i] += vec_dot_q8_0_q8_1(vx, &y[kbx], (row0 + i)*srow_s + kbx, kqs_s);
                    }
                }
            }
        } else {
            const int blocks_per_row_x = ncols_x / qk;
            const int n_groups = warp_size / (qi/vdr);
            const int kqs      = vdr * (threadIdx.x % (qi/vdr));
            const int kbx_offset = row0 * stride_row_x;
            const int n_items = rows_valid * blocks_per_row_x;
            for (int it = threadIdx.x / (qi/vdr); it < n_items; it += n_groups) {
                const int i   = it / blocks_per_row_x;
                const int kbx = it % blocks_per_row_x;
                const int kby = kbx * (qk/QK8_1);
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        }
        if ((int) threadIdx.x < rows_valid) {
            ((float *) fusion.shared_dst)[row0 + threadIdx.x] = tmp[threadIdx.x];
        }
    } else if (e < nchannels_dst) {
        const int32_t raw_id = ids_ptr[e];
        if (raw_id < 0) {
            if ((int) threadIdx.x < rows_valid) {
                s_down[e][threadIdx.x] = 0.0f;
            }
        } else {
            const uint32_t channel_x = (uint32_t) raw_id;
            const uint32_t channel_y = fastmodulo(e, nchannels_y);
            const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y*stride_channel_y;
            const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;

            const int blocks_per_row_x = ncols_x / qk;
            const int n_groups = warp_size / (qi/vdr);
            const int kqs      = vdr * (threadIdx.x % (qi/vdr));
            static_assert((n_groups & (n_groups - 1)) == 0, "the thread group count must be a power of two");
#if defined(RDNA2) || defined(RDNA4)
            const bool rows_abreast = fusion.moe_rows_abreast;
#else
            constexpr bool rows_abreast = false;
#endif
            auto dot_d = [&](const int kby, const int kbx_i) __attribute__((always_inline)) -> float {
                if constexpr (type == GGML_TYPE_IQ4_XS) {
                    if (vx_soa) {
                        return ggml_cuda_vec_dot_iq4_xs_soa_q8_1(vx_ptr, &y[kby], kbx_i, kqs);
                    }
                }
                return vec_dot_q_cuda(vx_ptr, &y[kby], kbx_i, kqs);
            };
            float tmp[c_rows_per_block] = {0.0f};
            if (rows_abreast && blocks_per_row_x % n_groups == 0) {
                for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += n_groups) {
                    const int kby = kbx * (qk/QK8_1);
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        if (i < rows_valid) {
                            tmp[i] += dot_d(kby, kbx_offset + i*stride_row_x + kbx);
                        }
                    }
                }
            } else if (rows_abreast && type != GGML_TYPE_IQ2_XS) {
                const int grp = threadIdx.x / (qi/vdr);
                int kb0[c_rows_per_block];
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    kb0[i] = i < rows_valid ? ((grp - i*blocks_per_row_x) & (n_groups - 1)) : blocks_per_row_x;
                }
                for (int k0 = 0; k0 < blocks_per_row_x; k0 += n_groups) {
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        const int kbx = kb0[i] + k0;
                        if (kbx < blocks_per_row_x) {
                            const int kby = kbx * (qk/QK8_1);
                            tmp[i] += dot_d(kby, kbx_offset + i*stride_row_x + kbx);
                        }
                    }
                }
            } else {
                const int n_items = rows_valid * blocks_per_row_x;
#pragma unroll type == GGML_TYPE_IQ2_XS ? 2 : 1
                for (int it = threadIdx.x / (qi/vdr); it < n_items; it += n_groups) {
                    const int i   = it / blocks_per_row_x;
                    const int kbx = it % blocks_per_row_x;
                    const int kby = kbx * (qk/QK8_1);
                    tmp[i] += dot_d(kby, kbx_offset + i*stride_row_x + kbx);
                }
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
            }
            if ((int) threadIdx.x < rows_valid) {
                s_down[e][threadIdx.x] = tmp[threadIdx.x];
            }
        }
    }

    ggml_cuda_pdl_lc();
    __syncthreads();

    if (e == 0 && (int) threadIdx.x < rows_valid) {
        const int   r  = row0 + (int) threadIdx.x;
        const float s0 = fusion.red_scale != nullptr ? fusion.red_scale[0] : 1.0f;
        const float * ws_e = fusion.red_wscale;
        const bool    ws_by_id = fusion.red_wscale_per_expert;
        auto wscale_at = [&](int ex) -> float {
            if (ws_e == nullptr) return 1.0f;
            if (!ws_by_id) return ws_e[0];
            const int32_t id = fusion.red_ids[ex*fusion.red_ids_stride];
            return id >= 0 ? ws_e[id] : 1.0f;
        };
        if (!fusion.red_contract) {
#pragma clang fp contract(off)
            float sum = ((s_down[0][threadIdx.x] * wscale_at(0)) * s0) * fusion.red_w[0];
            for (int ex = 1; ex < (int) nchannels_dst; ++ex) {
                const float s = fusion.red_scale != nullptr ? fusion.red_scale[ex] : 1.0f;
                sum += ((s_down[ex][threadIdx.x] * wscale_at(ex)) * s) * fusion.red_w[ex];
            }
            fusion.red_dst[r] = sum;
        } else {
            float sum = ((s_down[0][threadIdx.x] * wscale_at(0)) * s0) * fusion.red_w[0];
            for (int ex = 1; ex < (int) nchannels_dst; ++ex) {
                const float s = fusion.red_scale != nullptr ? fusion.red_scale[ex] : 1.0f;
                sum += ((s_down[ex][threadIdx.x] * wscale_at(ex)) * s) * fusion.red_w[ex];
            }
            fusion.red_dst[r] = sum;
        }
    }
}

#if defined(GGML_USE_HIP)
// R199: 64-column register-resident lane-dot primitives for MoE decode (Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS).
// Each lane owns 64 consecutive columns (two 32-column Q8_1 blocks), keeps the activations in registers
// across rows, and unpacks block scales once per 32-column block.
static constexpr int GGML_CUDA_MOE_LANE_COLS = 64;

template <ggml_type type>
static constexpr bool ggml_cuda_moe_lane_supported() {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

static_assert(sizeof(block_q8_1)   == 36,  "lane-dot block_q8_1 size");
static_assert(sizeof(block_q8_0)   == 34,  "lane-dot block_q8_0 size");
static_assert(sizeof(block_q4_K)   == 144, "lane-dot block_q4_K size");
static_assert(sizeof(block_q5_K)   == 176, "lane-dot block_q5_K size");
static_assert(sizeof(block_q6_K)   == 210, "lane-dot block_q6_K size");
static_assert(sizeof(block_iq4_xs) == 136, "lane-dot block_iq4_xs size");

struct ggml_cuda_moe_lane_y {
    int   q[2][8];  // quantized values of the two 32-col blocks
    int   s[2][2];  // sums of 16 values each (for Q6_K offset terms)
    float ds[2];    // d * sum(qs) from block_q8_1.ds.y (for Q4_K/Q5_K offset terms)
    float d[2];
};

template <ggml_type type>
static __device__ __forceinline__ void ggml_cuda_moe_lane_blocks(const int g, int & a, int & b) {
    if constexpr (type == GGML_TYPE_Q6_K) {  // low and high nibbles are 64 columns apart
        a = (g >> 1) * 4 + (g & 1);
        b = a + 2;
    } else {
        a = 2 * g;
        b = a + 1;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void ggml_cuda_moe_lane_load_y(ggml_cuda_moe_lane_y & r, const block_q8_1 * y, const int g) {
    int k[2];
    ggml_cuda_moe_lane_blocks<type>(g, k[0], k[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b[9];
        __builtin_memcpy(b, y + k[i], sizeof(b));
        const half2 ds = __builtin_bit_cast(half2, b[0]);
        r.d[i] = __half2float(__low2half(ds));
        if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
            r.ds[i] = __half2float(__high2half(ds));
        } else if constexpr (type == GGML_TYPE_Q6_K) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int s = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = ggml_cuda_dp4a(b[1 + 4 * h + j], 0x01010101, s);
                }
                r.s[i][h] = s;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r.q[i][j] = b[1 + j];
        }
    }
}

template <ggml_type type> struct ggml_cuda_moe_lane_w;

template <>
struct ggml_cuda_moe_lane_w<GGML_TYPE_Q8_0> {
    int     q[2][8];
    int16_t d[2];

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q8_0 * b = (const block_q8_0 *) row + 2 * g;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            __builtin_memcpy(&d[i], &b[i].d, sizeof(int16_t));
            __builtin_memcpy(q[i], b[i].qs, sizeof(q[i]));
        }
    }
    __device__ __forceinline__ float dot(const ggml_cuda_moe_lane_y & y) const {
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s = ggml_cuda_dp4a(q[i][j], y.q[i][j], s);
            }
            r += (float) s * (__half2float(__builtin_bit_cast(half, d[i])) * y.d[i]);
        }
        return r;
    }
};

// Q4_K and Q5_K share the 16-byte header {d, dmin, scales[12]}
struct ggml_cuda_moe_lane_kq_head {
    uint32_t u[4];

    __device__ __forceinline__ float combine(const int j, const int a, const int b, const ggml_cuda_moe_lane_y & y) const {
        const half2 dm = __builtin_bit_cast(half2, u[0]);
        const int      sh = (j & 1) * 16;
        const uint32_t s = u[1] >> sh, m = u[2] >> sh, e = u[3] >> sh;
        const bool     up = j >= 2;
        const uint32_t sa = up ? ( e        & 15) | ((s >>  2) & 48) :  s       & 63;
        const uint32_t sb = up ? ((e >>  8) & 15) | ((s >> 10) & 48) : (s >> 8) & 63;
        const uint32_t ma = up ? ((e >>  4) & 15) | ((m >>  2) & 48) :  m       & 63;
        const uint32_t mb = up ? ((e >> 12) & 15) | ((m >> 10) & 48) : (m >> 8) & 63;
        const float    f = (float) ((int) sa * a) * y.d[0] + (float) ((int) sb * b) * y.d[1];
        const float    o = (float) (int) ma * y.ds[0] + (float) (int) mb * y.ds[1];
        return __half2float(__low2half(dm)) * f - __half2float(__high2half(dm)) * o;
    }
};

template <>
struct ggml_cuda_moe_lane_w<GGML_TYPE_Q4_K> {
    uint32_t                    q[8];
    ggml_cuda_moe_lane_kq_head  h;
    int                         j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q4_K * b = (const block_q4_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(h.u, b, sizeof(h.u));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_moe_lane_y & y) const {
        int a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a = ggml_cuda_dp4a(q[i]        & 0x0F0F0F0F, y.q[0][i], a);
            b = ggml_cuda_dp4a((q[i] >> 4) & 0x0F0F0F0F, y.q[1][i], b);
        }
        return h.combine(j, a, b, y);
    }
};

template <>
struct ggml_cuda_moe_lane_w<GGML_TYPE_Q5_K> {
    uint32_t                    q[8];
    uint32_t                    t[8];
    ggml_cuda_moe_lane_kq_head  h;
    int                         j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q5_K * b = (const block_q5_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(h.u, b, sizeof(h.u));
        __builtin_memcpy(t, b->qh, sizeof(t));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_moe_lane_y & y) const {
        int a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = t[i] >> (2 * j);
            a = ggml_cuda_dp4a((q[i]        & 0x0F0F0F0F) | ((v << 4) & 0x10101010), y.q[0][i], a);
            b = ggml_cuda_dp4a(((q[i] >> 4) & 0x0F0F0F0F) | ((v << 3) & 0x10101010), y.q[1][i], b);
        }
        return h.combine(j, a, b, y);
    }
};

template <>
struct ggml_cuda_moe_lane_w<GGML_TYPE_Q6_K> {
    uint32_t q[8];
    uint32_t t[8];
    uint32_t sc[2];
    int16_t  d;
    int      j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_q6_K * b = (const block_q6_K *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(q, b->ql + 32 * j, sizeof(q));
        __builtin_memcpy(t, b->qh + 32 * (j / 2), sizeof(t));
        __builtin_memcpy(sc, b->scales + 8 * (j / 2), sizeof(sc));
        __builtin_memcpy(&d, &b->d, sizeof(d));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_moe_lane_y & y) const {
        const int sh = 2 * (j % 2);
        int s[2][2] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = t[i] >> sh;
            s[0][i / 4] = ggml_cuda_dp4a((q[i]        & 0x0F0F0F0F) | ((v << 4) & 0x30303030), y.q[0][i], s[0][i / 4]);
            s[1][i / 4] = ggml_cuda_dp4a(((q[i] >> 4) & 0x0F0F0F0F) | ( v       & 0x30303030), y.q[1][i], s[1][i / 4]);
        }
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t c = sc[i] >> (16 * (j % 2));
            r += (float) ((int) (int8_t) c * (s[i][0] - 32 * y.s[i][0]) +
                          (int) (int8_t) (c >> 8) * (s[i][1] - 32 * y.s[i][1])) * y.d[i];
        }
        return __half2float(__builtin_bit_cast(half, d)) * r;
    }
};

template <>
struct ggml_cuda_moe_lane_w<GGML_TYPE_IQ4_XS> {
    uint32_t q[2][4];
    uint32_t head[2];
    int      j;

    __device__ __forceinline__ void load(const char * row, const int g) {
        const block_iq4_xs * b = (const block_iq4_xs *) row + g / 4;
        j = g % 4;
        __builtin_memcpy(head, b, sizeof(head));
        __builtin_memcpy(q, b->qs + 32 * j, sizeof(q));
    }
    __device__ __forceinline__ void load_soa(const char * row, const int g) {
        const char * strip = row + (size_t) (g >> 5) * GGML_CUDA_IQ4_XS_SOA_BYTES;
        const int    l     = g & 31;
        j = l & 3;
        const uint4 lo = *((const uint4 *) (strip + l * 16));
        const uint4 hi = *((const uint4 *) (strip + 512 + l * 16));
        const uint2 hd = *((const uint2 *) (strip + 1024 + (l >> 2) * 8));
        q[0][0] = lo.x; q[0][1] = lo.y; q[0][2] = lo.z; q[0][3] = lo.w;
        q[1][0] = hi.x; q[1][1] = hi.y; q[1][2] = hi.z; q[1][3] = hi.w;
        head[0] = hd.x; head[1] = hd.y;
    }
    // four 4-bit indices -> kvalues_iq4nl via three v_perm_b32 instructions (gfx103x & gfx120x)
    static __device__ __forceinline__ int map_lo(const uint32_t q) {
        const uint32_t k  = q & 0x07070707u;
        const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, k);
        const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, k);
        return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
    }
    static __device__ __forceinline__ int map_hi(const uint32_t q) {
        const uint32_t k  = (q >> 4) & 0x07070707u;
        const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, k);
        const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, k);
        return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x80808080u) >> 5));
    }
    __device__ __forceinline__ float dot(const ggml_cuda_moe_lane_y & y) const {
        float r = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int s = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s = ggml_cuda_dp4a(map_lo(q[i][k]), y.q[i][k],     s);
                s = ggml_cuda_dp4a(map_hi(q[i][k]), y.q[i][4 + k], s);
            }
            const int b  = 2 * j + i;
            const int ls = (((head[1] >> (4 * b)) & 15) | (((head[0] >> (16 + 2 * b)) & 3) << 4)) - 32;
            r += (float) (ls * s) * y.d[i];
        }
        return __half2float(__low2half(__builtin_bit_cast(half2, head[0]))) * r;
    }
};

// 1-token NWARPS-warp x (32/NWARPS)-row (32 rows/block = 1 full Q8_1 group) lane-dot MoE gate+up+GLU -> Q8_1 kernel.
// Activations are loaded once per warp into registers and reused across all rows.
template <ggml_type type, int NWARPS = 8, bool PINGPONG = false, bool SOA = false>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void mul_mat_vec_q_moe_glu_lds_lane(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint32_t nchannels_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride,
        const void * cold_gate_base, const uint32_t cold_gate_n_res,
        const uint32_t cold_gate_channel_stride, const uint32_t cold_gate_row_stride) {
    static_assert(NWARPS == 4 || NWARPS == 8, "mul_mat_vec_q_moe_glu_lds_lane requires NWARPS 4 or 8");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32 || !ggml_cuda_moe_lane_supported<type>()) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                         stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst,
                         cold_base, n_res_cold, cold_channel_stride, cold_row_stride,
                         cold_gate_base, cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride);
        NO_DEVICE_CODE;
        return;
    }

    constexpr int MOE_LANE_GLU_WARPS = NWARPS;
    constexpr int MOE_LANE_GLU_ROWS  = 32 / NWARPS;
    constexpr int MOE_LANE_GLU_LOAD  = 2;
    constexpr int RPB_B              = MOE_LANE_GLU_WARPS * MOE_LANE_GLU_ROWS; // 32

    const int block_row0 = RPB_B * (int) blockIdx.x;
    if (block_row0 >= (int) nrows_x) {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    const int wid  = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int row0 = block_row0 + MOE_LANE_GLU_ROWS * wid;

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    float      * GGML_CUDA_RESTRICT dst   = shared_expert ? (float *) fusion.shared_dst  : dst_ptr;

    ggml_cuda_pdl_sync();

    const int32_t raw_id      = shared_expert ? 0 : ids_ptr[channel_dst];
    const int32_t raw_gate_id = shared_expert ? 0 : (fusion.gate_ids != nullptr ? ((const int32_t *) fusion.gate_ids)[channel_dst] : raw_id);
    if (raw_id < 0 || raw_gate_id < 0) {
        if (lane < MOE_LANE_GLU_ROWS && (uint32_t) (row0 + lane) < nrows_x) {
            dst[channel_dst * stride_channel_dst + row0 + lane] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = shared_expert ? 0u : (uint32_t) raw_id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = (shared_expert && fusion.shared_y != nullptr)
        ? ((const block_q8_1 *) fusion.shared_y)
        : ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y;

    __shared__ float s_glu[RPB_B];

    auto apply_glu = [&](const int row, float result, float gate_value) -> float {
        const uint32_t bias_idx = channel_x * stride_channel_dst + (uint32_t) row;
        if (fusion.x_scale_channel_dst && fusion.x_scale) {
            result *= ((const float *) fusion.x_scale)[channel_dst];
        }
        if (fusion.x_bias)    { result     += ((const float *) fusion.x_bias)[bias_idx]; }
        if (fusion.gate_bias) { gate_value += ((const float *) fusion.gate_bias)[bias_idx]; }
        switch (fusion.glu_op) {
            case GGML_GLU_OP_SWIGLU:
                result *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                result *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                break;
            default:
                result = result * gate_value;
                break;
        }
        return result;
    };

    auto run_glu_rows = [&](auto wt_tag) {
        constexpr ggml_type WType = decltype(wt_tag)::value;
        size_t up_row_bytes;
        size_t gate_row_bytes;
        const char * up_base;
        const char * gate_base;
        if (shared_expert) {
            const size_t shared_rb = (WType == GGML_TYPE_Q8_0 && fusion.shared_q8_0)
                ? (size_t) fusion.shared_stride_row_x * sizeof(block_q8_0)
                : (size_t) stride_row_x * (size_t) ggml_cuda_type_traits<WType>::bs;
            up_row_bytes   = shared_rb;
            gate_row_bytes = shared_rb;
            up_base        = (const char *) vx;
            gate_base      = (const char *) vgate;
        } else {
            const size_t bs = (size_t) ggml_cuda_type_traits<WType>::bs;
            const uint32_t up_raw    = (uint32_t) raw_id;
            const bool     up_cold   = cold_base != nullptr && up_raw >= n_res_cold;
            const uint32_t up_ch     = up_cold ? (up_raw - n_res_cold) : up_raw;
            const uint32_t up_ch_st  = up_cold ? cold_channel_stride : stride_channel_x;
            const uint32_t up_row_st = (up_cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
            up_row_bytes = (size_t) up_row_st * bs;
            up_base      = (const char *) (up_cold ? cold_base : vx) + (size_t) up_ch * (size_t) up_ch_st * bs;

            const uint32_t gate_raw    = (uint32_t) raw_gate_id;
            const bool     gate_cold   = cold_gate_base != nullptr && gate_raw >= cold_gate_n_res;
            const uint32_t gate_ch     = gate_cold ? (gate_raw - cold_gate_n_res) : gate_raw;
            const uint32_t gate_ch_st  = gate_cold ? cold_gate_channel_stride : stride_channel_x;
            const uint32_t gate_row_st = (gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
            gate_row_bytes = (size_t) gate_row_st * bs;
            gate_base      = (const char *) (gate_cold ? cold_gate_base : vgate) + (size_t) gate_ch * (size_t) gate_ch_st * bs;
        }

        ggml_cuda_moe_lane_y yl;
        ggml_cuda_moe_lane_load_y<WType>(yl, y, lane);
        const bool up_soa_live   = SOA && (WType == GGML_TYPE_IQ4_XS) && !shared_expert && (cold_base == nullptr || (uint32_t) raw_id < n_res_cold);
        const bool gate_soa_live = SOA && (WType == GGML_TYPE_IQ4_XS) && !shared_expert && (cold_gate_base == nullptr || (uint32_t) raw_gate_id < cold_gate_n_res);
        auto load_u = [&](ggml_cuda_moe_lane_w<WType> & dst_w, const char * ptr) __attribute__((always_inline)) {
            if constexpr (SOA && WType == GGML_TYPE_IQ4_XS) {
                if (up_soa_live) { dst_w.load_soa(ptr, lane); return; }
            }
            dst_w.load(ptr, lane);
        };
        auto load_g = [&](ggml_cuda_moe_lane_w<WType> & dst_w, const char * ptr) __attribute__((always_inline)) {
            if constexpr (SOA && WType == GGML_TYPE_IQ4_XS) {
                if (gate_soa_live) { dst_w.load_soa(ptr, lane); return; }
            }
            dst_w.load(ptr, lane);
        };

        if constexpr (PINGPONG) {
            ggml_cuda_moe_lane_w<WType> wu, wg;
            if (row0 < (int) nrows_x) {
                load_u(wu, up_base + (size_t) row0 * up_row_bytes);
            }
#pragma unroll 1
            for (int r = 0; r < MOE_LANE_GLU_ROWS; ++r) {
                const int row = row0 + r;
                if (row >= (int) nrows_x) {
                    break;
                }
                load_g(wg, gate_base + (size_t) row * gate_row_bytes);
                float result = warp_reduce_sum<warp_size, true>(wu.dot(yl));
                if (r + 1 < MOE_LANE_GLU_ROWS && row + 1 < (int) nrows_x) {
                    load_u(wu, up_base + (size_t) (row + 1) * up_row_bytes);
                }
                float gate_value = warp_reduce_sum<warp_size, true>(wg.dot(yl));
                if (lane == 0) {
                    s_glu[MOE_LANE_GLU_ROWS * wid + r] = apply_glu(row, result, gate_value);
                }
            }
        } else {
#pragma unroll 1
            for (int r0 = 0; r0 < MOE_LANE_GLU_ROWS; r0 += MOE_LANE_GLU_LOAD) {
                ggml_cuda_moe_lane_w<WType> u[MOE_LANE_GLU_LOAD];
                ggml_cuda_moe_lane_w<WType> g[MOE_LANE_GLU_LOAD];
#pragma unroll
                for (int r = 0; r < MOE_LANE_GLU_LOAD; ++r) {
                    const int row = row0 + r0 + r;
                    if (row < (int) nrows_x) {
                        load_u(u[r], up_base   + (size_t) row * up_row_bytes);
                        load_g(g[r], gate_base + (size_t) row * gate_row_bytes);
                    }
                }
#pragma unroll
                for (int r = 0; r < MOE_LANE_GLU_LOAD; ++r) {
                    const int row = row0 + r0 + r;
                    if (row < (int) nrows_x) {
                        float result     = warp_reduce_sum<warp_size, true>(u[r].dot(yl));
                        float gate_value = warp_reduce_sum<warp_size, true>(g[r].dot(yl));
                        if (lane == 0) {
                            s_glu[MOE_LANE_GLU_ROWS * wid + r0 + r] = apply_glu(row, result, gate_value);
                        }
                    }
                }
            }
        }
    };

    if (shared_expert && fusion.shared_q8_0) {
        run_glu_rows(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else {
        run_glu_rows(std::integral_constant<ggml_type, type>{});
    }

    ggml_cuda_pdl_lc();
    __syncthreads();

    if (wid != 0) {
        return;
    }

    const float xi = s_glu[lane];
    dst[channel_dst * stride_channel_dst + block_row0 + lane] = xi;
    const bool do_q8 = shared_expert ? (fusion.shared_glu_q8 != nullptr) : (fusion.glu_q8 != nullptr);
    if (do_q8) {
        const int g = block_row0 / QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d   = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
        const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
        block_q8_1 * ybase  = shared_expert ? fusion.shared_glu_q8 : fusion.glu_q8 + channel_dst * fusion.glu_q8_stride_channel;
        const uint32_t ystr = shared_expert ? fusion.shared_glu_q8_stride : fusion.glu_q8_stride_channel;
        block_q8_1 * yq = ybase + g;
        yq->qs[lane] = q;
        if (lane == 0) {
            yq->ds = make_half2(d, sum);
        }
        if (g == (int) (nrows_x / QK8_1) - 1 && ystr > nrows_x / QK8_1) {
            char * pad0 = (char *) (ybase + nrows_x / QK8_1);
            char * pad1 = (char *) (ybase + ystr);
            for (char * p = pad0 + lane; p < pad1; p += QK8_1) {
                *p = 0;
            }
        }
    }
}

// 1-token lane-dot MoE down + weighted reduction fold (and optional folded shared-expert down lane).
// LR lanes own one 64*LR-column row so each warp computes NR = 32/LR rows in parallel, times RPL passes
// reusing the register-resident activation y.
template <ggml_type type, int LR, int RPL>
__launch_bounds__(16 * 32, 1)
static __global__ void mul_mat_vec_q_moe_down_mwr_lane(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t nchannels_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32 || !ggml_cuda_moe_lane_supported<type>()) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, ncols_x, nchannels_y, nrows_x,
                         stride_row_x, stride_channel_x, stride_channel_y, nchannels_dst,
                         cold_base, n_res_cold, cold_channel_stride, cold_row_stride);
        NO_DEVICE_CODE;
        return;
    }

    constexpr int NR     = warp_size / LR;
    constexpr int ROWS_B = NR * RPL;
    static_assert(ROWS_B <= 32, "mul_mat_vec_q_moe_down_mwr_lane requires ROWS_B <= 32");

    const int block_row0 = ROWS_B * (int) blockIdx.x;
    if (block_row0 >= (int) nrows_x) {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    const int rows_left  = (int) nrows_x - block_row0;
    const int rows_valid = rows_left < ROWS_B ? rows_left : ROWS_B;

    const uint32_t e    = threadIdx.y;
    const int      lane = (int) threadIdx.x;
    const int      g    = lane % LR;
    const int      r    = lane / LR;
    const bool shared_expert = fusion.shared_up != nullptr && e == nchannels_dst;

    __shared__ float s_down[15][ROWS_B];

    ggml_cuda_pdl_sync();

    if (shared_expert) {
        const block_q8_1 * y_ptr = fusion.shared_y != nullptr
            ? ((const block_q8_1 *) fusion.shared_y)
            : ((const block_q8_1 *) vy_ptr);
        auto run_shared = [&](auto wt_tag) {
            constexpr ggml_type WType = decltype(wt_tag)::value;
            const size_t row_bytes = (WType == GGML_TYPE_Q8_0 && fusion.shared_q8_0)
                ? (size_t) fusion.shared_stride_row_x * sizeof(block_q8_0)
                : (size_t) stride_row_x * (size_t) ggml_cuda_type_traits<WType>::bs;
            const char * base = (const char *) fusion.shared_up;
            ggml_cuda_moe_lane_y y;
            ggml_cuda_moe_lane_load_y<WType>(y, y_ptr, g);
            if constexpr (RPL == 1) {
                ggml_cuda_moe_lane_w<WType> k;
                const int row = block_row0 + r;
                if (row < (int) nrows_x) {
                    k.load(base + (size_t) row * row_bytes, g);
                }
                const float v = warp_reduce_sum<LR, true>(row < (int) nrows_x ? k.dot(y) : 0.0f);
                if (g == 0 && row < (int) nrows_x) {
                    ((float *) fusion.shared_dst)[row] = v;
                }
            } else {
                ggml_cuda_moe_lane_w<WType> k0, k1;
                if (block_row0 + r < (int) nrows_x) {
                    k0.load(base + (size_t) (block_row0 + r) * row_bytes, g);
                }
#pragma unroll
                for (int rs = 0; rs < RPL; ++rs) {
                    const int row     = block_row0 + rs * NR + r;
                    const int row_nxt = row + NR;
                    ggml_cuda_moe_lane_w<WType> & cur = (rs & 1) == 0 ? k0 : k1;
                    ggml_cuda_moe_lane_w<WType> & nxt = (rs & 1) == 0 ? k1 : k0;
                    if (rs + 1 < RPL && row_nxt < (int) nrows_x) {
                        nxt.load(base + (size_t) row_nxt * row_bytes, g);
                    }
                    const float v = warp_reduce_sum<LR, true>(row < (int) nrows_x ? cur.dot(y) : 0.0f);
                    if (g == 0 && row < (int) nrows_x) {
                        ((float *) fusion.shared_dst)[row] = v;
                    }
                }
            }
        };
        if (fusion.shared_q8_0) {
            run_shared(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        } else {
            run_shared(std::integral_constant<ggml_type, type>{});
        }
    } else if (e < nchannels_dst) {
        const int32_t raw_id = ids_ptr[e];
        if (raw_id < 0) {
            if (g == 0) {
#pragma unroll
                for (int rs = 0; rs < RPL; ++rs) {
                    if (rs * NR + r < rows_valid) {
                        s_down[e][rs * NR + r] = 0.0f;
                    }
                }
            }
        } else {
            const uint32_t ch_raw    = (uint32_t) raw_id;
            const bool     is_cold   = (cold_base != nullptr) && (ch_raw >= n_res_cold);
            const uint32_t ch_idx    = is_cold ? (ch_raw - n_res_cold) : ch_raw;
            const uint32_t ch_stride = is_cold ? cold_channel_stride : stride_channel_x;
            const uint32_t r_stride  = (is_cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
            const uint32_t channel_y = fastmodulo(e, nchannels_y);
            const block_q8_1 * y_ptr = ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y;
            const size_t bs          = (size_t) ggml_cuda_type_traits<type>::bs;
            const size_t row_bytes   = (size_t) r_stride * bs;
            const char * base        = (const char *) (is_cold ? cold_base : vx_ptr) + (size_t) ch_idx * (size_t) ch_stride * bs;

            ggml_cuda_moe_lane_y y;
            ggml_cuda_moe_lane_load_y<type>(y, y_ptr, g);
            if constexpr (RPL == 1) {
                ggml_cuda_moe_lane_w<type> k;
                const int row = block_row0 + r;
                if (row < (int) nrows_x) {
                    k.load(base + (size_t) row * row_bytes, g);
                }
                const float v = warp_reduce_sum<LR, true>(row < (int) nrows_x ? k.dot(y) : 0.0f);
                if (g == 0 && row < (int) nrows_x) {
                    s_down[e][r] = v;
                }
            } else {
                ggml_cuda_moe_lane_w<type> k0, k1;
                if (block_row0 + r < (int) nrows_x) {
                    k0.load(base + (size_t) (block_row0 + r) * row_bytes, g);
                }
#pragma unroll
                for (int rs = 0; rs < RPL; ++rs) {
                    const int row     = block_row0 + rs * NR + r;
                    const int row_nxt = row + NR;
                    ggml_cuda_moe_lane_w<type> & cur = (rs & 1) == 0 ? k0 : k1;
                    ggml_cuda_moe_lane_w<type> & nxt = (rs & 1) == 0 ? k1 : k0;
                    if (rs + 1 < RPL && row_nxt < (int) nrows_x) {
                        nxt.load(base + (size_t) row_nxt * row_bytes, g);
                    }
                    const float v = warp_reduce_sum<LR, true>(row < (int) nrows_x ? cur.dot(y) : 0.0f);
                    if (g == 0 && row < (int) nrows_x) {
                        s_down[e][rs * NR + r] = v;
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();
    __syncthreads();

    if (e == 0 && lane < rows_valid) {
        const int   row = block_row0 + lane;
        const float s0  = fusion.red_scale != nullptr ? fusion.red_scale[0] : 1.0f;
        const float * ws_e = fusion.red_wscale;
        const bool    ws_by_id = fusion.red_wscale_per_expert;
        auto wscale_at = [&](int ex) -> float {
            if (ws_e == nullptr) return 1.0f;
            if (!ws_by_id) return ws_e[0];
            const int32_t id = fusion.red_ids[ex * fusion.red_ids_stride];
            return id >= 0 ? ws_e[id] : 1.0f;
        };
        if (!fusion.red_contract) {
#pragma clang fp contract(off)
            float sum = ((s_down[0][lane] * wscale_at(0)) * s0) * fusion.red_w[0];
            for (int ex = 1; ex < (int) nchannels_dst; ++ex) {
                const float s = fusion.red_scale != nullptr ? fusion.red_scale[ex] : 1.0f;
                sum += ((s_down[ex][lane] * wscale_at(ex)) * s) * fusion.red_w[ex];
            }
            fusion.red_dst[row] = sum;
        } else {
            float sum = ((s_down[0][lane] * wscale_at(0)) * s0) * fusion.red_w[0];
            for (int ex = 1; ex < (int) nchannels_dst; ++ex) {
                const float s = fusion.red_scale != nullptr ? fusion.red_scale[ex] : 1.0f;
                sum += ((s_down[ex][lane] * wscale_at(ex)) * s) * fusion.red_w[ex];
            }
            fusion.red_dst[row] = sum;
        }
    }
}

// 1-token 64-column register-resident lane-dot dense GEMV for RDNA2/RDNA4
// (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS). Zero LDS, zero __syncthreads(), 2-slot ping-pong for RPB >= 2.
template <ggml_type type, int RPB, bool K_EXACT_2048>
static __device__ __forceinline__ void mul_mat_vec_q_dense_lane_body(
        const char * base, const block_q8_1 * y_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const size_t row_bytes,
        const int row0, const float * x_bias) {
    if (row0 >= (int) nrows_x) {
        return;
    }
    const int lane = (int) threadIdx.x;

    if constexpr (K_EXACT_2048) {
        ggml_cuda_moe_lane_y yl;
        ggml_cuda_moe_lane_load_y<type>(yl, y_ptr, lane);
        if constexpr (RPB == 1) {
            ggml_cuda_moe_lane_w<type> k;
            k.load(base + (size_t) row0 * row_bytes, lane);
            const float v = warp_reduce_sum<32, true>(k.dot(yl));
            if (lane == 0) {
                dst_ptr[row0] = x_bias != nullptr ? (v + x_bias[row0]) : v;
            }
        } else {
            ggml_cuda_moe_lane_w<type> k0, k1;
            k0.load(base + (size_t) row0 * row_bytes, lane);
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const int row     = row0 + r;
                const int row_nxt = row + 1;
                ggml_cuda_moe_lane_w<type> & cur = (r & 1) == 0 ? k0 : k1;
                ggml_cuda_moe_lane_w<type> & nxt = (r & 1) == 0 ? k1 : k0;
                if (r + 1 < RPB && row_nxt < (int) nrows_x) {
                    nxt.load(base + (size_t) row_nxt * row_bytes, lane);
                }
                if (row < (int) nrows_x) {
                    const float v = warp_reduce_sum<32, true>(cur.dot(yl));
                    if (lane == 0) {
                        dst_ptr[row] = x_bias != nullptr ? (v + x_bias[row]) : v;
                    }
                }
            }
        }
    } else {
        float acc[RPB] = {};
        const int ng = (int) (ncols_x / GGML_CUDA_MOE_LANE_COLS);
#pragma unroll 1
        for (int g0 = 0; g0 < ng; g0 += 32) {
            const int g = g0 + lane;
            if (g < ng) {
                ggml_cuda_moe_lane_y yl;
                ggml_cuda_moe_lane_load_y<type>(yl, y_ptr, g);
                if constexpr (RPB == 1) {
                    ggml_cuda_moe_lane_w<type> k;
                    k.load(base + (size_t) row0 * row_bytes, g);
                    acc[0] += k.dot(yl);
                } else {
                    ggml_cuda_moe_lane_w<type> k0, k1;
                    k0.load(base + (size_t) row0 * row_bytes, g);
#pragma unroll
                    for (int r = 0; r < RPB; ++r) {
                        const int row     = row0 + r;
                        const int row_nxt = row + 1;
                        ggml_cuda_moe_lane_w<type> & cur = (r & 1) == 0 ? k0 : k1;
                        ggml_cuda_moe_lane_w<type> & nxt = (r & 1) == 0 ? k1 : k0;
                        if (r + 1 < RPB && row_nxt < (int) nrows_x) {
                            nxt.load(base + (size_t) row_nxt * row_bytes, g);
                        }
                        if (row < (int) nrows_x) {
                            acc[r] += cur.dot(yl);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int row = row0 + r;
            if (row < (int) nrows_x) {
                const float v = warp_reduce_sum<32, true>(acc[r]);
                if (lane == 0) {
                    dst_ptr[row] = x_bias != nullptr ? (v + x_bias[row]) : v;
                }
            }
        }
    }
}

template <ggml_type type, int RPB, bool K_EXACT_2048>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_dense_lane(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const size_t row_bytes,
        const float * x_bias) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32 || !ggml_cuda_moe_lane_supported<type>()) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, ncols_x, nrows_x, row_bytes, x_bias);
        NO_DEVICE_CODE;
        return;
    }

    ggml_cuda_pdl_sync();
    mul_mat_vec_q_dense_lane_body<type, RPB, K_EXACT_2048>(
        (const char *) vx_ptr, (const block_q8_1 *) vy_ptr, dst_ptr,
        ncols_x, nrows_x, row_bytes, RPB * (int) blockIdx.x, x_bias);
    ggml_cuda_pdl_lc();
}

struct mmvq_dense_lane_cat_args {
    const void * vx[3];
    float *      dst[3];
    uint32_t     nrows[3];
    size_t       row_bytes[3];
    uint32_t     blk_end[3];
    int          n_seg;
};

template <ggml_type type, int RPB, bool K_EXACT_2048>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_dense_lane_cat(
        const mmvq_dense_lane_cat_args args, const void * vy_ptr, const uint32_t ncols_x) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32 || !ggml_cuda_moe_lane_supported<type>()) {
        GGML_UNUSED_VARS(args, vy_ptr, ncols_x);
        NO_DEVICE_CODE;
        return;
    }

    const uint32_t b = blockIdx.x;
    int      seg     = 0;
    uint32_t local_b = b;
    if (b < args.blk_end[0]) {
        seg = 0;
        local_b = b;
    } else if (args.n_seg > 1 && b < args.blk_end[1]) {
        seg = 1;
        local_b = b - args.blk_end[0];
    } else if (args.n_seg > 2 && b < args.blk_end[2]) {
        seg = 2;
        local_b = b - args.blk_end[1];
    } else {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    ggml_cuda_pdl_sync();
    mul_mat_vec_q_dense_lane_body<type, RPB, K_EXACT_2048>(
        (const char *) args.vx[seg], (const block_q8_1 *) vy_ptr, args.dst[seg],
        ncols_x, args.nrows[seg], args.row_bytes[seg], RPB * (int) local_b, nullptr);
    ggml_cuda_pdl_lc();
}

// 1-token 8-warp x 4-row (32 rows/block = 1 full Q8_1 group) dense lane-dot gate+up+GLU -> optional inline Q8_1.
// Zero global atomics, zero __threadfence(), 2-struct wu/wg ping-pong streaming.
template <ggml_type type, bool K_EXACT_2048>
__launch_bounds__(8 * 32, 1)
static __global__ void mul_mat_vec_q_dense_lane_glu(
        const void * vx_up, const void * vx_gate, const void * vy_ptr, float * dst_ptr,
        block_q8_1 * glu_q8, const uint32_t glu_q8_stride,
        const uint32_t ncols_x, const uint32_t nrows_x, const size_t row_bytes,
        const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32 || !ggml_cuda_moe_lane_supported<type>()) {
        GGML_UNUSED_VARS(vx_up, vx_gate, vy_ptr, dst_ptr, glu_q8, glu_q8_stride,
                         ncols_x, nrows_x, row_bytes, glu_op, glu_limit);
        NO_DEVICE_CODE;
        return;
    }

    constexpr int ROWS_W = 4;
    constexpr int RPB_B  = 8 * ROWS_W; // 32

    const int block_row0 = RPB_B * (int) blockIdx.x;
    if (block_row0 >= (int) nrows_x) {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    const int wid  = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int row0 = block_row0 + ROWS_W * wid;

    const char *       up_base   = (const char *) vx_up;
    const char *       gate_base = (const char *) vx_gate;
    const block_q8_1 * y_ptr     = (const block_q8_1 *) vy_ptr;

    __shared__ float s_glu[RPB_B];

    auto apply_glu = [&](float result, float gate_value) -> float {
        switch (glu_op) {
            case GGML_GLU_OP_SWIGLU:
                result *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                result *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                break;
            default:
                result = result * gate_value;
                break;
        }
        return result;
    };

    ggml_cuda_pdl_sync();

    if constexpr (K_EXACT_2048) {
        ggml_cuda_moe_lane_y yl;
        ggml_cuda_moe_lane_load_y<type>(yl, y_ptr, lane);
        ggml_cuda_moe_lane_w<type> wu, wg;
        if (row0 < (int) nrows_x) {
            wu.load(up_base + (size_t) row0 * row_bytes, lane);
        }
#pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            if (row < (int) nrows_x) {
                wg.load(gate_base + (size_t) row * row_bytes, lane);
                const float result = warp_reduce_sum<32, true>(wu.dot(yl));
                if (r + 1 < ROWS_W && row + 1 < (int) nrows_x) {
                    wu.load(up_base + (size_t) (row + 1) * row_bytes, lane);
                }
                const float gate_value = warp_reduce_sum<32, true>(wg.dot(yl));
                if (lane == 0) {
                    s_glu[ROWS_W * wid + r] = apply_glu(result, gate_value);
                }
            }
        }
    } else {
        float acc_u[ROWS_W] = {};
        float acc_g[ROWS_W] = {};
        const int ng = (int) (ncols_x / GGML_CUDA_MOE_LANE_COLS);
#pragma unroll 1
        for (int g0 = 0; g0 < ng; g0 += 32) {
            const int g = g0 + lane;
            if (g < ng) {
                ggml_cuda_moe_lane_y yl;
                ggml_cuda_moe_lane_load_y<type>(yl, y_ptr, g);
                ggml_cuda_moe_lane_w<type> wu, wg;
                if (row0 < (int) nrows_x) {
                    wu.load(up_base + (size_t) row0 * row_bytes, g);
                }
#pragma unroll
                for (int r = 0; r < ROWS_W; ++r) {
                    const int row = row0 + r;
                    if (row < (int) nrows_x) {
                        wg.load(gate_base + (size_t) row * row_bytes, g);
                        acc_u[r] += wu.dot(yl);
                        if (r + 1 < ROWS_W && row + 1 < (int) nrows_x) {
                            wu.load(up_base + (size_t) (row + 1) * row_bytes, g);
                        }
                        acc_g[r] += wg.dot(yl);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            if (row < (int) nrows_x) {
                const float result     = warp_reduce_sum<32, true>(acc_u[r]);
                const float gate_value = warp_reduce_sum<32, true>(acc_g[r]);
                if (lane == 0) {
                    s_glu[ROWS_W * wid + r] = apply_glu(result, gate_value);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();
    __syncthreads();

    if (wid != 0) {
        return;
    }

    const float xi = s_glu[lane];
    dst_ptr[block_row0 + lane] = xi;
    if (glu_q8 != nullptr) {
        const int g = block_row0 / QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d   = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
        const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
        block_q8_1 * yq = glu_q8 + g;
        yq->qs[lane] = q;
        if (lane == 0) {
            yq->ds = make_half2(d, sum);
        }
        if (g == (int) (nrows_x / QK8_1) - 1 && glu_q8_stride > nrows_x / QK8_1) {
            char * pad0 = (char *) (glu_q8 + nrows_x / QK8_1);
            char * pad1 = (char *) (glu_q8 + glu_q8_stride);
            for (char * p = pad0 + lane; p < pad1; p += QK8_1) {
                *p = 0;
            }
        }
    }
}

static void * mmvq_dense_lane_get_y(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src1,
        bool                        allow_q8_1_cache,
        ggml_cuda_pool_alloc<char> & uncached) {
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10        = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    void * src1_q8_1 = const_cast<void *>(ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1));
    if (src1_q8_1 != nullptr) {
        return src1_q8_1;
    }
    const size_t src1_q8_1_size = (size_t) (ne10_padded / QK8_1) * sizeof(block_q8_1);
    const ggml_tensor * src1_key = src1;
    while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
        src1_key = src1_key->view_src;
    }
    const int64_t src1_s11 = src1->nb[1] / ts_src1;
    const int64_t src1_s12 = src1->nb[2] / ts_src1;
    const int64_t src1_s13 = src1->nb[3] / ts_src1;
    if (!allow_q8_1_cache) {
        uncached.alloc(src1_q8_1_size);
        src1_q8_1 = uncached.get();
        if (!ctx.q8_1_src_range_ok(src1, (const char *) src1->data)) {
            GGML_ABORT("fatal error");
        }
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, src1_s11, src1_s12, src1_s13, ne10_padded, 1, 1, 1, ctx.stream());
    } else {
        bool src1_q8_1_cached = false;
        src1_q8_1 = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, src1_q8_1_size,
                                       ne10, 1, 1, 1, src1_s11, src1_s12, src1_s13, src1_q8_1_cached);
        if (!src1_q8_1_cached) {
            if (!ctx.q8_1_src_range_ok(src1, (const char *) src1->data)) {
                GGML_ABORT("fatal error");
            }
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, src1_s11, src1_s12, src1_s13, ne10_padded, 1, 1, 1, ctx.stream());
        }
    }
    return src1_q8_1;
}
#endif // GGML_USE_HIP

bool ggml_cuda_try_mul_mat_vec_q_dense_lane(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        bool                        allow_q8_1_cache,
        const float *               x_bias) {
#if defined(GGML_USE_HIP)
    static const bool dense_lane_on      = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_DOT");   return e == nullptr || atoi(e) != 0; }();
    static const bool dense_lane_bias_on = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_BIAS");  return e != nullptr && atoi(e) != 0; }();
    static const int  dense_lane_rpb     = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_RPB");   return e ? atoi(e) : 0; }();
    static const int  dense_lane_arch    = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_ARCH");  return e ? atoi(e) : 0; }();
    static const int  dense_lane_types   = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_TYPES"); return e ? atoi(e) : 0; }();
    static const int  dense_lane_kmode   = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_KMODE"); return e ? atoi(e) : 0; }();

    if (!dense_lane_on || (x_bias != nullptr && !dense_lane_bias_on)) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int cc = dev.cc;
    if (dev.warp_size != 32) {
        return false;
    }
    const bool is_r2 = GGML_CUDA_CC_IS_RDNA2(cc);
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    if ((!is_r2 && !is_r4) || (dense_lane_arch == 2 && !is_r2) || (dense_lane_arch == 4 && !is_r4)) {
        return false;
    }

    const ggml_type t = src0->type;
    if (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K && t != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (dense_lane_types == 1 && t != GGML_TYPE_Q6_K) {
        return false;
    }
    if (dense_lane_types == 2 && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K) {
        return false;
    }
    if (dense_lane_types == 3 && t != GGML_TYPE_Q8_0) {
        return false;
    }
    if (dense_lane_types == 4 && t == GGML_TYPE_Q8_0) {
        return false;
    }

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1]) {
        return false;
    }
    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    if (src0->nb[0] != ts_src0 || src1->nb[0] != ts_src1 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ncols_x = src0->ne[0];
    const int64_t nrows_x = src0->ne[1];
    if (ncols_x < 2048 || (dense_lane_kmode == 1 && ncols_x != 2048) ||
            (t == GGML_TYPE_Q8_0 ? (ncols_x % 64 != 0) : (ncols_x % 256 != 0)) ||
            nrows_x < 128) {
        return false;
    }

    ggml_cuda_pool_alloc<char> src1_q8_1_uncached(ctx.pool());
    void * src1_q8_1 = mmvq_dense_lane_get_y(ctx, src1, allow_q8_1_cache, src1_q8_1_uncached);

    const int rpb = (dense_lane_rpb == 1 || dense_lane_rpb == 2 || dense_lane_rpb == 4 || dense_lane_rpb == 8)
        ? dense_lane_rpb : (ncols_x == 2048 ? 4 : 2);
    dim3 grid((unsigned) ((nrows_x + rpb - 1) / rpb), 1, 1);
    const dim3 block(32, 1, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "mul_mat_vec_q_dense_lane")) {
        grid.x++;
    }
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    const size_t row_bytes = (size_t) src0->nb[1];
    const bool k2048 = (ncols_x == 2048);

    const auto launch_rk = [&](auto type_tag, auto rpb_tag, auto k_tag) {
        constexpr ggml_type T     = decltype(type_tag)::value;
        constexpr int       RPB_C = decltype(rpb_tag)::value;
        constexpr bool      K2K   = decltype(k_tag)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_dense_lane<T, RPB_C, K2K>, lp,
            src0->data, src1_q8_1, (float *) dst->data, (uint32_t) ncols_x, (uint32_t) nrows_x, row_bytes, x_bias);
    };
    const auto launch_r = [&](auto type_tag, auto rpb_tag) {
        if (k2048) { launch_rk(type_tag, rpb_tag, std::true_type{}); }
        else       { launch_rk(type_tag, rpb_tag, std::false_type{}); }
    };
    const auto launch_t = [&](auto type_tag) {
        switch (rpb) {
            case 1:  launch_r(type_tag, std::integral_constant<int, 1>{}); break;
            case 2:  launch_r(type_tag, std::integral_constant<int, 2>{}); break;
            case 8:  launch_r(type_tag, std::integral_constant<int, 8>{}); break;
            default: launch_r(type_tag, std::integral_constant<int, 4>{}); break;
        }
    };

    switch (t) {
        case GGML_TYPE_Q8_0:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});   break;
        case GGML_TYPE_Q4_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});   break;
        case GGML_TYPE_Q5_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});   break;
        case GGML_TYPE_Q6_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});   break;
        case GGML_TYPE_IQ4_XS: launch_t(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
        default: return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, allow_q8_1_cache, x_bias);
    return false;
#endif // GGML_USE_HIP
}

int ggml_cuda_try_mul_mat_vec_q_dense_lane_row_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        int                         i) {
#if defined(GGML_USE_HIP)
    static const bool cat_on       = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_CAT");      return e == nullptr || atoi(e) != 0; }();
    static const int  cat_rpb_env  = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_CAT_RPB");  return e ? atoi(e) : 0; }();
    static const int  cat_arch     = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_CAT_ARCH"); return e ? atoi(e) : 0; }();

    if (!cat_on || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int cc = dev.cc;
    if (dev.warp_size != 32) {
        return 0;
    }
    const bool is_r2 = GGML_CUDA_CC_IS_RDNA2(cc);
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    if ((!is_r2 && !is_r4) || (cat_arch == 2 && !is_r2) || (cat_arch == 4 && !is_r4)) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
            node->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_type t = node->src[0]->type;
    if (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K && t != GGML_TYPE_IQ4_XS) {
        return 0;
    }
    const ggml_tensor * src1 = node->src[1];
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    const int64_t ncols_x = node->src[0]->ne[0];
    if (ncols_x < 2048 || ncols_x != src1->ne[0] ||
            (t == GGML_TYPE_Q8_0 ? (ncols_x % 64 != 0) : (ncols_x % 256 != 0))) {
        return 0;
    }
    const size_t ts_src0 = ggml_type_size(t);
    const size_t ts_src1 = ggml_type_size(src1->type);

    const auto ok = [&](const ggml_tensor * u) {
        return u->op == GGML_OP_MUL_MAT && (u->flags & GGML_TENSOR_FLAG_COMPUTE) &&
               u->src[1] == src1 && u->src[0]->type == t && u->src[0]->ne[0] == ncols_x &&
               ggml_is_matrix(u->src[0]) && u->src[0]->buffer != nullptr &&
               ggml_backend_buffer_get_usage(u->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               u->type == GGML_TYPE_F32 && u->ne[1] == 1 && u->ne[2] == 1 && u->ne[3] == 1 &&
               ggml_is_contiguous(u) && u->src[0]->nb[0] == ts_src0 && u->src[1]->nb[0] == ts_src1 &&
               u->nb[0] == sizeof(float) && u->ne[0] > 256 && u->ne[0] == u->src[0]->ne[1] &&
               ggml_cuda_should_fuse_mul_mat_vec_q(u, false);
    };
    if (!ok(node)) {
        return 0;
    }

    ggml_tensor * mm[3] = { node, nullptr, nullptr };
    int n_mm = 1;
    int last = i;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 8) && n_mm < 3; ++j) {
        ggml_tensor * u = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(u)) {
            continue;
        }
        if (!ok(u) || u->src[0] == node->src[0]) {
            break;
        }
        mm[n_mm++] = u;
        last = j;
    }
    if (n_mm < 2) {
        return 0;
    }

    // Do not steal row_concat's concat-elision (e.g. NemoChonk GDN q|k|v).
    for (int j = last + 1; j < std::min(cgraph->n_nodes, last + 12); ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            if (cgraph->nodes[j]->op == GGML_OP_CONCAT) {
                return 0;
            }
            break;
        }
    }

    const int rpb = (cat_rpb_env == 1 || cat_rpb_env == 2 || cat_rpb_env == 4 || cat_rpb_env == 8)
        ? cat_rpb_env : 2;

    mmvq_dense_lane_cat_args args{};
    args.n_seg = n_mm;
    uint32_t total_blk = 0;
    for (int s = 0; s < n_mm; ++s) {
        args.vx[s]        = mm[s]->src[0]->data;
        args.dst[s]       = (float *) mm[s]->data;
        args.nrows[s]     = (uint32_t) mm[s]->ne[0];
        args.row_bytes[s] = (size_t) mm[s]->src[0]->nb[1];
        total_blk        += (uint32_t) ((mm[s]->ne[0] + rpb - 1) / rpb);
        args.blk_end[s]   = total_blk;
    }

    ggml_cuda_pool_alloc<char> src1_q8_1_uncached(ctx.pool());
    void * src1_q8_1 = mmvq_dense_lane_get_y(ctx, src1, true, src1_q8_1_uncached);

    dim3 grid(total_blk, 1, 1);
    const dim3 block(32, 1, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "mul_mat_vec_q_dense_lane_cat")) {
        grid.x++;
    }
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    const bool k2048 = (ncols_x == 2048);

    const auto launch_rk = [&](auto type_tag, auto rpb_tag, auto k_tag) {
        constexpr ggml_type T     = decltype(type_tag)::value;
        constexpr int       RPB_C = decltype(rpb_tag)::value;
        constexpr bool      K2K   = decltype(k_tag)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_dense_lane_cat<T, RPB_C, K2K>, lp,
            args, src1_q8_1, (uint32_t) ncols_x);
    };
    const auto launch_r = [&](auto type_tag, auto rpb_tag) {
        if (k2048) { launch_rk(type_tag, rpb_tag, std::true_type{}); }
        else       { launch_rk(type_tag, rpb_tag, std::false_type{}); }
    };
    const auto launch_t = [&](auto type_tag) {
        switch (rpb) {
            case 1:  launch_r(type_tag, std::integral_constant<int, 1>{}); break;
            case 2:  launch_r(type_tag, std::integral_constant<int, 2>{}); break;
            case 8:  launch_r(type_tag, std::integral_constant<int, 8>{}); break;
            default: launch_r(type_tag, std::integral_constant<int, 4>{}); break;
        }
    };

    switch (t) {
        case GGML_TYPE_Q8_0:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});   break;
        case GGML_TYPE_Q4_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});   break;
        case GGML_TYPE_Q5_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});   break;
        case GGML_TYPE_Q6_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});   break;
        case GGML_TYPE_IQ4_XS: launch_t(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
        default: return 0;
    }
    return last - i;
#else
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
#endif // GGML_USE_HIP
}

bool ggml_cuda_try_mul_mat_vec_q_dense_lane_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         up_w,
        const ggml_tensor *         gate_w,
        const ggml_tensor *         src1,
        ggml_tensor *               glu_dst,
        ggml_glu_op                 glu_op,
        float                       glu_limit) {
#if defined(GGML_USE_HIP)
    static const bool glu_on       = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_GLU");      return e != nullptr && atoi(e) != 0; }();
    static const int  glu_arch     = [] { const char * e = getenv("GGML_CUDA_DENSE_LANE_GLU_ARCH"); return e ? atoi(e) : 0; }();
    static const bool dense_glu_q8 = [] { const char * e = getenv("GGML_CUDA_DENSE_GLU_Q8");        return e == nullptr || atoi(e) != 0; }();

    if (!glu_on) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int cc = dev.cc;
    if (dev.warp_size != 32) {
        return false;
    }
    const bool is_r2 = GGML_CUDA_CC_IS_RDNA2(cc);
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    if ((!is_r2 && !is_r4) || (glu_arch == 2 && !is_r2) || (glu_arch == 4 && !is_r4)) {
        return false;
    }

    const ggml_type t = up_w->type;
    if (t != gate_w->type ||
            (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K && t != GGML_TYPE_IQ4_XS)) {
        return false;
    }
    if (!ggml_are_same_shape(up_w, gate_w) || up_w->nb[1] != gate_w->nb[1] ||
            up_w->ne[2] != 1 || up_w->ne[3] != 1) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (glu_dst->type != GGML_TYPE_F32 ||
            glu_dst->ne[1] != 1 || glu_dst->ne[2] != 1 || glu_dst->ne[3] != 1 ||
            glu_dst->ne[0] % QK8_1 != 0 || !ggml_is_contiguous(glu_dst) ||
            glu_dst->ne[0] != up_w->ne[1] || up_w->ne[0] != src1->ne[0]) {
        return false;
    }
    const size_t ts_src0 = ggml_type_size(t);
    const size_t ts_src1 = ggml_type_size(src1->type);
    if (up_w->nb[0] != ts_src0 || gate_w->nb[0] != ts_src0 || src1->nb[0] != ts_src1 ||
            glu_dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ncols_x = up_w->ne[0];
    const int64_t nrows_x = up_w->ne[1];
    if (ncols_x < 2048 || nrows_x < 128 ||
            (t == GGML_TYPE_Q8_0 ? (ncols_x % 64 != 0) : (ncols_x % 256 != 0))) {
        return false;
    }
    {
        const uintptr_t a0 = (uintptr_t) glu_dst->data, a1 = a0 + ggml_nbytes(glu_dst);
        const uintptr_t b0 = (uintptr_t) src1->data,    b1 = b0 + ggml_nbytes(src1);
        if (a0 < b1 && b0 < a1) {
            return false;
        }
    }

    ggml_cuda_pool_alloc<char> src1_q8_1_uncached(ctx.pool());
    void * src1_q8_1 = mmvq_dense_lane_get_y(ctx, src1, true, src1_q8_1_uncached);

    block_q8_1 * glu_q8 = nullptr;
    uint32_t     glu_q8_stride = 0;
    if (dense_glu_q8 && (nrows_x / QK8_1) <= GGML_CUDA_MOE_GLU_Q8_CNT) {
        const int64_t ne0_padded = GGML_PAD(glu_dst->ne[0], MATRIX_ROW_PADDING);
        bool found = false;
        void * q8 = ctx.q8_1_cache_get(glu_dst, ctx.curr_stream_no, (size_t) (ne0_padded / QK8_1) * sizeof(block_q8_1),
                                       glu_dst->ne[0], glu_dst->ne[1], glu_dst->ne[2], glu_dst->ne[3],
                                       glu_dst->nb[1] / sizeof(float), glu_dst->nb[2] / sizeof(float), glu_dst->nb[3] / sizeof(float), found);
        if (!found) {
            glu_q8        = (block_q8_1 *) q8;
            glu_q8_stride = (uint32_t) (ne0_padded / QK8_1);
        }
    }

    dim3 grid((unsigned) (nrows_x / QK8_1), 1, 1);
    const dim3 block(32, 8, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "mul_mat_vec_q_dense_lane_glu")) {
        grid.x++;
    }
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    const size_t row_bytes = (size_t) up_w->nb[1];
    const bool k2048 = (ncols_x == 2048);

    const auto launch_k = [&](auto type_tag, auto k_tag) {
        constexpr ggml_type T   = decltype(type_tag)::value;
        constexpr bool      K2K = decltype(k_tag)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_dense_lane_glu<T, K2K>, lp,
            up_w->data, gate_w->data, src1_q8_1, (float *) glu_dst->data,
            glu_q8, glu_q8_stride, (uint32_t) ncols_x, (uint32_t) nrows_x, row_bytes, glu_op, glu_limit);
    };
    const auto launch_t = [&](auto type_tag) {
        if (k2048) { launch_k(type_tag, std::true_type{}); }
        else       { launch_k(type_tag, std::false_type{}); }
    };

    switch (t) {
        case GGML_TYPE_Q8_0:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});   break;
        case GGML_TYPE_Q4_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});   break;
        case GGML_TYPE_Q5_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});   break;
        case GGML_TYPE_Q6_K:   launch_t(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});   break;
        case GGML_TYPE_IQ4_XS: launch_t(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
        default: return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, up_w, gate_w, src1, glu_dst, glu_op, glu_limit);
    return false;
#endif // GGML_USE_HIP
}

// 1-token 16-warp x 2-row (32 rows/block = 1 full Q8_1 group) MoE gate+up+GLU -> Q8_1 kernel:
// each warp computes 2 rows (matching rpb=2 register pressure — zero VGPR spill on 256-weight
// superblocks like IQ4_XS), writes its 2 GLU outputs into LDS s_glu[32], and after one
// __syncthreads() warp 0 writes coalesced dst and quantizes directly to glu_q8 with ZERO global
// __threadfence(), ZERO atomicAdd, ZERO uncached NT_LOAD readback, and 16x L0/L1 sharing of y.
// Bit-identical to mul_mat_vec_q_moe<type, 2, true>.
template <ggml_type type>
__launch_bounds__(16*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_glu_lds(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint32_t nchannels_dst,
        const bool vx_soa = false, const bool vgate_soa = false) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                         stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst);
        NO_DEVICE_CODE;
        return;
    }

    constexpr int RPB_W  = 2;
    constexpr int RPB_B  = 32; // 16 warps x 2 rows = 1 full Q8_1 group
    const int block_row0 = RPB_B * (int) blockIdx.x;
    if (block_row0 >= (int) nrows_x) {
        return; // ggml_cuda_grid_stall_pad padding block
    }

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    const int wid  = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int row0 = block_row0 + RPB_W * wid;

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    float      * GGML_CUDA_RESTRICT dst   = shared_expert ? (float *) fusion.shared_dst  : dst_ptr;

    ggml_cuda_pdl_sync();

    const int32_t raw_id = shared_expert ? 0 : ids_ptr[channel_dst];
    if (raw_id < 0) {
        if (lane < RPB_W && (uint32_t) (row0 + lane) < nrows_x) {
            dst[channel_dst * stride_channel_dst + row0 + lane] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = shared_expert ? 0u : (uint32_t) raw_id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = (shared_expert && fusion.shared_y != nullptr)
        ? ((const block_q8_1 *) fusion.shared_y)
        : ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

    const int rows_left  = row0 < (int) nrows_x ? (int) nrows_x - row0 : 0;
    const int rows_valid = rows_left < RPB_W ? rows_left : RPB_W;

    float tmp[RPB_W]      = {0.0f, 0.0f};
    float tmp_gate[RPB_W] = {0.0f, 0.0f};

    if (shared_expert && fusion.shared_q8_0) {
        constexpr int qk_s  = QK8_0;
        constexpr int qi_s  = QI8_0;
        constexpr int vdr_s = VDR_Q8_0_Q8_1_MMVQ;
        const int blocks_per_row_s = ncols_x / qk_s;
        const int n_groups_s = warp_size / (qi_s / vdr_s);
        const int kqs_s = vdr_s * (lane % (qi_s / vdr_s));
        const uint32_t srow_s = fusion.shared_stride_row_x;
        for (int kbx = lane / (qi_s / vdr_s); kbx < blocks_per_row_s; kbx += n_groups_s) {
#pragma unroll
            for (int i = 0; i < RPB_W; ++i) {
                if (i < rows_valid) {
                    tmp[i]      += vec_dot_q8_0_q8_1(vx,    &y[kbx], (row0 + i) * srow_s + kbx, kqs_s);
                    tmp_gate[i] += vec_dot_q8_0_q8_1(vgate, &y[kbx], (row0 + i) * srow_s + kbx, kqs_s);
                }
            }
        }
    } else {
        const int blocks_per_row_x = ncols_x / qk;
        const int n_groups = warp_size / (qi / vdr);
        const int kqs      = vdr * (lane % (qi / vdr));
        const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;
        static_assert((n_groups & (n_groups - 1)) == 0, "the thread group count must be a power of two");
#if defined(RDNA2) || defined(RDNA4)
        const bool rows_abreast = fusion.moe_rows_abreast;
#else
        constexpr bool rows_abreast = false;
#endif
        auto dot_gu_u = [&](const int kby, const int kbx_i) __attribute__((always_inline)) -> float {
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                if (vx_soa && !shared_expert) {
                    return ggml_cuda_vec_dot_iq4_xs_soa_q8_1(vx, &y[kby], kbx_i, kqs);
                }
            }
            return vec_dot_q_cuda(vx, &y[kby], kbx_i, kqs);
        };
        auto dot_gu_g = [&](const int kby, const int kbx_i) __attribute__((always_inline)) -> float {
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                if (vgate_soa && !shared_expert) {
                    return ggml_cuda_vec_dot_iq4_xs_soa_q8_1(vgate, &y[kby], kbx_i, kqs);
                }
            }
            return vec_dot_q_cuda(vgate, &y[kby], kbx_i, kqs);
        };
        if (rows_abreast && blocks_per_row_x % n_groups == 0) {
            for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += n_groups) {
                const int kby = kbx * (qk / QK8_1);
#pragma unroll
                for (int i = 0; i < RPB_W; ++i) {
                    if (i < rows_valid) {
                        tmp[i]      += dot_gu_u(kby, kbx_offset + i * stride_row_x + kbx);
                        tmp_gate[i] += dot_gu_g(kby, kbx_offset + i * stride_row_x + kbx);
                    }
                }
            }
        } else if (rows_abreast && type != GGML_TYPE_IQ2_XS) {
            const int g = lane / (qi / vdr);
            int kb0[RPB_W];
#pragma unroll
            for (int i = 0; i < RPB_W; ++i) {
                kb0[i] = i < rows_valid ? ((g - i * blocks_per_row_x) & (n_groups - 1)) : blocks_per_row_x;
            }
            for (int k0 = 0; k0 < blocks_per_row_x; k0 += n_groups) {
#pragma unroll
                for (int i = 0; i < RPB_W; ++i) {
                    const int kbx = kb0[i] + k0;
                    if (kbx < blocks_per_row_x) {
                        const int kby = kbx * (qk / QK8_1);
                        tmp[i]      += dot_gu_u(kby, kbx_offset + i * stride_row_x + kbx);
                        tmp_gate[i] += dot_gu_g(kby, kbx_offset + i * stride_row_x + kbx);
                    }
                }
            }
        } else {
            const int n_items = rows_valid * blocks_per_row_x;
#pragma unroll type == GGML_TYPE_IQ2_XS ? 2 : 1
            for (int it = lane / (qi / vdr); it < n_items; it += n_groups) {
                const int i   = it / blocks_per_row_x;
                const int kbx = it % blocks_per_row_x;
                const int kby = kbx * (qk / QK8_1);
                tmp[i]      += dot_gu_u(kby, kbx_offset + i * stride_row_x + kbx);
                tmp_gate[i] += dot_gu_g(kby, kbx_offset + i * stride_row_x + kbx);
            }
        }
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int i = 0; i < RPB_W; ++i) {
        tmp[i]      = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i])      : warp_reduce_sum<warp_size>(tmp[i]);
        tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
    }

    __shared__ float s_glu[RPB_B];
    if (lane < rows_valid) {
        float result     = tmp[lane];
        float gate_value = tmp_gate[lane];
        const uint32_t bias_idx = channel_x * stride_channel_dst + row0 + lane;
        if constexpr (type == GGML_TYPE_NVFP4) {
            if (fusion.x_scale)    { result     *= ((const float *) fusion.x_scale)[channel_x]; }
            if (fusion.gate_scale) { gate_value *= ((const float *) fusion.gate_scale)[channel_x]; }
        }
        if (fusion.x_scale_channel_dst && fusion.x_scale) {
            result *= ((const float *) fusion.x_scale)[channel_dst];
        }
        if (fusion.x_bias)    { result     += ((const float *) fusion.x_bias)[bias_idx]; }
        if (fusion.gate_bias) { gate_value += ((const float *) fusion.gate_bias)[bias_idx]; }
        switch (fusion.glu_op) {
            case GGML_GLU_OP_SWIGLU:
                result *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                result *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                break;
            default:
                result = result * gate_value;
                break;
        }
        s_glu[RPB_W * wid + lane] = result;
    }

    __syncthreads();

    if (wid != 0) {
        return;
    }

    const float xi = s_glu[lane];
    dst[channel_dst * stride_channel_dst + block_row0 + lane] = xi;
    const bool do_q8 = shared_expert ? (fusion.shared_glu_q8 != nullptr) : (fusion.glu_q8 != nullptr);
    if (do_q8) {
        const int g = block_row0 / QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d   = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
        const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
        block_q8_1 * ybase  = shared_expert ? fusion.shared_glu_q8 : fusion.glu_q8 + channel_dst * fusion.glu_q8_stride_channel;
        const uint32_t ystr = shared_expert ? fusion.shared_glu_q8_stride : fusion.glu_q8_stride_channel;
        block_q8_1 * yq = ybase + g;
        yq->qs[lane] = q;
        if (lane == 0) {
            yq->ds = make_half2(d, sum);
        }
        if (g == (int) (nrows_x / QK8_1) - 1 && ystr > nrows_x / QK8_1) {
            char * pad0 = (char *) (ybase + nrows_x / QK8_1);
            char * pad1 = (char *) (ybase + ystr);
            for (char * p = pad0 + lane; p < pad1; p += QK8_1) {
                *p = 0;
            }
        }
    }
}

template <ggml_type type>
void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    // Phase 1b/3 UVA cold seam.  The slot-remap consumer redirects the op's `src0` to the cache arena, so
    // `vx` IS the arena base here; look the table up by it and, when it serves cold experts
    // (MOE_EXPERT_CACHE_COLD=uva), pass the pinned host alias + resident slot count + host geometry to the
    // kernel.  The default lookup misses and the kernel gets (nullptr, 0, 0, 0): the resident-only 1a
    // contract, unchanged.  The fused gate lane is a different table/arena, so resolve its cold geometry
    // too (without it the fused kernel would index the compact gate arena with a cold (host) expert id).
    void *  cold_base  = nullptr;
    int64_t n_res_cold = 0;
    size_t  cold_channel_bytes = 0;
    size_t  cold_row_bytes     = 0;
    void *  cold_gate_base     = nullptr;
    int64_t cold_gate_n_res    = 0;
    size_t  cold_gate_channel_bytes = 0;
    size_t  cold_gate_row_bytes     = 0;
    if (moe_cache_enabled()) {
        (void) moe_cache_get_cold(vx, &cold_base, &n_res_cold, &cold_channel_bytes, &cold_row_bytes);
        if (fusion.gate != nullptr) {
            (void) moe_cache_get_cold(fusion.gate, &cold_gate_base, &cold_gate_n_res,
                                      &cold_gate_channel_bytes, &cold_gate_row_bytes);
        }
    }
    GGML_ASSERT(fusion.gate == nullptr || fusion.gate_ids != nullptr);
    // The kernel indexes in type-block units; the cold geometry is reported in bytes.
    const size_t   ts = ggml_type_size(type);
    const uint32_t cold_channel_stride      = cold_channel_bytes      > 0 ? (uint32_t) (cold_channel_bytes      / ts) : 0;
    const uint32_t cold_row_stride          = cold_row_bytes          > 0 ? (uint32_t) (cold_row_bytes          / ts) : 0;
    const uint32_t cold_gate_channel_stride = cold_gate_channel_bytes > 0 ? (uint32_t) (cold_gate_channel_bytes / ts) : 0;
    const uint32_t cold_gate_row_stride     = cold_gate_row_bytes     > 0 ? (uint32_t) (cold_gate_row_bytes     / ts) : 0;

    // rows_per_block scaled for short-K expert GEMMs: the item-split loop in
    // mul_mat_vec_q_moe spreads (row, kblock) items over the 8 thread groups,
    // so pick rows_per_block to fill them (e.g. the down K=512 -> rpb=4).
    const int blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;
    int rpb = 2;
    if (blocks_per_row_x > 0 && blocks_per_row_x < 8) {
        rpb = std::min((8 + blocks_per_row_x - 1) / blocks_per_row_x, 8);
    }
    // mul_mat_vec_q_moe is only instantiated for RPB 2/4/8, and nblocks_rows below must be sized with
    // the value the kernel actually launches with.  ceil(8/blocks_per_row_x) is 3 for
    // blocks_per_row_x == 3 (k == 3*qk), which armed the grid for RPB 3 and then fell through the
    // switch to the RPB 2 default: only the first 2/3 of the rows were computed and the rest of the
    // output was left unwritten (test-backend-ops MUL_MAT_ID, m=64/n=16/k=96, ERR ~0.5).  Snap to a
    // supported value before sizing the grid.
    if (rpb != 4 && rpb != 8) {
        rpb = 2;
    }
    // RDNA4/RDNA2: a short-K expert GEMM (fewer than 8 K-blocks per row, e.g. the Flash-Next down projection split under
    // -sm tensor, K = 320, qk=32) gives each lane at most one dot product at 2 rows per block, so the warps are too short
    // to stream: 8 rows per block measured q2_0 43.0 -> 29.8 us per 4-token verify call (gfx1201).
    // For heavy 256-weight superblock quants (e.g. IQ4_XS/Q4_K/Q5_K/Q6_K at K=512, blocks_per_row_x=2) in single-token
    // decode (ncols_dst==1), rpb=8 unrolls 8 LUT/superblock dot products per wave and crushes VGPR occupancy, whereas
    // rpb=2 matches n_groups=4 cleanly (1 dot product per thread group, +4.6% on Qwen4-35B-A3B IQ4_XS).
    // GGML_CUDA_MOE_RPB_SHORT=0 restores the ceil(8 / K-blocks) rule; 2/4/8 force a value.
    const int dev = ggml_cuda_get_device();
    const bool soa_up   = (type == GGML_TYPE_IQ4_XS) && ggml_cuda_preshuffle_is_iq4_xs_soa(dev, vx);
    const bool soa_gate = (type == GGML_TYPE_IQ4_XS) && fusion.gate != nullptr && ggml_cuda_preshuffle_is_iq4_xs_soa(dev, fusion.gate);
    const int cc_moe = ggml_cuda_info().devices[dev].cc;
    const int n_groups = warp_size / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type, true));
    if (blocks_per_row_x > 0 && blocks_per_row_x < 8) {
        static const int rpb_env = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_SHORT"); return e ? atoi(e) : -1; }();
        if (rpb_env == 2 || rpb_env == 4 || rpb_env == 8) {
            rpb = rpb_env;
        } else if (rpb_env != 0 && (GGML_CUDA_CC_IS_RDNA4(cc_moe) || GGML_CUDA_CC_IS_RDNA2(cc_moe))) {
            if (ncols_dst == 1 && ggml_cuda_type_traits<type>::qk >= 256 && blocks_per_row_x >= 2) {
                rpb = 2;
            } else {
                rpb = 8;
            }
        }
    }
    // RDNA3_0/RDNA4/RDNA2, K of 8+ blocks: 4 rows per block while that still leaves >= 32 blocks per multiprocessor
    // (capped at a 1536-block floor matching 48-WGP gfx1100 so 512-row x 9-expert MoE gate/up stays at rpb=2 on
    // 14-16 WGP GPUs like gfx1032/gfx1200, where rpb=4 with fused gate+up spills VGPRs and regresses).
    // Bit-identical: with blocks_per_row_x % n_groups == 0 every row keeps its K-blocks in the same thread group and order, and
    // the per-row warp reduction does not depend on rows per block.  GGML_CUDA_MOE_RPB_WIDE=0: off.
    static const bool wide_on = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_WIDE"); return e == nullptr || atoi(e) != 0; }();
    const int64_t nch = nchannels_dst + (fusion.shared_up != nullptr);
    const int64_t min_wide_blocks = std::max<int64_t>(1536, 32 * (int64_t) ggml_cuda_info().devices[dev].nsm);
    const bool wide_heavy_gate = fusion.gate != nullptr && ggml_cuda_type_traits<type>::qk >= 256 && ncols_dst == 1;
    if (wide_on && !wide_heavy_gate && rpb == 2 && blocks_per_row_x >= 8 && n_groups > 0 && blocks_per_row_x % n_groups == 0 &&
            (GGML_CUDA_CC_IS_RDNA3_0(cc_moe) || GGML_CUDA_CC_IS_RDNA4(cc_moe) || GGML_CUDA_CC_IS_RDNA2(cc_moe)) &&
            ((int64_t) nrows_x + 3) / 4 * nch >= min_wide_blocks) {
        rpb = 4;
    }
    // The down + weighted reduction fold costs one counter atomic per block: 8 rows per block quarters them.  Bit-identical
    // under the same rule as above, or when n_groups <= 2 (even rows per block keep each row's group assignment).
    // RDNA4: 4 rows per block where 8 would leave fewer than 32 blocks per multiprocessor (HIP counts WGPs, 32 on an R9700):
    // NemoChonk-Nano's MXFP4 down (768 rows x 10 experts, 64 K-blocks) goes from 960 to 1920 blocks.
    // GGML_CUDA_MOE_RED_RPB=2/4/8 forces a value (0: the rule without the RDNA4 step).
    if (fusion.red_dst != nullptr && rpb == 2 && n_groups > 0 && (blocks_per_row_x % n_groups == 0 || n_groups <= 2)) {
        static const int red_rpb = [] { const char * e = getenv("GGML_CUDA_MOE_RED_RPB"); return e ? atoi(e) : -1; }();
        if (red_rpb == 2 || red_rpb == 4 || red_rpb == 8) {
            rpb = red_rpb;
        } else if (red_rpb != 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[dev].cc) &&
                ((int64_t) nrows_x + 7) / 8 * nch < 32 * (int64_t) ggml_cuda_info().devices[dev].nsm) {
            rpb = 4;
        } else {
            rpb = 8;
        }
    }
    const int64_t nblocks_rows = (nrows_x + rpb - 1) / rpb;
    // Upstream's fused shared-expert lane is the last blockIdx.y column.
    dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    if (ggml_cuda_grid_stall_pad(block_nums, block_dims, "mul_mat_vec_q_moe")) {
        block_nums.x++;   // the kernel returns for row0 >= nrows_x
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.x_scale_channel_dst ||
                            fusion.red_dst != nullptr || fusion.shared_up != nullptr;

    // RDNA2/RDNA4: rows side by side in the kernel's K loop (see mul_mat_vec_q_moe).  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    static const bool rows_abreast_on = [] { const char * e = getenv("GGML_CUDA_MOE_ROWS_ABREAST"); return e == nullptr || atoi(e) != 0; }();
    static const bool rows_abreast_rdna4 = [] { const char * e = getenv("GGML_CUDA_MOE_ROWS_ABREAST_RDNA4"); return e == nullptr || atoi(e) != 0; }();
    ggml_cuda_mm_fusion_args_device fusion_k = fusion;
    fusion_k.moe_rows_abreast = rows_abreast_on && (GGML_CUDA_CC_IS_RDNA2(cc_moe) || (rows_abreast_rdna4 && GGML_CUDA_CC_IS_RDNA4(cc_moe)));

#if defined(GGML_USE_HIP)
    // R199: 64-column register-resident lane-dot MoE decode (GGML_CUDA_MOE_LANE_DOT=0 disables both;
    // GGML_CUDA_MOE_LANE_GLU=0 / GGML_CUDA_MOE_LANE_DOWN=0 toggle individually;
    // GGML_CUDA_MOE_LANE_GLU_CFG=0..3 selects <NWARPS,PINGPONG>: 0=<8,false>, 1=<8,true>, 2=<4,false>, 3=<4,true>;
    // GGML_CUDA_MOE_LANE_DOWN_RPL=1|2|4|8).
    if constexpr (ggml_cuda_moe_lane_supported<type>()) {
        static const bool moe_lane_dot_on  = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_DOT");  return e == nullptr || atoi(e) != 0; }();
        static const bool moe_lane_glu_on  = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_GLU");  return e == nullptr || atoi(e) != 0; }();
        static const bool moe_lane_down_on = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_DOWN"); return e == nullptr || atoi(e) != 0; }();
        static const bool moe_lane_cold_on = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_COLD"); return e == nullptr || atoi(e) != 0; }();
        static const int  moe_lane_glu_cfg = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_GLU_CFG"); return e ? atoi(e) : 3; }();
        static const int  moe_lane_rpl_env = [] { const char * e = getenv("GGML_CUDA_MOE_LANE_DOWN_RPL"); return e ? atoi(e) : 0; }();

        bool cpu_pool_on_this_op = false;
        if (moe_lane_cold_on && (cold_base != nullptr || cold_gate_base != nullptr) &&
                moe_cpu_pool_any_active() && moe_cache_enabled()) {
            moe_cpu_pool_table_desc up_desc{};
            moe_cpu_pool_table_desc gate_desc{};
            const bool have_up   = moe_cache_get_cpu_pool_table(vx, &up_desc);
            const bool have_gate = fusion.gate != nullptr && moe_cache_get_cpu_pool_table(fusion.gate, &gate_desc);
            cpu_pool_on_this_op = (have_up && up_desc.active) || (have_gate && gate_desc.active);
        }

        if (moe_lane_dot_on && moe_lane_glu_on && warp_size == 32 && ncols_dst == 1 &&
                type_dst == GGML_TYPE_F32 && (fusion.shared_up == nullptr || fusion.shared_dst_type == GGML_TYPE_F32) &&
                ncols_x == 32 * GGML_CUDA_MOE_LANE_COLS &&
                fusion.gate != nullptr && fusion.red_dst == nullptr &&
                (fusion.x_scale == nullptr || fusion.x_scale_channel_dst) &&
                (fusion.glu_q8 != nullptr || fusion.shared_glu_q8 != nullptr) &&
                nrows_x % QK8_1 == 0 &&
                ((cold_base == nullptr && cold_gate_base == nullptr) ||
                 (moe_lane_cold_on && !cpu_pool_on_this_op && fusion.x_bias == nullptr && fusion.gate_bias == nullptr)) &&
                (GGML_CUDA_CC_IS_RDNA2(cc_moe) || GGML_CUDA_CC_IS_RDNA4(cc_moe))) {
            const int glu_cfg   = (moe_lane_glu_cfg >= 0 && moe_lane_glu_cfg <= 3) ? moe_lane_glu_cfg : 3;
            const int glu_warps = (glu_cfg == 2 || glu_cfg == 3) ? 4 : 8;
            dim3 g_nums(nrows_x / QK8_1, nchannels_dst + (fusion.shared_up != nullptr ? 1 : 0));
            const dim3 g_dims(32, glu_warps);
            if (ggml_cuda_grid_stall_pad(g_nums, g_dims, "mul_mat_vec_q_moe_glu_lds_lane")) {
                g_nums.x++;
            }
            const ggml_cuda_kernel_launch_params g_params(g_nums, g_dims, 0, stream);
            const auto launch_glu = [&](auto nw_c, auto pp_c) {
                constexpr int  NW = decltype(nw_c)::value;
                constexpr bool PP = decltype(pp_c)::value;
                if constexpr (type == GGML_TYPE_IQ4_XS) {
                    if (soa_up && soa_gate) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_glu_lds_lane<type, NW, PP, true>, g_params,
                            vx, vy, ids, fusion_k, (float *) dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, (uint32_t) nchannels_dst,
                            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
                            cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride);
                        return;
                    }
                }
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_glu_lds_lane<type, NW, PP>, g_params,
                    vx, vy, ids, fusion_k, (float *) dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, (uint32_t) nchannels_dst,
                    cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
                    cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride);
            };
            switch (glu_cfg) {
                case 1:  launch_glu(std::integral_constant<int, 8>{}, std::true_type{});  break;
                case 2:  launch_glu(std::integral_constant<int, 4>{}, std::false_type{}); break;
                case 3:  launch_glu(std::integral_constant<int, 4>{}, std::true_type{});  break;
                default: launch_glu(std::integral_constant<int, 8>{}, std::false_type{}); break;
            }
            return;
        }

        if (moe_lane_dot_on && moe_lane_down_on && warp_size == 32 && ncols_dst == 1 &&
                type_dst == GGML_TYPE_F32 && (fusion.shared_up == nullptr || fusion.shared_dst_type == GGML_TYPE_F32) &&
                (ncols_x == 512 || ncols_x == 1024 || ncols_x == 2048) &&
                fusion.red_dst != nullptr && fusion.gate == nullptr &&
                fusion.x_bias == nullptr && fusion.x_scale == nullptr &&
                !fusion.x_scale_channel_dst && nchannels_dst >= 2 && nchannels_dst <= 15 &&
                (cold_base == nullptr || (moe_lane_cold_on && !cpu_pool_on_this_op)) &&
                (GGML_CUDA_CC_IS_RDNA2(cc_moe) || GGML_CUDA_CC_IS_RDNA4(cc_moe))) {
            const int lr      = (int) ncols_x / GGML_CUDA_MOE_LANE_COLS;
            const int nr      = 32 / lr;
            const int max_rpl = 32 / nr;
            int rpl = (moe_lane_rpl_env == 1 || moe_lane_rpl_env == 2 || moe_lane_rpl_env == 4 || moe_lane_rpl_env == 8)
                ? moe_lane_rpl_env : (lr == 8 ? 2 : 1);
            if (rpl > max_rpl) {
                rpl = max_rpl;
            }
            const int rows_b = nr * rpl;
            dim3 m_nums((nrows_x + rows_b - 1) / rows_b, 1);
            const dim3 m_dims(32, nchannels_dst + (fusion.shared_up != nullptr ? 1 : 0));
            if (ggml_cuda_grid_stall_pad(m_nums, m_dims, "mul_mat_vec_q_moe_down_mwr_lane")) {
                m_nums.x++;
            }
            const ggml_cuda_kernel_launch_params m_params(m_nums, m_dims, 0, stream);
            const auto launch_down = [&](auto lr_c, auto rpl_c) {
                constexpr int LR_C  = decltype(lr_c)::value;
                constexpr int RPL_C = decltype(rpl_c)::value;
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_mwr_lane<type, LR_C, RPL_C>, m_params,
                    vx, vy, ids, fusion_k, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_channel_x, stride_channel_y, (uint32_t) nchannels_dst,
                    cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride);
            };
            if (lr == 8) {
                switch (rpl) {
                    case 1:  launch_down(std::integral_constant<int,  8>{}, std::integral_constant<int, 1>{}); break;
                    case 2:  launch_down(std::integral_constant<int,  8>{}, std::integral_constant<int, 2>{}); break;
                    case 4:  launch_down(std::integral_constant<int,  8>{}, std::integral_constant<int, 4>{}); break;
                    default: launch_down(std::integral_constant<int,  8>{}, std::integral_constant<int, 8>{}); break;
                }
            } else if (lr == 16) {
                switch (rpl) {
                    case 1:  launch_down(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}); break;
                    case 2:  launch_down(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}); break;
                    default: launch_down(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}); break;
                }
            } else {
                switch (rpl) {
                    case 1:  launch_down(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}); break;
                    case 2:  launch_down(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}); break;
                    default: launch_down(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{}); break;
                }
            }
            return;
        }
    }
#endif // GGML_USE_HIP

    // 1-token zero-fence/zero-atomic 16-warp x 2-row LDS MoE gate+up+GLU -> Q8_1 (GGML_CUDA_MOE_LDS_GLU=0: off).
    static const bool moe_lds_glu_on = [] { const char * e = getenv("GGML_CUDA_MOE_LDS_GLU"); return e == nullptr || atoi(e) != 0; }();
    if (moe_lds_glu_on && warp_size == 32 && ncols_dst == 1 && rpb == 2 &&
            type_dst == GGML_TYPE_F32 && (fusion.shared_up == nullptr || fusion.shared_dst_type == GGML_TYPE_F32) &&
            fusion.gate != nullptr && fusion.red_dst == nullptr &&
            (fusion.glu_q8 != nullptr || fusion.shared_glu_q8 != nullptr) &&
            nrows_x % QK8_1 == 0 && cold_base == nullptr && cold_gate_base == nullptr &&
            (GGML_CUDA_CC_IS_RDNA2(cc_moe) || GGML_CUDA_CC_IS_RDNA4(cc_moe))) {
        dim3 g_nums(nrows_x / QK8_1, nchannels_dst + (fusion.shared_up != nullptr ? 1 : 0));
        const dim3 g_dims(32, 16);
        if (ggml_cuda_grid_stall_pad(g_nums, g_dims, "mul_mat_vec_q_moe_glu_lds")) {
            g_nums.x++;
        }
        const ggml_cuda_kernel_launch_params g_params(g_nums, g_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_glu_lds<type>, g_params,
            vx, vy, ids, fusion_k, (float *) dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, (uint32_t) nchannels_dst,
            soa_up, soa_gate);
        return;
    }

    // 1-token zero-fence/zero-atomic LDS MoE down + weighted reduction fold (GGML_CUDA_MOE_LDS_MWR=0: off).
    static const bool moe_lds_mwr_on = [] { const char * e = getenv("GGML_CUDA_MOE_LDS_MWR"); return e == nullptr || atoi(e) != 0; }();
    static const int  moe_lds_mwr_rpb_env = [] { const char * e = getenv("GGML_CUDA_MOE_LDS_MWR_RPB"); return e ? atoi(e) : 0; }();
    if (moe_lds_mwr_on && warp_size == 32 && ncols_dst == 1 && fusion.red_dst != nullptr &&
            type_dst == GGML_TYPE_F32 && (fusion.shared_up == nullptr || fusion.shared_dst_type == GGML_TYPE_F32) &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.x_scale == nullptr &&
            !fusion.x_scale_channel_dst && nchannels_dst >= 2 && nchannels_dst <= 15 &&
            cold_base == nullptr && (GGML_CUDA_CC_IS_RDNA2(cc_moe) || GGML_CUDA_CC_IS_RDNA4(cc_moe))) {
        int mwr_rpb = (moe_lds_mwr_rpb_env == 2 || moe_lds_mwr_rpb_env == 4 || moe_lds_mwr_rpb_env == 8)
            ? moe_lds_mwr_rpb_env : 4;
        // Maintain bit-exact K-group assignment across RPB values when blocks_per_row_x % n_groups != 0
        if (n_groups > 2 && blocks_per_row_x % n_groups != 0) {
            mwr_rpb = rpb;
        }
        dim3 m_nums((nrows_x + mwr_rpb - 1) / mwr_rpb, 1);
        const dim3 m_dims(32, nchannels_dst + (fusion.shared_up != nullptr ? 1 : 0));
        if (ggml_cuda_grid_stall_pad(m_nums, m_dims, "mul_mat_vec_q_moe_down_mwr")) {
            m_nums.x++;
        }
        const ggml_cuda_kernel_launch_params m_params(m_nums, m_dims, 0, stream);
        const auto launch_mwr = [&](auto rpb_c) {
            constexpr int RPB = decltype(rpb_c)::value;
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_mwr<type, RPB>, m_params,
                vx, vy, ids, fusion_k, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_channel_x, stride_channel_y, (uint32_t) nchannels_dst, soa_up);
        };
        switch (mwr_rpb) {
            case 2:  launch_mwr(std::integral_constant<int, 2>{}); break;
            case 4:  launch_mwr(std::integral_constant<int, 4>{}); break;
            case 8:  launch_mwr(std::integral_constant<int, 8>{}); break;
            default: launch_mwr(std::integral_constant<int, 4>{}); break;
        }
        return;
    }

    const auto launch_raw = [&](auto rpb_c, auto fusion_c,
                                const void * vx_a, const void * vy_a, const int32_t * ids_a,
                                const ggml_cuda_mm_fusion_args_device & fus_a,
                                const uint32_t ids_stride_a,
                                const int32_t * cpu_up_ids_a, const int32_t * cpu_gate_ids_a,
                                const uint32_t cpu_ids_stride_a, const uint32_t * fb_flag_a,
                                const bool fb_up_pool_only_a = false, const bool fb_gate_pool_only_a = false) {
        constexpr int  RPB   = decltype(rpb_c)::value;
        constexpr bool CFUSE = decltype(fusion_c)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, CFUSE>, launch_params,
            vx_a, vy_a, ids_a, fus_a, dst, type_dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride_a, nchannels_dst,
            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
            cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride,
            cpu_up_ids_a, cpu_gate_ids_a, cpu_ids_stride_a, fb_flag_a,
            fb_up_pool_only_a, fb_gate_pool_only_a, soa_up, soa_gate);
    };
    const auto launch = [&](auto rpb_c, auto fusion_c) {
        launch_raw(rpb_c, fusion_c, vx, vy, ids, fusion_k, ids_stride, nullptr, nullptr, 0u, nullptr);
    };
    const auto launch_rpb = [&](auto rpb_c) {
        if (has_fusion) {
            launch(rpb_c, std::true_type{});
        } else {
            launch(rpb_c, std::false_type{});
        }
    };
    // CPU-miss expert pool (Q4_K, Q5_K, Q6_K, Q8_0, IQ3_S, IQ2_S, IQ4_XS, IQ4_NL): when active on this overflow table, bracket
    // mul_mat_vec_q_moe with the 1-block mapped-memory publish and wait-and-accumulate kernels so
    // host AVX2/scalar workers compute CPU-delegated misses concurrently with GPU VRAM-hit experts.
    moe_cpu_pool_launch_ctx cpu_lctx{};
    const int32_t * cpu_fb_up_ids       = nullptr;
    const int32_t * cpu_fb_gate_ids     = nullptr;
    bool            cpu_fb_up_pool_only = false;
    bool            cpu_fb_gate_pool_only = false;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
                  type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL) {
        if (ncols_dst <= 4u && moe_cpu_pool_any_active() && moe_cache_enabled()) {
            const bool expect_glu = (fusion.gate != nullptr);
            const bool unsupported_glu_mod = expect_glu &&
                (fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                 fusion.gate_scale != nullptr || fusion.x_scale_channel_dst);
            moe_cpu_pool_table_desc up_desc{};
            moe_cpu_pool_table_desc gate_desc{};
            const bool have_up   = moe_cache_get_cpu_pool_table(vx, &up_desc);
            const bool have_gate = expect_glu && moe_cache_get_cpu_pool_table(fusion.gate, &gate_desc);
            if ((have_up && up_desc.active) || (have_gate && gate_desc.active)) {
                // wip/moe-cpu-overlap B2: delegate an op only when every delegated lane has a true GPU
                // fallback source (cold_base for the up table and, when fused, the gate table, plus the
                // cpu_ids buffers the conditional fallback decode reads).
                const bool can_gpu_fallback = (cold_base != nullptr) &&
                                              (!expect_glu || cold_gate_base != nullptr);
                const bool have_fb_ids = have_up && up_desc.cpu_ids_dev != nullptr &&
                                         (!expect_glu || (have_gate && gate_desc.cpu_ids_dev != nullptr));
                if (!can_gpu_fallback || !have_fb_ids) {
                    // wip/moe-cpu-overlap B2 R2 (P1-1): this can only fire after remap masking; skipping
                    // publish/wait here would leave delegated -1 rows at 0.0f. Fail closed: mark the
                    // device faulted (graph invalidation) so subsequent passes run pure GPU.
                    const int fdev = (have_up && up_desc.device >= 0)
                            ? up_desc.device
                            : ((have_gate && gate_desc.device >= 0) ? gate_desc.device : ggml_cuda_get_device());
                    static bool warned_no_fallback = false;
                    if (!warned_no_fallback) {
                        warned_no_fallback = true;
                        GGML_LOG_ERROR("moe_cpu_pool: fail-closed on MoE op: GPU fallback unavailable after "
                                       "remap masking (cold_base=%s, cold_gate_base=%s, cpu_ids=%s); "
                                       "marking device fault\n",
                                       cold_base != nullptr ? "ok" : "null",
                                       (!expect_glu || cold_gate_base != nullptr) ? "ok" : "null",
                                       have_fb_ids ? "ok" : "missing");
                    }
                    moe_cpu_pool_mark_device_fault(fdev, "delegated MoE op lacks GPU fallback cold_base/cpu_ids");
                } else if (!have_up) {
                    moe_cpu_pool_mark_device_fault(gate_desc.device, "fused GLU active gate without up_desc");
                } else {
                    cpu_lctx = moe_cpu_pool_publish(
                            up_desc,
                            have_gate ? &gate_desc : nullptr,
                            expect_glu,
                            unsupported_glu_mod,
                            vy,
                            ncols_x,
                            nrows_x,
                            (uint32_t) nchannels_dst,
                            ncols_dst,
                            nchannels_y.z,
                            stride_channel_y,
                            stride_col_y,
                            fusion.glu_op,
                            fusion.glu_limit,
                            (void *) stream);
                    if (cpu_lctx.active) {
                        cpu_fb_up_ids         = up_desc.cpu_ids_dev;
                        cpu_fb_gate_ids       = expect_glu ? gate_desc.cpu_ids_dev : nullptr;
                        cpu_fb_up_pool_only   = (up_desc.pool_base != nullptr && up_desc.pool_slots > 0 && up_desc.pool_slots < up_desc.n_experts);
                        cpu_fb_gate_pool_only = expect_glu && (gate_desc.pool_base != nullptr && gate_desc.pool_slots > 0 && gate_desc.pool_slots < gate_desc.n_experts);
                    }
                }
            }
        }
    }

    switch (rpb) {
        case 2:  launch_rpb(std::integral_constant<int, 2>{});  break;
        case 4:  launch_rpb(std::integral_constant<int, 4>{});  break;
        case 8:  launch_rpb(std::integral_constant<int, 8>{});  break;
        default: launch_rpb(std::integral_constant<int, 2>{});  break;
    }

    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
                  type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL) {
        if (cpu_lctx.active) {
            moe_cpu_pool_fusion_args cpu_fargs{};
            cpu_fargs.glu_q8                = fusion.glu_q8;
            cpu_fargs.glu_q8_stride_channel = fusion.glu_q8_stride_channel;
            cpu_fargs.red_dst               = fusion.red_dst;
            cpu_fargs.red_w                 = fusion.red_w;
            cpu_fargs.red_scale             = fusion.red_scale;
            cpu_fargs.red_wscale            = fusion.red_wscale;
            cpu_fargs.red_ids               = fusion.red_ids;
            cpu_fargs.red_ids_stride        = fusion.red_ids_stride;
            cpu_fargs.red_wscale_per_expert = fusion.red_wscale_per_expert;
            cpu_fargs.red_contract          = fusion.red_contract;
            moe_cpu_pool_wait_and_accumulate(
                    cpu_lctx,
                    (float *) dst,
                    (const float *) fusion.x_bias,
                    (const float *) fusion.x_scale,
                    fusion.x_scale_channel_dst,
                    nrows_x,
                    (uint32_t) nchannels_dst,
                    ncols_dst,
                    stride_channel_dst,
                    stride_col_dst,
                    cpu_fargs,
                    (void *) stream);

            // wip/moe-cpu-overlap B2 R2 (P0-1): keep the primary remapped ids / fusion.gate_ids on the
            // fallback launch too so an asymmetric lane (one side enc < 0) resolves its VRAM/cold
            // slot via the exact primary rule; the CPU-pool entries arrive in the separate cpu_* ids
            // parameters. wait_acc_kernel wrote the VRAM fallback flag; healthy passes return inside
            // the kernel on s_fb_flag == 0.
            const uint32_t * fb_flag = cpu_lctx.fallback_flag_dev;
            if (fb_flag != nullptr && cpu_fb_up_ids != nullptr) {
                const uint32_t cpu_ids_stride_fb = (uint32_t) nchannels_dst;
                const auto launch_fb = [&](auto rpb_c, auto fusion_c) {
                    launch_raw(rpb_c, fusion_c, vx, vy, ids, fusion_k, ids_stride,
                               cpu_fb_up_ids, cpu_fb_gate_ids, cpu_ids_stride_fb, fb_flag,
                               cpu_fb_up_pool_only, cpu_fb_gate_pool_only);
                };
                const auto launch_fb_rpb = [&](auto rpb_c) {
                    if (has_fusion) {
                        launch_fb(rpb_c, std::true_type{});
                    } else {
                        launch_fb(rpb_c, std::false_type{});
                    }
                };
                switch (rpb) {
                    case 2:  launch_fb_rpb(std::integral_constant<int, 2>{});  break;
                    case 4:  launch_fb_rpb(std::integral_constant<int, 4>{});  break;
                    case 8:  launch_fb_rpb(std::integral_constant<int, 8>{});  break;
                    default: launch_fb_rpb(std::integral_constant<int, 2>{});  break;
                }
                if (fusion.red_dst != nullptr && ncols_dst == 1u) {
                    moe_cpu_pool_fallback_red_dst(
                            fb_flag,
                            fusion.red_dst,
                            (const float *) dst,
                            fusion.red_w,
                            fusion.red_scale,
                            fusion.red_wscale,
                            fusion.red_ids,
                            fusion.red_ids_stride,
                            fusion.red_wscale_per_expert,
                            fusion.red_contract,
                            nrows_x,
                            (uint32_t) nchannels_dst,
                            stride_channel_dst,
                            (void *) stream);
                }
            }
        }
    }
}

// The dense dispatch (mmvq.cu) instantiates the surrounding per-type switch, so every
// type it can reach must have its MoE launch specialization available here.
#define GGML_CUDA_MMVQ_MOE_INSTANTIATE(TYPE) \
    template void mul_mat_vec_q_moe_launch<TYPE>( \
        const void *, const void *, const int32_t *, const ggml_cuda_mm_fusion_args_device, void *, const ggml_type, \
        const uint32_t, const uint3, const uint32_t, const uint32_t, const uint32_t, const uint32_t, \
        const uint32_t, const uint32_t, const uint32_t, const uint32_t, const uint32_t, const int, \
        const int, cudaStream_t);
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q1_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q8_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_MXFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_NVFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q3_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q6_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_M)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_NL)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ1_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ2_0)
#undef GGML_CUDA_MMVQ_MOE_INSTANTIATE
