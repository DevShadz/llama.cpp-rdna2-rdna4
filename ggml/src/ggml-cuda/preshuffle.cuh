#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "common-context.cuh"
#include "common-math.cuh"
#include "quantize-unpack.cuh"

#include <cstddef>
#include <cstdint>

// Load-time in-place Wave32-coalesced SoA weight preshuffling for IQ4_XS MoE tensors.
// Zero extra VRAM: every contiguous 8-block (2,048-element) strip of 1,088 bytes
// (68 x 16 B, 16 B & 64 B aligned when ne[0] % 2048 == 0) is repacked in place:
//   [   0 ..  511]: 32 x uint4 q_lo[lane] = b[lane>>2].qs[32*(lane&3) +  0..15]
//   [ 512 .. 1023]: 32 x uint4 q_hi[lane] = b[lane>>2].qs[32*(lane&3) + 16..31]
//   [1024 .. 1087]:  8 x uint2 head[blk]  = *(uint2 *)&b[blk]  ({half d, scales_h, scales_l[4]})
//
// Env: GGML_CUDA_WEIGHT_PRESHUFFLE
//   0 = disabled (standard AoS)
//   1 = enabled for USAGE_WEIGHTS 3D IQ4_XS tensors (default)
//   2 = also enabled for USAGE_ANY 3D IQ4_XS tensors (for test-backend-ops)

static constexpr size_t GGML_CUDA_IQ4_XS_SOA_BLOCKS = 8;
static constexpr size_t GGML_CUDA_IQ4_XS_SOA_ELEMS  = GGML_CUDA_IQ4_XS_SOA_BLOCKS * QK_K; // 2048
static constexpr size_t GGML_CUDA_IQ4_XS_SOA_BYTES  = GGML_CUDA_IQ4_XS_SOA_BLOCKS * 136u; // 1088

// Host API (implemented in mmvq-moe.cu; zero CMake changes needed)
int  ggml_cuda_weight_preshuffle_mode();
bool ggml_cuda_preshuffle_eligible(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor);
bool ggml_cuda_preshuffle_is_iq4_xs_soa(int device, const void * ptr);
void ggml_cuda_preshuffle_iq4_xs_repack(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                        size_t offset, size_t size, cudaStream_t stream);
void ggml_cuda_preshuffle_iq4_xs_repack_2d(int device, ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                           size_t offset, size_t size, size_t n_copies, size_t stride_tensor,
                                           cudaStream_t stream);
bool ggml_cuda_preshuffle_iq4_xs_get_unshuffled(int device, const ggml_tensor * tensor, void * host_dst,
                                                size_t offset, size_t size, cudaStream_t stream);
void ggml_cuda_preshuffle_invalidate_buffer(int device, const void * dev_ptr, size_t buf_size);

// Shared device helper: locate (strip_ptr, blk, lane_s, hi) for IQ4_XS block `kbx`, sub-block `ib` (0..7).
static __device__ __forceinline__ const char * ggml_cuda_iq4_xs_soa_strip(const void * vbq, const int kbx) {
    return (const char *) vbq + (size_t) (kbx >> 3) * GGML_CUDA_IQ4_XS_SOA_BYTES;
}

static __device__ __forceinline__ uint2 ggml_cuda_iq4_xs_soa_head(const char * strip, const int blk) {
    return *((const uint2 *) (strip + 1024 + blk * 8));
}

static __device__ __forceinline__ int ggml_cuda_iq4_xs_soa_q4(const char * strip, const int blk, const int ib, const int q4_idx) {
    const int lane_s = (blk << 2) | (ib >> 1);
    const int hi     = ib & 1;
    return *((const int *) (strip + hi * 512 + lane_s * 16 + q4_idx * 4));
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
// Shared device helper: bit-identical vec_dot_iq4_xs_q8_1 over SoA-preshuffled weights.
static __device__ __forceinline__ float ggml_cuda_vec_dot_iq4_xs_soa_q8_1(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const char * strip  = ggml_cuda_iq4_xs_soa_strip(vbq, kbx);
    const int    blk    = kbx & 7;
    const int    ib     = iqs >> 2;
    const int    lane_s = (blk << 2) | (ib >> 1);
    const int    hi     = ib & 1;
    const int *  qs16   = (const int *) (strip + hi * 512 + lane_s * 16);

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int  aux_q4 = qs16[j];
        const int2 v      = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int  u0     = get_int_b4(bq8_1[ib].qs, j + 0);
        const int  u1     = get_int_b4(bq8_1[ib].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }

    const uint2    hd       = ggml_cuda_iq4_xs_soa_head(strip, blk);
    const uint32_t scales_h = hd.x >> 16;
    const uint32_t scales_l = hd.y;
    const int      ls       = (int) (((scales_l >> (4 * ib)) & 0x0Fu) | (((scales_h >> (2 * ib)) & 0x03u) << 4));
    sumi = ggml_cuda_mul_small(sumi, ls - 32);

    const float d = __half2float(__low2half(__builtin_bit_cast(half2, hd.x))) * __low2float(bq8_1[ib].ds);
    return d * sumi;
}
#endif
