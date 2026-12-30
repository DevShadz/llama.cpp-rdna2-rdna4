#pragma once

#include "common-math.cuh"

#include "mmq-config.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

// RDNA4: the int32 WMMA accumulator of a K block starts at the bits of 1.5 * 2^23, so its bits read as a float are
// 1.5 * 2^23 + sum while |sum| < 2^22 (a 32-value int8 block sums to at most 32 * 128 * 128 = 2^19). Subtracting
// 1.5 * 2^23 gives the sum exactly, as v_cvt_f32_i32 does, but as a v_sub_f32, which dual-issues (VOPD) with the scale
// FMAs; v_cvt_f32_i32 has no VOPD form.
template <typename tile_C>
static __device__ __forceinline__ void ggml_cuda_mmq_acc_init(tile_C & C) {
#if defined(RDNA4)
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
        C.x[l] = 0x4B400000;
    }
#else
    GGML_UNUSED(C);
#endif // defined(RDNA4)
}

static __device__ __forceinline__ float ggml_cuda_mmq_acc_f32(const int x) {
#if defined(RDNA4)
    return __int_as_float(x) - 12582912.0f;
#else
    return x;
#endif // defined(RDNA4)
}

#if defined(RDNA2)
typedef int ggml_rdna2_sload8_t __attribute__((ext_vector_type(8), aligned(16)));
typedef const ggml_rdna2_sload8_t __attribute__((address_space(4))) * ggml_rdna2_sload8_ptr;
typedef const float               __attribute__((address_space(4))) * ggml_rdna2_sf32_ptr;
typedef const uint32_t            __attribute__((address_space(4))) * ggml_rdna2_su32_ptr;

static __device__ __forceinline__ const int * ggml_cuda_mmq_uniform_ptr_rdna2(const int * p) {
    const uint64_t addr = (uint64_t) p;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) addr);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (addr >> 32));
    return (const int *) (((uint64_t) hi << 32) | lo);
}

// Exact int32 -> fp32 conversion for |x| <= 2^22 - 1 (4,194,303) using two full-rate VALU ops
// instead of quarter-rate v_cvt_f32_i32 on RDNA2.
static __device__ __forceinline__ float ggml_cuda_mmq_i2f_rdna2(const int x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

// Initializes integer dot-product accumulator with 0x4B400000 (1.5 * 2^23) via VOP3P v_dot4_i32_i8,
// eliminating both zero-init and integer bias add before ggml_cuda_mmq_biased_i2f_rdna2.
template <bool vy_is_scalar = true>
static __device__ __forceinline__ int ggml_cuda_mmq_dp4a_init_bias_rdna2(const int vy, const int vx) {
    int c;
    const int bias = 0x4B400000;
    if constexpr (vy_is_scalar) {
        asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(c) : "s"(vy), "v"(vx), "s"(bias));
    } else {
        asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(c) : "v"(vy), "v"(vx), "s"(bias));
    }
    return c;
}

static __device__ __forceinline__ float ggml_cuda_mmq_biased_i2f_rdna2(const int x_biased) {
    return __int_as_float(x_biased) - 12582912.0f;
}
#endif // defined(RDNA2)

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_0_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_0 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_0 + l];
                }

                const float d4  = x_df[i*sram_stride + k0/(QR4_0*QI4_0)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

                const float2 ds8f = __half22float2(ds8);
                sum[j0/nwarps*I/warp_size + i0/warp_size] += d4 * (sumi * ds8f.x - 8.0f * ds8f.y);
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_1 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_1 + l];
                }

                const half2 dm4 = x_dm[i*sram_stride + k0/(QR4_1*QI4_1)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm4, ds8));
                const float d4d8 = tmp.x;
                const float m4s8 = tmp.y;
#else
                const float2 dm4f = __half22float2(dm4);
                const float2 ds8f = __half22float2(ds8);
                const float d4d8 = dm4f.x * ds8f.x;
                const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * d4d8 + m4s8;
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.
    constexpr int nwarps        = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    // halo-box: J/2 row split for Q8_0 J=128 at I=64/256thr (4 row-warps x 2 j-groups) so each warp
    // covers rows within I and only J/2 columns -> the per-thread sum[] stays in bounds. Inert for the
    // upstream geometries (I == nwarps*16 -> split_j false).
    constexpr int  I        = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr bool split_j  = type == GGML_TYPE_Q8_0 && J == 128 && !fallback && I == 64 && nwarps == 8;
    constexpr int  j_group  = split_j ? J/2 : J;

    const int warp_i = split_j ? threadIdx.y % 4 : threadIdx.y;
    const int warp_j = split_j ? threadIdx.y / 4 : 0;

    y += (warp_j*j_group + (warp_i % ntx)*tile_C::J) * MMQ_TILE_Y_K;

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (warp_i / ntx) * rows_per_warp;

#if defined(RDNA3)
    // On RDNA3 a fully unrolled k01 loop at J == 32 needs 256 VGPRs and spills to scratch: keep it rolled for J >= 32.
    constexpr int k01_unroll = J < 32 ? MMQ_TILE_NE_K/QI8_0 : 1;
#pragma unroll k01_unroll
#elif defined(RDNA4)
#pragma unroll 1
#endif // defined(RDNA3)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

        // Row scale is invariant over the j0 loop; load it once per element.
        float dA_reg[ntx][tile_C::ne];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                dA_reg[n][l] = x_df[i*sram_stride + k0/QI8_0];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < j_group; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            float dB;
            const int j = j0 + tile_C::get_j(0);
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            } else {
                dB = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                ggml_cuda_mmq_acc_init(C);
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += ggml_cuda_mmq_acc_f32(C.x[l])*dA_reg[n][l]*dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
#else
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

#if defined(RDNA2)
    static_assert(QI8_0 == 8, "RDNA2 DP4A register-blocked Q8_0 requires QI8_0 == 8");
    constexpr int ni = I / warp_size;
    constexpr int nj = J / nwarps;
    constexpr bool vy_scalar = ggml_cuda_mmq_rdna2_direct_y(type);
    constexpr bool exact_bias_fma =
        type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL;
    const int warp_y = __builtin_amdgcn_readfirstlane((int) threadIdx.y);

    const int * x_row[ni];
#pragma unroll
    for (int ii = 0; ii < ni; ++ii) {
        const int i = ii * warp_size + threadIdx.x;
        x_row[ii] = &x_qs[i * sram_stride + k00];
    }

    const int   * y_qs_w = y_qs + (size_t) warp_y * MMQ_TILE_Y_K;
    const float * y_df_w = y_df + (size_t) warp_y * MMQ_TILE_Y_K;

    if constexpr (vy_scalar) {
        constexpr int nj_blk = (nj >= 8 && nj % 4 == 0) ? 4 : nj;
        const int   * y_u      = ggml_cuda_mmq_uniform_ptr_rdna2(y);
        const int   * y_qs_w_u = (y_u + 4) + (size_t) warp_y * MMQ_TILE_Y_K;
        const float * y_df_w_u = ((const float *) y_u) + (size_t) warp_y * MMQ_TILE_Y_K;

        #pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            const int   * y_qs_k = y_qs_w_u + k01;
            const float * y_df_k = y_df_w_u + k01 / QI8_1;

            int vx[ni][8];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int * x_ptr = x_row[ii] + k01;
                vx[ii][0] = x_ptr[0];
                vx[ii][1] = x_ptr[1];
                vx[ii][2] = x_ptr[2];
                vx[ii][3] = x_ptr[3];
                vx[ii][4] = x_ptr[4];
                vx[ii][5] = x_ptr[5];
                vx[ii][6] = x_ptr[6];
                vx[ii][7] = x_ptr[7];
            }

            float xdf[ni];
            float neg_bias_xdf[ni];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii * warp_size + threadIdx.x;
                xdf[ii] = x_df[i * sram_stride + k0 / QI8_0];
                if constexpr (exact_bias_fma) {
                    neg_bias_xdf[ii] = -12582912.0f * xdf[ii];
                }
            }

#pragma unroll
            for (int jg = 0; jg < nj; jg += nj_blk) {
                ggml_rdna2_sload8_t vy[nj_blk];
                float yd[nj_blk];
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
                    const int j_idx = jg + jj;
                    vy[jj] = *(ggml_rdna2_sload8_ptr) (y_qs_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                    yd[jj] = *(ggml_rdna2_sf32_ptr)   (y_df_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                }

                int sumi[nj_blk][ni];
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_mmq_dp4a_init_bias_rdna2<true>(vy[jj][0], vx[ii][0]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][1], vx[ii][1], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][2], vx[ii][2], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][3], vx[ii][3], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][4], vx[ii][4], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][5], vx[ii][5], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][6], vx[ii][6], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][7], vx[ii][7], sumi[jj][ii]);
                    }
                }

#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        if constexpr (exact_bias_fma) {
                            const float scaled = __fmaf_rn(__int_as_float(sumi[jj][ii]), xdf[ii], neg_bias_xdf[ii]);
                            sum[(jg + jj) * ni + ii] = __fmaf_rn(scaled, yd[jj], sum[(jg + jj) * ni + ii]);
                        } else {
                            const float f = ggml_cuda_mmq_biased_i2f_rdna2(sumi[jj][ii]);
                            sum[(jg + jj) * ni + ii] = __fmaf_rn(f * xdf[ii], yd[jj], sum[(jg + jj) * ni + ii]);
                        }
                    }
                }

                if constexpr (nj > nj_blk) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            const int * y_qs_k = y_qs_w + k01;
            int sumi[nj][ni];

#pragma unroll
            for (int kh = 0; kh < QI8_0; kh += 4) {
                int vx[ni][4];
#pragma unroll
                for (int ii = 0; ii < ni; ++ii) {
                    const int * x_ptr = x_row[ii] + k01 + kh;
                    vx[ii][0] = x_ptr[0];
                    vx[ii][1] = x_ptr[1];
                    vx[ii][2] = x_ptr[2];
                    vx[ii][3] = x_ptr[3];
                }

#pragma unroll
                for (int jj = 0; jj < nj; ++jj) {
                    const int4 vy = *(const int4 *) (y_qs_k + (size_t) jj * nwarps * MMQ_TILE_Y_K + kh);

#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = (kh == 0)
                            ? ggml_cuda_mmq_dp4a_init_bias_rdna2<false>(vy.x, vx[ii][0])
                            : ggml_cuda_dp4a(vy.x, vx[ii][0], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy.y, vx[ii][1], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy.z, vx[ii][2], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy.w, vx[ii][3], sumi[jj][ii]);
                    }
                }
            }

            float xdf[ni];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii * warp_size + threadIdx.x;
                xdf[ii] = x_df[i * sram_stride + k0 / QI8_0];
            }

            const float * y_df_k = y_df_w + k01 / QI8_1;
#pragma unroll
            for (int jj = 0; jj < nj; ++jj) {
                const float yd = *(y_df_k + (size_t) jj * nwarps * MMQ_TILE_Y_K);
#pragma unroll
                for (int ii = 0; ii < ni; ++ii) {
                    const float f = ggml_cuda_mmq_biased_i2f_rdna2(sumi[jj][ii]);
                    sum[jj * ni + ii] = __fmaf_rn(f * xdf[ii], yd, sum[jj * ni + ii]);
                }
            }
        }
    }
#else
// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (padding == 1) {
                    int sumi = 0;
#pragma unroll
                    for (int k2 = 0; k2 < QI8_0; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }

                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi
                        * x_df[i*sram_stride  +  (k00 + k01)/QI8_0]
                        * y_df[j*MMQ_TILE_Y_K + ((k00 + k01)/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                } else {
                    int sumi = 0;
#pragma unroll
                    for (int k02 = 0; k02 < QI8_0; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    const int k0 = k00 + k01;
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * x_df[i*sram_stride + k0/QI8_0] * y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                }
            }
        }
    }
#endif // defined(RDNA2)
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}


template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1 // the default fully unrolls at J <= 64 on gfx12 (Q5_K J=64: 256 VGPRs + scratch)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

        // Row scale pair (d, m) is invariant over the j0 loop; load it once per element.
        float2 dmA_reg[ntx][tile_C::ne];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                dmA_reg[n][l] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dsB = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                ggml_cuda_mmq_acc_init(C);
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA_reg[n][l].x*dsB.x*ggml_cuda_mmq_acc_f32(C.x[l]);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA_reg[n][l].y*dsB.y;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

#if defined(RDNA2)
    if constexpr (ggml_cuda_mmq_rdna2_direct_y(type)) {
        static_assert(QI8_1 == 8, "RDNA2 DP4A register-blocked Q8_1 requires QI8_1 == 8");
        constexpr int ni = I / warp_size;
        constexpr int nj = J / nwarps;
        constexpr int nj_blk = (nj >= 8 && nj % 4 == 0) ? 4 : nj;
        const int warp_y = __builtin_amdgcn_readfirstlane((int) threadIdx.y);

        const int * x_row[ni];
#pragma unroll
        for (int ii = 0; ii < ni; ++ii) {
            const int i = ii * warp_size + threadIdx.x;
            x_row[ii] = &x_qs[i * sram_stride + k00];
        }

        const int      * y_u    = ggml_cuda_mmq_uniform_ptr_rdna2(y);
        const int      * y_qs_w = (y_u + 4) + (size_t) warp_y * MMQ_TILE_Y_K;
        const uint32_t * y_ds_w = ((const uint32_t *) y_u) + (size_t) warp_y * MMQ_TILE_Y_K;

        #pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;
            const int      * y_qs_k = y_qs_w + k01;
            const uint32_t * y_ds_k = y_ds_w + k01 / QI8_1;

            int vx[ni][8];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int * x_ptr = x_row[ii] + k01;
                vx[ii][0] = x_ptr[0];
                vx[ii][1] = x_ptr[1];
                vx[ii][2] = x_ptr[2];
                vx[ii][3] = x_ptr[3];
                vx[ii][4] = x_ptr[4];
                vx[ii][5] = x_ptr[5];
                vx[ii][6] = x_ptr[6];
                vx[ii][7] = x_ptr[7];
            }

            float2 xdm[ni];
            float  neg_bias_xd[ni];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii * warp_size + threadIdx.x;
                xdm[ii] = __half22float2(x_dm[i * sram_stride + k0 / QI8_1]);
                neg_bias_xd[ii] = -12582912.0f * xdm[ii].x;
            }

#pragma unroll
            for (int jg = 0; jg < nj; jg += nj_blk) {
                ggml_rdna2_sload8_t vy[nj_blk];
                uint32_t yds_raw[nj_blk];
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
                    const int j_idx = jg + jj;
                    vy[jj]      = *(ggml_rdna2_sload8_ptr) (y_qs_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                    yds_raw[jj] = *(ggml_rdna2_su32_ptr)   (y_ds_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                }

                int sumi[nj_blk][ni];
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_mmq_dp4a_init_bias_rdna2<true>(vy[jj][0], vx[ii][0]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][1], vx[ii][1], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][2], vx[ii][2], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][3], vx[ii][3], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][4], vx[ii][4], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][5], vx[ii][5], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][6], vx[ii][6], sumi[jj][ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi[jj][ii] = ggml_cuda_dp4a(vy[jj][7], vx[ii][7], sumi[jj][ii]);
                    }
                }

#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
                    half2 yds_h;
                    memcpy(&yds_h, &yds_raw[jj], sizeof(half2));
                    const float2 ds8 = __half22float2(yds_h);
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        const float acc    = __fmaf_rn(xdm[ii].y, ds8.y, sum[(jg + jj) * ni + ii]);
                        const float scaled = __fmaf_rn(__int_as_float(sumi[jj][ii]), xdm[ii].x, neg_bias_xd[ii]);
                        sum[(jg + jj) * ni + ii] = __fmaf_rn(scaled, ds8.x, acc);
                    }
                }

                if constexpr (nj > nj_blk) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    } else
#endif // defined(RDNA2)
    {
// #pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;

#pragma unroll
                for (int i0 = 0; i0 < I; i0 += warp_size) {
                    const int i = i0 + threadIdx.x;

                    int sumi = 0;
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int k2 = 0; k2 < QI8_1; ++k2) {
                            sumi = ggml_cuda_dp4a(
                                x_qs[i*sram_stride  +  k00 + k01 + k2],
                                y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                                sumi);
                        }
                    } else {
#pragma unroll
                        for (int k02 = 0; k02 < QI8_1; k02 += 4) {
                            const int k0 = k00 + k01 + k02;

                            int u[4];
                            int v[4];
                            ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                            ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                            }
                        }
                    }

                    const int k0 = k00 + k01;
                    const half2 dm = x_dm[i*sram_stride  + k0/QI8_1];
                    const half2 ds = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];
#ifdef FAST_FP16_AVAILABLE
                    const float2 tmp = __half22float2(__hmul2(dm, ds));
                    const float d8d8 = tmp.x;
                    const float m8s8 = tmp.y;
#else
                    const float2 dmf = __half22float2(dm);
                    const float2 dsf = __half22float2(ds);
                    const float d8d8 = dmf.x * dsf.x;
                    const float m8s8 = dmf.y * dsf.y;
#endif // FAST_FP16_AVAILABLE
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*d8d8 + m8s8;
                }
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1 // the default fully unrolls at J=16 on gfx12 and spills (256 VGPRs + scratch)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                ggml_cuda_mmq_acc_init(C);
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += ggml_cuda_mmq_acc_f32(C.x[l]) * x_df[i*sram_stride + k0/4] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                float sumf = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < QI8_0; k02 += QI8_0/2) {
                    int sumi = 0;
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int l = 0; l < QI8_0/2; ++l) {
                            sumi = ggml_cuda_dp4a(
                                x_qs[i*sram_stride  + k0  + k02 + l],
                                y_qs[j*MMQ_TILE_Y_K + k01 + k02 + l],
                                sumi);
                        }
                    } else {
                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    sumf += sumi * x_df[i*sram_stride + (k0 + k02)/(QI8_0/2)];
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumf * y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q6_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    // Row base scales are invariant over the k01 and j0 loops; load them once.
    // Each thread owns fixed elements of the C tile, so one value per element suffices.
    float x_df_reg[ntx][tile_C::ne];
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(l);
            x_df_reg[n][l] = x_df[i*sram_stride];
        }
    }

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

        // Sub-scales for this k01 chunk; invariant over the j0 loop.
        int8_t x_sc_reg[ntx][tile_C::ne];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                x_sc_reg[n][l] = ((const int8_t *) (x_sc + i*sram_stride + k00/16))[k01/4];
            }
        }

        // Fold the sub-scale and the row base scale into one f32 per element;
        // saves one int-multiply and one convert per element in the j0 loop.
        float x_s2_reg[ntx][tile_C::ne];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                x_s2_reg[n][l] = (float) x_sc_reg[n][l] * x_df_reg[n][l];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                ggml_cuda_mmq_acc_init(C);
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += ggml_cuda_mmq_acc_f32(C.x[l]) * x_s2_reg[n][l] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A   A[ntx][8];
    int    scA[ntx][tile_C::ne/2][8];
    float   dA[ntx][tile_C::ne/2];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/4 + 0], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + 0),         sram_stride);
            load_ldmatrix(A[n][k01/4 + 1], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

                const int      sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc        = (const int8_t *) &sc_packed;

#pragma unroll
                for (int ksc = 0; ksc < sizeof(int); ++ksc) {
                    scA[n][l][k01/4 + ksc] = sc[ksc];
                }
            }
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

            dA[n][l] = x_df[i*sram_stride];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float tmp[ntx][tile_C::ne] = {{0.0f}};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + 0         + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    tmp[n][l] += (C[0].x[l]*scA[n][l/2][k01/4 + 0] + C[1].x[l]*scA[n][l/2][k01/4 + 1])*dB[l%2];
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp[n][l]*dA[n][l/2];
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) (x_qs + 2*MMQ_TILE_NE_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * x_sc = (const int   *) (x_qs + 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

#if defined(RDNA2)
    if constexpr (ggml_cuda_mmq_rdna2_direct_y(type)) {
        static_assert(QI8_1 == 8, "RDNA2 DP4A register-blocked Q6_K requires QI8_1 == 8");
        constexpr int ni = I / warp_size;
        constexpr int nj = J / nwarps;
        constexpr int nj_blk = (nj >= 8 && nj % 4 == 0) ? 4 : nj;
        const int warp_y = __builtin_amdgcn_readfirstlane((int) threadIdx.y);

        float xdf[ni];
        const int * x_row[ni];
#pragma unroll
        for (int ii = 0; ii < ni; ++ii) {
            const int i = ii * warp_size + threadIdx.x;
            xdf[ii]   = x_df[i * sram_stride];
            x_row[ii] = &x_qs[i * sram_stride + k00];
        }

        const int   * y_u    = ggml_cuda_mmq_uniform_ptr_rdna2(y);
        const int   * y_qs_w = (y_u + 4) + (size_t) warp_y * MMQ_TILE_Y_K;
        const float * y_df_w = ((const float *) y_u) + (size_t) warp_y * MMQ_TILE_Y_K;

        #pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;
            const int sc_shift = (k01 & 8) ? 16 : 0;

            int vx0[ni][4];
            int vx1[ni][4];
            float xscale0[ni];
            float xscale1[ni];
            float neg_bias_xscale0[ni];
            float neg_bias_xscale1[ni];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii * warp_size + threadIdx.x;
                const int * x_ptr0 = x_row[ii] + k01;
                vx0[ii][0] = x_ptr0[0];
                vx0[ii][1] = x_ptr0[1];
                vx0[ii][2] = x_ptr0[2];
                vx0[ii][3] = x_ptr0[3];

                const int * x_ptr1 = x_ptr0 + 4;
                vx1[ii][0] = x_ptr1[0];
                vx1[ii][1] = x_ptr1[1];
                vx1[ii][2] = x_ptr1[2];
                vx1[ii][3] = x_ptr1[3];

                const int sc_word = x_sc[i * sram_stride + k0 / 16];
                const int sc_val0 = (int) (int8_t) (sc_word >> sc_shift);
                const int sc_val1 = (int) (int8_t) (sc_word >> (sc_shift + 8));
                xscale0[ii] = xdf[ii] * ggml_cuda_mmq_i2f_rdna2(sc_val0);
                xscale1[ii] = xdf[ii] * ggml_cuda_mmq_i2f_rdna2(sc_val1);
                neg_bias_xscale0[ii] = -12582912.0f * xscale0[ii];
                neg_bias_xscale1[ii] = -12582912.0f * xscale1[ii];
            }

            const int   * y_qs_k = y_qs_w + k01;
            const float * y_df_k = y_df_w + k01 / QI8_1;
#pragma unroll
            for (int jg = 0; jg < nj; jg += nj_blk) {
                ggml_rdna2_sload8_t vy[nj_blk];
                float yd[nj_blk];
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
                    const int j_idx = jg + jj;
                    vy[jj] = *(ggml_rdna2_sload8_ptr) (y_qs_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                    yd[jj] = *(ggml_rdna2_sf32_ptr)   (y_df_k + (size_t) j_idx * nwarps * MMQ_TILE_Y_K);
                }

                // Full-rate biased-i2f FMA (avoids quarter-rate v_cvt_f32_i32 on RDNA2) with
                // nj_blk-batched s_load_dwordx8 overlapping scalar loads across columns.
#pragma unroll
                for (int jj = 0; jj < nj_blk; ++jj) {
                    int sumi0[ni];
                    int sumi1[ni];
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi0[ii] = ggml_cuda_mmq_dp4a_init_bias_rdna2<true>(vy[jj][0], vx0[ii][0]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi0[ii] = ggml_cuda_dp4a(vy[jj][1], vx0[ii][1], sumi0[ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi0[ii] = ggml_cuda_dp4a(vy[jj][2], vx0[ii][2], sumi0[ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi0[ii] = ggml_cuda_dp4a(vy[jj][3], vx0[ii][3], sumi0[ii]);
                    }

#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi1[ii] = ggml_cuda_mmq_dp4a_init_bias_rdna2<true>(vy[jj][4], vx1[ii][0]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi1[ii] = ggml_cuda_dp4a(vy[jj][5], vx1[ii][1], sumi1[ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi1[ii] = ggml_cuda_dp4a(vy[jj][6], vx1[ii][2], sumi1[ii]);
                    }
#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        sumi1[ii] = ggml_cuda_dp4a(vy[jj][7], vx1[ii][3], sumi1[ii]);
                    }

#pragma unroll
                    for (int ii = 0; ii < ni; ++ii) {
                        const float s0 = __fmaf_rn(__int_as_float(sumi0[ii]), xscale0[ii], neg_bias_xscale0[ii]);
                        const float s1 = __fmaf_rn(__int_as_float(sumi1[ii]), xscale1[ii], neg_bias_xscale1[ii]);
                        sum[(jg + jj) * ni + ii] = __fmaf_rn(s0 + s1, yd[jj], sum[(jg + jj) * ni + ii]);
                    }
                }

                if constexpr (nj > nj_blk) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    } else
#endif // defined(RDNA2)
    {
// #pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 2*QI8_1) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;

#pragma unroll
                for (int i0 = 0; i0 < I; i0 += warp_size) {
                    const int i = i0 + threadIdx.x;

                    const int sc_packed = x_sc[i*sram_stride + k0/16];
                    const int8_t * sc_reg = (const int8_t *) &sc_packed;

                    float sumf_d = 0.0f;
#pragma unroll
                    for (int k02 = 0; k02 < 2*QI8_1; k02 += 8) {
                        int sumi_d[2] = {0, 0};
                        if constexpr (padding == 1) {
#pragma unroll
                            for (int s = 0; s < 2; ++s) {
#pragma unroll
                                for (int l = 0; l < 4; ++l) {
                                    sumi_d[s] = ggml_cuda_dp4a(
                                        x_qs[i*sram_stride  + k0  + k02 + 4*s + l],
                                        y_qs[j*MMQ_TILE_Y_K + k01 + k02 + 4*s + l],
                                        sumi_d[s]);
                                }
                            }
                        } else {
#pragma unroll
                            for (int s = 0; s < 2; ++s) {
                                int u[4];
                                int v[4];
                                ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02 + 4*s);
                                ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02 + 4*s);
#pragma unroll
                                for (int l = 0; l < 4; ++l) {
                                    sumi_d[s] = ggml_cuda_dp4a(u[l], v[l], sumi_d[s]);
                                }
                            }
                        }
                        sumf_d += y_df[j*MMQ_TILE_Y_K + (k01 + k02)/QI8_1] * (sc_reg[k02/4 + 0]*sumi_d[0] + sc_reg[k02/4 + 1]*sumi_d[1]);
                    }
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += x_df[i*sram_stride] * sumf_d;
                }
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

// Shared MMA kernel for MXFP4 and NVFP4 on Blackwell.
// Both quantizations encode values as e2m1 (FP4) and produce one uint32 scale per
// m16n8k64 MMA call; only the PTX kind (scale_vec::2X ue8m0 vs scale_vec::4X ue4m3)
// and the per-type stride constant differ.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_fp4_fp4(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 8, int>   tile_A;
    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q4);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int nfrags        = MMQ_TILE_NE_K / tile_A::J;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int *      x_qs = (const int *) x;
    const uint32_t * x_sc = (const uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);
    const int *      y_qs = (const int *) y + 4;
    const uint32_t * y_sc = (const uint32_t *) y;

    // 2 threads per quad supply the packed scale register to the block_scale MMA,
    // see https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-block-scaling
    const int tidx_A = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int tidx_B = threadIdx.x / 4;
    const int i0     = (threadIdx.y / ntx) * rows_per_warp;

    tile_A   A[ntx][nfrags];
    uint32_t scaleA[ntx][nfrags];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = k00 + frag * tile_A::J;
            load_ldmatrix(A[n][frag], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            scaleA[n][frag] = x_sc[(i0 + n * tile_A::I + tidx_A) * sram_stride + k0 / tile_A::J];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        tile_B   B[nfrags];
        uint32_t scaleB[nfrags];

#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = frag * tile_B::J;
            load_generic(B[frag], y_qs + j0 * MMQ_TILE_Y_K + k0, MMQ_TILE_Y_K);
            scaleB[frag] = y_sc[(j0 + tidx_B) * MMQ_TILE_Y_K + frag];
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            // accumulate in place into the output sum array
            tile_C & C = *reinterpret_cast<tile_C *>(sum + (j0 / tile_C::J + n) * tile_C::ne);
#pragma unroll
            for (int frag = 0; frag < nfrags; ++frag) {
                mma_block_scaled_fp4<type>(C, A[n][frag], B[frag], scaleA[n][frag], scaleB[frag]);
            }
        }
    }
}

