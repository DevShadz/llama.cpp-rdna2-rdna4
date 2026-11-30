// RDNA/ROCm flash-attention policy layer -- the BODIES.  See fattn-rdna-policy.cuh for why they live in
// a translation unit of their own (a policy edit must not recompile the 171 flash-attention instance
// translation units) and wip/fa-tu-decoupling/ for the campaign and its measurements.
//
// This TU is the only one that compiles the policy, and therefore the only one that needs what the
// bodies use but the declarations do not: `FATTN_KQ_STRIDE` and
// `ggml_cuda_flash_attn_ext_has_mask` (both fattn-common.cuh).
#include "fattn-common.cuh"
#include "fattn-rdna-policy.cuh"

#include <algorithm>
#include <cstdint>


bool ggml_cuda_fattn_type_pair_compiled(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:     return GGML_CUDA_FA_F16_F16;
        case GGML_TYPE_BF16:    return GGML_CUDA_FA_BF16_BF16;
        default:                return false;
    }
}

// The ggml_type a native code stands for (FATTN_KV_NATIVE_NONE -> F16, i.e. the staged type).
bool ggml_cuda_fattn_kv_pair_native_host(int cc, ggml_type type_k, ggml_type type_v) {
}
