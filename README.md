# llama.cpp-rdna2-rdna4

<div align="center">

**Windows ROCm / HIP Fork of `llama.cpp` Optimized for AMD RDNA2 & RDNA4 GPUs**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

> **Fork lineage:** Based on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) (`r545`, base commit `5c0a68813`), with additional RDNA2 (`gfx1030`/`gfx1031`/`gfx1032`), RDNA4 (`gfx1200`/`gfx1201`), multi-GPU Windows ROCm, and Qwen4 (`qwen4exp`) decode/prefill optimizations plus selected upstream fixes.

---

## Key Optimizations in This Fork

### RDNA2 (`gfx1030` / `gfx1031` / `gfx1032`)
- **RDNA2 MMQ Matrix / Integer-Dot Path (`v_dot4_i32_i8`):** Direct-Y activation loading, unpacked `Q4_K`/`Q5_K` tiles, and tuned 8-wave `J=64` MMQ configurations (`mmq-config-rdna2.cuh`, `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`).
- **Custom RDNA2 FlashAttention (`fattn-rdna2.cuh`):** Dedicated wave32/DPP/permlane FlashAttention kernel utilizing `v_dot8` (`__builtin_amdgcn_sdot8`) and conflict-free LDS layouts for `F16`, `Q8_0`, `Q4_0`, and `Q4_1` KV caches.
- **MoE & Decode Fusions:** Enabled `routed-compact` MoE MMQ for RDNA2 (`mmq.cu`), RDNA2 `vec4` GDN decode fast path (`gated_delta_net.cu`), RDNA2 QSA lightning-indexer acceleration (`lightning-indexer.cu`), and RDNA2 GDN/MoE decode fusions (`gdn-conv.cu`, `mmvq-moe.cu`).

### RDNA4 (`gfx1200` / `gfx1201`)
- **32-Element `VDR4` MMVQ Kernels:** Default-enabled `GGML_HIP_RDNA4_Q4K_DENSE_VDR4`, `GGML_HIP_RDNA4_Q5K_DENSE_VDR4`, `GGML_HIP_RDNA4_Q6K_DENSE_VDR4`, and `GGML_HIP_RDNA4_Q4K_MOE_VDR4` (`ggml/src/ggml-hip/CMakeLists.txt`).
- **WMMA & Router Fusion:** RDNA4 WMMA Gated-Delta-Net enablement (`gated-delta-net-mma.cu`) and fused MoE router + top-k kernel (`GGML_CUDA_ROUTER_TOPK_RDNA4`, `topk-moe.cu`).

### Multi-GPU, Windows ROCm & Qwen4 (`qwen4exp`)
- **Low-Overhead HIP Execution:** HIP single-graph capture support (`GGML_HIP_GRAPHS`), multi-layout `gallocr` graph cache (`ggml-alloc.c`), per-copy event ring, and `own_stream` async input ring (`ggml-cuda.cu`, `ggml-backend.cpp`).
- **Qwen4 Architecture & PLE:** Adjacent QKV emissions, fused `beta_alpha` / `HC_COMBINE + HC_MIX` + shared-expert gate folding (`hc-mix.cu`), PLE decode reshape, direct BF16 PLE conv (`#34164`), and HC norm pinning to layer device (`#34461`).
- **Selected Upstream Fixes & Tune-ups:** LLVM 21 GDN-MMA segfault fix (`#34354`), `n_expert_used == 1` `mm_ids_helper` specialization (`#34581`), contiguous `MUL_MAT_ID` expert tiles (`#34805`), zero-size async read guard (`#33709`), in-place op backend scheduling (`#33716`), and view-parent reuse in `ggml-alloc` (`#34030`).

---

## Pre-built Windows Release Packages

Each release `.zip` is a portable x86-64 (AVX2 + FMA + F16C) build with embedded Llama Chat WebUI (`llama-server.exe`).

### Unified All-Arch RDNA2 + RDNA4 Build (Recommended)
`llama-cpp-rdna2-rdna4-win-rocm-all.zip` uses dynamic per-architecture HIP backend loading (`GGML_BACKEND_DL=ON` + `ggml-hip-arch.dll`) to stay well under the Windows PE/COFF 2 GiB relocation limit while covering **all 9 ROCm RDNA2 & RDNA4 architectures** in one download. At startup, `ggml.dll` probes visible GPUs via the tiny `ggml-hip-arch.dll` (~10 KB, no device code) and loads **only** the matching `ggml-hip-*.dll` plugin(s):

- `ggml-hip-gfx1030.dll` — Navi 21 (RX 6800 / 6800 XT / 6900 XT / 6950 XT / PRO W6800)
- `ggml-hip-gfx1031.dll` — Navi 22 (RX 6700 / 6700 XT / 6750 XT / 6800M)
- `ggml-hip-gfx1032.dll` — Navi 23 (RX 6600 / 6600 XT / 6650 XT / 6700S / 6800S)
- `ggml-hip-gfx1033-gfx1034-gfx1035-gfx1036.dll` — Van Gogh, Navi 24 (RX 6400 / 6500 XT), Rembrandt (680M / 660M), Raphael / Mendocino iGPUs
- `ggml-hip-gfx1200.dll` — Navi 44 (RX 9060 / 9060 XT)
- `ggml-hip-gfx1201.dll` — Navi 48 (RX 9070 / 9070 XT / RX 9070 GRE / Radeon AI PRO R9700)

### Individual Per-Architecture Packages

| Archive | Target Arch | Supported AMD GPUs |
| :--- | :--- | :--- |
| `llama-cpp-rdna2-rdna4-win-rocm-all.zip` | **All RDNA2 + RDNA4** | `gfx1030`–`gfx1036`, `gfx1200`–`gfx1201` (dynamic plugin loader) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1030.zip` | `gfx1030` | Radeon RX 6800 / 6800 XT / 6900 XT / 6950 XT / PRO W6800 (Navi 21) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1031.zip` | `gfx1031` | Radeon RX 6700 XT / 6750 XT / 6700 (Navi 22) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1032.zip` | `gfx1032` | Radeon RX 6600 / 6600 XT / 6650 XT / 6700S / 6800S (Navi 23) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1200.zip` | `gfx1200` | Radeon RX 9060 / 9060 XT (Navi 44) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1201.zip` | `gfx1201` | Radeon RX 9070 / 9070 XT (Navi 48) |
| `llama-cpp-rdna2-rdna4-win-rocm-gfx1200-gfx1032.zip` | `gfx1200;gfx1032` | Dual-GPU combo (e.g., RX 9060 XT + RX 6700S) |

---

## Runtime Requirements (Windows)

1. **CPU:** x86-64 processor with AVX2, FMA, and F16C support.
2. **AMD ROCm / HIP Runtime:** Installed AMD HIP SDK / ROCm runtime on Windows with `amdhip64_7.dll`, `hipblas.dll`, and `rocblas.dll` reachable on `PATH` (for example, `$env:ROCM_PATH\bin`).
3. **Compatible AMD Adrenalin / HIP Driver** matching your ROCm installation.

---

## Recommended Usage

Add your ROCm `bin` directory to `PATH` before launching if it is not already in the system `PATH`:

```powershell
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
```

### Single-GPU or Dual-GPU Server (with WebUI)

```powershell
# Launch OpenAI-compatible API + embedded Llama Chat WebUI
.\llama-server.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf -dev ROCm0,ROCm1 -sm layer -ts 75,25 -fit off -fa on -ctk q4_0 -ctv q4_0 --host 127.0.0.1 --port 8080
```

### CLI & Benchmark

```powershell
# Interactive / single completion
.\llama-cli.exe -m .\models\model.gguf -dev ROCm0 -fa on -p "Explain wave32 DPP reductions on RDNA2."

# Benchmark without speculative decoding / MTP
.\llama-bench.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf -dev ROCm0/ROCm1 -sm layer -ts 75/25 -fa 1 -ctk q4_0 -ctv q4_0 -b 2048 -ub 256
```

---

## Verified Benchmark Snapshot

Measured on Windows (dual-GPU `-sm layer`, `-fa 1 -ctk q4_0 -ctv q4_0`, **no MTP / speculative decoding**), `Qwen4-35B-A3B-UD-IQ4_XS` (`ROCm0` = RX 9060 XT 16 GB via USB4, `ROCm1` = RX 6700S 8 GB via PCIe 4.0 x8):

- **Decode (`tg256`):** `~52–53 tok/s` (`~52.79–53.11 tok/s`) with fused hyper-connections + shared-expert folding (`~653` GPU kernel launches/token across both GPUs).

---

## Building from Source (Windows ROCm / HIP)

Ensure `cmake`, `ninja`, and the AMD ROCm/HIP SDK (`$env:ROCM_PATH`) are installed, then run from the repository root:

```powershell
# Individual per-architecture packages
.\scripts\build-release-win-rocm.ps1

# Unified all-RDNA2 + all-RDNA4 dynamic-backend package (GGML_BACKEND_DL=ON)
.\scripts\build-release-win-rocm.ps1 -UnifiedAllArch
```

Or configure manually with relative paths:

```powershell
$rocm = $env:ROCM_PATH
cmake -S . -B build-hip -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER="$rocm/lib/llvm/bin/clang.exe" `
  -DCMAKE_CXX_COMPILER="$rocm/lib/llvm/bin/clang++.exe" `
  -DCMAKE_PREFIX_PATH="$rocm" `
  -DBUILD_SHARED_LIBS=ON `
  -DGGML_HIP=ON `
  -DGGML_HIP_NO_VMM=ON `
  -DGGML_HIP_GRAPHS=ON `
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON `
  -DGPU_TARGETS="gfx1200;gfx1032" `
  -DLLAMA_USE_PREBUILT_UI=ON
cmake --build build-hip -j 8
```

---

## Upstream Documentation & Acknowledgements

- Upstream `llama.cpp` repository: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- RDNA optimization base: [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
- Upstream guides: [Build Guide](docs/build.md) | [Multi-GPU Usage](docs/multi-gpu.md) | [llama-server](tools/server/README.md) | [Performance Tips](docs/development/token_generation_performance_tips.md)
- Licensed under the [MIT License](LICENSE).
