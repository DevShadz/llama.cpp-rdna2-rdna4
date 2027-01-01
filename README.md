# llama.cpp-rdna2-rdna4

<div align="center">

**Windows ROCm / HIP Fork of `llama.cpp` Optimized for AMD RDNA2 & RDNA4 GPUs**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

> **Fork lineage:** Based on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`6a72ead81` + selected Dec 21 ports) and [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) (`r685`, base commit `a6cfdf590`), with additional RDNA2 (`gfx1030`/`gfx1031`/`gfx1032`), RDNA4 (`gfx1200`/`gfx1201`), MoE preshuffling/caching, multi-GPU Windows ROCm, and Qwen4 (`qwen4exp`) decode/prefill/MTP optimizations through commit `17a03ffc2`.

---

## Key Optimizations in This Fork

### RDNA2 (`gfx1030` / `gfx1031` / `gfx1032`)
- **RDNA2 MMQ Matrix / Integer-Dot Path (`v_dot4_i32_i8`):** Direct-Y `s_load_dwordx8` activation loading, unpacked `Q4_K`/`Q5_K` tiles, synced `r685` SRAM layouts (`mmq-config-rdna2.cuh`, `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`), and multi-row `router_rpb=8`.
- **Custom RDNA2 FlashAttention (`fattn-rdna2.cuh`):** Dedicated wave32/DPP/permlane FlashAttention kernel utilizing `v_dot8` (`__builtin_amdgcn_sdot8`) and conflict-free LDS layouts for `F16`, `Q8_0`, `Q4_0`, and `Q4_1` KV caches.
- **QSA & Decode Fusions:** RDNA2 QSA lightning-indexer acceleration (`lightning-indexer.cu`) with derived QSA mask & 32K sparse decode crossover; `routed-compact` MoE MMQ (`mmq.cu`), `vec4` GDN decode fast path (`gated_delta_net.cu`), `hc-mix` `exact_nw=2`, `gdn_lds_ng` 2-CTA `H>=32`, `cat_reorder`, and fused `conv-store` (`gdn-conv.cu`, `mmvq-moe.cu`).

### RDNA4 (`gfx1200` / `gfx1201`)
- **32-Element `VDR4` MMVQ Kernels:** Default-enabled `GGML_HIP_RDNA4_Q4K_DENSE_VDR4`, `GGML_HIP_RDNA4_Q5K_DENSE_VDR4`, `GGML_HIP_RDNA4_Q6K_DENSE_VDR4`, and `GGML_HIP_RDNA4_Q4K_MOE_VDR4` (`ggml/src/ggml-hip/CMakeLists.txt`).
- **MMQ & WMMA Tuning:** Hoisted MMQ `Q8_0` `dA` scale loads, extended `rows_per_warp=32` (`Q5_K`/`Q8_0`/`IQ4_XS`/`IQ4_NL`), bit-exact `0x4B400000` WMMA bias in `mkq`/`mmb`, RDNA4 WMMA Gated-Delta-Net enablement (`gated-delta-net-mma.cu`), and fused MoE router + top-k kernel (`GGML_CUDA_ROUTER_TOPK_RDNA4`, `topk-moe.cu`).

### MoE, Dense Decode & Weight Preshuffling (RDNA2 + RDNA4)
- **In-Place Wave32 SoA Preshuffling:** Load-time in-place Wave32 SoA preshuffling for `IQ4_XS` MoE experts paired with pure-SoA `glu_lds_lane` and a single router fence.
- **64-Col Register-Resident Lane-Dot Kernels (`mmvq.cu`, `mmvq-moe.cu`):** 1-token dense lane-dot GEMV (`rpb=4` for `K=2048`, `rpb=2` for `K>2048`), 1-token dense lane-dot `row_concat` (`CAT rpb=2`), and 4-warp × 8-row ping-pong lane-dot MoE GLU + `RPL=1..8` down streaming with direct `Q4_K`/`Q5_K` `ds_y` reads (also enabled for cached MoE tables).
- **Asymmetric Multi-GPU MoE Caching & CPU-Miss Pool:** Per-device asymmetric caching policy with WDDM commit guard, physical-core-capped AVX2/F16C 4-row `IQ4_XS`/`IQ4_NL`/`Q5_K` CPU-miss fallback pool, async slow-link promotion with USB4 hysteresis (`8/4/96`), ABBA probe bypass, and pool L1 sizing.

### Multi-GPU, Windows ROCm & Qwen4 (`qwen4exp`)
- **Bandwidth-Weighted Dual-GPU Splits:** Zero-copy split `output.weight` (`54/46`) with overlapped zero-input GPU splits, cross-layer Bresenham rounding for asymmetric 2-GPU `-sm tensor` FFN/MoE splits, and split `qwen4exp` shared experts fused into MoE AllReduce + 1-way broadcast.
- **Qwen4 Architecture, PLE & Built-in MTP (`blk.40`):** Adjacent QKV emissions, fused `beta_alpha` / `HC_COMBINE + HC_MIX` + shared-expert gate folding (`hc-mix.cu`), fused `qwen4exp` PLE gate+norm+residual add (`ple-conv.cu`); built-in MTP split-`output.weight` support with 2-lane `LLAMA_MTP_DEV_GREEDY` mapped device argmax (including contiguous `ggml_reshape_2d` views for `--spec-draft-mtp-vocab`), split-head `mtp_draft_vocab` gathering, and `sched_reserve()` pre-reservation.
- **Low-Overhead HIP Execution & Upstream Ports:** HIP single-graph capture (`GGML_HIP_GRAPHS`), multi-layout `gallocr` graph cache (`ggml-alloc.c`), per-copy event ring, `own_stream` async input ring, `GGML_SCHED_SPLIT_TIMING=1` profiling (`ggml-cuda.cu`, `ggml-backend.cpp`), plus selected post-`6a72ead81` upstream ports (`#35314`, `#35378`, `#35371`).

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
.\llama-server.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf -dev ROCm0,ROCm1 -sm layer -ts 68,32 -fit off -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080
```

### CLI, Built-in Qwen4 MTP & Benchmark

```powershell
# Interactive / single completion
.\llama-cli.exe -m .\models\model.gguf -dev ROCm0 -fa on -p "Explain wave32 DPP reductions on RDNA2."

# Dual-GPU Qwen4 with built-in MTP (blk.40, n_max=3 full split vocab)
# Note: -b 16 -ub 16 avoids a pre-existing ub >= 17 prefill issue on Qwen4-35B-A3B-UD-IQ4_XS in llama-cli
.\llama-cli.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf -sm layer -ts 68,32 -fit off -fa on -ctk q8_0 -ctv q8_0 -b 16 -ub 16 --reasoning off --spec-type draft-mtp --spec-draft-n-max 3 -p "Write a C++20 lock-free SPSC ring buffer."

# Benchmark without speculative decoding / MTP (raw batch=1)
.\llama-bench.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf -ngl 99 -sm layer -ts 68/32 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 256 -r 3
```

---

## Verified Benchmark Snapshot

Measured on Windows 11 with `Qwen4-35B-A3B-UD-IQ4_XS` (`ROCm0` = RX 9060 XT 16 GB via USB4, `ROCm1` = RX 6700S 8 GB via PCIe 4.0 x8, `-sm layer -ts 68,32 -ctk q8_0 -ctv q8_0 -fa on`):

### 1. Raw `batch=1` (No MTP / Speculative Decoding)
- **Decode (`llama-bench tg256`):** **`78.3–80.2 tok/s`** (`~84–85%` of sustained dual-GPU GDDR6 roofline; up from `~52 tok/s` initial baseline).
- **Prefill (`llama-bench pp512`):** **`1839–1883 tok/s`** (`-sm layer`) / **`~1597 tok/s`** (`-sm tensor`).

### 2. Built-in Qwen4 MTP Speculative Decoding (`blk.40`, `llama-cli -n 512 -b 16 -ub 16 --temp 0 --seed 42 --reasoning off`)
| Workload | Raw `batch=1` | MTP Mode | Effective `t/s` | Accept % / Mean Len | Timing (`ver/rd` / `dg/rd`) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| C++20 SPSC Code | `76.16 t/s` | `draft-mtp --spec-draft-n-max 3` (full split vocab) | **`87.17–88.46 t/s`** | `62.2%` / `2.87` | `25.2 ms` / `7.7 ms` |
| Technical Prose | `66.60 t/s` | `draft-mtp-adaptive --spec-draft-n-max 3` | **`70.99 t/s`** | `43.2%` / `2.30` | `24.7 ms` / `7.8 ms` |

*(On `Qwen4-35B-A3B` MoE, `T=4` verify reads ~22–26 unique routed experts/layer vs 8 at `T=1`, so verify takes `~25 ms/round` vs `~7.7 ms/round` to draft 3 tokens with 2-lane `LLAMA_MTP_DEV_GREEDY`; `--spec-draft-mtp-vocab 32768` cuts draft time further to `5.2 ms/round`.)*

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
