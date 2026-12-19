[CmdletBinding()]
param(
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { $env:HIP_PATH }),
    [string[]]$Archs = @("gfx1030", "gfx1031", "gfx1032", "gfx1200", "gfx1201", "gfx1200;gfx1032"),
    [int]$Jobs = 8,
    [string]$NinjaPath = "",
    [switch]$UnifiedAllArch,
    [switch]$BuildUiFromSource,
    [switch]$SkipPackaging
)

$ErrorActionPreference = "Stop"

if ($UnifiedAllArch) {
    $Archs = @("gfx1030", "gfx1031", "gfx1032", "gfx1033;gfx1034;gfx1035;gfx1036", "gfx1200", "gfx1201")
}

if ([string]::IsNullOrWhiteSpace($RocmPath)) {
    throw "ROCM_PATH is not set. Pass -RocmPath or set `$env:ROCM_PATH before running this script."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RocmNorm = (Resolve-Path $RocmPath).Path -replace "\\", "/"
$ClangC   = "$RocmNorm/lib/llvm/bin/clang.exe"
$ClangCxx = "$RocmNorm/lib/llvm/bin/clang++.exe"

if (-not (Test-Path $ClangC) -or -not (Test-Path $ClangCxx)) {
    throw "HIP LLVM compilers not found under '$RocmNorm/lib/llvm/bin'."
}

if (-not (Get-Command rc.exe -ErrorAction SilentlyContinue) -or [string]::IsNullOrWhiteSpace($env:INCLUDE)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
        if ($vsInstall) {
            $vsDevCmd = Join-Path $vsInstall "Common7\Tools\VsDevCmd.bat"
            if (Test-Path $vsDevCmd) {
                $envDump = & cmd.exe /d /s /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 -no_logo >nul && set"
                foreach ($line in $envDump) {
                    $eq = $line.IndexOf("=")
                    if ($eq -gt 0) {
                        $k = $line.Substring(0, $eq)
                        $v = $line.Substring($eq + 1)
                        [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
                    }
                }
            }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($NinjaPath)) {
    $ninjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($ninjaCmd) {
        $NinjaPath = $ninjaCmd.Source
    } else {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $vswhere) {
            $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
            if ($vsInstall) {
                $candidate = Join-Path $vsInstall "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
                if (Test-Path $candidate) {
                    $NinjaPath = $candidate
                }
            }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($NinjaPath) -or -not (Test-Path $NinjaPath)) {
    throw "Ninja executable not found. Add ninja to PATH or pass -NinjaPath."
}
$NinjaNorm = (Resolve-Path $NinjaPath).Path -replace "\\", "/"

$OrigRocmPath = $env:ROCM_PATH
$DeviceLibDir = "$RocmNorm/lib/llvm/amdgcn/bitcode"
if (-not $BuildUiFromSource -and [string]::IsNullOrWhiteSpace($env:HF_UI_VERSION)) {
    $env:HF_UI_VERSION = "latest"
}

$ReleaseDir = Join-Path $RepoRoot "release"
if (-not (Test-Path $ReleaseDir)) {
    New-Item -ItemType Directory -Path $ReleaseDir | Out-Null
}

function Get-ArchTag([string]$Target) {
    return ($Target -replace ";", "-")
}

$CoreTargets = @(
    "ggml-hip",
    "ggml",
    "ggml-base",
    "ggml-cpu",
    "llama",
    "llama-common",
    "mtmd",
    "llama-server",
    "llama-cli",
    "llama-completion",
    "llama-bench",
    "llama-quantize",
    "llama-perplexity",
    "llama-gguf-split",
    "llama-app"
)
if ($UnifiedAllArch) {
    $CoreTargets += "ggml-hip-arch"
}

$PrimaryArch = $Archs[0]
$PrimaryBuildDir = Join-Path $RepoRoot ("build-rel-" + $(if ($UnifiedAllArch) { "dl-" } else { "" }) + (Get-ArchTag $PrimaryArch))

foreach ($arch in $Archs) {
    $tag = Get-ArchTag $arch
    $buildDir = Join-Path $RepoRoot ("build-rel-" + $(if ($UnifiedAllArch) { "dl-" } else { "" }) + $tag)

    Write-Host "=== Configuring $tag ($arch) ==="
    $cmakeArgs = @(
        "-S", $RepoRoot,
        "-B", $buildDir,
        "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=$NinjaNorm",
        "-DCMAKE_C_COMPILER=$ClangC",
        "-DCMAKE_CXX_COMPILER=$ClangCxx",
        "-DCMAKE_PREFIX_PATH=$RocmNorm",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_HIP=ON",
        "-DGGML_HIP_NO_VMM=ON",
        "-DGGML_HIP_GRAPHS=ON",
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX2=ON",
        "-DGGML_FMA=ON",
        "-DGGML_F16C=ON",
        "-DGPU_TARGETS=$arch",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_MTMD=OFF"
    )

    if ($UnifiedAllArch) {
        $cmakeArgs += "-DGGML_BACKEND_DL=ON"
    }

    if ($BuildUiFromSource) {
        $cmakeArgs += @("-DLLAMA_BUILD_UI=ON", "-DLLAMA_USE_PREBUILT_UI=OFF")
    } else {
        $cmakeArgs += @("-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=ON")
    }

    $env:ROCM_PATH = $RocmNorm
    & cmake @cmakeArgs
    $cfgExit = $LASTEXITCODE
    if (Test-Path $DeviceLibDir) {
        # AMD Clang on Windows locates <rocm>/lib/llvm/amdgcn/bitcode relative to clang++ when ROCM_PATH is unset.
        Remove-Item Env:ROCM_PATH -ErrorAction SilentlyContinue
    } else {
        $env:ROCM_PATH = $OrigRocmPath
    }
    if ($cfgExit -ne 0) {
        throw "CMake configure failed for $tag"
    }

    if ($arch -eq $PrimaryArch) {
        Write-Host "=== Building host tools, WebUI, and ggml-hip for $tag ==="
        & cmake --build $buildDir --target @CoreTargets -j $Jobs
    } else {
        Write-Host "=== Building ggml-hip for $tag ==="
        & cmake --build $buildDir --target ggml-hip -j $Jobs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed for $tag"
    }
}

if (-not $SkipPackaging) {
    $PrimaryBin = Join-Path $PrimaryBuildDir "bin"
    $CommonFiles = @(
        "llama.exe",
        "llama-server.exe",
        "llama-cli.exe",
        "llama-completion.exe",
        "llama-bench.exe",
        "llama-quantize.exe",
        "llama-perplexity.exe",
        "llama-gguf-split.exe",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cpu.dll",
        "llama.dll",
        "llama-common.dll",
        "mtmd.dll",
        "llama-server-impl.dll",
        "llama-cli-impl.dll",
        "llama-completion-impl.dll",
        "llama-bench-impl.dll",
        "llama-quantize-impl.dll",
        "llama-perplexity-impl.dll",
        "llama-batched-bench-impl.dll",
        "llama-fit-params-impl.dll"
    )

    if ($UnifiedAllArch) {
        $stageDir = Join-Path $ReleaseDir "stage-all"
        if (Test-Path $stageDir) {
            Remove-Item -Recurse -Force $stageDir
        }
        New-Item -ItemType Directory -Path $stageDir | Out-Null

        foreach ($f in ($CommonFiles + "ggml-hip-arch.dll")) {
            $src = Join-Path $PrimaryBin $f
            if (-not (Test-Path $src)) {
                throw "Missing required release binary: $src"
            }
            Copy-Item $src (Join-Path $stageDir $f) -Force
        }

        foreach ($arch in $Archs) {
            $tag = Get-ArchTag $arch
            $hipDll = Join-Path (Join-Path $RepoRoot ("build-rel-dl-" + $tag)) "bin\ggml-hip.dll"
            if (-not (Test-Path $hipDll)) {
                throw "Missing arch plugin ggml-hip.dll: $hipDll"
            }
            Copy-Item $hipDll (Join-Path $stageDir "ggml-hip-$tag.dll") -Force
        }

        Copy-Item (Join-Path $RepoRoot "README.md") (Join-Path $stageDir "README.md") -Force
        Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $stageDir "LICENSE") -Force

        $zipName = "llama-cpp-rdna2-rdna4-win-rocm-all.zip"
        $zipPath = Join-Path $ReleaseDir $zipName
        if (Test-Path $zipPath) {
            Remove-Item -Force $zipPath
        }

        Write-Host "=== Packaging $zipName ==="
        & tar.exe -a -c -f $zipPath -C $stageDir .
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create archive $zipPath"
        }

        Remove-Item -Recurse -Force $stageDir
        $hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
        $SumPath = Join-Path $ReleaseDir "SHA256SUMS.txt"
        "$hash  $zipName" | Set-Content -Encoding Ascii $SumPath
        Write-Host "Unified release archive and SHA256SUMS.txt written to $ReleaseDir"
    } else {
        $SumLines = @()
        foreach ($arch in $Archs) {
            $tag = Get-ArchTag $arch
            $stageDir = Join-Path $ReleaseDir ("stage-" + $tag)
            if (Test-Path $stageDir) {
                Remove-Item -Recurse -Force $stageDir
            }
            New-Item -ItemType Directory -Path $stageDir | Out-Null

            foreach ($f in $CommonFiles) {
                $src = Join-Path $PrimaryBin $f
                if (-not (Test-Path $src)) {
                    throw "Missing required release binary: $src"
                }
                Copy-Item $src (Join-Path $stageDir $f) -Force
            }

            $hipDll = Join-Path (Join-Path $RepoRoot ("build-rel-" + $tag)) "bin\ggml-hip.dll"
            if (-not (Test-Path $hipDll)) {
                throw "Missing arch ggml-hip.dll: $hipDll"
            }
            Copy-Item $hipDll (Join-Path $stageDir "ggml-hip.dll") -Force
            Copy-Item (Join-Path $RepoRoot "README.md") (Join-Path $stageDir "README.md") -Force
            Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $stageDir "LICENSE") -Force

            $zipName = "llama-cpp-rdna2-rdna4-win-rocm-$tag.zip"
            $zipPath = Join-Path $ReleaseDir $zipName
            if (Test-Path $zipPath) {
                Remove-Item -Force $zipPath
            }

            Write-Host "=== Packaging $zipName ==="
            & tar.exe -a -c -f $zipPath -C $stageDir .
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to create archive $zipPath"
            }

            Remove-Item -Recurse -Force $stageDir
            $hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
            $SumLines += "$hash  $zipName"
        }

        $SumPath = Join-Path $ReleaseDir "SHA256SUMS.txt"
        $SumLines | Set-Content -Encoding Ascii $SumPath
        Write-Host "Release archives and SHA256SUMS.txt written to $ReleaseDir"
    }
}
