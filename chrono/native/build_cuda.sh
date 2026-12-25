#!/usr/bin/env bash
# Turnkey Linux NVIDIA CUDA build for Chrono GPU Simulator & PPO Runtime (CUDA sm_75..sm_120)
# Auto-detects live GPU SM (including NVIDIA RTX PRO 6000 Blackwell sm_120, H100 sm_90, L4 sm_89, A100 sm_80)
# and builds native SASS fatbin + portable PTX fallback + zero-OpenMP host .so libraries.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH. Install CUDA Toolkit or add /usr/local/cuda/bin to PATH." >&2
    exit 1
fi

NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9]\+\)\.\([0-9]\+\).*/\1.\2/p' | head -n 1)"
echo "Detected nvcc ${NVCC_VER:-unknown} at $(command -v nvcc)"

# Query exact architectures supported by this nvcc installation (handles CUDA 11.x..12.8+ / Blackwell sm_120!)
SUPPORTED_ARCHS="$(nvcc --list-gpu-code 2>/dev/null || true)"
has_arch() {
    local a="$1"
    if [ -n "$SUPPORTED_ARCHS" ]; then
        echo "$SUPPORTED_ARCHS" | grep -qx "$a"
    else
        return 1
    fi
}

# Detect live GPU compute capability (e.g. 12.0 -> 120 for RTX PRO 6000 Blackwell!)
LIVE_CAP=""
if [ -z "${CUDA_ARCH:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    LIVE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
    if [ -n "$LIVE_CAP" ]; then
        echo "Detected live NVIDIA GPU compute capability: sm_${LIVE_CAP}"
    fi
fi

GENCODES=()
PTX_ARCH="compute_80"

if [ -n "${CUDA_ARCH:-}" ]; then
    CAP_NUM="${CUDA_ARCH#sm_}"
    CAP_NUM="${CAP_NUM#compute_}"
    if has_arch "sm_${CAP_NUM}"; then
        GENCODES+=(-gencode "arch=compute_${CAP_NUM},code=sm_${CAP_NUM}" -gencode "arch=compute_${CAP_NUM},code=compute_${CAP_NUM}")
        PTX_ARCH="compute_${CAP_NUM}"
    else
        echo "WARNING: nvcc ${NVCC_VER} does not support sm_${CAP_NUM}; falling back to highest supported PTX for JIT."
    fi
fi

if [ ${#GENCODES[@]} -eq 0 ]; then
    if [ -n "$LIVE_CAP" ] && has_arch "sm_${LIVE_CAP}"; then
        echo "Building native SASS + PTX for live GPU: sm_${LIVE_CAP}"
        GENCODES+=(-gencode "arch=compute_${LIVE_CAP},code=sm_${LIVE_CAP}" -gencode "arch=compute_${LIVE_CAP},code=compute_${LIVE_CAP}")
        PTX_ARCH="compute_${LIVE_CAP}"
    else
        if [ -n "$LIVE_CAP" ]; then
            echo "Note: nvcc ${NVCC_VER} does not natively list sm_${LIVE_CAP}; embedding highest supported SASS + portable PTX for driver JIT."
        fi
        HIGHEST_CAP="80"
        for cap in 75 80 86 89 90 100 103 120; do
            if has_arch "sm_${cap}"; then
                GENCODES+=(-gencode "arch=compute_${cap},code=sm_${cap}")
                HIGHEST_CAP="$cap"
            fi
        done
        if [ ${#GENCODES[@]} -eq 0 ]; then
            # Fallback if --list-gpu-code was unavailable on older nvcc
            GENCODES+=(-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86)
            HIGHEST_CAP="80"
        fi
        GENCODES+=(-gencode "arch=compute_${HIGHEST_CAP},code=compute_${HIGHEST_CAP}")
        PTX_ARCH="compute_${HIGHEST_CAP}"
    fi
fi

echo "GENCODES: ${GENCODES[*]} | PTX_ARCH: ${PTX_ARCH}"

echo "Compiling CUDA kernels & C++20 host libraries in parallel (zero OpenMP, dynamic libcuda.so.1)..."
pids=()
if [ "${CHRONO_FAST_BUILD:-0}" = "1" ]; then
    # Fast single-arch Colab/dev mode: fatbin embeds both live SASS + PTX fallback; compile targets concurrently
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/gpu_physics.gpu" -o "$DIR/chrono_physics_cuda.fatbin" &
    pids+=($!)
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/chrono_all.gpu" -o "$DIR/chrono_all_cuda.fatbin" &
    pids+=($!)
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.fatbin" &
    pids+=($!)
else
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/gpu_physics.gpu" -o "$DIR/chrono_physics_cuda.fatbin" &
    pids+=($!)
    nvcc -x cu -std=c++17 --ptx -O3 -arch="$PTX_ARCH" "$DIR/gpu_physics.gpu" -o "$DIR/chrono_physics_cuda.ptx" &
    pids+=($!)
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/chrono_all.gpu" -o "$DIR/chrono_all_cuda.fatbin" &
    pids+=($!)
    nvcc -x cu -std=c++17 --ptx -O3 -arch="$PTX_ARCH" "$DIR/chrono_all.gpu" -o "$DIR/chrono_all_cuda.ptx" &
    pids+=($!)
    nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.fatbin" &
    pids+=($!)
    nvcc -x cu -std=c++17 --ptx -O3 -arch="$PTX_ARCH" "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.ptx" &
    pids+=($!)
fi

g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_physics_host.cpp" -ldl -o "$DIR/libchrono_physics_host.so" &
pids+=($!)
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_ppo_host.cpp" -ldl -o "$DIR/libchrono_ppo_host.so" &
pids+=($!)

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "Linux CUDA Chrono build complete:"
ls -lh "$DIR"/chrono_all_cuda.fatbin "$DIR"/chrono_physics_cuda.fatbin "$DIR"/chrono_blas_cuda.fatbin "$DIR"/libchrono_ppo_host.so "$DIR"/libchrono_physics_host.so
