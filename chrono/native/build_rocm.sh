#!/usr/bin/env bash
# Turnkey Linux AMD ROCm/HIP build for Chrono (RDNA2/3/4, CDNA MI250/MI300, AMD Radeon 680M/780M/890M iGPUs)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HIPCC="${HIPCC:-clang++}"
if ! command -v "$HIPCC" >/dev/null 2>&1; then
    if [ -x /opt/rocm/llvm/bin/clang++ ]; then
        HIPCC=/opt/rocm/llvm/bin/clang++
    else
        echo "ERROR: ROCm clang++ not found. Install ROCm or set HIPCC=/path/to/clang++." >&2
        exit 1
    fi
fi

ARCHS="${ROCM_ARCHS:-gfx1032 gfx1035 gfx1100 gfx1103 gfx1200 gfx942}"
echo "Using ROCm compiler: $HIPCC | Targets: $ARCHS"

for arch in $ARCHS; do
    echo "Compiling gpu_physics.gpu -> chrono_physics_${arch}.hsaco ..."
    "$HIPCC" -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter "$DIR/gpu_physics.gpu" -o "$DIR/chrono_physics_${arch}.hsaco"
    echo "Compiling chrono_all.gpu -> chrono_all_${arch}.hsaco ..."
    "$HIPCC" -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter "$DIR/chrono_all.gpu" -o "$DIR/chrono_all_${arch}.hsaco"
    echo "Compiling gpu_blas.gpu -> chrono_blas_${arch}.hsaco ..."
    "$HIPCC" -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_${arch}.hsaco"
done

echo "Compiling host shared libraries (C++20, zero OpenMP, dynamic libamdhip64.so)..."
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_physics_host.cpp" -ldl -o "$DIR/libchrono_physics_host.so"
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_ppo_host.cpp" -ldl -o "$DIR/libchrono_ppo_host.so"

echo "Linux ROCm Chrono build complete:"
ls -lh "$DIR"/chrono_*_*.hsaco "$DIR"/libchrono_physics_host.so "$DIR"/libchrono_ppo_host.so
