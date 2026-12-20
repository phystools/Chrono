#!/usr/bin/env bash
# build_metal.sh — Build Chrono Native Apple Silicon Metal 3/4 Runtime (.dylib + optional .metallib)
# Works on BOTH Command-Line-Tools-only Macs (runtime .metal + MTLBinaryArchive cache) AND full Xcode Macs!
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

CXX="${CXX:-clang++}"
COMMON_FLAGS=(-O3 -mcpu=native -std=c++20 -fPIC -Wall -Wno-unused-function)
FRAMEWORKS=(-framework Metal -framework Foundation -framework MetalPerformanceShaders -framework IOKit)

echo "=== Chrono Apple Silicon Metal 3/4 Build ==="
echo "Compiler: $($CXX --version | head -n 1)"

echo "Compiling metal_backend.o (Objective-C++ ARC)..."
"$CXX" "${COMMON_FLAGS[@]}" -ObjC++ -fobjc-arc -c metal_backend.mm -o metal_backend.o

echo "Compiling libchrono_physics_host.dylib (chrono_physics_host.cpp + metal_backend.o)..."
"$CXX" "${COMMON_FLAGS[@]}" -shared \
    chrono_physics_host.cpp metal_backend.o \
    "${FRAMEWORKS[@]}" \
    -o libchrono_physics_host.dylib

echo "Compiling libchrono_ppo_host.dylib (chrono_ppo_host.cpp + metal_backend.o)..."
"$CXX" "${COMMON_FLAGS[@]}" -shared \
    chrono_ppo_host.cpp metal_backend.o \
    "${FRAMEWORKS[@]}" \
    -o libchrono_ppo_host.dylib

rm -f metal_backend.o

# Optional offline dual .metallib precompilation if full Xcode (`xcrun -sdk macosx metal`) is installed
if xcrun -sdk macosx -f metal >/dev/null 2>&1; then
    echo "Full Xcode Metal toolchain found -> precompiling dual safe+fast .metallib..."
    MTL_DEFS=(-DHS_APPLE_FAMILY=7 -DHS_HAS_BF16=0 -DHS_HAS_METAL4=0 -DHS_HAS_MPP_MATMUL=0)
    xcrun -sdk macosx metal -std=metal3.1 -O2 -fno-fast-math "${MTL_DEFS[@]}" -I metal -c metal/chrono_all.metal -o /tmp/chrono_all_safe.air
    xcrun -sdk macosx metallib /tmp/chrono_all_safe.air -o chrono_all_metal.metallib
    xcrun -sdk macosx metal -std=metal3.1 -O2 -ffast-math "${MTL_DEFS[@]}" -I metal -c metal/chrono_all.metal -o /tmp/chrono_all_fast.air
    xcrun -sdk macosx metallib /tmp/chrono_all_fast.air -o chrono_all_metal_fast.metallib
    xcrun -sdk macosx metal -std=metal3.1 -O2 -fno-fast-math "${MTL_DEFS[@]}" -I metal -c metal/gpu_physics.metal -o /tmp/gpu_physics_safe.air
    xcrun -sdk macosx metallib /tmp/gpu_physics_safe.air -o chrono_physics_metal.metallib
    rm -f /tmp/chrono_all_safe.air /tmp/chrono_all_fast.air /tmp/gpu_physics_safe.air
    echo "Compiled chrono_all_metal.metallib (safe) + chrono_all_metal_fast.metallib (fast) + chrono_physics_metal.metallib cleanly!"
else
    echo "Command Line Tools mode (no xcrun metal CLI) -> using runtime .metal compiler + MTLBinaryArchive disk cache!"
fi

ls -lh libchrono_physics_host.dylib libchrono_ppo_host.dylib
echo "Apple Silicon Metal 3/4 build complete."
