#!/usr/bin/env bash
# build_metal.sh — Build Chrono Native Apple Silicon Metal 3/4 Runtime (.dylib + family-tagged .metallib)
# Works on BOTH Command-Line-Tools-only Macs (runtime .metal + MTLBinaryArchive cache) AND full Xcode Macs!
#
# D4 Fix (V4.1):
#   Outputs family-tagged `.metallib` archives (`chrono_all_apple7.metallib`, `chrono_all_apple9.metallib`,
#   `chrono_all_apple10.metallib`, plus `*_fast.metallib` and `chrono_physics_apple*.metallib`) so M3/M4/M5+
#   (Apple9/Apple10) unlock native BF16, Metal 4, and MPP matmul instead of downgrading to Apple7!
#   Control target families via `CHRONO_APPLE_FAMILY` (`auto` [default], `7`, `8`, `9`, `10`, or `all`).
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

detect_host_apple_family() {
    local brand=""
    brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    if [[ "$brand" =~ M([0-9]+) ]]; then
        local gen="${BASH_REMATCH[1]}"
        if (( gen >= 5 )); then echo "10"; return; fi
        if (( gen >= 3 )); then echo "9"; return; fi
        if (( gen == 2 )); then echo "8"; return; fi
        echo "7"; return
    fi
    echo "7"
}

compile_metallib_family() {
    local fam="$1"
    local std_ver="metal3.1"
    local has_bf16=0
    local has_m4=0
    local has_mpp=0

    if (( fam >= 9 )); then
        has_bf16=1
    fi
    if (( fam >= 10 )); then
        # Probe Metal 4.0 support on the installed Xcode toolchain; cleanly fall back to metal3.2/3.1 if older
        if xcrun -sdk macosx metal -std=metal4.0 -x metal -E - </dev/null >/dev/null 2>&1; then
            std_ver="metal4.0"
            has_m4=1
            has_mpp=1
        elif xcrun -sdk macosx metal -std=metal3.2 -x metal -E - </dev/null >/dev/null 2>&1; then
            std_ver="metal3.2"
        fi
    elif (( fam == 9 )); then
        if xcrun -sdk macosx metal -std=metal3.2 -x metal -E - </dev/null >/dev/null 2>&1; then
            std_ver="metal3.2"
        fi
    fi

    local defs=(
        "-DHS_APPLE_FAMILY=${fam}"
        "-DHS_HAS_BF16=${has_bf16}"
        "-DHS_HAS_METAL4=${has_m4}"
        "-DHS_HAS_MPP_MATMUL=${has_mpp}"
    )
    local tag="apple${fam}"
    echo "  -> Precompiling ${tag} (std=${std_ver}, BF16=${has_bf16}, METAL4=${has_m4}, MPP=${has_mpp})..."
    xcrun -sdk macosx metal -std="${std_ver}" -O2 -fno-fast-math "${defs[@]}" -I metal -c metal/chrono_all.metal -o "/tmp/chrono_all_${tag}_safe.air"
    xcrun -sdk macosx metallib "/tmp/chrono_all_${tag}_safe.air" -o "chrono_all_${tag}.metallib"
    xcrun -sdk macosx metal -std="${std_ver}" -O2 -ffast-math "${defs[@]}" -I metal -c metal/chrono_all.metal -o "/tmp/chrono_all_${tag}_fast.air"
    xcrun -sdk macosx metallib "/tmp/chrono_all_${tag}_fast.air" -o "chrono_all_${tag}_fast.metallib"
    xcrun -sdk macosx metal -std="${std_ver}" -O2 -fno-fast-math "${defs[@]}" -I metal -c metal/gpu_physics.metal -o "/tmp/chrono_physics_${tag}_safe.air"
    xcrun -sdk macosx metallib "/tmp/chrono_physics_${tag}_safe.air" -o "chrono_physics_${tag}.metallib"
    rm -f "/tmp/chrono_all_${tag}_safe.air" "/tmp/chrono_all_${tag}_fast.air" "/tmp/chrono_physics_${tag}_safe.air"
}

# Optional offline family-tagged dual .metallib precompilation if full Xcode (`xcrun -sdk macosx metal`) is installed
if xcrun -sdk macosx -f metal >/dev/null 2>&1; then
    REQ_FAM="${CHRONO_APPLE_FAMILY:-auto}"
    if [[ "$REQ_FAM" == "all" ]]; then
        FAMILIES=(7 9 10)
    elif [[ "$REQ_FAM" == "auto" ]]; then
        HOST_FAM="$(detect_host_apple_family)"
        if [[ "$HOST_FAM" == "7" ]]; then
            FAMILIES=(7)
        else
            FAMILIES=(7 "$HOST_FAM")
        fi
    else
        # Accept comma/space-separated family numbers (e.g. "9" or "7,9,10")
        IFS=', ' read -r -a FAMILIES <<< "$REQ_FAM"
    fi
    echo "Full Xcode Metal toolchain found -> precompiling family-tagged dual safe+fast .metallib (${FAMILIES[*]})..."
    for f in "${FAMILIES[@]}"; do
        [[ -n "$f" ]] && compile_metallib_family "$f"
    done
    # Only emit legacy untagged Apple7 alias if explicitly requested (prevents M3-M5 silent Apple7 downgrade)
    if [[ "${CHRONO_BUILD_LEGACY_METALLIB:-0}" == "1" ]] && [[ -f chrono_all_apple7.metallib ]]; then
        cp chrono_all_apple7.metallib chrono_all_metal.metallib
        cp chrono_all_apple7_fast.metallib chrono_all_metal_fast.metallib
        cp chrono_physics_apple7.metallib chrono_physics_metal.metallib
    fi
    echo "Compiled family-tagged .metallib archives cleanly!"
else
    echo "Command Line Tools mode (no xcrun metal CLI) -> using runtime .metal compiler + MTLBinaryArchive disk cache!"
fi

ls -lh libchrono_physics_host.dylib libchrono_ppo_host.dylib
echo "Apple Silicon Metal 3/4 build complete."
