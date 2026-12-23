// metal/chrono_all.metal — Unified Single-File Metal 3/4 Entrypoint for Chrono (Apple Silicon M1..M5+)
// Compiled at runtime via [device newLibraryWithSource:options:error:] + MTLBinaryArchive disk cache
// (Works cleanly on CLT-only Macs without `xcrun metal`, as well as offline `xcrun metal`!)

#include "chrono_metal_common.h"
#include "gpu_physics.metal"
#include "chrono_rng_utils.metal"
#include "ppo_kernels.metal"
#include "gpu_soft_cloth.metal"
#include "gpu_render.metal"
#include "gpu_ml_ops.metal"
#include "gpu_vm.metal"
