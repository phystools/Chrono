// gpu_compat.h — Single-Source Portable AMD ROCm HIP (RDNA2 ISA) + NVIDIA CUDA PTX Header
//
// Compiles cleanly under BOTH:
//   - AMD ROCm/HIP: clang++ -x hip --cuda-device-only -O3 --offload-arch=gfx1032 (RDNA2 Wave32)
//   - NVIDIA CUDA:  nvcc --ptx -O3 -arch=sm_80..90 (Warp32)
//
// Uses native ISA/PTX intrinsics where they beat generic C++ FP32 (FMA, rsqrt, fmin/fmax,
// RDNA2 ds_swizzle / Wave32 shfl_xor, CUDA PTX shfl.sync).

#pragma once

#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    #include <hip/hip_runtime.h>
    #define GPU_BACKEND_HIP 1
    #define GPU_BACKEND_CUDA 0
    #if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
        #define GPU_WAVE_SIZE 32
        #define GPU_WAVE_MASK 31u
        #define GPU_WAVE_SHIFT 5u
        #define GPU_WAVES_PER_256 8u
    #else
        #define GPU_WAVE_SIZE 64
        #define GPU_WAVE_MASK 63u
        #define GPU_WAVE_SHIFT 6u
        #define GPU_WAVES_PER_256 4u
    #endif
    #define GPU_SHFL_XOR(val, lane_mask) __shfl_xor((val), (lane_mask))
    #define GPU_SHFL_DOWN(val, delta)    __shfl_down((val), (delta))
    #define GPU_FMAF(a, b, c)            __fmaf_rn((a), (b), (c))
    #define GPU_RSQRTF(x)                rsqrtf((x))
    #define GPU_SQRTF(x)                 sqrtf((x))
    #define GPU_EXPF(x)                  expf((x))
    #define GPU_TANHF(x)                 tanhf((x))
    #define GPU_LOGF(x)                  logf((x))
    #define GPU_FMINF(a, b)              fminf((a), (b))
    #define GPU_FMAXF(a, b)              fmaxf((a), (b))
    #define GPU_FABSF(x)                 fabsf((x))
    #define GPU_ACOSF(x)                 acosf((x))
    #define GPU_ATANF(x)                 atanf((x))
    #define GPU_SINF(x)                  sinf((x))
    #define GPU_COSF(x)                  cosf((x))
    #define GPU_SINCOSF(x, ps, pc)       sincosf((x), (ps), (pc))
    #define GPU_FINITE(x)                isfinite((x))
    #define GPU_GLOBAL                   extern "C" __global__
    #define GPU_DEVICE                   __device__ __forceinline__
    #define GPU_NOINLINE                 __device__ __noinline__
    #define GPU_SHARED                   __shared__
    #define GPU_LAUNCH_BOUNDS(n)         __launch_bounds__(n)
    #define GPU_LAUNCH_BOUNDS_MIN(n, m)  __launch_bounds__(n, m)
    #define GPU_LAUNCH_BOUNDS_REG5       __launch_bounds__(64)
    #if GPU_WAVE_SIZE == 64
        #define GPU_LAUNCH_BOUNDS_PHYS   __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_NARROW __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_SPG    __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_ENV    __launch_bounds__(128)
    #else
        #define GPU_LAUNCH_BOUNDS_PHYS   __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_NARROW __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_SPG    __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_ENV    __launch_bounds__(128)
    #endif
    #define GPU_LDCG_F32(ptr)            (*(ptr))
    #define GPU_BITCAST_F32(i)           __int_as_float((int)(i))
    #define GPU_BITCAST_I32(f)           __float_as_int((float)(f))
    #define GPU_SYNCTHREADS()            __syncthreads()
    #if defined(__GFX12__)
        #define GPU_LDS_BARRIER()        do { asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); } while (0)
    #elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX9__)
        #define GPU_LDS_BARRIER()        do { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); } while (0)
    #else
        #define GPU_LDS_BARRIER()        __syncthreads()
    #endif
    #define GPU_ATOMIC_ADD(ptr, val)     atomicAdd((ptr), (val))
    #define GPU_RESTRICT                 __restrict__
    #define GPU_CTZ64(x)                 (__ffsll(static_cast<unsigned long long>(x)) - 1)
    #define GPU_CLZ64(x)                 (__clzll(static_cast<unsigned long long>(x)))
    #define GPU_CTZ32(x)                 (__ffs(static_cast<int>(x)) - 1)
    #define GPU_POPC32(x)                (__popc(static_cast<unsigned int>(x)))
    #define GPU_SHFL_IDX32(v, src)       __shfl((v), (src), 32)
    #define GPU_READFIRSTLANE(x)         __builtin_amdgcn_readfirstlane(x)
    template <typename T>
    using gpu_gptr = T __attribute__((address_space(1)))*;
    template <typename T>
    GPU_DEVICE gpu_gptr<T> gpu_as_global(T* p) {
        return (gpu_gptr<T>)(p);
    }
    template <typename T>
    GPU_DEVICE gpu_gptr<const T> gpu_as_global(const T* p) {
        return (gpu_gptr<const T>)(p);
    }
#elif defined(__CUDACC__)
    #include <cuda_runtime.h>
    #define GPU_BACKEND_HIP 0
    #define GPU_BACKEND_CUDA 1
    #define GPU_WAVE_SIZE 32
    #define GPU_WAVE_MASK 31u
    #define GPU_WAVE_SHIFT 5u
    #define GPU_WAVES_PER_256 8u
    #define GPU_SHFL_XOR(val, lane_mask) __shfl_xor_sync(0xFFFFFFFFu, (val), (lane_mask))
    #define GPU_SHFL_DOWN(val, delta)    __shfl_down_sync(0xFFFFFFFFu, (val), (delta))
    #define GPU_FMAF(a, b, c)            __fmaf_rn((a), (b), (c))
    #define GPU_RSQRTF(x)                rsqrtf((x))
    #define GPU_SQRTF(x)                 sqrtf((x))
    #define GPU_EXPF(x)                  expf((x))
    #define GPU_TANHF(x)                 tanhf((x))
    #define GPU_LOGF(x)                  logf((x))
    #define GPU_FMINF(a, b)              fminf((a), (b))
    #define GPU_FMAXF(a, b)              fmaxf((a), (b))
    #define GPU_FABSF(x)                 fabsf((x))
    #define GPU_ACOSF(x)                 acosf((x))
    #define GPU_ATANF(x)                 atanf((x))
    #define GPU_SINF(x)                  sinf((x))
    #define GPU_COSF(x)                  cosf((x))
    #define GPU_SINCOSF(x, ps, pc)       sincosf((x), (ps), (pc))
    #define GPU_FINITE(x)                isfinite((x))
    #define GPU_GLOBAL                   extern "C" __global__
    #define GPU_DEVICE                   __device__ __forceinline__
    #define GPU_NOINLINE                 __device__ __noinline__
    #define GPU_SHARED                   __shared__
    #define GPU_LAUNCH_BOUNDS(n)         __launch_bounds__(n)
    #define GPU_LAUNCH_BOUNDS_MIN(n, m)  __launch_bounds__(n, m)
    #define GPU_LAUNCH_BOUNDS_REG5       __launch_bounds__(64, 12)
    // 64 threads/block, <=128 regs -> 8 blocks/SM = 16 warps/SM (1 full wave at B=65536 on H100!)
    #define GPU_LAUNCH_BOUNDS_PHYS       __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_NARROW     __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_SPG        __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_ENV        __launch_bounds__(128, 3)
    #define GPU_LDCG_F32(ptr)            __ldcg((ptr))
    #define GPU_BITCAST_F32(i)           __int_as_float((int)(i))
    #define GPU_BITCAST_I32(f)           __float_as_int((float)(f))
    #define GPU_SYNCTHREADS()            __syncthreads()
    #define GPU_LDS_BARRIER()            __syncthreads()
    #define GPU_ATOMIC_ADD(ptr, val)     atomicAdd((ptr), (val))
    #define GPU_RESTRICT                 __restrict__
    #define GPU_CTZ64(x)                 (__ffsll(static_cast<long long>(x)) - 1)
    #define GPU_CLZ64(x)                 (__clzll(static_cast<long long>(x)))
    #define GPU_CTZ32(x)                 (__ffs(static_cast<int>(x)) - 1)
    #define GPU_POPC32(x)                (__popc(static_cast<unsigned int>(x)))
    #define GPU_SHFL_IDX32(v, src)       __shfl_sync(0xFFFFFFFFu, (v), (src), 32)
    // On CUDA sm_70+ (Independent Thread Scheduling), ptxas automatically promotes uniform scalars to UR
    // without requiring all 32 lanes to be active (unlike __shfl_sync(0xFFFFFFFFu, x, 0) which fails under divergence).
    #define GPU_READFIRSTLANE(x)         (x)
    template <typename T>
    using gpu_gptr = T*;
    template <typename T>
    GPU_DEVICE T* gpu_as_global(T* p) { return p; }
    template <typename T>
    GPU_DEVICE const T* gpu_as_global(const T* p) { return p; }
#else
    #error "Compile gpu_compat.h with AMD ROCm HIP (clang++ -x hip) or NVIDIA CUDA (nvcc)."
#endif

// Portable exact IEEE-754 float clamp using hardware fmin/fmax instructions
GPU_DEVICE float gpu_clampf(float x, float lo, float hi) {
    return GPU_FMINF(GPU_FMAXF(x, lo), hi);
}

// Fast portable Wave32 / Warp32 sum reduction (RDNA2 hardware shuffle / CUDA shfl.sync)
GPU_DEVICE float gpu_wave_reduce_sum_f32(float v) {
#if GPU_WAVE_SIZE == 64
    v += GPU_SHFL_XOR(v, 32);
#endif
    v += GPU_SHFL_XOR(v, 16);
    v += GPU_SHFL_XOR(v, 8);
    v += GPU_SHFL_XOR(v, 4);
    v += GPU_SHFL_XOR(v, 2);
    v += GPU_SHFL_XOR(v, 1);
    return v;
}

// Full-wave lockstep 64-bit bitwise OR -> uniform SGPR bitmask for 100% coalesced PHYS32 sweeps!
// Caller MUST invoke with uniform wave control flow (all lanes in wave active).
GPU_DEVICE uint64_t gpu_wave_or_u64(uint64_t v) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
#if GPU_WAVE_SIZE == 64
    lo |= GPU_SHFL_XOR(lo, 32);
    hi |= GPU_SHFL_XOR(hi, 32);
#endif
    lo |= GPU_SHFL_XOR(lo, 16); hi |= GPU_SHFL_XOR(hi, 16);
    lo |= GPU_SHFL_XOR(lo, 8);  hi |= GPU_SHFL_XOR(hi, 8);
    lo |= GPU_SHFL_XOR(lo, 4);  hi |= GPU_SHFL_XOR(hi, 4);
    lo |= GPU_SHFL_XOR(lo, 2);  hi |= GPU_SHFL_XOR(hi, 2);
    lo |= GPU_SHFL_XOR(lo, 1);  hi |= GPU_SHFL_XOR(hi, 1);
    lo = static_cast<uint32_t>(GPU_READFIRSTLANE(static_cast<int>(lo)));
    hi = static_cast<uint32_t>(GPU_READFIRSTLANE(static_cast<int>(hi)));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Portable block-wide sum reduction (blockDim.x <= 256, multiple of GPU_WAVE_SIZE)
GPU_DEVICE float gpu_block_reduce_sum_f32(float v, float* smem) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (GPU_WAVE_SIZE - 1);
    const uint32_t wid = tid / GPU_WAVE_SIZE;
    const uint32_t nwaves = (blockDim.x + GPU_WAVE_SIZE - 1) / GPU_WAVE_SIZE;

    v = gpu_wave_reduce_sum_f32(v);
    if (lane == 0) smem[wid] = v;
    GPU_SYNCTHREADS();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwaves) ? smem[lane] : 0.0f;
        total = gpu_wave_reduce_sum_f32(total);
        if (lane == 0) smem[0] = total;
    }
    GPU_SYNCTHREADS();
    return smem[0];
}
