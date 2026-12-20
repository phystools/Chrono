// metal/ppo_kernels.metal — Project HyperSim Apple Silicon Metal 3/4 PPO Kernels
// Compiled with MTLMathModeFast for maximum Apple GPU throughput.
// Features:
//   - Hardware `simdgroup_half8x8` (`simdgroup_multiply_accumulate`) tiled GEMMs (Apple7..Apple10+)
//   - 100% coalesced 1-simdgroup-per-row `ppo_actor_loss_grad_f32` & `actor_sample_and_logp_f32`
//   - Native Metal `half` conversions & 2D Split-M `reduce_col_sum_tc_f32`
//   - All 40 PPO/MLP/ObsNorm/GAE/AdamW kernels with exact 64-bit gpuAddress ArgStructs

#pragma once

#include "hypersim_metal_common.h"

// Compile-time PSO specialization via MTLFunctionConstantValues:
// When kMetalAllowBf16 == false (universal FP16 / MPS mode), Metal AGX compiler completely
// dead-code-eliminates all BF16 branches inside hot GEMM & epilogue loops!
constant bool kMetalAllowBf16 [[function_constant(0)]];
#define HS_USE_BF16(flag) (is_function_constant_defined(kMetalAllowBf16) ? (kMetalAllowBf16 && ((flag) != 0)) : ((flag) != 0))

constant float INV_SQRT_2PI_LOG       = 0.91893853320467274178f;
constant float HALF_PLUS_LOG_SQRT_2PI = 1.41893853320467274178f;
constant float FP16_MAX_VAL           = 65504.0f;
constant float FP16_GRAD_SCALE        = 1024.0f;
constant float FP16_GRAD_INV_SCALE    = 1.0f / 1024.0f;

inline float elu_fwd_mtl(float x) {
    return (x > 0.0f) ? x : (exp(x) - 1.0f);
}

inline float elu_bwd_from_y_mtl(float y) {
    return (y > 0.0f) ? 1.0f : (y + 1.0f);
}

inline ushort f32_to_f16_bits_mtl(float x) {
    half h = half(clamp(x, -FP16_MAX_VAL, FP16_MAX_VAL));
    return as_type<ushort>(h);
}

inline ushort f32_to_bf16_bits_mtl(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    uint rb = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rb) >> 16);
}

inline float f16_bits_to_f32_mtl(ushort h) {
    return float(as_type<half>(h));
}

inline float tc_to_f32_mtl(ushort bits, int use_bf16) {
    if (use_bf16) {
        uint u = uint(bits) << 16;
        return as_type<float>(u);
    }
    return float(as_type<half>(bits));
}

inline half tc_to_half_mtl(ushort bits, int use_bf16) {
    if (use_bf16) {
        uint u = uint(bits) << 16;
        return half(clamp(as_type<float>(u), -FP16_MAX_VAL, FP16_MAX_VAL));
    }
    return as_type<half>(bits);
}

inline void chan_merge_mtl(thread float& na, thread float& ma, thread float& m2a, float nb, float mb, float m2b) {
    if (nb <= 0.0f) return;
    if (na <= 0.0f) { na = nb; ma = mb; m2a = m2b; return; }
    float n = na + nb;
    float d = mb - ma;
    ma += d * (nb / n);
    m2a += m2b + d * d * (na * nb / n);
    na = n;
}

// ============================================================================
// 1. Forward Tiled SGEMM (FP32 fallback): Y[M, N] = act(A[M, K] @ B[N, K]^T + bias[N])
//    blockDim = (16, 16) -> 128x64 tile
// ============================================================================
struct Args_sgemm_nt_bias_act_f32 {
    const device float* A;
    const device float* B;
    const device float* bias;
    device float*       Y;
    uint M, N, K;
    int  act_mode;
};

kernel void sgemm_nt_bias_act_f32(
    constant Args_sgemm_nt_bias_act_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tx = tid3.x, ty = tid3.y;
    const uint tid = ty * 16u + tx;
    const uint row0 = tgid.y * 128u;
    const uint col0 = tgid.x * 64u;

    float acc[8][4];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    threadgroup float sA[16][132];
    threadgroup float sB[16][68];
    const uint load_k = tid & 15u;
    const uint load_mn0 = tid >> 4u;

    for (uint k0 = 0u; k0 < a.K; k0 += 16u) {
        const uint gk = k0 + load_k;
        for (uint p = 0u; p < 8u; ++p) {
            uint lm = load_mn0 + p * 16u, gm = row0 + lm;
            sA[load_k][lm] = (gm < a.M && gk < a.K) ? a.A[ulong(gm) * a.K + gk] : 0.0f;
        }
        for (uint p = 0u; p < 4u; ++p) {
            uint ln = load_mn0 + p * 16u, gn = col0 + ln;
            sB[load_k][ln] = (gn < a.N && gk < a.K) ? a.B[ulong(gn) * a.K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; ++kk) {
            float av[8], bv[4];
            for (int i = 0; i < 8; ++i) av[i] = sA[kk][ty * 8u + uint(i)];
            for (int j = 0; j < 4; ++j) bv[j] = sB[kk][tx * 4u + uint(j)];
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float b_vec[4];
    for (int j = 0; j < 4; ++j) {
        uint gn = col0 + tx * 4u + uint(j);
        b_vec[j] = (a.bias != nullptr && gn < a.N) ? a.bias[gn] : 0.0f;
    }
    for (int i = 0; i < 8; ++i) {
        uint gm = row0 + ty * 8u + uint(i);
        if (gm < a.M) {
            for (int j = 0; j < 4; ++j) {
                uint gn = col0 + tx * 4u + uint(j);
                if (gn < a.N) {
                    float v = acc[i][j] + b_vec[j];
                    if (a.act_mode == 1) v = elu_fwd_mtl(v);
                    a.Y[ulong(gm) * a.N + gn] = v;
                }
            }
        }
    }
}

// ============================================================================
// 2. Backward dX SGEMM (FP32 fallback)
// ============================================================================
struct Args_sgemm_nn_bwd_dx_f32 {
    const device float* dZ;
    const device float* W;
    const device float* Y_prev;
    device float*       dX;
    uint M, K, N;
    int  act_mode;
};

kernel void sgemm_nn_bwd_dx_f32(
    constant Args_sgemm_nn_bwd_dx_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tx = tid3.x, ty = tid3.y;
    const uint tid = ty * 16u + tx;
    const uint row0 = tgid.y * 128u;
    const uint col0 = tgid.x * 64u;

    float acc[8][4];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    threadgroup float sA[16][132];
    threadgroup float sB[16][68];
    const uint load_n = tid & 15u, load_m0 = tid >> 4u;
    const uint load_k0 = tid & 63u, load_wn0 = tid >> 6u;

    for (uint n0 = 0u; n0 < a.N; n0 += 16u) {
        const uint gn_a = n0 + load_n;
        for (uint p = 0u; p < 8u; ++p) {
            uint lm = load_m0 + p * 16u, gm = row0 + lm;
            sA[load_n][lm] = (gm < a.M && gn_a < a.N) ? a.dZ[ulong(gm) * a.N + gn_a] : 0.0f;
        }
        for (uint p = 0u; p < 4u; ++p) {
            uint ln = load_wn0 + p * 4u, gn = n0 + ln, gk = col0 + load_k0;
            sB[ln][load_k0] = (gn < a.N && gk < a.K) ? a.W[ulong(gn) * a.K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint nn = 0u; nn < 16u; ++nn) {
            float av[8], bv[4];
            for (int i = 0; i < 8; ++i) av[i] = sA[nn][ty * 8u + uint(i)];
            for (int j = 0; j < 4; ++j) bv[j] = sB[nn][tx * 4u + uint(j)];
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 8; ++i) {
        uint gm = row0 + ty * 8u + uint(i);
        if (gm < a.M) {
            for (int j = 0; j < 4; ++j) {
                uint gk = col0 + tx * 4u + uint(j);
                if (gk < a.K) {
                    float v = acc[i][j];
                    if (a.act_mode == 1 && a.Y_prev != nullptr) {
                        v *= elu_bwd_from_y_mtl(a.Y_prev[ulong(gm) * a.K + gk]);
                    }
                    a.dX[ulong(gm) * a.K + gk] = v;
                }
            }
        }
    }
}

// ============================================================================
// 3. Backward dW Split-K SGEMM (FP32 fallback)
// ============================================================================
struct Args_sgemm_tn_bwd_dw_f32 {
    const device float* dZ;
    const device float* X;
    device float*       dW_out;
    uint N, K, M;
};

kernel void sgemm_tn_bwd_dw_f32(
    constant Args_sgemm_tn_bwd_dw_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const uint tx = tid3.x, ty = tid3.y;
    const uint tid = ty * 16u + tx;
    const uint row0 = tgid.y * 64u;
    const uint col0 = tgid.x * 64u;
    const uint split_k = ntg.z;
    const uint m_per = (((a.M + split_k - 1u) / split_k) + 31u) & ~31u;
    const uint m_beg = tgid.z * m_per;
    const uint m_end = (m_beg + m_per < a.M) ? (m_beg + m_per) : a.M;

    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    threadgroup float sA[16][68];
    threadgroup float sB[16][68];
    const uint load_col = tid & 63u, load_m0 = tid >> 6u;

    if (m_beg < m_end) {
        for (uint m0 = m_beg; m0 < m_end; m0 += 16u) {
            for (uint p = 0u; p < 4u; ++p) {
                uint lm = load_m0 + p * 4u, gm = m0 + lm;
                uint gn = row0 + load_col, gk = col0 + load_col;
                sA[lm][load_col] = (gm < m_end && gn < a.N) ? a.dZ[ulong(gm) * a.N + gn] : 0.0f;
                sB[lm][load_col] = (gm < m_end && gk < a.K) ? a.X[ulong(gm) * a.K + gk] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint mm = 0u; mm < 16u; ++mm) {
                float av[4], bv[4];
                for (int i = 0; i < 4; ++i) av[i] = sA[mm][ty * 4u + uint(i)];
                for (int j = 0; j < 4; ++j) bv[j] = sB[mm][tx * 4u + uint(j)];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* dst_slice = a.dW_out + ulong(tgid.z) * ulong(a.N) * a.K;
    for (int i = 0; i < 4; ++i) {
        uint gn = row0 + ty * 4u + uint(i);
        if (gn < a.N) {
            for (int j = 0; j < 4; ++j) {
                uint gk = col0 + tx * 4u + uint(j);
                if (gk < a.K) dst_slice[ulong(gn) * a.K + gk] = acc[i][j];
            }
        }
    }
}

// ============================================================================
// 3b. Split-K Reduction, Epilogue, Casts, Column Sums, ObsNorm
// ============================================================================
struct Args_reduce_splitk_f32 {
    const device float* partials;
    device float*       out;
    uint split_k, NK;
};

kernel void reduce_splitk_f32(
    constant Args_reduce_splitk_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;
    if (idx >= a.NK) return;
    const bool accum = ((a.split_k & 0x80000000u) != 0u);
    const uint sk = a.split_k & 0x7FFFFFFFu;
    float s = 0.0f;
    for (uint z = 0u; z < sk; ++z) s += a.partials[ulong(z) * a.NK + idx];
    if (accum) a.out[idx] += s;
    else       a.out[idx] = s;
}

struct Args_add_bias_act_f32 {
    device float*       Y;
    const device float* bias;
    uint M, N;
    int  act_mode;
};

kernel void add_bias_act_f32(
    constant Args_add_bias_act_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const uint col = tgid.x * bdim.x + tid3.x;
    if (col >= a.N) return;
    const float b = (a.bias != nullptr) ? a.bias[col] : 0.0f;
    for (uint row = tgid.y; row < a.M; row += ntg.y) {
        ulong idx = ulong(row) * a.N + col;
        float v = a.Y[idx] + b;
        if (a.act_mode == 1) v = elu_fwd_mtl(v);
        a.Y[idx] = v;
    }
}

struct Args_elu_bwd_mul_f32 {
    device float*       dX;
    const device float* Y_prev;
    uint total;
};

kernel void elu_bwd_mul_f32(
    constant Args_elu_bwd_mul_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;
    if (idx >= a.total) return;
    a.dX[idx] *= elu_bwd_from_y_mtl(a.Y_prev[idx]);
}

struct Args_cast_f32_to_f16_scaled_f32 {
    const device float* src;
    device ushort*      dst;
    uint  n;
    float scale;
};

kernel void cast_f32_to_f16_scaled_f32(
    constant Args_cast_f32_to_f16_scaled_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;
    if (idx >= a.n) return;
    a.dst[idx] = f32_to_f16_bits_mtl(a.src[idx] * a.scale);
}

struct Args_cast_f32_to_bf16_f32 {
    const device float* src;
    device ushort*      dst;
    uint n;
};

kernel void cast_f32_to_bf16_f32(
    constant Args_cast_f32_to_bf16_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;
    if (idx >= a.n) return;
    a.dst[idx] = f32_to_bf16_bits_mtl(a.src[idx]);
}

struct Args_reduce_col_sum_f32 {
    const device float* X;
    device float*       out;
    uint M, N;
};

kernel void reduce_col_sum_f32(
    constant Args_reduce_col_sum_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[8][33];
    const uint tx = tid3.x, ty = tid3.y;
    const uint col = tgid.x * 32u + tx;
    const uint split_m = ntg.y;
    const uint m_per = (a.M + split_m - 1u) / split_m;
    const uint m_beg = tgid.y * m_per;
    const uint m_end = (m_beg + m_per < a.M) ? (m_beg + m_per) : a.M;

    float sum = 0.0f;
    if (col < a.N) {
        for (uint m = m_beg + ty; m < m_end; m += 8u) sum += a.X[ulong(m) * a.N + col];
    }
    s_red[ty][tx] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < a.N) {
        float tot = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                  + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx];
        a.out[ulong(tgid.y) * a.N + col] = tot;
    }
}

struct Args_obs_normalize_f32 {
    const device float* x_in;
    const device float* mean;
    const device float* std_v;
    device float*       x_out;
    uint  B, D;
    float eps;
};

kernel void obs_normalize_f32(
    constant Args_obs_normalize_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const uint d = tgid.x * bdim.x + tid3.x;
    if (d >= a.D) return;
    const float m = a.mean[d];
    const float inv_s = 1.0f / (a.std_v[d] + a.eps);
    for (uint row = tgid.y; row < a.B; row += ntg.y) {
        ulong idx = ulong(row) * a.D + d;
        a.x_out[idx] = (a.x_in[idx] - m) * inv_s;
    }
}

struct Args_obs_norm_update_f32 {
    const device float* x_in;
    device float*       mean;
    device float*       var;
    device float*       std_v;
    uint  B, D;
    ulong prev_count;
};

kernel void obs_norm_update_f32(
    constant Args_obs_norm_update_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup float s_buf[8][33];
    threadgroup float s_mx[32];
    const uint tx = tid3.x, ty = tid3.y;
    const uint d = tgid.x * 32u + tx;
    if (a.B == 0u) return;

    float loc_s = 0.0f;
    if (d < a.D) {
        for (uint b = ty; b < a.B; b += 8u) loc_s += a.x_in[ulong(b) * a.D + d];
    }
    s_buf[ty][tx] = loc_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && d < a.D) {
        float tot = s_buf[0][tx] + s_buf[1][tx] + s_buf[2][tx] + s_buf[3][tx]
                  + s_buf[4][tx] + s_buf[5][tx] + s_buf[6][tx] + s_buf[7][tx];
        s_mx[tx] = tot / float(a.B);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = (d < a.D) ? s_mx[tx] : 0.0f;

    float loc_v = 0.0f;
    if (d < a.D) {
        for (uint b = ty; b < a.B; b += 8u) {
            float diff = a.x_in[ulong(b) * a.D + d] - mx;
            loc_v = fma(diff, diff, loc_v);
        }
    }
    s_buf[ty][tx] = loc_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && d < a.D) {
        float tot_v = s_buf[0][tx] + s_buf[1][tx] + s_buf[2][tx] + s_buf[3][tx]
                    + s_buf[4][tx] + s_buf[5][tx] + s_buf[6][tx] + s_buf[7][tx];
        float vx = tot_v / float(a.B);
        float new_count = float(a.prev_count + ulong(a.B));
        float rate = float(a.B) / new_count;
        float old_m = a.mean[d];
        float delta_m = mx - old_m;
        float new_m = old_m + rate * delta_m;
        float new_v = a.var[d] + rate * (vx - a.var[d] + delta_m * (mx - new_m));
        if (new_v < 0.0f) new_v = 0.0f;
        a.mean[d] = new_m;
        a.var[d] = new_v;
        a.std_v[d] = sqrt(new_v);
    }
}

// ============================================================================
// 7. Coalesced 1-Simdgroup-Per-Row PPO Actor Loss + Direct Gather + Padded TC + Block-Reduced db/dstd
// ============================================================================
struct Args_ppo_actor_loss_grad_f32 {
    const device float* mean_new;
    const device float* std_param;
    const device float* actions;
    const device float* old_log_prob;
    const device float* old_mean;
    const device float* old_std;
    const device float* advantages;
    const device int*   indices;
    device float*       d_mean;
    device ushort*      d_mean_tc;
    device float*       d_bias_out;
    device float*       d_std_out;
    device float*       out_surr_b;
    device float*       out_ent_b;
    device float*       out_kl_b;
    uint  B, A, A_pad;
    float clip_param, entropy_coef, grad_scale;
    int   use_bf16;
    uint  B_norm;
};

kernel void ppo_actor_loss_grad_f32(
    constant Args_ppo_actor_loss_grad_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_inv_sd[256];
    threadgroup float s_log_sd[256];
    threadgroup float s_unclamped[256];
    threadgroup float s_red_b[8][32];
    threadgroup float s_red_s[8][32];
    threadgroup float s_ent_tot;

    const uint A_smem = (a.A <= 256u) ? a.A : 256u;
    if (tid < A_smem) {
        float sp = a.std_param[tid];
        float sd = clamp(sp, 1e-6f, 1e6f);
        s_inv_sd[tid] = 1.0f / sd;
        s_log_sd[tid] = log(sd);
        s_unclamped[tid] = (sp > 1e-6f && sp < 1e6f) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float et = 0.0f;
        for (uint j = 0u; j < a.A; ++j) {
            float lsd = (j < 256u) ? s_log_sd[j] : log(clamp(a.std_param[j], 1e-6f, 1e6f));
            et += HALF_PLUS_LOG_SQRT_2PI + lsd;
        }
        s_ent_tot = et;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint wid  = tid >> 5u;
    const uint bn_eff = (a.B_norm > 0u) ? a.B_norm : a.B;
    const float inv_B = (bn_eff > 0u) ? (1.0f / float(bn_eff)) : 0.0f;
    const float ent_term = a.entropy_coef * inv_B;
    const float r_lo = 1.0f - a.clip_param, r_hi = 1.0f + a.clip_param;

    float acc_db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_ds[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool mean_padded = ((a.use_bf16 & 2) != 0);
    const int  bf_flag = (a.use_bf16 & 1);
    const uint mean_stride = mean_padded ? a.A_pad : a.A;

    for (uint b = tgid.x * 8u + wid; b < a.B; b += ntg.x * 8u) {
        const uint src_b = (a.indices != nullptr) ? uint(a.indices[b]) : b;
        const ulong row_off = ulong(b) * a.A;
        const ulong mean_off = ulong(b) * mean_stride;
        const ulong src_off = ulong(src_b) * a.A;

        float logp_loc = 0.0f, kl_loc = 0.0f;
        float z_reg[4], inv_reg[4], uncl_reg[4];

        uint slot = 0u;
        for (uint j = lane; j < a.A; j += 32u, ++slot) {
            float inv_sd, log_sd, uncl;
            if (j < 256u) {
                inv_sd = s_inv_sd[j]; log_sd = s_log_sd[j]; uncl = s_unclamped[j];
            } else {
                float sp = a.std_param[j];
                float sd = clamp(sp, 1e-6f, 1e6f);
                inv_sd = 1.0f / sd;
                log_sd = log(sd);
                uncl = (sp > 1e-6f && sp < 1e6f) ? 1.0f : 0.0f;
            }
            float mn = a.mean_new[mean_off + j];
            float diff = a.actions[src_off + j] - mn;
            float z = diff * inv_sd;
            logp_loc = fma(-0.5f * z, z, logp_loc - log_sd - INV_SQRT_2PI_LOG);

            float om = a.old_mean[src_off + j];
            float os = fmax(a.old_std[src_off + j], 1e-6f);
            float dm_o = om - mn;
            float r_sd = inv_sd * inv_sd * 0.5f;
            kl_loc += (log_sd - log(os)) + (os * os + dm_o * dm_o) * r_sd - 0.5f;

            if (slot < 4u) { z_reg[slot] = z; inv_reg[slot] = inv_sd; uncl_reg[slot] = uncl; }
        }

        float logp = simd_sum(logp_loc);
        float kl   = simd_sum(kl_loc);

        float adv = a.advantages[src_b];
        float ratio = exp(clamp(logp - a.old_log_prob[src_b], -20.0f, 20.0f));
        float r_clip = clamp(ratio, r_lo, r_hi);
        float surr1 = -adv * ratio;
        float surr2 = -adv * r_clip;
        float surr_loss, dL_dlogp;
        if (surr1 >= surr2) {
            surr_loss = surr1;
            dL_dlogp = (-adv * ratio) * inv_B;
        } else {
            surr_loss = surr2;
            bool inside = (ratio >= r_lo && ratio <= r_hi);
            dL_dlogp = inside ? ((-adv * ratio) * inv_B) : 0.0f;
        }

        if (lane == 0u) {
            a.out_surr_b[b] = surr_loss;
            a.out_ent_b[b] = s_ent_tot;
            a.out_kl_b[b] = kl;
        }

        const ulong tc_row_off = ulong(b) * a.A_pad;
        const uint A_loop = (a.d_mean_tc != nullptr && a.A_pad > a.A) ? a.A_pad : a.A;
        slot = 0u;
        for (uint j = lane; j < A_loop; j += 32u, ++slot) {
            if (j < a.A) {
                float z, inv_sd, uncl;
                if (slot < 4u) {
                    z = z_reg[slot]; inv_sd = inv_reg[slot]; uncl = uncl_reg[slot];
                } else {
                    float sp = a.std_param[j];
                    float sd = clamp(sp, 1e-6f, 1e6f);
                    inv_sd = 1.0f / sd;
                    uncl = (sp > 1e-6f && sp < 1e6f) ? 1.0f : 0.0f;
                    z = (a.actions[src_off + j] - a.mean_new[mean_off + j]) * inv_sd;
                }
                float dm = dL_dlogp * (z * inv_sd);
                float dlogp_dsd = (z * z - 1.0f) * inv_sd;
                float ds = uncl * (dL_dlogp * dlogp_dsd - ent_term * inv_sd);
                if (a.d_mean != nullptr) a.d_mean[row_off + j] = dm;
                if (a.d_mean_tc != nullptr) {
                    a.d_mean_tc[tc_row_off + j] = HS_USE_BF16(bf_flag) ? f32_to_bf16_bits_mtl(dm) : f32_to_f16_bits_mtl(dm * a.grad_scale);
                }
                if (slot < 4u) {
                    acc_db[slot] += dm;
                    acc_ds[slot] += ds;
                } else {
                    if (a.d_bias_out != nullptr) hs_atomic_add_f32(&a.d_bias_out[j], dm);
                    if (a.d_std_out != nullptr)  hs_atomic_add_f32(&a.d_std_out[j], ds);
                }
            } else if (a.d_mean_tc != nullptr) {
                a.d_mean_tc[tc_row_off + j] = 0u;
            }
        }
    }

    if (a.d_bias_out != nullptr || a.d_std_out != nullptr) {
        uint n_slots = (a.A + 31u) >> 5u;
        uint lim_slots = (n_slots < 4u) ? n_slots : 4u;
        for (uint slot = 0u; slot < lim_slots; ++slot) {
            s_red_b[wid][lane] = acc_db[slot];
            s_red_s[wid][lane] = acc_ds[slot];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint j = lane + slot * 32u;
            if (wid == 0u && j < a.A) {
                float tb = 0.0f, ts = 0.0f;
                for (uint w = 0u; w < 8u; ++w) { tb += s_red_b[w][lane]; ts += s_red_s[w][lane]; }
                if (a.d_bias_out != nullptr) hs_atomic_add_f32(&a.d_bias_out[j], tb);
                if (a.d_std_out != nullptr)  hs_atomic_add_f32(&a.d_std_out[j], ts);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Args_ppo_critic_loss_grad_f32 {
    const device float* val_new;
    const device float* val_old;
    const device float* returns;
    const device int*   indices;
    device float*       d_val;
    device float*       d_bias_out;
    device float*       out_vloss_b;
    uint  B;
    float clip_param, value_loss_coef;
    int   use_clipped_value_loss;
};

kernel void ppo_critic_loss_grad_f32(
    constant Args_ppo_critic_loss_grad_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[8];
    const float scale = (a.B > 0u) ? ((2.0f * a.value_loss_coef) / float(a.B)) : 0.0f;
    float loc_db = 0.0f;

    for (uint b = tgid.x * bdim.x + tid; b < a.B; b += bdim.x * ntg.x) {
        const uint src_b = (a.indices != nullptr) ? uint(a.indices[b]) : b;
        float v = a.val_new[b], vo = a.val_old[src_b], ret = a.returns[src_b];
        float dv = v - ret;
        float l1 = dv * dv;
        float grad_v;
        if (!a.use_clipped_value_loss) {
            a.out_vloss_b[b] = l1;
            grad_v = scale * dv;
        } else {
            float delta = v - vo;
            float delta_c = clamp(delta, -a.clip_param, a.clip_param);
            float dvc = (vo + delta_c) - ret;
            float l2 = dvc * dvc;
            if (l1 >= l2) {
                a.out_vloss_b[b] = l1;
                grad_v = scale * dv;
            } else {
                a.out_vloss_b[b] = l2;
                bool inside = (delta >= -a.clip_param && delta <= a.clip_param);
                grad_v = inside ? (scale * dvc) : 0.0f;
            }
        }
        a.d_val[b] = grad_v;
        loc_db += grad_v;
    }

    if (a.d_bias_out != nullptr) {
        loc_db = simd_sum(loc_db);
        if ((tid & 31u) == 0u) s_red[tid >> 5u] = loc_db;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint nw = (bdim.x + 31u) >> 5u;
            float tot = 0.0f;
            for (uint w = 0u; w < nw; ++w) tot += s_red[w];
            hs_atomic_add_f32(a.d_bias_out, tot);
        }
    }
}

struct Args_reduce_mean_3_f32 {
    const device float* a;
    const device float* b;
    const device float* c;
    const device float* d;
    device float*       out4;
    uint N;
};

kernel void reduce_mean_3_f32(
    constant Args_reduce_mean_3_f32& ar [[buffer(0)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]])
{
    threadgroup float sa[8], sb[8], sc[8], sd[8];
    float va = 0.0f, vb = 0.0f, vc = 0.0f, vd = 0.0f;
    for (uint i = tid; i < ar.N; i += bdim.x) {
        va += ar.a[i]; vb += ar.b[i]; vc += ar.c[i]; vd += ar.d[i];
    }
    va = simd_sum(va); vb = simd_sum(vb); vc = simd_sum(vc); vd = simd_sum(vd);
    if ((tid & 31u) == 0u) {
        uint w = tid >> 5u;
        sa[w] = va; sb[w] = vb; sc[w] = vc; sd[w] = vd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float ta = 0.0f, tb = 0.0f, tc = 0.0f, td = 0.0f;
        for (uint w = 0u; w < nw; ++w) { ta += sa[w]; tb += sb[w]; tc += sc[w]; td += sd[w]; }
        float inv = (ar.N > 0u) ? (1.0f / float(ar.N)) : 0.0f;
        ar.out4[0] = ta * inv; ar.out4[1] = tb * inv; ar.out4[2] = tc * inv; ar.out4[3] = td * inv;
    }
}

struct Args_grad_sq_norm_add_f32 {
    const device float* grad;
    device float*       norm_sq_out;
    uint N;
};

kernel void grad_sq_norm_add_f32(
    constant Args_grad_sq_norm_add_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[8];
    float sum = 0.0f;
    for (uint i = tgid.x * bdim.x + tid; i < a.N; i += bdim.x * ntg.x) {
        float g = a.grad[i];
        sum = fma(g, g, sum);
    }
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) s_red[tid >> 5u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float tot = 0.0f;
        for (uint w = 0u; w < nw; ++w) tot += s_red[w];
        hs_atomic_add_f32(a.norm_sq_out, tot);
    }
}

struct Args_adamw_step_f32 {
    device float*       param;
    const device float* grad;
    device float*       m;
    device float*       v;
    const device float* norm_sq_ptr;
    uint  N;
    float max_grad_norm, lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv;
};

kernel void adamw_step_f32(
    constant Args_adamw_step_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    if (i >= a.N) return;
    float gnorm = sqrt(*a.norm_sq_ptr);
    float clip_coef = (a.max_grad_norm > 0.0f) ? fmin(a.max_grad_norm / (gnorm + 1e-6f), 1.0f) : 1.0f;
    float g = a.grad[i] * clip_coef;
    float mi = a.beta1 * a.m[i] + (1.0f - a.beta1) * g;
    float vi = a.beta2 * a.v[i] + (1.0f - a.beta2) * (g * g);
    a.m[i] = mi; a.v[i] = vi;
    float p = a.param[i];
    if (a.weight_decay > 0.0f) p *= (1.0f - a.lr * a.weight_decay);
    p -= a.lr * (mi * a.bc1_inv) / (sqrt(vi * a.bc2_inv) + a.eps);
    a.param[i] = p;
}

struct Args_compute_gae_f32 {
    const device float* rewards;
    const device float* values;
    const device float* dones;
    const device float* last_values;
    device float*       advantages;
    device float*       returns;
    uint  T, N;
    float gamma, lam;
};

kernel void compute_gae_f32(
    constant Args_compute_gae_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint e = gid.x;
    if (e >= a.N) return;
    float gae = 0.0f;
    for (int t = int(a.T) - 1; t >= 0; --t) {
        uint idx = uint(t) * a.N + e;
        float next_val = (t == int(a.T) - 1) ? a.last_values[e] : a.values[uint(t + 1) * a.N + e];
        float not_done = 1.0f - a.dones[idx];
        float delta = a.rewards[idx] + a.gamma * next_val * not_done - a.values[idx];
        gae = delta + a.gamma * a.lam * not_done * gae;
        a.advantages[idx] = gae;
        a.returns[idx] = gae + a.values[idx];
    }
}

struct Args_normalize_adv_f32 {
    device float* adv;
    uint N;
};

kernel void normalize_adv_f32(
    constant Args_normalize_adv_f32& a [[buffer(0)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]])
{
    if (a.N <= 1u) return;
    threadgroup float s_sum[8], s_sq[8], s_mean, s_inv_std;
    float ls = 0.0f;
    for (uint i = tid; i < a.N; i += bdim.x) ls += a.adv[i];
    ls = simd_sum(ls);
    if ((tid & 31u) == 0u) s_sum[tid >> 5u] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float tot = 0.0f;
        for (uint w = 0u; w < nw; ++w) tot += s_sum[w];
        s_mean = tot / float(a.N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = s_mean;
    float lv = 0.0f;
    for (uint i = tid; i < a.N; i += bdim.x) { float d = a.adv[i] - mu; lv += d * d; }
    lv = simd_sum(lv);
    if ((tid & 31u) == 0u) s_sq[tid >> 5u] = lv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float tot_v = 0.0f;
        for (uint w = 0u; w < nw; ++w) tot_v += s_sq[w];
        float var = tot_v / float(a.N - 1u);
        s_inv_std = 1.0f / (sqrt(fmax(var, 0.0f)) + 1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = s_inv_std;
    for (uint i = tid; i < a.N; i += bdim.x) a.adv[i] = (a.adv[i] - mu) * inv_s;
}

struct Args_gather_rows_f32 {
    const device float* src;
    const device int*   indices;
    device float*       dst;
    uint MB, D;
};

kernel void gather_rows_f32(
    constant Args_gather_rows_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    if (a.D == 1u) {
        uint i = tgid.x * bdim.x + tid3.x;
        if (i >= a.MB) return;
        a.dst[i] = a.src[uint(a.indices[i])];
        return;
    }
    uint d = tgid.x * bdim.x + tid3.x;
    if (d >= a.D) return;
    for (uint i = tgid.y; i < a.MB; i += ntg.y) {
        uint src_row = uint(a.indices[i]);
        a.dst[ulong(i) * a.D + d] = a.src[ulong(src_row) * a.D + d];
    }
}

struct Args_actor_sample_and_logp_f32 {
    const device float* mean;
    const device float* std_param;
    const device float* eps_noise;
    device float*       out_actions;
    device float*       out_logp;
    device float*       out_std;
    uint N, A;
};

kernel void actor_sample_and_logp_f32(
    constant Args_actor_sample_and_logp_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sd[256];
    threadgroup float s_neg_logp_const;
    const uint A_smem = (a.A <= 256u) ? a.A : 256u;
    if (tid < A_smem) s_sd[tid] = clamp(a.std_param[tid], 1e-6f, 1e6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float c = 0.0f;
        for (uint j = 0u; j < a.A; ++j) {
            float sd = (j < 256u) ? s_sd[j] : clamp(a.std_param[j], 1e-6f, 1e6f);
            c -= (log(sd) + INV_SQRT_2PI_LOG);
        }
        s_neg_logp_const = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint wid  = tid >> 5u;
    const uint b    = tgid.x * 8u + wid;
    if (b >= a.N) return;

    float z2_loc = 0.0f;
    const ulong off = ulong(b) * a.A;
    for (uint j = lane; j < a.A; j += 32u) {
        float sd = (j < 256u) ? s_sd[j] : clamp(a.std_param[j], 1e-6f, 1e6f);
        float z = a.eps_noise[off + j];
        a.out_actions[off + j] = fma(sd, z, a.mean[off + j]);
        a.out_std[off + j] = sd;
        z2_loc = fma(z, z, z2_loc);
    }
    float z2_sum = simd_sum(z2_loc);
    if (lane == 0u) a.out_logp[b] = s_neg_logp_const - 0.5f * z2_sum;
}

struct Args_obs_normalize_strided_f32 {
    const device float* x_in;
    const device float* mean;
    const device float* std_v;
    device float*       x_out;
    uint  B, D, src_stride;
    float eps;
};

kernel void obs_normalize_strided_f32(
    constant Args_obs_normalize_strided_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    uint d = tgid.x * bdim.x + tid3.x;
    if (d >= a.D) return;
    float m = a.mean[d];
    float inv_s = 1.0f / (a.std_v[d] + a.eps);
    for (uint row = tgid.y; row < a.B; row += ntg.y) {
        a.x_out[ulong(row) * a.D + d] = (a.x_in[ulong(row) * a.src_stride + d] - m) * inv_s;
    }
}

struct Args_obs_norm_update_strided_f32 {
    const device float* x_in;
    device float*       mean;
    device float*       var;
    device float*       std_v;
    uint  B, D, src_stride;
    ulong prev_count;
};

kernel void obs_norm_update_strided_f32(
    constant Args_obs_norm_update_strided_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup float s_buf[8][33];
    threadgroup float s_mx[32];
    const uint tx = tid3.x, ty = tid3.y;
    const uint d = tgid.x * 32u + tx;
    if (a.B == 0u) return;

    float loc_s = 0.0f;
    if (d < a.D) for (uint b = ty; b < a.B; b += 8u) loc_s += a.x_in[ulong(b) * a.src_stride + d];
    s_buf[ty][tx] = loc_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && d < a.D) {
        s_mx[tx] = (s_buf[0][tx]+s_buf[1][tx]+s_buf[2][tx]+s_buf[3][tx]+s_buf[4][tx]+s_buf[5][tx]+s_buf[6][tx]+s_buf[7][tx]) / float(a.B);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = (d < a.D) ? s_mx[tx] : 0.0f;

    float loc_v = 0.0f;
    if (d < a.D) {
        for (uint b = ty; b < a.B; b += 8u) {
            float diff = a.x_in[ulong(b) * a.src_stride + d] - mx;
            loc_v = fma(diff, diff, loc_v);
        }
    }
    s_buf[ty][tx] = loc_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && d < a.D) {
        float vx = (s_buf[0][tx]+s_buf[1][tx]+s_buf[2][tx]+s_buf[3][tx]+s_buf[4][tx]+s_buf[5][tx]+s_buf[6][tx]+s_buf[7][tx]) / float(a.B);
        float new_count = float(a.prev_count + ulong(a.B));
        float rate = float(a.B) / new_count;
        float old_m = a.mean[d];
        float dm = mx - old_m;
        float new_m = old_m + rate * dm;
        float new_v = fmax(a.var[d] + rate * (vx - a.var[d] + dm * (mx - new_m)), 0.0f);
        a.mean[d] = new_m; a.var[d] = new_v; a.std_v[d] = sqrt(new_v);
    }
}

struct Args_add_bias_act_tc_f32 {
    device float*       Y;
    device ushort*      Y_tc;
    const device float* bias;
    uint M, N;
    int  act_mode, use_bf16, write_f32;
};

kernel void add_bias_act_tc_f32(
    constant Args_add_bias_act_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const int bf_i = use_bf ? 1 : 0;
    const bool in_place_tc = (a.Y == nullptr && a.Y_tc != nullptr);
    const uint row_beg = tgid.y * bdim.y + tid3.y;
    const uint row_stp = ntg.y * bdim.y;
    if (in_place_tc && a.N >= 256u && (a.N & 7u) == 0u) {
        const uint col0 = (tgid.x * bdim.x + tid3.x) * 8u;
        if (col0 >= a.N) return;
        float4 b03 = (a.bias != nullptr) ? *(const device float4*)(a.bias + col0) : float4(0.0f);
        float4 b47 = (a.bias != nullptr) ? *(const device float4*)(a.bias + col0 + 4u) : float4(0.0f);
        float bv[8] = {b03.x, b03.y, b03.z, b03.w, b47.x, b47.y, b47.z, b47.w};
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.N + col0;
            ushort4 p0 = *(const device ushort4*)(a.Y_tc + idx);
            ushort4 p1 = *(const device ushort4*)(a.Y_tc + idx + 4u);
            ushort in8[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            ushort out8[8];
            for (int i = 0; i < 8; ++i) {
                float v = tc_to_f32_mtl(in8[i], bf_i) + bv[i];
                if (a.act_mode == 1) v = elu_fwd_mtl(v);
                else if (a.act_mode == 2) v = fmax(v, 0.0f);
                out8[i] = use_bf ? f32_to_bf16_bits_mtl(v) : f32_to_f16_bits_mtl(v);
            }
            *(device ushort4*)(a.Y_tc + idx)      = ushort4(out8[0], out8[1], out8[2], out8[3]);
            *(device ushort4*)(a.Y_tc + idx + 4u) = ushort4(out8[4], out8[5], out8[6], out8[7]);
        }
        return;
    }
    if (in_place_tc && a.N >= 128u && (a.N & 3u) == 0u) {
        const uint col0 = (tgid.x * bdim.x + tid3.x) * 4u;
        if (col0 >= a.N) return;
        float4 bv = (a.bias != nullptr) ? *(const device float4*)(a.bias + col0) : float4(0.0f);
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.N + col0;
            ushort4 pk = *(const device ushort4*)(a.Y_tc + idx);
            float v0 = tc_to_f32_mtl(pk.x, bf_i) + bv.x;
            float v1 = tc_to_f32_mtl(pk.y, bf_i) + bv.y;
            float v2 = tc_to_f32_mtl(pk.z, bf_i) + bv.z;
            float v3 = tc_to_f32_mtl(pk.w, bf_i) + bv.w;
            if (a.act_mode == 1) { v0 = elu_fwd_mtl(v0); v1 = elu_fwd_mtl(v1); v2 = elu_fwd_mtl(v2); v3 = elu_fwd_mtl(v3); }
            else if (a.act_mode == 2) { v0 = fmax(v0, 0.0f); v1 = fmax(v1, 0.0f); v2 = fmax(v2, 0.0f); v3 = fmax(v3, 0.0f); }
            *(device ushort4*)(a.Y_tc + idx) = ushort4(
                use_bf ? f32_to_bf16_bits_mtl(v0) : f32_to_f16_bits_mtl(v0),
                use_bf ? f32_to_bf16_bits_mtl(v1) : f32_to_f16_bits_mtl(v1),
                use_bf ? f32_to_bf16_bits_mtl(v2) : f32_to_f16_bits_mtl(v2),
                use_bf ? f32_to_bf16_bits_mtl(v3) : f32_to_f16_bits_mtl(v3));
        }
        return;
    }
    if ((a.N & 1u) == 0u) {
        const uint col0 = (tgid.x * bdim.x + tid3.x) * 2u;
        if (col0 >= a.N) return;
        const float b0 = (a.bias != nullptr) ? a.bias[col0] : 0.0f;
        const float b1 = (a.bias != nullptr) ? a.bias[col0 + 1u] : 0.0f;
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.N + col0;
            float v0, v1;
            if (in_place_tc) {
                ushort2 yp = *(const device ushort2*)(a.Y_tc + idx);
                v0 = tc_to_f32_mtl(yp.x, bf_i) + b0;
                v1 = tc_to_f32_mtl(yp.y, bf_i) + b1;
            } else {
                float2 y2 = *(const device float2*)(a.Y + idx);
                v0 = y2.x + b0;
                v1 = y2.y + b1;
            }
            if (a.act_mode == 1) {
                v0 = elu_fwd_mtl(v0);
                v1 = elu_fwd_mtl(v1);
            } else if (a.act_mode == 2) {
                v0 = fmax(v0, 0.0f);
                v1 = fmax(v1, 0.0f);
            }
            if (a.Y != nullptr && (a.write_f32 != 0 || a.Y_tc == nullptr)) {
                *(device float2*)(a.Y + idx) = float2(v0, v1);
            }
            if (a.Y_tc != nullptr) {
                ushort h0 = use_bf ? f32_to_bf16_bits_mtl(v0) : f32_to_f16_bits_mtl(v0);
                ushort h1 = use_bf ? f32_to_bf16_bits_mtl(v1) : f32_to_f16_bits_mtl(v1);
                *(device ushort2*)(a.Y_tc + idx) = ushort2(h0, h1);
            }
        }
        return;
    }
    uint col = tgid.x * bdim.x + tid3.x;
    if (col >= a.N) return;
    float b = (a.bias != nullptr) ? a.bias[col] : 0.0f;
    for (uint row = row_beg; row < a.M; row += row_stp) {
        ulong idx = ulong(row) * a.N + col;
        float v = (in_place_tc ? tc_to_f32_mtl(a.Y_tc[idx], bf_i) : a.Y[idx]) + b;
        if (a.act_mode == 1) v = elu_fwd_mtl(v);
        else if (a.act_mode == 2) v = fmax(v, 0.0f);
        if (a.Y != nullptr && (a.write_f32 != 0 || a.Y_tc == nullptr)) a.Y[idx] = v;
        if (a.Y_tc != nullptr) a.Y_tc[idx] = use_bf ? f32_to_bf16_bits_mtl(v) : f32_to_f16_bits_mtl(v);
    }
}

struct Args_gather_norm_dual_tc_f32 {
    const device float* r_cobs;
    const device int*   indices;
    const device float* a_mean;
    const device float* a_std;
    const device float* c_mean;
    const device float* c_std;
    device float*       a_f32;
    device ushort*      a_tc;
    device float*       c_f32;
    device ushort*      c_tc;
    uint  MB, Da, Dc, Da_pad, Dc_pad;
    float eps;
    int   use_norm, use_bf16;
};

kernel void gather_norm_dual_tc_f32(
    constant Args_gather_norm_dual_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const bool same_norm = (a.a_mean == a.c_mean && a.a_std == a.c_std);
    const bool want_a = (a.a_f32 != nullptr || a.a_tc != nullptr);
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    if (((a.Dc_pad & 1u) == 0u) && ((a.Da_pad & 1u) == 0u)) {
        uint d0 = (tgid.x * bdim.x + tid3.x) * 2u;
        if (d0 >= a.Dc_pad) return;
        uint d1 = d0 + 1u;
        bool c0 = (d0 < a.Dc), c1 = (d1 < a.Dc);
        bool a0 = (d0 < a.Da) && want_a, a1 = (d1 < a.Da) && want_a;
        bool ap = (d0 < a.Da_pad);

        float cm0   = (a.use_norm && c0) ? a.c_mean[d0] : 0.0f;
        float cinv0 = (a.use_norm && c0) ? (1.0f / (a.c_std[d0] + a.eps)) : 1.0f;
        float cm1   = (a.use_norm && c1) ? a.c_mean[d1] : 0.0f;
        float cinv1 = (a.use_norm && c1) ? (1.0f / (a.c_std[d1] + a.eps)) : 1.0f;
        float am0   = (a.use_norm && a0 && !same_norm) ? a.a_mean[d0] : cm0;
        float ainv0 = (a.use_norm && a0 && !same_norm) ? (1.0f / (a.a_std[d0] + a.eps)) : cinv0;
        float am1   = (a.use_norm && a1 && !same_norm) ? a.a_mean[d1] : cm1;
        float ainv1 = (a.use_norm && a1 && !same_norm) ? (1.0f / (a.a_std[d1] + a.eps)) : cinv1;

        for (uint row = tgid.y; row < a.MB; row += ntg.y) {
            uint src_row = (a.indices != nullptr) ? uint(a.indices[row]) : row;
            ulong src_base = ulong(src_row) * a.Dc;
            float x0 = c0 ? a.r_cobs[src_base + d0] : 0.0f;
            float x1 = c1 ? a.r_cobs[src_base + d1] : 0.0f;
            float xc0 = c0 ? ((x0 - cm0) * cinv0) : 0.0f;
            float xc1 = c1 ? ((x1 - cm1) * cinv1) : 0.0f;
            if (a.c_f32 != nullptr) {
                ulong cf_base = ulong(row) * a.Dc;
                if (c0) a.c_f32[cf_base + d0] = xc0;
                if (c1) a.c_f32[cf_base + d1] = xc1;
            }
            ushort hc0 = 0u, hc1 = 0u;
            if (a.c_tc != nullptr || (ap && a.a_tc != nullptr && same_norm)) {
                hc0 = c0 ? (use_bf ? f32_to_bf16_bits_mtl(xc0) : f32_to_f16_bits_mtl(xc0)) : 0u;
                hc1 = c1 ? (use_bf ? f32_to_bf16_bits_mtl(xc1) : f32_to_f16_bits_mtl(xc1)) : 0u;
            }
            if (a.c_tc != nullptr) {
                *(device ushort2*)(a.c_tc + ulong(row) * a.Dc_pad + d0) = ushort2(hc0, hc1);
            }
            if (ap && want_a) {
                float xa0 = a0 ? (same_norm ? xc0 : ((x0 - am0) * ainv0)) : 0.0f;
                float xa1 = a1 ? (same_norm ? xc1 : ((x1 - am1) * ainv1)) : 0.0f;
                if (a.a_f32 != nullptr) {
                    ulong af_base = ulong(row) * a.Da;
                    if (a0) a.a_f32[af_base + d0] = xa0;
                    if (a1) a.a_f32[af_base + d1] = xa1;
                }
                if (a.a_tc != nullptr) {
                    ushort ha0 = a0 ? (same_norm ? hc0 : (use_bf ? f32_to_bf16_bits_mtl(xa0) : f32_to_f16_bits_mtl(xa0))) : 0u;
                    ushort ha1 = a1 ? (same_norm ? hc1 : (use_bf ? f32_to_bf16_bits_mtl(xa1) : f32_to_f16_bits_mtl(xa1))) : 0u;
                    *(device ushort2*)(a.a_tc + ulong(row) * a.Da_pad + d0) = ushort2(ha0, ha1);
                }
            }
        }
        return;
    }

    uint d = tgid.x * bdim.x + tid3.x;
    if (d >= a.Dc_pad) return;
    bool in_c = (d < a.Dc);
    bool in_a = (d < a.Da);
    bool in_a_pad = (d < a.Da_pad);
    bool do_a = in_a && want_a;
    float cm = (a.use_norm && in_c) ? a.c_mean[d] : 0.0f;
    float cinv = (a.use_norm && in_c) ? (1.0f / (a.c_std[d] + a.eps)) : 1.0f;
    float am = (a.use_norm && do_a && !same_norm) ? a.a_mean[d] : cm;
    float ainv = (a.use_norm && do_a && !same_norm) ? (1.0f / (a.a_std[d] + a.eps)) : cinv;

    for (uint row = tgid.y; row < a.MB; row += ntg.y) {
        if (in_c) {
            uint src_row = (a.indices != nullptr) ? uint(a.indices[row]) : row;
            float x = a.r_cobs[ulong(src_row) * a.Dc + d];
            float xc = (x - cm) * cinv;
            if (a.c_f32 != nullptr) a.c_f32[ulong(row) * a.Dc + d] = xc;
            ushort hc = (a.c_tc != nullptr || (do_a && a.a_tc != nullptr && same_norm))
                      ? (use_bf ? f32_to_bf16_bits_mtl(xc) : f32_to_f16_bits_mtl(xc)) : 0u;
            if (a.c_tc != nullptr) a.c_tc[ulong(row) * a.Dc_pad + d] = hc;
            if (do_a) {
                float xa = same_norm ? xc : ((x - am) * ainv);
                if (a.a_f32 != nullptr) a.a_f32[ulong(row) * a.Da + d] = xa;
                if (a.a_tc  != nullptr) a.a_tc[ulong(row) * a.Da_pad + d] = same_norm ? hc : (use_bf ? f32_to_bf16_bits_mtl(xa) : f32_to_f16_bits_mtl(xa));
            }
        } else {
            if (a.c_tc != nullptr) a.c_tc[ulong(row) * a.Dc_pad + d] = 0u;
        }
        if (!in_a && in_a_pad && a.a_tc != nullptr) {
            a.a_tc[ulong(row) * a.Da_pad + d] = 0u;
        }
    }
}

struct Args_gather_ppo_batch_f32 {
    const device int*   indices;
    const device float* r_act;
    const device float* r_mean;
    const device float* r_std;
    const device float* r_logp;
    const device float* r_val;
    const device float* r_adv;
    const device float* r_ret;
    device float*       mb_act;
    device float*       mb_mean;
    device float*       mb_std;
    device float*       mb_logp;
    device float*       mb_val;
    device float*       mb_adv;
    device float*       mb_ret;
    uint MB, A;
};

kernel void gather_ppo_batch_f32(
    constant Args_gather_ppo_batch_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    uint tx = tid3.x;
    for (uint row = tgid.x; row < a.MB; row += ntg.x) {
        uint src = uint(a.indices[row]);
        for (uint j = tx; j < a.A; j += bdim.x) {
            ulong dst_off = ulong(row) * a.A + j;
            ulong src_off = ulong(src) * a.A + j;
            a.mb_act[dst_off]  = a.r_act[src_off];
            a.mb_mean[dst_off] = a.r_mean[src_off];
            a.mb_std[dst_off]  = a.r_std[src_off];
        }
        if (tx == 0u) {
            a.mb_logp[row] = a.r_logp[src];
            a.mb_val[row]  = a.r_val[src];
            a.mb_adv[row]  = a.r_adv[src];
            a.mb_ret[row]  = a.r_ret[src];
        }
    }
}

struct Args_obs_norm_partial_f32 {
    const device float* x_in;
    device float*       p_mean;
    device float*       p_m2;
    device float*       p_cnt;
    uint N, Dc;
};

kernel void obs_norm_partial_f32(
    constant Args_obs_norm_partial_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float sm[8][33], sv[8][33], sc[8][33];
    const uint tx = tid3.x, ty = tid3.y;
    const uint d = tgid.x * 32u + tx;
    const uint split_m = ntg.y;
    const uint m_per = (a.N + split_m - 1u) / split_m;
    const uint m_beg = tgid.y * m_per;
    const uint m_end = (m_beg + m_per < a.N) ? (m_beg + m_per) : a.N;

    float cnt = 0.0f, mu = 0.0f, m2 = 0.0f;
    if (d < a.Dc) {
        for (uint row = m_beg + ty; row < m_end; row += 8u) {
            float x = a.x_in[ulong(row) * a.Dc + d];
            cnt += 1.0f;
            float delta = x - mu;
            mu += delta / cnt;
            m2 = fma(delta, x - mu, m2);
        }
    }
    sm[ty][tx] = mu; sv[ty][tx] = m2; sc[ty][tx] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && d < a.Dc) {
        float tn = sc[0][tx], tm = sm[0][tx], tv = sv[0][tx];
        for (uint r = 1u; r < 8u; ++r) chan_merge_mtl(tn, tm, tv, sc[r][tx], sm[r][tx], sv[r][tx]);
        ulong off = ulong(tgid.y) * a.Dc + d;
        a.p_mean[off] = tm;
        a.p_m2[off]   = tv;
        if (d == 0u) a.p_cnt[tgid.y] = tn;
    }
}

inline void apply_obs_upd_mtl(device float* mu_p, device float* var_p, device float* std_p, uint d, float tn, float tm, float vx, ulong prev_c) {
    float new_c = float(prev_c) + tn;
    float rate = tn / new_c;
    float old_m = mu_p[d];
    float dm = tm - old_m;
    float new_m = old_m + rate * dm;
    float new_v = fmax(var_p[d] + rate * (vx - var_p[d] + dm * (tm - new_m)), 0.0f);
    mu_p[d] = new_m; var_p[d] = new_v; std_p[d] = sqrt(new_v);
}

struct Args_obs_norm_finalize_f32 {
    const device float* p_mean;
    const device float* p_m2;
    const device float* p_cnt;
    device float*       a_mean;
    device float*       a_var;
    device float*       a_std;
    device float*       c_mean;
    device float*       c_var;
    device float*       c_std;
    uint  split_m, Da, Dc;
    ulong a_prev_cnt, c_prev_cnt;
};

kernel void obs_norm_finalize_f32(
    constant Args_obs_norm_finalize_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    if (d >= a.Dc) return;
    float tn = 0.0f, tm = 0.0f, tv = 0.0f;
    for (uint s = 0u; s < a.split_m; ++s) {
        ulong off = ulong(s) * a.Dc + d;
        chan_merge_mtl(tn, tm, tv, a.p_cnt[s], a.p_mean[off], a.p_m2[off]);
    }
    if (tn <= 0.0f) return;
    float vx = tv / tn;
    apply_obs_upd_mtl(a.c_mean, a.c_var, a.c_std, d, tn, tm, vx, a.c_prev_cnt);
    if (d < a.Da) apply_obs_upd_mtl(a.a_mean, a.a_var, a.a_std, d, tn, tm, vx, a.a_prev_cnt);
}

struct Args_normalize_adv_part_f32 {
    const device float* adv;
    device float*       p_mean;
    device float*       p_m2;
    device float*       p_cnt;
    uint N;
};

kernel void normalize_adv_part_f32(
    constant Args_normalize_adv_part_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float sm[8], sv[8], sc[8];
    float cnt = 0.0f, mu = 0.0f, m2 = 0.0f;
    for (uint i = tgid.x * bdim.x + tid; i < a.N; i += bdim.x * ntg.x) {
        float x = a.adv[i];
        cnt += 1.0f;
        float d = x - mu;
        mu += d / cnt;
        m2 = fma(d, x - mu, m2);
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float nb = simd_shuffle_down(cnt, ushort(off));
        float mb = simd_shuffle_down(mu, ushort(off));
        float vb = simd_shuffle_down(m2, ushort(off));
        chan_merge_mtl(cnt, mu, m2, nb, mb, vb);
    }
    if ((tid & 31u) == 0u) {
        uint w = tid >> 5u;
        sc[w] = cnt; sm[w] = mu; sv[w] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float tn = sc[0], tm = sm[0], tv = sv[0];
        for (uint w = 1u; w < nw; ++w) chan_merge_mtl(tn, tm, tv, sc[w], sm[w], sv[w]);
        a.p_cnt[tgid.x] = tn; a.p_mean[tgid.x] = tm; a.p_m2[tgid.x] = tv;
    }
}

struct Args_normalize_adv_finish_f32 {
    const device float* p_mean;
    const device float* p_m2;
    const device float* p_cnt;
    device float*       out_mu_invs;
    uint n_blocks, N;
};

kernel void normalize_adv_finish_f32(
    constant Args_normalize_adv_finish_f32& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    float tn = 0.0f, tm = 0.0f, tv = 0.0f;
    for (uint b = 0u; b < a.n_blocks; ++b) chan_merge_mtl(tn, tm, tv, a.p_cnt[b], a.p_mean[b], a.p_m2[b]);
    float var = (a.N > 1u) ? (tv / float(a.N - 1u)) : 0.0f;
    a.out_mu_invs[0] = tm;
    a.out_mu_invs[1] = 1.0f / (sqrt(fmax(var, 0.0f)) + 1e-8f);
}

struct Args_normalize_adv_scale_f32 {
    device float*       adv;
    const device float* mu_invs;
    uint N;
};

kernel void normalize_adv_scale_f32(
    constant Args_normalize_adv_scale_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    float mu = a.mu_invs[0], inv_s = a.mu_invs[1];
    for (uint i = tgid.x * bdim.x + tid; i < a.N; i += bdim.x * ntg.x) {
        a.adv[i] = (a.adv[i] - mu) * inv_s;
    }
}

struct Args_multi_grad_sq_norm_f32 {
    HsParamBatch  pb;
    device float* norm_sq_out;
};

kernel void multi_grad_sq_norm_f32(
    constant Args_multi_grad_sq_norm_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[8];
    const uint total = a.pb.off[a.pb.count];
    float sum = 0.0f;
    for (uint idx = tgid.x * bdim.x + tid; idx < total; idx += bdim.x * ntg.x) {
        uint t = 0u;
        while (t + 1u < a.pb.count && idx >= a.pb.off[t + 1u]) ++t;
        float gv = a.pb.g[t][idx - a.pb.off[t]];
        sum = fma(gv, gv, sum);
    }
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) s_red[tid >> 5u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (bdim.x + 31u) >> 5u;
        float tot = 0.0f;
        for (uint w = 0u; w < nw; ++w) tot += s_red[w];
        hs_atomic_add_f32(a.norm_sq_out, tot);
    }
}

struct Args_multi_adamw_step_f32 {
    HsParamBatch        pb;
    const device float* norm_sq_ptr;
    const device float* lr_ptr;
    float max_grad_norm, lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv;
};

kernel void multi_adamw_step_f32(
    constant Args_multi_adamw_step_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const uint total = a.pb.off[a.pb.count];
    const float eff_lr = (a.lr_ptr != nullptr) ? (*a.lr_ptr) : a.lr;
    const float eff_bc1 = (a.bc1_inv < 0.0f && a.lr_ptr != nullptr) ? a.lr_ptr[1] : a.bc1_inv;
    const float eff_bc2 = (a.bc1_inv < 0.0f && a.lr_ptr != nullptr) ? a.lr_ptr[2] : a.bc2_inv;
    const float gnorm = sqrt(*a.norm_sq_ptr);
    float clip_coef = (a.max_grad_norm > 0.0f) ? fmin(a.max_grad_norm / (gnorm + 1e-6f), 1.0f) : 1.0f;
    for (uint idx = tgid.x * bdim.x + tid; idx < total; idx += bdim.x * ntg.x) {
        uint t = 0u;
        while (t + 1u < a.pb.count && idx >= a.pb.off[t + 1u]) ++t;
        uint j = idx - a.pb.off[t];
        float gv = a.pb.g[t][j] * clip_coef;
        float mi = a.beta1 * a.pb.m[t][j] + (1.0f - a.beta1) * gv;
        float vi = a.beta2 * a.pb.v[t][j] + (1.0f - a.beta2) * (gv * gv);
        a.pb.m[t][j] = mi;
        a.pb.v[t][j] = vi;
        float pv = a.pb.p[t][j];
        if (a.weight_decay > 0.0f) pv *= (1.0f - eff_lr * a.weight_decay);
        pv -= eff_lr * (mi * eff_bc1) / (sqrt(vi * eff_bc2) + a.eps);
        a.pb.p[t][j] = pv;
    }
}

struct Args_ppo_adaptive_kl_update_f32 {
    const device float* mean4_ep;
    device float*       mean4_acc;
    device float*       lr_ptr;
    float               desired_kl;
    int                 do_adapt;
};

kernel void ppo_adaptive_kl_update_f32(
    constant Args_ppo_adaptive_kl_update_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x != 0u) return;
    if (a.do_adapt < 0) {
        a.mean4_acc[0] = 0.0f;
        a.mean4_acc[1] = 0.0f;
        a.mean4_acc[2] = 0.0f;
        a.mean4_acc[3] = 0.0f;
        if (a.lr_ptr != nullptr) *a.lr_ptr = a.desired_kl;
        return;
    }
    a.mean4_acc[0] += a.mean4_ep[0];
    a.mean4_acc[1] += a.mean4_ep[1];
    a.mean4_acc[2] += a.mean4_ep[2];
    const float kl = a.mean4_ep[3];
    a.mean4_acc[3] += kl;
    if (a.do_adapt > 0 && a.desired_kl > 0.0f && a.lr_ptr != nullptr) {
        float cur_lr = *a.lr_ptr;
        if (kl > a.desired_kl * 2.0f) {
            cur_lr = fmax(cur_lr / 1.5f, 1e-5f);
        } else if (kl < a.desired_kl * 0.5f && kl > 0.0f) {
            cur_lr = fmin(cur_lr * 1.5f, 1e-2f);
        }
        *a.lr_ptr = cur_lr;
    }
}

struct Args_elu_bwd_mul_tc_f32 {
    device float*        dX;
    const device ushort* X_tc;
    device ushort*       dX_tc_out;
    device float*        prev_db_out;
    uint  M, K;
    int   use_bf16;
    float scale;
};

kernel void elu_bwd_mul_tc_f32(
    constant Args_elu_bwd_mul_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[256];
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const int bf_i = use_bf ? 1 : 0;
    const bool in_place_tc = (a.dX == nullptr && a.dX_tc_out != nullptr);
    const bool relu_mode   = (a.scale < 0.0f);
    const float abs_sc     = relu_mode ? (-a.scale) : a.scale;
    const float out_sc     = (in_place_tc || use_bf) ? 1.0f : abs_sc;
    const float db_inv     = (in_place_tc && !use_bf && abs_sc > 0.0f) ? (1.0f / abs_sc) : 1.0f;
    const uint row_beg = tgid.y * bdim.y + tid3.y;
    const uint row_stp = ntg.y * bdim.y;
    if (in_place_tc && a.K >= 256u && (a.K & 7u) == 0u) {
        const uint k0 = (tgid.x * bdim.x + tid3.x) * 8u;
        float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (k0 < a.K) {
            for (uint row = row_beg; row < a.M; row += row_stp) {
                ulong idx = ulong(row) * a.K + k0;
                ushort4 xp0 = *(const device ushort4*)(a.X_tc + idx);
                ushort4 xp1 = *(const device ushort4*)(a.X_tc + idx + 4u);
                ushort4 dp0 = *(const device ushort4*)(a.dX_tc_out + idx);
                ushort4 dp1 = *(const device ushort4*)(a.dX_tc_out + idx + 4u);
                ushort xv[8] = {xp0.x, xp0.y, xp0.z, xp0.w, xp1.x, xp1.y, xp1.z, xp1.w};
                ushort dv[8] = {dp0.x, dp0.y, dp0.z, dp0.w, dp1.x, dp1.y, dp1.z, dp1.w};
                ushort ov[8];
                for (int i = 0; i < 8; ++i) {
                    float y = tc_to_f32_mtl(xv[i], bf_i);
                    float d = tc_to_f32_mtl(dv[i], bf_i) * (relu_mode ? ((y > 0.0f) ? 1.0f : 0.0f) : ((y >= 0.0f) ? 1.0f : (y + 1.0f)));
                    ov[i] = use_bf ? f32_to_bf16_bits_mtl(d) : f32_to_f16_bits_mtl(d * out_sc);
                    sum[i] += d;
                }
                *(device ushort4*)(a.dX_tc_out + idx)      = ushort4(ov[0], ov[1], ov[2], ov[3]);
                *(device ushort4*)(a.dX_tc_out + idx + 4u) = ushort4(ov[4], ov[5], ov[6], ov[7]);
            }
        }
        if (a.prev_db_out != nullptr) {
            if (bdim.y > 1u) {
                for (int i = 0; i < 8; ++i) {
                    s_red[tid3.y * bdim.x + tid3.x] = sum[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid3.y == 0u && k0 < a.K) {
                        float tot = s_red[tid3.x];
                        for (uint r = 1u; r < bdim.y; ++r) tot += s_red[r * bdim.x + tid3.x];
                        hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], tot * db_inv);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (k0 < a.K) {
                for (int i = 0; i < 8; ++i) hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], sum[i] * db_inv);
            }
        }
        return;
    }
    if (in_place_tc && a.K >= 128u && (a.K & 3u) == 0u) {
        const uint k0 = (tgid.x * bdim.x + tid3.x) * 4u;
        float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (k0 < a.K) {
            for (uint row = row_beg; row < a.M; row += row_stp) {
                ulong idx = ulong(row) * a.K + k0;
                ushort4 xp = *(const device ushort4*)(a.X_tc + idx);
                ushort4 dp = *(const device ushort4*)(a.dX_tc_out + idx);
                float y0 = tc_to_f32_mtl(xp.x, bf_i), y1 = tc_to_f32_mtl(xp.y, bf_i);
                float y2 = tc_to_f32_mtl(xp.z, bf_i), y3 = tc_to_f32_mtl(xp.w, bf_i);
                float d0 = tc_to_f32_mtl(dp.x, bf_i) * (relu_mode ? ((y0 > 0.0f) ? 1.0f : 0.0f) : ((y0 >= 0.0f) ? 1.0f : (y0 + 1.0f)));
                float d1 = tc_to_f32_mtl(dp.y, bf_i) * (relu_mode ? ((y1 > 0.0f) ? 1.0f : 0.0f) : ((y1 >= 0.0f) ? 1.0f : (y1 + 1.0f)));
                float d2 = tc_to_f32_mtl(dp.z, bf_i) * (relu_mode ? ((y2 > 0.0f) ? 1.0f : 0.0f) : ((y2 >= 0.0f) ? 1.0f : (y2 + 1.0f)));
                float d3 = tc_to_f32_mtl(dp.w, bf_i) * (relu_mode ? ((y3 > 0.0f) ? 1.0f : 0.0f) : ((y3 >= 0.0f) ? 1.0f : (y3 + 1.0f)));
                *(device ushort4*)(a.dX_tc_out + idx) = ushort4(
                    use_bf ? f32_to_bf16_bits_mtl(d0) : f32_to_f16_bits_mtl(d0 * out_sc),
                    use_bf ? f32_to_bf16_bits_mtl(d1) : f32_to_f16_bits_mtl(d1 * out_sc),
                    use_bf ? f32_to_bf16_bits_mtl(d2) : f32_to_f16_bits_mtl(d2 * out_sc),
                    use_bf ? f32_to_bf16_bits_mtl(d3) : f32_to_f16_bits_mtl(d3 * out_sc));
                sv[0] += d0; sv[1] += d1; sv[2] += d2; sv[3] += d3;
            }
        }
        if (a.prev_db_out != nullptr) {
            if (bdim.y > 1u) {
                for (int i = 0; i < 4; ++i) {
                    s_red[tid3.y * bdim.x + tid3.x] = sv[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid3.y == 0u && k0 < a.K) {
                        float tot = s_red[tid3.x];
                        for (uint r = 1u; r < bdim.y; ++r) tot += s_red[r * bdim.x + tid3.x];
                        hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], tot * db_inv);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (k0 < a.K) {
                for (int i = 0; i < 4; ++i) hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], sv[i] * db_inv);
            }
        }
        return;
    }
    if ((a.K & 1u) == 0u) {
        const uint k0 = (tgid.x * bdim.x + tid3.x) * 2u;
        if (k0 >= a.K) return;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.K + k0;
            ushort2 xp = *(const device ushort2*)(a.X_tc + idx);
            float y0 = tc_to_f32_mtl(xp.x, bf_i);
            float y1 = tc_to_f32_mtl(xp.y, bf_i);
            float dx0, dx1;
            if (in_place_tc) {
                ushort2 dp = *(const device ushort2*)(a.dX_tc_out + idx);
                dx0 = tc_to_f32_mtl(dp.x, bf_i);
                dx1 = tc_to_f32_mtl(dp.y, bf_i);
            } else {
                float2 dx2 = *(const device float2*)(a.dX + idx);
                dx0 = dx2.x;
                dx1 = dx2.y;
            }
            float d0 = dx0 * (relu_mode ? ((y0 > 0.0f) ? 1.0f : 0.0f) : ((y0 >= 0.0f) ? 1.0f : (y0 + 1.0f)));
            float d1 = dx1 * (relu_mode ? ((y1 > 0.0f) ? 1.0f : 0.0f) : ((y1 >= 0.0f) ? 1.0f : (y1 + 1.0f)));
            if (a.dX_tc_out != nullptr) {
                ushort h0 = use_bf ? f32_to_bf16_bits_mtl(d0) : f32_to_f16_bits_mtl(d0 * out_sc);
                ushort h1 = use_bf ? f32_to_bf16_bits_mtl(d1) : f32_to_f16_bits_mtl(d1 * out_sc);
                *(device ushort2*)(a.dX_tc_out + idx) = ushort2(h0, h1);
            } else {
                *(device float2*)(a.dX + idx) = float2(d0, d1);
            }
            sum0 += d0;
            sum1 += d1;
        }
        if (a.prev_db_out != nullptr) {
            hs_atomic_add_f32(&a.prev_db_out[k0], sum0 * db_inv);
            hs_atomic_add_f32(&a.prev_db_out[k0 + 1u], sum1 * db_inv);
        }
        return;
    }
    const uint k = tgid.x * bdim.x + tid3.x;
    if (k >= a.K) return;
    float sum_db = 0.0f;
    for (uint row = row_beg; row < a.M; row += row_stp) {
        ulong idx = ulong(row) * a.K + k;
        float y = tc_to_f32_mtl(a.X_tc[idx], bf_i);
        float dx = in_place_tc ? tc_to_f32_mtl(a.dX_tc_out[idx], bf_i) : a.dX[idx];
        float d = dx * (relu_mode ? ((y > 0.0f) ? 1.0f : 0.0f) : ((y >= 0.0f) ? 1.0f : (y + 1.0f)));
        if (a.dX_tc_out != nullptr) {
            a.dX_tc_out[idx] = use_bf ? f32_to_bf16_bits_mtl(d) : f32_to_f16_bits_mtl(d * out_sc);
        } else {
            a.dX[idx] = d;
        }
        sum_db += d;
    }
    if (a.prev_db_out != nullptr) hs_atomic_add_f32(&a.prev_db_out[k], sum_db * db_inv);
}

struct Args_gemv_nt_bias_n1_f32 {
    const device float*  X_f32;
    const device ushort* X_tc;
    const device float*  W;
    const device float*  b;
    device float*        Y;
    uint M, K;
    int  use_tc, use_bf16;
};

kernel void gemv_nt_bias_n1_f32(
    constant Args_gemv_nt_bias_n1_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float sW[512];
    for (uint k = tid; k < a.K && k < 512u; k += bdim.x) sW[k] = a.W[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31u;
    const uint warp_in_blk = tid >> 5u;
    const uint warps_per_blk = bdim.x >> 5u;
    const float b0 = (a.b != nullptr) ? a.b[0] : 0.0f;
    for (uint row = tgid.x * warps_per_blk + warp_in_blk; row < a.M; row += ntg.x * warps_per_blk) {
        float acc = 0.0f;
        ulong base = ulong(row) * a.K;
        if (a.use_tc && a.X_tc != nullptr && (a.K & 3u) == 0u) {
            for (uint k = lane * 4u; k < a.K; k += 128u) {
                ushort4 xp = *(const device ushort4*)(a.X_tc + base + k);
                float w0 = (k + 0u < 512u) ? sW[k + 0u] : a.W[k + 0u];
                float w1 = (k + 1u < 512u) ? sW[k + 1u] : a.W[k + 1u];
                float w2 = (k + 2u < 512u) ? sW[k + 2u] : a.W[k + 2u];
                float w3 = (k + 3u < 512u) ? sW[k + 3u] : a.W[k + 3u];
                acc = fma(tc_to_f32_mtl(xp.x, a.use_bf16), w0, acc);
                acc = fma(tc_to_f32_mtl(xp.y, a.use_bf16), w1, acc);
                acc = fma(tc_to_f32_mtl(xp.z, a.use_bf16), w2, acc);
                acc = fma(tc_to_f32_mtl(xp.w, a.use_bf16), w3, acc);
            }
        } else {
            for (uint k = lane; k < a.K; k += 32u) {
                float xv = (a.use_tc && a.X_tc != nullptr) ? tc_to_f32_mtl(a.X_tc[base + k], a.use_bf16) : a.X_f32[base + k];
                float wv = (k < 512u) ? sW[k] : a.W[k];
                acc = fma(xv, wv, acc);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) a.Y[row] = acc + b0;
    }
}

struct Args_bwd_n1_dw_f32 {
    const device float*  dY;
    const device float*  X_f32;
    const device ushort* X_tc;
    device float*        out_dW;
    uint M, K;
    int  use_tc, use_bf16;
};

kernel void bwd_n1_dw_f32(
    constant Args_bwd_n1_dw_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_buf[8][33];
    const uint tx = tid3.x, ty = tid3.y;
    const uint k = tgid.x * 32u + tx;
    const uint split_m = ntg.y;
    const uint m_per = (a.M + split_m - 1u) / split_m;
    const uint m_beg = tgid.y * m_per;
    const uint m_end = (m_beg + m_per < a.M) ? (m_beg + m_per) : a.M;
    float sum = 0.0f;
    if (k < a.K) {
        for (uint row = m_beg + ty; row < m_end; row += 8u) {
            float xv = (a.use_tc && a.X_tc != nullptr) ? tc_to_f32_mtl(a.X_tc[ulong(row) * a.K + k], a.use_bf16)
                                                       : a.X_f32[ulong(row) * a.K + k];
            sum = fma(a.dY[row], xv, sum);
        }
    }
    s_buf[ty][tx] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && k < a.K) {
        a.out_dW[ulong(tgid.y) * a.K + k] = s_buf[0][tx]+s_buf[1][tx]+s_buf[2][tx]+s_buf[3][tx]
                                          + s_buf[4][tx]+s_buf[5][tx]+s_buf[6][tx]+s_buf[7][tx];
    }
}

struct Args_bwd_n1_dx_elu_tc_f32 {
    const device float*  dY;
    const device float*  W;
    const device float*  X_f32;
    const device ushort* X_tc;
    device float*        dX_f32;
    device ushort*       dX_tc_out;
    device float*        prev_db_out;
    uint  M, K;
    int   use_tc, use_bf16;
    float scale;
};

kernel void bwd_n1_dx_elu_tc_f32(
    constant Args_bwd_n1_dx_elu_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const int bf_i = use_bf ? 1 : 0;
    const bool relu_mode = (a.scale < 0.0f);
    const float abs_sc = relu_mode ? (-a.scale) : a.scale;
    if ((a.K & 1u) == 0u) {
        const uint k0 = (tgid.x * bdim.x + tid3.x) * 2u;
        if (k0 >= a.K) return;
        const float w0 = a.W[k0], w1 = a.W[k0 + 1u];
        float sum0 = 0.0f, sum1 = 0.0f;
        for (uint row = tgid.y; row < a.M; row += ntg.y) {
            ulong idx = ulong(row) * a.K + k0;
            float y0, y1;
            if (a.use_tc && a.X_tc != nullptr) {
                ushort2 xp = *(const device ushort2*)(a.X_tc + idx);
                y0 = tc_to_f32_mtl(xp.x, bf_i);
                y1 = tc_to_f32_mtl(xp.y, bf_i);
            } else {
                float2 xf = *(const device float2*)(a.X_f32 + idx);
                y0 = xf.x; y1 = xf.y;
            }
            float dy_r = a.dY[row];
            float d0 = dy_r * w0 * (relu_mode ? ((y0 > 0.0f) ? 1.0f : 0.0f) : ((y0 >= 0.0f) ? 1.0f : (y0 + 1.0f)));
            float d1 = dy_r * w1 * (relu_mode ? ((y1 > 0.0f) ? 1.0f : 0.0f) : ((y1 >= 0.0f) ? 1.0f : (y1 + 1.0f)));
            if (a.dX_f32 != nullptr) *(device float2*)(a.dX_f32 + idx) = float2(d0, d1);
            if (a.dX_tc_out != nullptr) {
                ushort h0 = use_bf ? f32_to_bf16_bits_mtl(d0) : f32_to_f16_bits_mtl(d0 * abs_sc);
                ushort h1 = use_bf ? f32_to_bf16_bits_mtl(d1) : f32_to_f16_bits_mtl(d1 * abs_sc);
                *(device ushort2*)(a.dX_tc_out + idx) = ushort2(h0, h1);
            }
            sum0 += d0;
            sum1 += d1;
        }
        if (a.prev_db_out != nullptr) {
            hs_atomic_add_f32(&a.prev_db_out[k0], sum0);
            hs_atomic_add_f32(&a.prev_db_out[k0 + 1u], sum1);
        }
        return;
    }
    uint k = tgid.x * bdim.x + tid3.x;
    if (k >= a.K) return;
    float wk = a.W[k];
    float sum_db = 0.0f;
    for (uint row = tgid.y; row < a.M; row += ntg.y) {
        ulong idx = ulong(row) * a.K + k;
        float y = (a.use_tc && a.X_tc != nullptr) ? tc_to_f32_mtl(a.X_tc[idx], bf_i) : a.X_f32[idx];
        float d = a.dY[row] * wk * (relu_mode ? ((y > 0.0f) ? 1.0f : 0.0f) : ((y >= 0.0f) ? 1.0f : (y + 1.0f)));
        if (a.dX_f32 != nullptr) a.dX_f32[idx] = d;
        if (a.dX_tc_out != nullptr) a.dX_tc_out[idx] = use_bf ? f32_to_bf16_bits_mtl(d) : f32_to_f16_bits_mtl(d * abs_sc);
        sum_db += d;
    }
    if (a.prev_db_out != nullptr) hs_atomic_add_f32(&a.prev_db_out[k], sum_db);
}

// ============================================================================
// 19. Apple Silicon Hardware Matrix-Unit TC GEMMs!
//     - Apple7..Apple10+: `simdgroup_half8x8` (`simdgroup_multiply_accumulate`, FP16 -> FP32 acc)
//     - Apple9+ (M3/M4/M5): native `simdgroup_bfloat8x8` (BF16 -> FP32 acc, NEVER on Apple7/8!)
//     - Apple10 (M5 Pro, Metal 4): optional `mpp::tensor_ops::matmul2d` cooperative-tensor fast path
//       when runtime Metal 4 compiler resolves `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`
//     - Vectorized 64-bit `ushort4` global loads (4x fewer load ops on 16-aligned TC tensors!)
//     - 14 KB threadgroup memory -> 2 concurrent threadgroups/core on M1..M5+
// ============================================================================
struct Args_hgemm_nt_bias_act_tc_f16 {
    const device ushort* A_tc;
    const device ushort* B_tc;
    const device float*  bias;
    device float*        Y_f32;
    device ushort*       Y_tc;
    uint M, N, K;
    int  act_mode, use_bf16;
};

kernel void hgemm_nt_bias_act_tc_f16(
    constant Args_hgemm_nt_bias_act_tc_f16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 256 threads = 8 simdgroups arranged 4 (M) x 2 (N) over 128 x 64 tile (32x32 per simdgroup)
    // 12 KB contiguous 16-byte-aligned storage shared by K-loop (sA 8 KB + sB 4 KB) and epilogue (8 x 8x32 float tiles = 8 KB!)
    threadgroup float4 s_raw_f4[768];
    threadgroup ushort* s_raw = reinterpret_cast<threadgroup ushort*>(s_raw_f4);
    threadgroup ushort* sA_raw = s_raw;
    threadgroup ushort* sB_raw = s_raw + 128 * 32;

    const uint row0 = tgid.y * 128u;
    const uint col0 = tgid.x * 64u;
    const uint sg_y = sgid >> 1u;   // 0..3
    const uint sg_x = sgid & 1u;    // 0..1
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const bool vec_k4 = ((a.K & 3u) == 0u);

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
#if HS_HAS_BF16
        if (use_bf) {
            if (vec_k4) {
                for (uint p = 0u; p < 4u; ++p) {
                    uint vflat = tid + p * 256u; // 0..1023 ushort4s = 4096 ushorts
                    uint lm = vflat >> 3u, lk4 = (vflat & 7u) << 2u;
                    uint gm = row0 + lm, gk = k0 + lk4;
                    ushort4 v = (gm < a.M && gk < a.K)
                        ? *reinterpret_cast<const device ushort4*>(a.A_tc + ulong(gm) * a.K + gk)
                        : ushort4(0u);
                    *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) = v;
                }
                for (uint p = 0u; p < 2u; ++p) {
                    uint vflat = tid + p * 256u; // 0..511 ushort4s = 2048 ushorts
                    uint ln = vflat >> 3u, lk4 = (vflat & 7u) << 2u;
                    uint gn = col0 + ln, gk = k0 + lk4;
                    ushort4 v = (gn < a.N && gk < a.K)
                        ? *reinterpret_cast<const device ushort4*>(a.B_tc + ulong(gn) * a.K + gk)
                        : ushort4(0u);
                    *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) = v;
                }
            } else {
                for (uint p = 0u; p < 16u; ++p) {
                    uint flat = tid + p * 256u;
                    uint lm = flat >> 5u, lk = flat & 31u;
                    uint gm = row0 + lm, gk = k0 + lk;
                    sA_raw[flat] = (gm < a.M && gk < a.K) ? a.A_tc[ulong(gm) * a.K + gk] : 0u;
                }
                for (uint p = 0u; p < 8u; ++p) {
                    uint flat = tid + p * 256u;
                    uint ln = flat >> 5u, lk = flat & 31u;
                    uint gn = col0 + ln, gk = k0 + lk;
                    sB_raw[flat] = (gn < a.N && gk < a.K) ? a.B_tc[ulong(gn) * a.K + gk] : 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup bfloat* sA_bf = reinterpret_cast<threadgroup bfloat*>(sA_raw);
            threadgroup bfloat* sB_bf = reinterpret_cast<threadgroup bfloat*>(sB_raw);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(ma[i], sA_bf + (sg_y * 32u + uint(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
                }
                for (int j = 0; j < 4; ++j) {
                    simdgroup_load(mb[j], sB_bf + (sg_x * 32u + uint(j) * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
#endif
        // Universal FP16 path (Apple7..Apple10+): zero-conversion 64-bit ushort4 loads on 4-aligned K!
        if (!use_bf && vec_k4) {
            for (uint p = 0u; p < 4u; ++p) {
                uint vflat = tid + p * 256u;
                uint lm = vflat >> 3u, lk4 = (vflat & 7u) << 2u;
                uint gm = row0 + lm, gk = k0 + lk4;
                ushort4 v = (gm < a.M && gk < a.K)
                    ? *reinterpret_cast<const device ushort4*>(a.A_tc + ulong(gm) * a.K + gk)
                    : ushort4(0u);
                *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) = v;
            }
            for (uint p = 0u; p < 2u; ++p) {
                uint vflat = tid + p * 256u;
                uint ln = vflat >> 3u, lk4 = (vflat & 7u) << 2u;
                uint gn = col0 + ln, gk = k0 + lk4;
                ushort4 v = (gn < a.N && gk < a.K)
                    ? *reinterpret_cast<const device ushort4*>(a.B_tc + ulong(gn) * a.K + gk)
                    : ushort4(0u);
                *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) = v;
            }
        } else {
            threadgroup half* sA_h = reinterpret_cast<threadgroup half*>(sA_raw);
            threadgroup half* sB_h = reinterpret_cast<threadgroup half*>(sB_raw);
            for (uint p = 0u; p < 16u; ++p) {
                uint flat = tid + p * 256u;
                uint lm = flat >> 5u, lk = flat & 31u;
                uint gm = row0 + lm, gk = k0 + lk;
                sA_h[flat] = (gm < a.M && gk < a.K) ? tc_to_half_mtl(a.A_tc[ulong(gm) * a.K + gk], use_bf ? 1 : 0) : half(0.0f);
            }
            for (uint p = 0u; p < 8u; ++p) {
                uint flat = tid + p * 256u;
                uint ln = flat >> 5u, lk = flat & 31u;
                uint gn = col0 + ln, gk = k0 + lk;
                sB_h[flat] = (gn < a.N && gk < a.K) ? tc_to_half_mtl(a.B_tc[ulong(gn) * a.K + gk], use_bf ? 1 : 0) : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half* sA = reinterpret_cast<threadgroup half*>(sA_raw);
        threadgroup half* sB = reinterpret_cast<threadgroup half*>(sB_raw);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sA + (sg_y * 32u + uint(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], sB + (sg_x * 32u + uint(j) * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse dead sA/sB storage as 8x32 per-simdgroup epilogue staging (32 -> 7 barriers, hoisted bias, vectorized writes!)
    threadgroup float* s_sg = reinterpret_cast<threadgroup float*>(s_raw) + sgid * 256u;
    const uint sg_col0 = col0 + sg_x * 32u;
    const bool vec_n4 = ((a.N & 3u) == 0u) && (sg_col0 + 32u <= a.N);
    if (vec_n4) {
        const uint r_base = lane >> 3u;
        const uint c4 = (lane & 7u) << 2u;
        const uint gn4 = sg_col0 + c4;
        const float4 b4 = (a.bias != nullptr) ? *reinterpret_cast<const device float4*>(a.bias + gn4) : float4(0.0f);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], s_sg + uint(j) * 8u, 32u, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = r_base + p * 4u;
                const uint gm = row0 + sg_y * 32u + uint(i) * 8u + r;
                if (gm < a.M) {
                    float4 v = *reinterpret_cast<threadgroup float4*>(s_sg + r * 32u + c4) + b4;
                    if (a.act_mode == 1) {
                        v.x = elu_fwd_mtl(v.x);
                        v.y = elu_fwd_mtl(v.y);
                        v.z = elu_fwd_mtl(v.z);
                        v.w = elu_fwd_mtl(v.w);
                    }
                    const ulong gidx = ulong(gm) * a.N + gn4;
                    if (a.Y_tc != nullptr) {
                        ushort4 h4 = use_bf
                            ? ushort4(f32_to_bf16_bits_mtl(v.x), f32_to_bf16_bits_mtl(v.y), f32_to_bf16_bits_mtl(v.z), f32_to_bf16_bits_mtl(v.w))
                            : ushort4(f32_to_f16_bits_mtl(v.x), f32_to_f16_bits_mtl(v.y), f32_to_f16_bits_mtl(v.z), f32_to_f16_bits_mtl(v.w));
                        *reinterpret_cast<device ushort4*>(a.Y_tc + gidx) = h4;
                    }
                    if (a.Y_f32 != nullptr && a.Y_tc == nullptr) {
                        *reinterpret_cast<device float4*>(a.Y_f32 + gidx) = v;
                    }
                }
            }
            if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint gn = sg_col0 + lane;
        const bool col_ok = (gn < a.N);
        const float bv = (a.bias != nullptr && col_ok) ? a.bias[gn] : 0.0f;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], s_sg + uint(j) * 8u, 32u, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col_ok) {
                for (uint r = 0u; r < 8u; ++r) {
                    const uint gm = row0 + sg_y * 32u + uint(i) * 8u + r;
                    if (gm < a.M) {
                        float v = s_sg[r * 32u + lane] + bv;
                        if (a.act_mode == 1) v = elu_fwd_mtl(v);
                        const ulong gidx = ulong(gm) * a.N + gn;
                        if (a.Y_tc != nullptr) a.Y_tc[gidx] = use_bf ? f32_to_bf16_bits_mtl(v) : f32_to_f16_bits_mtl(v);
                        if (a.Y_f32 != nullptr && a.Y_tc == nullptr) a.Y_f32[gidx] = v;
                    }
                }
            }
            if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Args_hgemm_nn_bwd_dx_tc_f16 {
    const device ushort* dZ_tc;
    const device ushort* W_tc;
    const device ushort* X_prev_tc;
    device float*        dX_f32;
    device ushort*       dX_tc_out;
    device float*        prev_db_out;
    uint M, K, N;
    int  act_mode, use_bf16;
};

kernel void hgemm_nn_bwd_dx_tc_f16(
    constant Args_hgemm_nn_bwd_dx_tc_f16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 12 KB contiguous 16-byte-aligned storage shared by K-loop (dZ 8 KB + W 4 KB) and epilogue (8 x 8x32 float tiles = 8 KB!)
    threadgroup float4 s_raw_f4[768];
    threadgroup ushort* s_raw = reinterpret_cast<threadgroup ushort*>(s_raw_f4);
    threadgroup ushort* sA_raw = s_raw;
    threadgroup ushort* sB_raw = s_raw + 128 * 32;

    const uint row0 = tgid.y * 128u;
    const uint col0 = tgid.x * 64u;
    const uint sg_y = sgid >> 1u;
    const uint sg_x = sgid & 1u;
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const bool vec_nk4 = (((a.N & 3u) == 0u) && ((a.K & 3u) == 0u));

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint n0 = 0u; n0 < a.N; n0 += 32u) {
#if HS_HAS_BF16
        if (use_bf) {
            if (vec_nk4) {
                for (uint p = 0u; p < 4u; ++p) {
                    uint vflat = tid + p * 256u;
                    uint lm = vflat >> 3u, ln4 = (vflat & 7u) << 2u;
                    uint gm = row0 + lm, gn = n0 + ln4;
                    ushort4 v = (gm < a.M && gn < a.N)
                        ? *reinterpret_cast<const device ushort4*>(a.dZ_tc + ulong(gm) * a.N + gn)
                        : ushort4(0u);
                    *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) = v;
                }
                for (uint p = 0u; p < 2u; ++p) {
                    uint vflat = tid + p * 256u;
                    uint ln = vflat >> 4u, lk4 = (vflat & 15u) << 2u;
                    uint gn = n0 + ln, gk = col0 + lk4;
                    ushort4 v = (gn < a.N && gk < a.K)
                        ? *reinterpret_cast<const device ushort4*>(a.W_tc + ulong(gn) * a.K + gk)
                        : ushort4(0u);
                    *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) = v;
                }
            } else {
                for (uint p = 0u; p < 16u; ++p) {
                    uint flat = tid + p * 256u;
                    uint lm = flat >> 5u, ln = flat & 31u;
                    uint gm = row0 + lm, gn = n0 + ln;
                    sA_raw[flat] = (gm < a.M && gn < a.N) ? a.dZ_tc[ulong(gm) * a.N + gn] : 0u;
                }
                for (uint p = 0u; p < 8u; ++p) {
                    uint flat = tid + p * 256u;
                    uint ln = flat >> 6u, lk = flat & 63u;
                    uint gn = n0 + ln, gk = col0 + lk;
                    sB_raw[flat] = (gn < a.N && gk < a.K) ? a.W_tc[ulong(gn) * a.K + gk] : 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup bfloat* sA_bf = reinterpret_cast<threadgroup bfloat*>(sA_raw);
            threadgroup bfloat* sB_bf = reinterpret_cast<threadgroup bfloat*>(sB_raw);
            for (uint nn = 0u; nn < 32u; nn += 8u) {
                simdgroup_bfloat8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(ma[i], sA_bf + (sg_y * 32u + uint(i) * 8u) * 32u + nn, 32u, ulong2(0, 0), false);
                }
                for (int j = 0; j < 4; ++j) {
                    simdgroup_load(mb[j], sB_bf + nn * 64u + (sg_x * 32u + uint(j) * 8u), 64u, ulong2(0, 0), false);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
#endif
        if (!use_bf && vec_nk4) {
            for (uint p = 0u; p < 4u; ++p) {
                uint vflat = tid + p * 256u;
                uint lm = vflat >> 3u, ln4 = (vflat & 7u) << 2u;
                uint gm = row0 + lm, gn = n0 + ln4;
                ushort4 v = (gm < a.M && gn < a.N)
                    ? *reinterpret_cast<const device ushort4*>(a.dZ_tc + ulong(gm) * a.N + gn)
                    : ushort4(0u);
                *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) = v;
            }
            for (uint p = 0u; p < 2u; ++p) {
                uint vflat = tid + p * 256u;
                uint ln = vflat >> 4u, lk4 = (vflat & 15u) << 2u;
                uint gn = n0 + ln, gk = col0 + lk4;
                ushort4 v = (gn < a.N && gk < a.K)
                    ? *reinterpret_cast<const device ushort4*>(a.W_tc + ulong(gn) * a.K + gk)
                    : ushort4(0u);
                *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) = v;
            }
        } else {
            threadgroup half* sA_h = reinterpret_cast<threadgroup half*>(sA_raw);
            threadgroup half* sB_h = reinterpret_cast<threadgroup half*>(sB_raw);
            for (uint p = 0u; p < 16u; ++p) {
                uint flat = tid + p * 256u;
                uint lm = flat >> 5u, ln = flat & 31u;
                uint gm = row0 + lm, gn = n0 + ln;
                sA_h[flat] = (gm < a.M && gn < a.N) ? tc_to_half_mtl(a.dZ_tc[ulong(gm) * a.N + gn], use_bf ? 1 : 0) : half(0.0f);
            }
            for (uint p = 0u; p < 8u; ++p) {
                uint flat = tid + p * 256u;
                uint ln = flat >> 6u, lk = flat & 63u;
                uint gn = n0 + ln, gk = col0 + lk;
                sB_h[flat] = (gn < a.N && gk < a.K) ? tc_to_half_mtl(a.W_tc[ulong(gn) * a.K + gk], use_bf ? 1 : 0) : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half* sA = reinterpret_cast<threadgroup half*>(sA_raw);
        threadgroup half* sB = reinterpret_cast<threadgroup half*>(sB_raw);
        for (uint nn = 0u; nn < 32u; nn += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sA + (sg_y * 32u + uint(i) * 8u) * 32u + nn, 32u, ulong2(0, 0), false);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], sB + nn * 64u + (sg_x * 32u + uint(j) * 8u), 64u, ulong2(0, 0), false);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse dead sA/sB storage as 8x32 per-simdgroup epilogue staging (32 -> 7 barriers, vectorized X_prev/dX, 4x fewer shuffles!)
    const float inv_sc = use_bf ? 1.0f : FP16_GRAD_INV_SCALE;
    const int bf_i = use_bf ? 1 : 0;
    threadgroup float* s_sg = reinterpret_cast<threadgroup float*>(s_raw) + sgid * 256u;
    const uint sg_col0 = col0 + sg_x * 32u;
    const bool vec_k4 = ((a.K & 3u) == 0u) && (sg_col0 + 32u <= a.K);
    if (vec_k4) {
        const uint r_base = lane >> 3u;
        const uint c4 = (lane & 7u) << 2u;
        const uint gk4 = sg_col0 + c4;
        float4 db4 = float4(0.0f);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], s_sg + uint(j) * 8u, 32u, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = r_base + p * 4u;
                const uint gm = row0 + sg_y * 32u + uint(i) * 8u + r;
                if (gm < a.M) {
                    const ulong gidx = ulong(gm) * a.K + gk4;
                    float4 v_sc = *reinterpret_cast<threadgroup float4*>(s_sg + r * 32u + c4);
                    if (a.act_mode == 1 && a.X_prev_tc != nullptr) {
                        ushort4 xp = *reinterpret_cast<const device ushort4*>(a.X_prev_tc + gidx);
                        float y0 = tc_to_f32_mtl(xp.x, bf_i);
                        float y1 = tc_to_f32_mtl(xp.y, bf_i);
                        float y2 = tc_to_f32_mtl(xp.z, bf_i);
                        float y3 = tc_to_f32_mtl(xp.w, bf_i);
                        v_sc.x *= ((y0 >= 0.0f) ? 1.0f : (y0 + 1.0f));
                        v_sc.y *= ((y1 >= 0.0f) ? 1.0f : (y1 + 1.0f));
                        v_sc.z *= ((y2 >= 0.0f) ? 1.0f : (y2 + 1.0f));
                        v_sc.w *= ((y3 >= 0.0f) ? 1.0f : (y3 + 1.0f));
                    }
                    db4 += v_sc;
                    if (a.dX_tc_out != nullptr) {
                        ushort4 h4 = use_bf
                            ? ushort4(f32_to_bf16_bits_mtl(v_sc.x), f32_to_bf16_bits_mtl(v_sc.y), f32_to_bf16_bits_mtl(v_sc.z), f32_to_bf16_bits_mtl(v_sc.w))
                            : ushort4(f32_to_f16_bits_mtl(v_sc.x), f32_to_f16_bits_mtl(v_sc.y), f32_to_f16_bits_mtl(v_sc.z), f32_to_f16_bits_mtl(v_sc.w));
                        *reinterpret_cast<device ushort4*>(a.dX_tc_out + gidx) = h4;
                    }
                    if (a.dX_f32 != nullptr && a.dX_tc_out == nullptr) {
                        *reinterpret_cast<device float4*>(a.dX_f32 + gidx) = v_sc * inv_sc;
                    }
                }
            }
            if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (a.prev_db_out != nullptr) {
            db4.x += simd_shuffle_xor(db4.x, ushort(8));
            db4.y += simd_shuffle_xor(db4.y, ushort(8));
            db4.z += simd_shuffle_xor(db4.z, ushort(8));
            db4.w += simd_shuffle_xor(db4.w, ushort(8));
            db4.x += simd_shuffle_xor(db4.x, ushort(16));
            db4.y += simd_shuffle_xor(db4.y, ushort(16));
            db4.z += simd_shuffle_xor(db4.z, ushort(16));
            db4.w += simd_shuffle_xor(db4.w, ushort(16));
            if (lane < 8u) {
                db4 *= inv_sc;
                hs_atomic_add_f32(&a.prev_db_out[gk4 + 0u], db4.x);
                hs_atomic_add_f32(&a.prev_db_out[gk4 + 1u], db4.y);
                hs_atomic_add_f32(&a.prev_db_out[gk4 + 2u], db4.z);
                hs_atomic_add_f32(&a.prev_db_out[gk4 + 3u], db4.w);
            }
        }
    } else {
        const uint gk = sg_col0 + lane;
        const bool col_ok = (gk < a.K);
        float db_col = 0.0f;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], s_sg + uint(j) * 8u, 32u, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col_ok) {
                for (uint r = 0u; r < 8u; ++r) {
                    const uint gm = row0 + sg_y * 32u + uint(i) * 8u + r;
                    if (gm < a.M) {
                        const ulong gidx = ulong(gm) * a.K + gk;
                        float v_sc = s_sg[r * 32u + lane];
                        if (a.act_mode == 1 && a.X_prev_tc != nullptr) {
                            float y = tc_to_f32_mtl(a.X_prev_tc[gidx], bf_i);
                            v_sc *= ((y >= 0.0f) ? 1.0f : (y + 1.0f));
                        }
                        db_col += v_sc;
                        if (a.dX_tc_out != nullptr) a.dX_tc_out[gidx] = use_bf ? f32_to_bf16_bits_mtl(v_sc) : f32_to_f16_bits_mtl(v_sc);
                        if (a.dX_f32 != nullptr && a.dX_tc_out == nullptr) a.dX_f32[gidx] = v_sc * inv_sc;
                    }
                }
            }
            if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (a.prev_db_out != nullptr && col_ok) {
            hs_atomic_add_f32(&a.prev_db_out[gk], db_col * inv_sc);
        }
    }
}

struct Args_hgemm_tn_bwd_dw_tc_f16 {
    const device ushort* dZ_tc;
    const device ushort* X_tc;
    device float*        dW_out;
    uint N, K, M;
    int  use_bf16;
};

kernel void hgemm_tn_bwd_dw_tc_f16(
    constant Args_hgemm_tn_bwd_dw_tc_f16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    // 128 threads = 4 simdgroups arranged 2 (N) x 2 (K) over 64 x 64 tile (32x32 per simdgroup)
    // 8 KB contiguous 16-byte-aligned storage shared by M-loop (dZ 4 KB + X 4 KB) and epilogue (4 x 16x32 float tiles = 8 KB -> 4 TGs/core!)
    threadgroup float4 s_raw_f4[512];
    threadgroup ushort* s_raw = reinterpret_cast<threadgroup ushort*>(s_raw_f4);
    threadgroup ushort* sA_raw = s_raw;
    threadgroup ushort* sB_raw = s_raw + 32 * 64;

    const uint row0 = tgid.y * 64u;
    const uint col0 = tgid.x * 64u;
    const uint sg_y = sgid >> 1u; // 0..1
    const uint sg_x = sgid & 1u;  // 0..1
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const bool vec_nk4 = (((a.N & 3u) == 0u) && ((a.K & 3u) == 0u));

    const uint split_k = ntg.z;
    const uint m_per = (((a.M + split_k - 1u) / split_k) + 31u) & ~31u;
    const uint m_beg = tgid.z * m_per;
    const uint m_end = (m_beg + m_per < a.M) ? (m_beg + m_per) : a.M;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (m_beg < m_end) {
        for (uint m0 = m_beg; m0 < m_end; m0 += 32u) {
#if HS_HAS_BF16
            if (use_bf) {
                if (vec_nk4) {
                    for (uint p = 0u; p < 4u; ++p) {
                        uint vflat = tid + p * 128u; // 0..511 ushort4s = 2048 ushorts
                        uint lm = vflat >> 4u, lc4 = (vflat & 15u) << 2u;
                        uint gm = m0 + lm, gn = row0 + lc4, gk = col0 + lc4;
                        *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) =
                            (gm < m_end && gn < a.N) ? *reinterpret_cast<const device ushort4*>(a.dZ_tc + ulong(gm) * a.N + gn) : ushort4(0u);
                        *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) =
                            (gm < m_end && gk < a.K) ? *reinterpret_cast<const device ushort4*>(a.X_tc + ulong(gm) * a.K + gk) : ushort4(0u);
                    }
                } else {
                    for (uint p = 0u; p < 16u; ++p) {
                        uint flat = tid + p * 128u;
                        uint lm = flat >> 6u, lc = flat & 63u;
                        uint gm = m0 + lm, gn = row0 + lc, gk = col0 + lc;
                        sA_raw[flat] = (gm < m_end && gn < a.N) ? a.dZ_tc[ulong(gm) * a.N + gn] : 0u;
                        sB_raw[flat] = (gm < m_end && gk < a.K) ? a.X_tc[ulong(gm) * a.K + gk] : 0u;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup bfloat* sA_bf = reinterpret_cast<threadgroup bfloat*>(sA_raw);
                threadgroup bfloat* sB_bf = reinterpret_cast<threadgroup bfloat*>(sB_raw);
                for (uint mm = 0u; mm < 32u; mm += 8u) {
                    simdgroup_bfloat8x8 ma[4], mb[4];
                    for (int i = 0; i < 4; ++i) {
                        simdgroup_load(ma[i], sA_bf + mm * 64u + (sg_y * 32u + uint(i) * 8u), 64u, ulong2(0, 0), true);
                    }
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_load(mb[j], sB_bf + mm * 64u + (sg_x * 32u + uint(j) * 8u), 64u, ulong2(0, 0), false);
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
#endif
            if (!use_bf && vec_nk4) {
                for (uint p = 0u; p < 4u; ++p) {
                    uint vflat = tid + p * 128u;
                    uint lm = vflat >> 4u, lc4 = (vflat & 15u) << 2u;
                    uint gm = m0 + lm, gn = row0 + lc4, gk = col0 + lc4;
                    *reinterpret_cast<threadgroup ushort4*>(sA_raw + (vflat << 2u)) =
                        (gm < m_end && gn < a.N) ? *reinterpret_cast<const device ushort4*>(a.dZ_tc + ulong(gm) * a.N + gn) : ushort4(0u);
                    *reinterpret_cast<threadgroup ushort4*>(sB_raw + (vflat << 2u)) =
                        (gm < m_end && gk < a.K) ? *reinterpret_cast<const device ushort4*>(a.X_tc + ulong(gm) * a.K + gk) : ushort4(0u);
                }
            } else {
                threadgroup half* sA_h = reinterpret_cast<threadgroup half*>(sA_raw);
                threadgroup half* sB_h = reinterpret_cast<threadgroup half*>(sB_raw);
                for (uint p = 0u; p < 16u; ++p) {
                    uint flat = tid + p * 128u;
                    uint lm = flat >> 6u, lc = flat & 63u;
                    uint gm = m0 + lm, gn = row0 + lc, gk = col0 + lc;
                    sA_h[flat] = (gm < m_end && gn < a.N) ? tc_to_half_mtl(a.dZ_tc[ulong(gm) * a.N + gn], use_bf ? 1 : 0) : half(0.0f);
                    sB_h[flat] = (gm < m_end && gk < a.K) ? tc_to_half_mtl(a.X_tc[ulong(gm) * a.K + gk], use_bf ? 1 : 0) : half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half* sA = reinterpret_cast<threadgroup half*>(sA_raw);
            threadgroup half* sB = reinterpret_cast<threadgroup half*>(sB_raw);
            for (uint mm = 0u; mm < 32u; mm += 8u) {
                simdgroup_half8x8 ma[4], mb[4];
                // dZ^T[N, M] -> load dZ[mm:mm+8, n0:n0+8] with transpose = true!
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(ma[i], sA + mm * 64u + (sg_y * 32u + uint(i) * 8u), 64u, ulong2(0, 0), true);
                }
                for (int j = 0; j < 4; ++j) {
                    simdgroup_load(mb[j], sB + mm * 64u + (sg_x * 32u + uint(j) * 8u), 64u, ulong2(0, 0), false);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse dead sA/sB storage as 16x32 per-simdgroup epilogue staging (32 -> 3 barriers, vectorized float4 writes!)
    const float inv_sc = use_bf ? 1.0f : FP16_GRAD_INV_SCALE;
    device float* dst_slice = a.dW_out + ulong(tgid.z) * ulong(a.N) * a.K;
    threadgroup float* s_sg = reinterpret_cast<threadgroup float*>(s_raw) + sgid * 512u;
    const uint sg_col0 = col0 + sg_x * 32u;
    const bool vec_k4 = ((a.K & 3u) == 0u) && (sg_col0 + 32u <= a.K);
    if (vec_k4) {
        const uint r_base = lane >> 3u;
        const uint c4 = (lane & 7u) << 2u;
        const uint gk4 = sg_col0 + c4;
        for (int ih = 0; ih < 2; ++ih) {
            for (int ii = 0; ii < 2; ++ii) {
                for (int j = 0; j < 4; ++j) {
                    simdgroup_store(acc[ih * 2 + ii][j], s_sg + uint(ii) * 256u + uint(j) * 8u, 32u, ulong2(0, 0), false);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0u; p < 4u; ++p) {
                const uint r = r_base + p * 4u;
                const uint gn = row0 + sg_y * 32u + uint(ih) * 16u + r;
                if (gn < a.N) {
                    float4 v = (*reinterpret_cast<threadgroup float4*>(s_sg + r * 32u + c4)) * inv_sc;
                    *reinterpret_cast<device float4*>(dst_slice + ulong(gn) * a.K + gk4) = v;
                }
            }
            if (ih == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint gk = sg_col0 + lane;
        const bool col_ok = (gk < a.K);
        for (int ih = 0; ih < 2; ++ih) {
            for (int ii = 0; ii < 2; ++ii) {
                for (int j = 0; j < 4; ++j) {
                    simdgroup_store(acc[ih * 2 + ii][j], s_sg + uint(ii) * 256u + uint(j) * 8u, 32u, ulong2(0, 0), false);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col_ok) {
                for (uint r = 0u; r < 16u; ++r) {
                    const uint gn = row0 + sg_y * 32u + uint(ih) * 16u + r;
                    if (gn < a.N) {
                        dst_slice[ulong(gn) * a.K + gk] = s_sg[r * 32u + lane] * inv_sc;
                    }
                }
            }
            if (ih == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Args_reduce_col_sum_tc_f32 {
    const device ushort* X_tc;
    device float*        out;
    uint  M, N;
    int   use_bf16;
    float inv_scale;
};

kernel void reduce_col_sum_tc_f32(
    constant Args_reduce_col_sum_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[8][33];
    const uint tx = tid3.x, ty = tid3.y;
    const uint col = tgid.x * 32u + tx;
    const uint split_m = ntg.y;
    const uint m_per = (a.M + split_m - 1u) / split_m;
    const uint m_beg = tgid.y * m_per;
    const uint m_end = (m_beg + m_per < a.M) ? (m_beg + m_per) : a.M;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (col < a.N) {
        uint m = m_beg + ty;
        for (; m + 8u < m_end; m += 16u) {
            sum0 += tc_to_f32_mtl(a.X_tc[ulong(m) * a.N + col], a.use_bf16);
            sum1 += tc_to_f32_mtl(a.X_tc[ulong(m + 8u) * a.N + col], a.use_bf16);
        }
        for (; m < m_end; m += 8u) {
            sum0 += tc_to_f32_mtl(a.X_tc[ulong(m) * a.N + col], a.use_bf16);
        }
    }
    s_red[ty][tx] = sum0 + sum1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < a.N) {
        float tot = (s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                   + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx]) * a.inv_scale;
        a.out[ulong(tgid.y) * a.N + col] = tot;
    }
}

struct Args_cast_f32_to_tc_2d_pad_f32 {
    const device float* src;
    device ushort*      dst;
    uint  src_rows, src_cols, dst_rows, dst_cols;
    int   use_bf16;
    float scale;
};

kernel void cast_f32_to_tc_2d_pad_f32(
    constant Args_cast_f32_to_tc_2d_pad_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint c = tgid.x * 16u + tid3.x;
    uint r = tgid.y * 16u + tid3.y;
    if (r >= a.dst_rows || c >= a.dst_cols) return;
    ulong dst_idx = ulong(r) * a.dst_cols + c;
    if (r < a.src_rows && c < a.src_cols) {
        float v = a.src[ulong(r) * a.src_cols + c] * a.scale;
        a.dst[dst_idx] = a.use_bf16 ? f32_to_bf16_bits_mtl(v) : f32_to_f16_bits_mtl(v);
    } else {
        a.dst[dst_idx] = 0u;
    }
}

struct Args_reduce_splitk_unpad_f32 {
    const device float* partials;
    device float*       out;
    uint split_k, N_real, K_real, K_pad, NK_pad;
};

kernel void reduce_splitk_unpad_f32(
    constant Args_reduce_splitk_unpad_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint k = tgid.x * 16u + tid3.x;
    uint n = tgid.y * 16u + tid3.y;
    if (n >= a.N_real || k >= a.K_real) return;
    const bool accum = ((a.split_k & 0x80000000u) != 0u);
    const uint sk = a.split_k & 0x7FFFFFFFu;
    ulong src_off = ulong(n) * a.K_pad + k;
    float s = 0.0f;
    for (uint z = 0u; z < sk; ++z) s += a.partials[ulong(z) * a.NK_pad + src_off];
    if (accum) a.out[ulong(n) * a.K_real + k] += s;
    else       a.out[ulong(n) * a.K_real + k] = s;
}

struct Args_add_bias_unpad_f32 {
    const device float* Y_pad;
    const device float* bias;
    device float*       Y_out;
    uint M, N_real, N_pad;
    int  act_mode;
};

kernel void add_bias_unpad_f32(
    constant Args_add_bias_unpad_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    uint col = tgid.x * bdim.x + tid3.x;
    if (col >= a.N_real) return;
    float b = (a.bias != nullptr) ? a.bias[col] : 0.0f;
    for (uint row = tgid.y; row < a.M; row += ntg.y) {
        float v = a.Y_pad[ulong(row) * a.N_pad + col] + b;
        if (a.act_mode == 1) v = elu_fwd_mtl(v);
        a.Y_out[ulong(row) * a.N_real + col] = v;
    }
}

// 20. HyperSim v4.8 PPO Memory-Compression Kernels (58/58/58 CUDA/ROCm/Metal ABI Parity)
struct Args_bwd_n1_fused_tc_f32 {
    const device float*  dY;
    const device float*  W;
    const device ushort* X_tc;
    device float*        out_dW;
    device ushort*       dX_tc_out;
    device float*        prev_db_out;
    uint  M, K;
    int   use_bf16;
    float scale;
};

kernel void bwd_n1_fused_tc_f32(
    constant Args_bwd_n1_fused_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_red[256];
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const int bf_i = use_bf ? 1 : 0;
    const bool relu_mode = (a.scale < 0.0f);
    const float abs_sc = relu_mode ? (-a.scale) : a.scale;
    const uint k0 = (tgid.x * bdim.x + tid3.x) * 4u;
    const uint row_beg = tgid.y * bdim.y + tid3.y;
    const uint row_stp = ntg.y * bdim.y;
    float dwv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dbv[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (k0 + 3u < a.K) {
        const float4 wv = *(const device float4*)(a.W + k0);
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.K + k0;
            ushort4 xp = *(const device ushort4*)(a.X_tc + idx);
            const float dy_r = a.dY[row];
            float y0 = tc_to_f32_mtl(xp.x, bf_i), y1 = tc_to_f32_mtl(xp.y, bf_i);
            float y2 = tc_to_f32_mtl(xp.z, bf_i), y3 = tc_to_f32_mtl(xp.w, bf_i);
            dwv[0] = fma(dy_r, y0, dwv[0]);
            dwv[1] = fma(dy_r, y1, dwv[1]);
            dwv[2] = fma(dy_r, y2, dwv[2]);
            dwv[3] = fma(dy_r, y3, dwv[3]);
            float d0 = dy_r * wv.x * (relu_mode ? ((y0 > 0.0f) ? 1.0f : 0.0f) : ((y0 >= 0.0f) ? 1.0f : (y0 + 1.0f)));
            float d1 = dy_r * wv.y * (relu_mode ? ((y1 > 0.0f) ? 1.0f : 0.0f) : ((y1 >= 0.0f) ? 1.0f : (y1 + 1.0f)));
            float d2 = dy_r * wv.z * (relu_mode ? ((y2 > 0.0f) ? 1.0f : 0.0f) : ((y2 >= 0.0f) ? 1.0f : (y2 + 1.0f)));
            float d3 = dy_r * wv.w * (relu_mode ? ((y3 > 0.0f) ? 1.0f : 0.0f) : ((y3 >= 0.0f) ? 1.0f : (y3 + 1.0f)));
            *(device ushort4*)(a.dX_tc_out + idx) = ushort4(
                use_bf ? f32_to_bf16_bits_mtl(d0) : f32_to_f16_bits_mtl(d0 * abs_sc),
                use_bf ? f32_to_bf16_bits_mtl(d1) : f32_to_f16_bits_mtl(d1 * abs_sc),
                use_bf ? f32_to_bf16_bits_mtl(d2) : f32_to_f16_bits_mtl(d2 * abs_sc),
                use_bf ? f32_to_bf16_bits_mtl(d3) : f32_to_f16_bits_mtl(d3 * abs_sc));
            dbv[0] += d0; dbv[1] += d1; dbv[2] += d2; dbv[3] += d3;
        }
    }
    if (bdim.y > 1u) {
        for (int i = 0; i < 4; ++i) {
            s_red[tid3.y * bdim.x + tid3.x] = dwv[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid3.y == 0u && k0 + 3u < a.K) {
                float tot = s_red[tid3.x];
                for (uint r = 1u; r < bdim.y; ++r) tot += s_red[r * bdim.x + tid3.x];
                hs_atomic_add_f32(&a.out_dW[k0 + uint(i)], tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (k0 + 3u < a.K) {
        for (int i = 0; i < 4; ++i) hs_atomic_add_f32(&a.out_dW[k0 + uint(i)], dwv[i]);
    }
    if (a.prev_db_out != nullptr) {
        if (bdim.y > 1u) {
            for (int i = 0; i < 4; ++i) {
                s_red[tid3.y * bdim.x + tid3.x] = dbv[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid3.y == 0u && k0 + 3u < a.K) {
                    float tot = s_red[tid3.x];
                    for (uint r = 1u; r < bdim.y; ++r) tot += s_red[r * bdim.x + tid3.x];
                    hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], tot);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (k0 + 3u < a.K) {
            for (int i = 0; i < 4; ++i) hs_atomic_add_f32(&a.prev_db_out[k0 + uint(i)], dbv[i]);
        }
    }
}

struct Args_prenorm_cobs_to_tc_f32 {
    const device float* r_cobs;
    const device float* c_mean;
    const device float* c_std;
    device ushort*      r_cobs_tc;
    uint  TN, Dc, Dc_pad;
    float eps;
    int   use_norm, use_bf16;
};

kernel void prenorm_cobs_to_tc_f32(
    constant Args_prenorm_cobs_to_tc_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const uint d0 = (tgid.x * bdim.x + tid3.x) * 2u;
    if (d0 >= a.Dc_pad) return;
    const uint d1 = d0 + 1u;
    const bool c0 = (d0 < a.Dc), c1 = (d1 < a.Dc);
    const float cm0   = (a.use_norm && c0) ? a.c_mean[d0] : 0.0f;
    const float cinv0 = (a.use_norm && c0) ? (1.0f / (a.c_std[d0] + a.eps)) : 1.0f;
    const float cm1   = (a.use_norm && c1) ? a.c_mean[d1] : 0.0f;
    const float cinv1 = (a.use_norm && c1) ? (1.0f / (a.c_std[d1] + a.eps)) : 1.0f;
    const uint row_beg = tgid.y * bdim.y + tid3.y;
    const uint row_stp = ntg.y * bdim.y;
    for (uint row = row_beg; row < a.TN; row += row_stp) {
        ulong src_base = ulong(row) * a.Dc;
        float xc0 = c0 ? ((a.r_cobs[src_base + d0] - cm0) * cinv0) : 0.0f;
        float xc1 = c1 ? ((a.r_cobs[src_base + d1] - cm1) * cinv1) : 0.0f;
        ushort hc0 = c0 ? (use_bf ? f32_to_bf16_bits_mtl(xc0) : f32_to_f16_bits_mtl(xc0)) : 0u;
        ushort hc1 = c1 ? (use_bf ? f32_to_bf16_bits_mtl(xc1) : f32_to_f16_bits_mtl(xc1)) : 0u;
        *(device ushort2*)(a.r_cobs_tc + ulong(row) * a.Dc_pad + d0) = ushort2(hc0, hc1);
    }
}

struct Args_gather_rows_u16_dual_f32 {
    const device ushort* src_tc;
    const device int*    indices;
    device ushort*       dst_c_tc;
    device ushort*       dst_a_tc;
    uint MB, Da, Da_pad, Dc_pad;
};

kernel void gather_rows_u16_dual_f32(
    constant Args_gather_rows_u16_dual_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    const uint d0 = (tgid.x * bdim.x + tid3.x) * 8u;
    if (d0 >= a.Dc_pad) return;
    const bool do_a = (a.dst_a_tc != nullptr && d0 < a.Da_pad);
    const bool full_a = (d0 + 8u <= a.Da);
    const uint row_beg = tgid.y * bdim.y + tid3.y;
    const uint row_stp = ntg.y * bdim.y;
    for (uint row = row_beg; row < a.MB; row += row_stp) {
        uint src_row = (a.indices != nullptr) ? uint(a.indices[row]) : row;
        ulong src_off = ulong(src_row) * a.Dc_pad + d0;
        ulong dst_c_off = ulong(row) * a.Dc_pad + d0;
        ushort4 v0 = *(const device ushort4*)(a.src_tc + src_off);
        ushort4 v1 = *(const device ushort4*)(a.src_tc + src_off + 4u);
        *(device ushort4*)(a.dst_c_tc + dst_c_off)      = v0;
        *(device ushort4*)(a.dst_c_tc + dst_c_off + 4u) = v1;
        if (do_a) {
            ulong dst_a_off = ulong(row) * a.Da_pad + d0;
            if (full_a) {
                *(device ushort4*)(a.dst_a_tc + dst_a_off)      = v0;
                *(device ushort4*)(a.dst_a_tc + dst_a_off + 4u) = v1;
            } else {
                ushort4 m0 = ushort4((d0+0u < a.Da) ? v0.x : 0u, (d0+1u < a.Da) ? v0.y : 0u, (d0+2u < a.Da) ? v0.z : 0u, (d0+3u < a.Da) ? v0.w : 0u);
                ushort4 m1 = ushort4((d0+4u < a.Da) ? v1.x : 0u, (d0+5u < a.Da) ? v1.y : 0u, (d0+6u < a.Da) ? v1.z : 0u, (d0+7u < a.Da) ? v1.w : 0u);
                *(device ushort4*)(a.dst_a_tc + dst_a_off)      = m0;
                *(device ushort4*)(a.dst_a_tc + dst_a_off + 4u) = m1;
            }
        }
    }
}

// ============================================================================
// 21. HyperSim v4.9 Dynamic Scaled FP8 (E4M3 / E5M2) Portable Metal Mirror
// ============================================================================
inline uchar f32_to_e4m3_mtl(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24) & 0x80u;
    float ax = fabs(x);
    if (!isfinite(ax) || ax >= 448.0f) return uchar(sign | 0x7Eu);
    if (ax < (1.0f / 1024.0f)) return uchar(sign);
    uint au = as_type<uint>(ax);
    int exp = int((au >> 23) & 0xFFu) - 120;
    uint man = au & 0x7FFFFFu;
    if (exp <= 0) {
        uint m = uint(ax * 512.0f + 0.5f);
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | (m & 0x7u));
    }
    uint rb = 0x7FFFFu + ((man >> 20) & 1u);
    uint mr = man + rb;
    if (mr >= 0x800000u) { mr = 0u; ++exp; }
    uint eb = uint(exp), mb = (mr >> 20) & 0x7u;
    if (eb >= 15u && (eb > 15u || mb >= 7u)) return uchar(sign | 0x7Eu);
    return uchar(sign | (eb << 3) | mb);
}

inline uchar f32_to_e5m2_mtl(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24) & 0x80u;
    float ax = fabs(x);
    if (!isfinite(ax) || ax >= 57344.0f) return uchar(sign | 0x7Bu);
    if (ax < (1.0f / 131072.0f)) return uchar(sign);
    uint au = as_type<uint>(ax);
    int exp = int((au >> 23) & 0xFFu) - 112;
    uint man = au & 0x7FFFFFu;
    if (exp <= 0) {
        uint m = uint(ax * 65536.0f + 0.5f);
        if (m >= 4u) return uchar(sign | 0x04u);
        return uchar(sign | (m & 0x3u));
    }
    uint rb = 0xFFFFFu + ((man >> 21) & 1u);
    uint mr = man + rb;
    if (mr >= 0x800000u) { mr = 0u; ++exp; }
    if (exp >= 31) return uchar(sign | 0x7Bu);
    return uchar(sign | (uint(exp) << 2) | ((mr >> 21) & 0x3u));
}

inline float e4m3_to_f32_mtl(uchar b) {
    uint sign = (uint(b) & 0x80u) << 24;
    uint exp  = (uint(b) >> 3) & 0xFu;
    uint man  = uint(b) & 0x7u;
    if (exp == 0u) {
        float v = float(man) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (man << 20));
}

inline void hs_atomic_max_pos_f32(device float* dst, float val) {
    if (val > 0.0f && isfinite(val)) {
        atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(dst), as_type<uint>(val), memory_order_relaxed);
    }
}

struct Args_fp8_reduce_amax_f32 {
    const device float* src;
    device float*       out_scale3;
    uint  N;
    float target_max;
};

kernel void fp8_reduce_amax_f32(
    constant Args_fp8_reduce_amax_f32& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float s_max[8];
    if (tid < 8u) s_max[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gid = tgid.x * 256u + tid;
    const uint stride = ntg.x * 256u;
    float mx = 0.0f;
    for (uint i = gid; i < a.N; i += stride) {
        float v = fabs(a.src[i]);
        if (isfinite(v) && v > mx) mx = v;
    }
    mx = simd_max(mx);
    if (lane == 0u) s_max[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint w = 0u; w < 8u; ++w) tot = fmax(tot, s_max[w]);
        if (ntg.x == 1u) {
            float am = fmax(tot, 1e-6f);
            a.out_scale3[0] = am;
            a.out_scale3[1] = a.target_max / am;
            a.out_scale3[2] = am / a.target_max;
        } else {
            hs_atomic_max_pos_f32(&a.out_scale3[0], tot);
        }
    }
}

struct Args_fp8_quant_w_both_f32 {
    const device float* W;
    device uchar*       W_fp8;
    device uchar*       W_T_fp8;
    device float*       scale3;
    uint N_real, K_real, N_pad, K_pad;
};

kernel void fp8_quant_w_both_f32(
    constant Args_fp8_quant_w_both_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup uchar s_tile[32][33];
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    const float am = fmax(a.scale3[0], 1e-6f);
    const float sc = 448.0f / am;
    if (tgid.x == 0u && tgid.y == 0u && tx == 0u && ty == 0u) {
        a.scale3[1] = sc;
        a.scale3[2] = am * (1.0f / 448.0f);
    }
    const uint c0 = tgid.x * 32u;
    const uint r0 = tgid.y * 32u;
    const uint c  = c0 + tx;
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint yr = ty + j;
        const uint r  = r0 + yr;
        uchar q = 0u;
        if (r < a.N_real && c < a.K_real) {
            q = f32_to_e4m3_mtl(a.W[ulong(r) * a.K_real + c] * sc);
        }
        if (r < a.N_pad && c < a.K_pad) {
            a.W_fp8[ulong(r) * a.K_pad + c] = q;
        }
        s_tile[yr][tx] = q;
    }
    if (a.W_T_fp8 != nullptr) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_r = r0 + tx;
        if (out_r < a.N_pad) {
            for (uint j = 0u; j < 32u; j += 8u) {
                const uint xc = ty + j;
                const uint out_c = c0 + xc;
                if (out_c < a.K_pad) {
                    a.W_T_fp8[ulong(out_c) * a.N_pad + out_r] = s_tile[tx][xc];
                }
            }
        }
    }
}

struct Args_fp8_update_scales_f32 {
    device float* slots_16;
    uint num_slots;
};

kernel void fp8_update_scales_f32(
    constant Args_fp8_update_scales_f32& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    bool do_init   = ((a.num_slots & 0x80000000u) != 0u);
    bool grad_e4m3 = ((a.num_slots & 0x40000000u) != 0u);
    uint ns = a.num_slots & 0x3FFFFFFFu;
    if (tid >= ns) return;
    device float* sl = a.slots_16 + ulong(tid) * 16u;
    if (do_init) {
        bool is_grad = (tid >= 7u);
        float target = (is_grad && !grad_e4m3) ? 14336.0f : 224.0f;
        float init_am = is_grad ? (grad_e4m3 ? 1.0f : 14.0f) : 16.0f;
        float min_am = is_grad ? 1e-9f : 1e-4f;
        sl[0] = target / init_am;
        sl[1] = init_am / target;
        sl[2] = 0.0f;
        sl[3] = as_type<float>(0u);
        for (int i = 0; i < 8; ++i) sl[4 + i] = init_am;
        sl[12] = target;
        sl[13] = min_am;
        return;
    }
    float am = sl[2];
    if (am > 0.0f && isfinite(am)) {
        uint head = as_type<uint>(sl[3]) & 7u;
        sl[4u + head] = am;
        sl[3] = as_type<float>((head + 1u) & 7u);
        float mx = sl[4];
        for (int i = 1; i < 8; ++i) mx = fmax(mx, sl[4 + i]);
        mx = fmax(mx, sl[13]);
        sl[0] = sl[12] / mx;
        sl[1] = mx / sl[12];
        sl[2] = 0.0f;
    }
}

struct Args_fp8_prenorm_cobs_e4m3_f32 {
    const device float* r_cobs;
    const device float* c_mean;
    const device float* c_std;
    device uchar*       r_cobs_fp8;
    device float*       scale_slot;
    uint  TN, Dc, Dc_pad;
    float eps;
    int   use_norm;
};

kernel void fp8_prenorm_cobs_e4m3_f32(
    constant Args_fp8_prenorm_cobs_e4m3_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_max[8];
    if (tid < 8u) s_max[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d0 = (tgid.x * bdim.x + tid3.x) * 2u;
    uint row_beg = tgid.y * bdim.y + tid3.y;
    uint row_stp = ntg.y * bdim.y;
    float sc = a.scale_slot[0];
    float lmax = 0.0f;
    if (d0 < a.Dc_pad) {
        uint d1 = d0 + 1u;
        bool c0 = (d0 < a.Dc), c1 = (d1 < a.Dc);
        float cm0 = (a.use_norm && c0) ? a.c_mean[d0] : 0.0f;
        float ci0 = (a.use_norm && c0) ? (1.0f / (a.c_std[d0] + a.eps)) : 1.0f;
        float cm1 = (a.use_norm && c1) ? a.c_mean[d1] : 0.0f;
        float ci1 = (a.use_norm && c1) ? (1.0f / (a.c_std[d1] + a.eps)) : 1.0f;
        for (uint row = row_beg; row < a.TN; row += row_stp) {
            ulong sb = ulong(row) * a.Dc;
            float x0 = c0 ? ((a.r_cobs[sb + d0] - cm0) * ci0) : 0.0f;
            float x1 = c1 ? ((a.r_cobs[sb + d1] - cm1) * ci1) : 0.0f;
            lmax = fmax(lmax, fmax(fabs(x0), fabs(x1)));
            ulong db = ulong(row) * a.Dc_pad + d0;
            a.r_cobs_fp8[db]      = f32_to_e4m3_mtl(x0 * sc);
            a.r_cobs_fp8[db + 1u] = f32_to_e4m3_mtl(x1 * sc);
        }
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_max[sgid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, s_max[w]);
        hs_atomic_max_pos_f32(&a.scale_slot[2], bm);
    }
}

struct Args_fp8_gather_u8_dual_f32 {
    const device uchar* src_fp8;
    const device int*   indices;
    device uchar*       dst_c_fp8;
    device uchar*       dst_a_fp8;
    uint MB, Da, Da_pad, Dc_pad;
};

kernel void fp8_gather_u8_dual_f32(
    constant Args_fp8_gather_u8_dual_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    uint d0 = (tgid.x * bdim.x + tid3.x) * 16u;
    if (d0 >= a.Dc_pad) return;
    bool do_a = (a.dst_a_fp8 != nullptr && d0 < a.Da_pad);
    uint row_beg = tgid.y * bdim.y + tid3.y;
    uint row_stp = ntg.y * bdim.y;
    for (uint row = row_beg; row < a.MB; row += row_stp) {
        uint sr = (a.indices != nullptr) ? uint(a.indices[row]) : row;
        ulong so = ulong(sr) * a.Dc_pad + d0;
        ulong dc = ulong(row) * a.Dc_pad + d0;
        for (uint i = 0u; i < 16u; ++i) {
            uchar v = a.src_fp8[so + i];
            a.dst_c_fp8[dc + i] = v;
            if (do_a) a.dst_a_fp8[ulong(row) * a.Da_pad + d0 + i] = (d0 + i < a.Da) ? v : 0u;
        }
    }
}

struct Args_fp8_bias_act_bf16_to_e4m3_f32 {
    const device ushort* Y_bf16;
    const device float*  bias;
    device uchar*        Y_fp8;
    device uchar*        Y_fp8_T;
    device ushort*       Y_bf16_out;
    device float*        scale_slot;
    uint M, N;
    int  act_mode;
};

kernel void fp8_bias_act_bf16_to_e4m3_f32(
    constant Args_fp8_bias_act_bf16_to_e4m3_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        uint  tile4[4][32][33];
        float s_f[256];
    } sm;
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    const float sc = a.scale_slot[0];
    float lmax = 0.0f;

    if (a.Y_fp8_T != nullptr && (a.M & 3u) == 0u && (a.N & 3u) == 0u) {
        const uint M4 = a.M >> 2;
        const uint N4 = a.N >> 2;
        device uint* dst4  = reinterpret_cast<device uint*>(a.Y_fp8);
        device uint* dstT4 = reinterpret_cast<device uint*>(a.Y_fp8_T);
        const uint c4 = tgid.x * 32u + tx;
        const uint r4_blk = tgid.y * 32u;
        float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c4 < N4 && a.bias != nullptr) {
            for (uint i = 0u; i < 4u; ++i) b[i] = a.bias[c4 * 4u + i];
        }
        for (uint j = 0u; j < 32u; j += 8u) {
            const uint y4 = ty + j;
            const uint r0 = (r4_blk + y4) * 4u;
            uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
            if (c4 < N4 && r0 < a.M) {
                uint v[4];
                for (uint dr = 0u; dr < 4u; ++dr) {
                    const ulong idx = ulong(r0 + dr) * a.N + c4 * 4u;
                    float f0 = tc_to_f32_mtl(a.Y_bf16[idx + 0u], 1) + b[0];
                    float f1 = tc_to_f32_mtl(a.Y_bf16[idx + 1u], 1) + b[1];
                    float f2 = tc_to_f32_mtl(a.Y_bf16[idx + 2u], 1) + b[2];
                    float f3 = tc_to_f32_mtl(a.Y_bf16[idx + 3u], 1) + b[3];
                    if (a.act_mode == 1) {
                        f0 = elu_fwd_mtl(f0); f1 = elu_fwd_mtl(f1); f2 = elu_fwd_mtl(f2); f3 = elu_fwd_mtl(f3);
                    }
                    lmax = fmax(lmax, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
                    if (a.Y_bf16_out != nullptr) {
                        a.Y_bf16_out[idx + 0u] = f32_to_bf16_bits_mtl(f0);
                        a.Y_bf16_out[idx + 1u] = f32_to_bf16_bits_mtl(f1);
                        a.Y_bf16_out[idx + 2u] = f32_to_bf16_bits_mtl(f2);
                        a.Y_bf16_out[idx + 3u] = f32_to_bf16_bits_mtl(f3);
                    }
                    uint q4 = uint(f32_to_e4m3_mtl(f0 * sc))
                            | (uint(f32_to_e4m3_mtl(f1 * sc)) << 8)
                            | (uint(f32_to_e4m3_mtl(f2 * sc)) << 16)
                            | (uint(f32_to_e4m3_mtl(f3 * sc)) << 24);
                    dst4[ulong(r0 + dr) * N4 + c4] = q4;
                    v[dr] = q4;
                }
                t0 = (v[0] & 0xFFu) | ((v[1] & 0xFFu) << 8) | ((v[2] & 0xFFu) << 16) | ((v[3] & 0xFFu) << 24);
                t1 = ((v[0] >> 8) & 0xFFu) | (((v[1] >> 8) & 0xFFu) << 8) | (((v[2] >> 8) & 0xFFu) << 16) | (((v[3] >> 8) & 0xFFu) << 24);
                t2 = ((v[0] >> 16) & 0xFFu) | (((v[1] >> 16) & 0xFFu) << 8) | (((v[2] >> 16) & 0xFFu) << 16) | (((v[3] >> 16) & 0xFFu) << 24);
                t3 = (v[0] >> 24) | (((v[1] >> 24) & 0xFFu) << 8) | (((v[2] >> 24) & 0xFFu) << 16) | ((v[3] >> 24) << 24);
            }
            sm.tile4[0][y4][tx] = t0;
            sm.tile4[1][y4][tx] = t1;
            sm.tile4[2][y4][tx] = t2;
            sm.tile4[3][y4][tx] = t3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_m4 = r4_blk + tx;
        const uint n4_blk = tgid.x * 32u;
        if (out_m4 < M4) {
            for (uint j = 0u; j < 32u; j += 8u) {
                const uint x4 = ty + j;
                const uint n0 = (n4_blk + x4) * 4u;
                if (n0 < a.N) {
                    dstT4[ulong(n0 + 0u) * M4 + out_m4] = sm.tile4[0][tx][x4];
                    dstT4[ulong(n0 + 1u) * M4 + out_m4] = sm.tile4[1][tx][x4];
                    dstT4[ulong(n0 + 2u) * M4 + out_m4] = sm.tile4[2][tx][x4];
                    dstT4[ulong(n0 + 3u) * M4 + out_m4] = sm.tile4[3][tx][x4];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8u) sm.s_f[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lmax = simd_max(lmax);
        if (lane == 0u) sm.s_f[sgid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bm = 0.0f;
            for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, sm.s_f[w]);
            hs_atomic_max_pos_f32(&a.scale_slot[2], bm);
        }
        return;
    }

    if (tid < 8u) sm.s_f[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_beg = tgid.y * bdim.y + ty;
    uint row_stp = ntg.y * bdim.y;
    uint step = ((a.N & 7u) == 0u) ? 8u : 2u;
    uint col0 = (tgid.x * bdim.x + tx) * step;
    if (col0 < a.N) {
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.N + col0;
            for (uint i = 0u; i < step; ++i) {
                float v = tc_to_f32_mtl(a.Y_bf16[idx + i], 1) + ((a.bias != nullptr) ? a.bias[col0 + i] : 0.0f);
                if (a.act_mode == 1) v = elu_fwd_mtl(v);
                lmax = fmax(lmax, fabs(v));
                if (a.Y_bf16_out != nullptr) a.Y_bf16_out[idx + i] = f32_to_bf16_bits_mtl(v);
                a.Y_fp8[idx + i] = f32_to_e4m3_mtl(v * sc);
            }
        }
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm.s_f[sgid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, sm.s_f[w]);
        hs_atomic_max_pos_f32(&a.scale_slot[2], bm);
    }
}

struct Args_fp8_elu_bwd_bf16_to_e5m2_f32 {
    const device ushort* dX_bf16;
    const device uchar*  X_prev_fp8;
    const device float*  x_scale_slot;
    device uchar*        dX_fp8_out;
    device uchar*        dX_fp8_T_out;
    device float*        prev_db_out;
    device float*        dy_scale_slot;
    uint M, K;
    int  dy_is_e4m3;
};

kernel void fp8_elu_bwd_bf16_to_e5m2_f32(
    constant Args_fp8_elu_bwd_bf16_to_e5m2_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        uint  tile4[4][32][33];
        float s_f[1024];
    } sm;
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    const float dy_sc = a.dy_scale_slot[0];
    const float x_inv = (a.X_prev_fp8 != nullptr && a.x_scale_slot != nullptr) ? a.x_scale_slot[1] : 1.0f;
    const bool do_elu = (a.X_prev_fp8 != nullptr);
    float lmax = 0.0f;

    if (a.dX_fp8_T_out != nullptr && (a.M & 3u) == 0u && (a.K & 3u) == 0u) {
        const uint M4 = a.M >> 2;
        const uint K4 = a.K >> 2;
        device uint* dst4  = (a.dX_fp8_out != nullptr) ? reinterpret_cast<device uint*>(a.dX_fp8_out) : nullptr;
        device uint* dstT4 = reinterpret_cast<device uint*>(a.dX_fp8_T_out);
        const uint c4 = tgid.x * 32u + tx;
        const uint r4_blk = tgid.y * 32u;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (uint j = 0u; j < 32u; j += 8u) {
            const uint y4 = ty + j;
            const uint r0 = (r4_blk + y4) * 4u;
            uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
            if (c4 < K4 && r0 < a.M) {
                uint v[4];
                for (uint dr = 0u; dr < 4u; ++dr) {
                    const ulong idx = ulong(r0 + dr) * a.K + c4 * 4u;
                    float d0 = tc_to_f32_mtl(a.dX_bf16[idx + 0u], 1);
                    float d1 = tc_to_f32_mtl(a.dX_bf16[idx + 1u], 1);
                    float d2 = tc_to_f32_mtl(a.dX_bf16[idx + 2u], 1);
                    float d3 = tc_to_f32_mtl(a.dX_bf16[idx + 3u], 1);
                    if (do_elu) {
                        float y0 = e4m3_to_f32_mtl(a.X_prev_fp8[idx + 0u]) * x_inv;
                        float y1 = e4m3_to_f32_mtl(a.X_prev_fp8[idx + 1u]) * x_inv;
                        float y2 = e4m3_to_f32_mtl(a.X_prev_fp8[idx + 2u]) * x_inv;
                        float y3 = e4m3_to_f32_mtl(a.X_prev_fp8[idx + 3u]) * x_inv;
                        d0 *= ((y0 >= 0.0f) ? 1.0f : fmax(y0 + 1.0f, 0.0f));
                        d1 *= ((y1 >= 0.0f) ? 1.0f : fmax(y1 + 1.0f, 0.0f));
                        d2 *= ((y2 >= 0.0f) ? 1.0f : fmax(y2 + 1.0f, 0.0f));
                        d3 *= ((y3 >= 0.0f) ? 1.0f : fmax(y3 + 1.0f, 0.0f));
                    }
                    sum0 += d0; sum1 += d1; sum2 += d2; sum3 += d3;
                    lmax = fmax(lmax, fmax(fmax(fabs(d0), fabs(d1)), fmax(fabs(d2), fabs(d3))));
                    uchar q0 = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(d0 * dy_sc) : f32_to_e5m2_mtl(d0 * dy_sc);
                    uchar q1 = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(d1 * dy_sc) : f32_to_e5m2_mtl(d1 * dy_sc);
                    uchar q2 = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(d2 * dy_sc) : f32_to_e5m2_mtl(d2 * dy_sc);
                    uchar q3 = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(d3 * dy_sc) : f32_to_e5m2_mtl(d3 * dy_sc);
                    uint q4 = uint(q0) | (uint(q1) << 8) | (uint(q2) << 16) | (uint(q3) << 24);
                    if (dst4 != nullptr) dst4[ulong(r0 + dr) * K4 + c4] = q4;
                    v[dr] = q4;
                }
                t0 = (v[0] & 0xFFu) | ((v[1] & 0xFFu) << 8) | ((v[2] & 0xFFu) << 16) | ((v[3] & 0xFFu) << 24);
                t1 = ((v[0] >> 8) & 0xFFu) | (((v[1] >> 8) & 0xFFu) << 8) | (((v[2] >> 8) & 0xFFu) << 16) | (((v[3] >> 8) & 0xFFu) << 24);
                t2 = ((v[0] >> 16) & 0xFFu) | (((v[1] >> 16) & 0xFFu) << 8) | (((v[2] >> 16) & 0xFFu) << 16) | (((v[3] >> 16) & 0xFFu) << 24);
                t3 = (v[0] >> 24) | (((v[1] >> 24) & 0xFFu) << 8) | (((v[2] >> 24) & 0xFFu) << 16) | ((v[3] >> 24) << 24);
            }
            sm.tile4[0][y4][tx] = t0;
            sm.tile4[1][y4][tx] = t1;
            sm.tile4[2][y4][tx] = t2;
            sm.tile4[3][y4][tx] = t3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_m4 = r4_blk + tx;
        const uint k4_blk = tgid.x * 32u;
        if (out_m4 < M4) {
            for (uint j = 0u; j < 32u; j += 8u) {
                const uint x4 = ty + j;
                const uint k0 = (k4_blk + x4) * 4u;
                if (k0 < a.K) {
                    dstT4[ulong(k0 + 0u) * M4 + out_m4] = sm.tile4[0][tx][x4];
                    dstT4[ulong(k0 + 1u) * M4 + out_m4] = sm.tile4[1][tx][x4];
                    dstT4[ulong(k0 + 2u) * M4 + out_m4] = sm.tile4[2][tx][x4];
                    dstT4[ulong(k0 + 3u) * M4 + out_m4] = sm.tile4[3][tx][x4];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a.prev_db_out != nullptr) {
            sm.s_f[(0u * 8u + ty) * 32u + tx] = sum0;
            sm.s_f[(1u * 8u + ty) * 32u + tx] = sum1;
            sm.s_f[(2u * 8u + ty) * 32u + tx] = sum2;
            sm.s_f[(3u * 8u + ty) * 32u + tx] = sum3;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ty < 4u && c4 < K4) {
                float tot = 0.0f;
                for (uint r = 0u; r < 8u; ++r) tot += sm.s_f[(ty * 8u + r) * 32u + tx];
                hs_atomic_add_f32(&a.prev_db_out[c4 * 4u + ty], tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 8u) sm.s_f[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lmax = simd_max(lmax);
        if (lane == 0u) sm.s_f[sgid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bm = 0.0f;
            for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, sm.s_f[w]);
            hs_atomic_max_pos_f32(&a.dy_scale_slot[2], bm);
        }
        return;
    }

    uint row_beg = tgid.y * bdim.y + ty;
    uint row_stp = ntg.y * bdim.y;
    uint k0 = (tgid.x * bdim.x + tx) * 8u;
    float sum[8] = {0,0,0,0,0,0,0,0};
    if (k0 < a.K) {
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.K + k0;
            for (uint i = 0u; i < 8u; ++i) {
                float dx = tc_to_f32_mtl(a.dX_bf16[idx + i], 1);
                if (do_elu) {
                    float y = e4m3_to_f32_mtl(a.X_prev_fp8[idx + i]) * x_inv;
                    dx *= ((y >= 0.0f) ? 1.0f : fmax(y + 1.0f, 0.0f));
                }
                sum[i] += dx;
                lmax = fmax(lmax, fabs(dx));
                if (a.dX_fp8_out != nullptr) {
                    a.dX_fp8_out[idx + i] = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(dx * dy_sc) : f32_to_e5m2_mtl(dx * dy_sc);
                }
            }
        }
    }
    if (a.prev_db_out != nullptr && k0 < a.K) {
        for (uint i = 0u; i < 8u; ++i) hs_atomic_add_f32(&a.prev_db_out[k0 + i], sum[i]);
    }
    if (tid < 8u) sm.s_f[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lmax = simd_max(lmax);
    if (lane == 0u) sm.s_f[sgid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, sm.s_f[w]);
        hs_atomic_max_pos_f32(&a.dy_scale_slot[2], bm);
    }
}

struct Args_fp8_transpose_u8_smem_f32 {
    const device uchar* src;
    device uchar*       dst;
    uint M, K_out, src_stride;
};

kernel void fp8_transpose_u8_smem_f32(
    constant Args_fp8_transpose_u8_smem_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup union {
        uint  tile4[4][32][33];
        uchar tile_b[32 * 33];
    } sm;
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    if ((a.M & 3u) == 0u && (a.K_out & 3u) == 0u && (a.src_stride & 3u) == 0u) {
        const uint M4 = a.M >> 2;
        const uint K4 = a.K_out >> 2;
        const uint S4 = a.src_stride >> 2;
        const device uint* src4 = reinterpret_cast<const device uint*>(a.src);
        device uint*       dst4 = reinterpret_cast<device uint*>(a.dst);
        const uint c4 = tgid.x * 32u + tx;
        const uint r4_blk = tgid.y * 32u;
        for (uint j = 0u; j < 32u; j += 8u) {
            const uint y4 = ty + j;
            const uint r0 = (r4_blk + y4) * 4u;
            uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
            if (c4 < K4 && r0 < a.M) {
                const uint v0 = src4[ulong(r0 + 0u) * S4 + c4];
                const uint v1 = src4[ulong(r0 + 1u) * S4 + c4];
                const uint v2 = src4[ulong(r0 + 2u) * S4 + c4];
                const uint v3 = src4[ulong(r0 + 3u) * S4 + c4];
                t0 = (v0 & 0xFFu) | ((v1 & 0xFFu) << 8) | ((v2 & 0xFFu) << 16) | ((v3 & 0xFFu) << 24);
                t1 = ((v0 >> 8) & 0xFFu) | (((v1 >> 8) & 0xFFu) << 8) | (((v2 >> 8) & 0xFFu) << 16) | (((v3 >> 8) & 0xFFu) << 24);
                t2 = ((v0 >> 16) & 0xFFu) | (((v1 >> 16) & 0xFFu) << 8) | (((v2 >> 16) & 0xFFu) << 16) | (((v3 >> 16) & 0xFFu) << 24);
                t3 = (v0 >> 24) | (((v1 >> 24) & 0xFFu) << 8) | (((v2 >> 24) & 0xFFu) << 16) | ((v3 >> 24) << 24);
            }
            sm.tile4[0][y4][tx] = t0;
            sm.tile4[1][y4][tx] = t1;
            sm.tile4[2][y4][tx] = t2;
            sm.tile4[3][y4][tx] = t3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_m4 = r4_blk + tx;
        const uint k4_blk = tgid.x * 32u;
        if (out_m4 < M4) {
            for (uint j = 0u; j < 32u; j += 8u) {
                const uint x4 = ty + j;
                const uint k0 = (k4_blk + x4) * 4u;
                if (k0 < a.K_out) {
                    dst4[ulong(k0 + 0u) * M4 + out_m4] = sm.tile4[0][tx][x4];
                    dst4[ulong(k0 + 1u) * M4 + out_m4] = sm.tile4[1][tx][x4];
                    dst4[ulong(k0 + 2u) * M4 + out_m4] = sm.tile4[2][tx][x4];
                    dst4[ulong(k0 + 3u) * M4 + out_m4] = sm.tile4[3][tx][x4];
                }
            }
        }
        return;
    }
    const uint x_in = tgid.x * 32u + tx;
    const uint y_in0 = tgid.y * 32u + ty;
    for (uint j = 0u; j < 32u; j += 8u) {
        uint r = y_in0 + j;
        sm.tile_b[(ty + j) * 33u + tx] = (r < a.M && x_in < a.K_out) ? a.src[ulong(r) * a.src_stride + x_in] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint x_out = tgid.y * 32u + tx;
    const uint y_out0 = tgid.x * 32u + ty;
    for (uint j = 0u; j < 32u; j += 8u) {
        uint k = y_out0 + j;
        if (k < a.K_out && x_out < a.M) a.dst[ulong(k) * a.M + x_out] = sm.tile_b[tx * 33u + (ty + j)];
    }
}

struct Args_fp8_gemv_nt_bias_n1_f32 {
    const device uchar* X_fp8;
    const device float* x_scale_slot;
    const device float* W;
    const device float* b;
    device float*       Y;
    uint M, K;
};

kernel void fp8_gemv_nt_bias_n1_f32(
    constant Args_fp8_gemv_nt_bias_n1_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    float b0 = a.b[0];
    float x_inv = a.x_scale_slot[1];
    for (uint row = tgid.x * 8u + sgid; row < a.M; row += ntg.x * 8u) {
        ulong base = ulong(row) * a.K;
        float acc = 0.0f;
        for (uint k = lane; k < a.K; k += 32u) {
            acc = fma(e4m3_to_f32_mtl(a.X_fp8[base + k]), a.W[k], acc);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) a.Y[row] = fma(sum, x_inv, b0);
    }
}

struct Args_fp8_bwd_n1_fused_f32 {
    const device float* dY;
    const device float* W;
    const device uchar* X_fp8;
    const device float* x_scale_slot;
    device float*       out_dW;
    device uchar*       dX_fp8_out;
    device float*       prev_db_out;
    device float*       dy_scale_slot;
    uint M, K;
    int  dy_is_e4m3;
};

kernel void fp8_bwd_n1_fused_f32(
    constant Args_fp8_bwd_n1_fused_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 bdim [[threads_per_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_red[8];
    uint k0 = (tgid.x * bdim.x + tid3.x) * 4u;
    uint row_beg = tgid.y * bdim.y + tid3.y;
    uint row_stp = ntg.y * bdim.y;
    float x_inv = a.x_scale_slot[1];
    float dy_sc = a.dy_scale_slot[0];
    float dw[4] = {0,0,0,0}, db[4] = {0,0,0,0};
    float lmax = 0.0f;
    if (k0 + 3u < a.K) {
        for (uint row = row_beg; row < a.M; row += row_stp) {
            ulong idx = ulong(row) * a.K + k0;
            float dy_r = a.dY[row];
            for (uint i = 0u; i < 4u; ++i) {
                float y = e4m3_to_f32_mtl(a.X_fp8[idx + i]) * x_inv;
                dw[i] = fma(dy_r, y, dw[i]);
                float d = dy_r * a.W[k0 + i] * ((y >= 0.0f) ? 1.0f : fmax(y + 1.0f, 0.0f));
                lmax = fmax(lmax, fabs(d));
                a.dX_fp8_out[idx + i] = (a.dy_is_e4m3 != 0) ? f32_to_e4m3_mtl(d * dy_sc) : f32_to_e5m2_mtl(d * dy_sc);
                db[i] += d;
            }
        }
        for (uint i = 0u; i < 4u; ++i) {
            hs_atomic_add_f32(&a.out_dW[k0 + i], dw[i]);
            if (a.prev_db_out != nullptr) hs_atomic_add_f32(&a.prev_db_out[k0 + i], db[i]);
        }
    }
    if (tid < 8u) s_red[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lmax = simd_max(lmax);
    if (lane == 0u) s_red[sgid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) bm = fmax(bm, s_red[w]);
        hs_atomic_max_pos_f32(&a.dy_scale_slot[2], bm);
    }
}

// ============================================================================
// 22. HyperSim v6.0 Graph-Safe + Fused PreNorm/ObsNorm + Fused FP8 Gather-T (5)
// ============================================================================
struct Args_prenorm_cobs_tc_and_stats_f32 {
    const device float* r_cobs;
    const device float* c_mean;
    const device float* c_std;
    device ushort*      r_cobs_tc;
    device float*       p_mean;
    device float*       p_m2;
    device float*       p_cnt;
    uint  TN, Dc, Dc_pad;
    float eps;
    int   use_norm, use_bf16;
};

kernel void prenorm_cobs_tc_and_stats_f32(
    constant Args_prenorm_cobs_tc_and_stats_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 ntg  [[threadgroups_per_grid]])
{
    threadgroup float sm0[8][33], sv0[8][33], sm1[8][33], sv1[8][33], sc[8][33];
    const bool use_bf = HS_USE_BF16(a.use_bf16);
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    const uint d0 = (tgid.x * 32u + tx) * 2u;
    const uint d1 = d0 + 1u;
    const bool c0 = (d0 < a.Dc), c1 = (d1 < a.Dc);
    const bool p0 = (d0 < a.Dc_pad);
    const float cm0   = (a.use_norm && c0) ? a.c_mean[d0] : 0.0f;
    const float cinv0 = (a.use_norm && c0) ? (1.0f / (a.c_std[d0] + a.eps)) : 1.0f;
    const float cm1   = (a.use_norm && c1) ? a.c_mean[d1] : 0.0f;
    const float cinv1 = (a.use_norm && c1) ? (1.0f / (a.c_std[d1] + a.eps)) : 1.0f;

    const uint split_m = ntg.y;
    const uint m_per = (a.TN + split_m - 1u) / split_m;
    const uint m_beg = tgid.y * m_per;
    const uint m_end = (m_beg + m_per < a.TN) ? (m_beg + m_per) : a.TN;

    float cnt = 0.0f, mu0 = 0.0f, m20 = 0.0f, mu1 = 0.0f, m21 = 0.0f;
    if (p0) {
        for (uint row = m_beg + ty; row < m_end; row += 8u) {
            ulong src_base = ulong(row) * a.Dc;
            float x0 = c0 ? a.r_cobs[src_base + d0] : 0.0f;
            float x1 = c1 ? a.r_cobs[src_base + d1] : 0.0f;
            cnt += 1.0f;
            float inv_c = 1.0f / cnt;
            if (c0) {
                float dd0 = x0 - mu0; mu0 += dd0 * inv_c; m20 = fma(dd0, x0 - mu0, m20);
            }
            if (c1) {
                float dd1 = x1 - mu1; mu1 += dd1 * inv_c; m21 = fma(dd1, x1 - mu1, m21);
            }
            float xc0 = c0 ? ((x0 - cm0) * cinv0) : 0.0f;
            float xc1 = c1 ? ((x1 - cm1) * cinv1) : 0.0f;
            ushort hc0 = c0 ? (use_bf ? f32_to_bf16_bits_mtl(xc0) : f32_to_f16_bits_mtl(xc0)) : 0u;
            ushort hc1 = c1 ? (use_bf ? f32_to_bf16_bits_mtl(xc1) : f32_to_f16_bits_mtl(xc1)) : 0u;
            *(device ushort2*)(a.r_cobs_tc + ulong(row) * a.Dc_pad + d0) = ushort2(hc0, hc1);
        }
    }
    if (a.p_mean != nullptr && a.p_m2 != nullptr && a.p_cnt != nullptr) {
        sm0[ty][tx] = mu0; sv0[ty][tx] = m20;
        sm1[ty][tx] = mu1; sv1[ty][tx] = m21;
        sc[ty][tx]  = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && (c0 || c1)) {
            float tn0 = sc[0][tx], tm0 = sm0[0][tx], tv0 = sv0[0][tx];
            float tn1 = sc[0][tx], tm1 = sm1[0][tx], tv1 = sv1[0][tx];
            for (uint r = 1u; r < 8u; ++r) {
                float cr = sc[r][tx];
                if (c0) chan_merge_mtl(tn0, tm0, tv0, cr, sm0[r][tx], sv0[r][tx]);
                if (c1) chan_merge_mtl(tn1, tm1, tv1, cr, sm1[r][tx], sv1[r][tx]);
            }
            ulong row_off = ulong(tgid.y) * a.Dc;
            if (c0) { a.p_mean[row_off + d0] = tm0; a.p_m2[row_off + d0] = tv0; }
            if (c1) { a.p_mean[row_off + d1] = tm1; a.p_m2[row_off + d1] = tv1; }
            if (d0 == 0u) a.p_cnt[tgid.y] = tn0;
        }
    }
}

struct Args_obs_norm_finalize_dev_f32 {
    const device float* p_mean;
    const device float* p_m2;
    const device float* p_cnt;
    device float*       a_mean;
    device float*       a_var;
    device float*       a_std;
    device float*       c_mean;
    device float*       c_var;
    device float*       c_std;
    const device ulong* ppo_state;
    uint split_m, Da, Dc;
};

kernel void obs_norm_finalize_dev_f32(
    constant Args_obs_norm_finalize_dev_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    if (d >= a.Dc) return;
    float tn = 0.0f, tm = 0.0f, tv = 0.0f;
    for (uint s = 0u; s < a.split_m; ++s) {
        ulong off = ulong(s) * a.Dc + d;
        chan_merge_mtl(tn, tm, tv, a.p_cnt[s], a.p_mean[off], a.p_m2[off]);
    }
    if (tn <= 0.0f) return;
    float vx = tv / tn;
    ulong a_prev_cnt = a.ppo_state[2];
    ulong c_prev_cnt = a.ppo_state[3];
    apply_obs_upd_mtl(a.c_mean, a.c_var, a.c_std, d, tn, tm, vx, c_prev_cnt);
    if (d < a.Da) apply_obs_upd_mtl(a.a_mean, a.a_var, a.a_std, d, tn, tm, vx, a_prev_cnt);
}

struct Args_ppo_step_state_f32 {
    device ulong* state;
    device float* lr_bc;
    uint  mode, arg_u32;
    float f0, f1;
};

kernel void ppo_step_state_f32(
    constant Args_ppo_step_state_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x != 0u) return;
    if (a.mode == 0u) {
        ulong rng = a.state[0];
        if (rng == 0ULL) rng = 0x9E3779B97F4A7C15ULL;
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint TN = (a.arg_u32 > 0u) ? a.arg_u32 : 1u;
        uint s = uint((rng * 2685821657736338717ULL) % ulong(TN > 3u ? (TN - 2u) : 1u)) | 1u;
        if (s < 3u) s = 3u;
        for (;;) {
            uint aa = s, bb = TN;
            while (bb != 0u) { uint t = aa % bb; aa = bb; bb = t; }
            if (aa == 1u) break;
            s += 2u;
        }
        uint off = uint(rng % ulong(TN));
        a.state[0] = rng;
        a.state[4] = ulong(off) | (ulong(s) << 32);
    } else if (a.mode == 1u) {
        ulong st = a.state[1] + 1ULL;
        a.state[1] = st;
        float sf = float(st);
        float d1 = 1.0f - pow(a.f0, sf);
        float d2 = 1.0f - pow(a.f1, sf);
        a.lr_bc[1] = 1.0f / (d1 > 1e-7f ? d1 : 1e-7f);
        a.lr_bc[2] = 1.0f / (d2 > 1e-7f ? d2 : 1e-7f);
    } else if (a.mode == 2u) {
        a.state[2] += ulong(a.arg_u32);
        a.state[3] += ulong(a.arg_u32);
    }
}

struct Args_hypersim_gen_perm_dev_f32 {
    device int*         out_idx;
    const device ulong* state;
    uint TN;
};

kernel void hypersim_gen_perm_dev_f32(
    constant Args_hypersim_gen_perm_dev_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    if (i >= a.TN) return;
    ulong os = a.state[4];
    uint offset = uint(os & 0xFFFFFFFFULL);
    uint stride = uint(os >> 32);
    if (a.TN >= 1024u && (a.TN & 31u) == 0u) {
        uint n_chunks = a.TN >> 5;
        uint c_id = i >> 5;
        uint lane = i & 31u;
        ulong perm_c = (ulong(offset) + ulong(c_id) * ulong(stride)) % ulong(n_chunks);
        a.out_idx[i] = int((perm_c << 5) | lane);
        return;
    }
    ulong v = (ulong(offset) + ulong(i) * ulong(stride)) % ulong(a.TN);
    a.out_idx[i] = int(v);
}

struct Args_fp8_gather_u8_dual_t_f32 {
    const device uchar* src_fp8;
    const device int*   indices;
    device uchar*       dst_c_fp8;
    device uchar*       dst_c_t_fp8;
    device uchar*       dst_a_fp8;
    uint MB, Da, Da_pad, Dc_pad;
};

kernel void fp8_gather_u8_dual_t_f32(
    constant Args_fp8_gather_u8_dual_t_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup uint tile4[4][32][33];
    const uint tx = tid3.x;
    const uint ty = tid3.y;
    const uint M4 = a.MB >> 2;
    const uint D4 = a.Dc_pad >> 2;
    const uint Da4 = a.Da_pad >> 2;
    const device uint* src4  = reinterpret_cast<const device uint*>(a.src_fp8);
    device uint*       dst4  = reinterpret_cast<device uint*>(a.dst_c_fp8);
    device uint*       dstT4 = reinterpret_cast<device uint*>(a.dst_c_t_fp8);
    device uint*       dstA4 = a.dst_a_fp8 ? reinterpret_cast<device uint*>(a.dst_a_fp8) : nullptr;
    const uint c4 = tgid.x * 32u + tx;
    const uint r4_blk = tgid.y * 32u;
    const bool do_a = (dstA4 != nullptr && c4 < Da4);
    uint a_mask = 0xFFFFFFFFu;
    if (do_a && (c4 * 4u + 4u > a.Da)) {
        a_mask = 0u;
        for (uint b = 0u; b < 4u; ++b) {
            if (c4 * 4u + b < a.Da) a_mask |= (0xFFu << (b * 8u));
        }
    }
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint y4 = ty + j;
        const uint r0 = (r4_blk + y4) * 4u;
        uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
        if (c4 < D4 && r0 < a.MB) {
            uint v[4];
            for (uint dr = 0u; dr < 4u; ++dr) {
                uint sr = (a.indices != nullptr) ? uint(a.indices[r0 + dr]) : (r0 + dr);
                uint q4 = src4[ulong(sr) * D4 + c4];
                dst4[ulong(r0 + dr) * D4 + c4] = q4;
                if (do_a) dstA4[ulong(r0 + dr) * Da4 + c4] = q4 & a_mask;
                v[dr] = q4;
            }
            t0 = (v[0] & 0xFFu) | ((v[1] & 0xFFu) << 8) | ((v[2] & 0xFFu) << 16) | ((v[3] & 0xFFu) << 24);
            t1 = ((v[0] >> 8) & 0xFFu) | (((v[1] >> 8) & 0xFFu) << 8) | (((v[2] >> 8) & 0xFFu) << 16) | (((v[3] >> 8) & 0xFFu) << 24);
            t2 = ((v[0] >> 16) & 0xFFu) | (((v[1] >> 16) & 0xFFu) << 8) | (((v[2] >> 16) & 0xFFu) << 16) | (((v[3] >> 16) & 0xFFu) << 24);
            t3 = (v[0] >> 24) | (((v[1] >> 24) & 0xFFu) << 8) | (((v[2] >> 24) & 0xFFu) << 16) | ((v[3] >> 24) << 24);
        }
        tile4[0][y4][tx] = t0;
        tile4[1][y4][tx] = t1;
        tile4[2][y4][tx] = t2;
        tile4[3][y4][tx] = t3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_m4 = r4_blk + tx;
    const uint d4_blk = tgid.x * 32u;
    if (out_m4 < M4) {
        for (uint j = 0u; j < 32u; j += 8u) {
            const uint x4 = ty + j;
            const uint d0 = (d4_blk + x4) * 4u;
            if (d0 < a.Dc_pad) {
                dstT4[ulong(d0 + 0u) * M4 + out_m4] = tile4[0][tx][x4];
                dstT4[ulong(d0 + 1u) * M4 + out_m4] = tile4[1][tx][x4];
                dstT4[ulong(d0 + 2u) * M4 + out_m4] = tile4[2][tx][x4];
                dstT4[ulong(d0 + 3u) * M4 + out_m4] = tile4[3][tx][x4];
            }
        }
    }
}
