// metal/hypersim_metal_common.h — Shared MSL 3.1+ Types, Math, & Exact C-ABI Device Structs
// (Apple Silicon M1..M5+ / Apple7..Apple10, Metal 3 & Metal 4, Unified Memory 64-bit gpuAddress)
//
// Strictly matches C-ABI memory layout of HsModelDev, HsStateDev, HsCfgDev, HsMotionDev,
// HsModelDev, HsStateDev, and HsParamBatch in gpu_physics.gpu, chrono_rng_utils.gpu, and ppo_kernels.gpu!

#pragma once

#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef HS_APPLE_FAMILY
#define HS_APPLE_FAMILY 7
#endif
#ifndef HS_HAS_BF16
#define HS_HAS_BF16 0
#endif
#ifndef HS_HAS_METAL4
#define HS_HAS_METAL4 0
#endif
#ifndef HS_HAS_MPP_MATMUL
#define HS_HAS_MPP_MATMUL 0
#endif
#if HS_HAS_MPP_MATMUL
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define HS_NB             78
#define HS_NQ             80
#define HS_NV             79
#define HS_NU             73
#define HS_MAX_CON        32
#define HS_GRID_NX        24
#define HS_GRID_NY        12
#define HS_GRID_NZ        32
#define HS_GRID_MAX_CELL  16
#define HS_HGRID_MAX_CELL 24

#define HS_ENV_NONE       (-1)
#define HS_ENV_FLOOR      (-2)
#define HS_ENV_WALL       (-3)
#define HS_ENV_DYN        (-4)

#define HS_PART_FINGERTIP 1
#define HS_PART_WRIST     6

#define HS_NUM_HOLD_TYPES 8
#define HS_SMEAR_TYPE_ID  7
#define HS_PINCH_TYPE_ID  3
#define HS_MAX_TRANS_S    2.0f

// Metal 3/4 scalar math helpers
inline float hs_clampf(float x, float lo, float hi) { return clamp(x, lo, hi); }
inline float hs_fmaf(float a, float b, float c)     { return fma(a, b, c); }
inline float hs_rsqrtf(float x)                     { return rsqrt(x); }
inline bool  hs_finite(float x)                     { return isfinite(x); }

// 64-bit bit-scan helpers (MSL clz/ctz natively support ulong!)
inline int hs_clz64(ulong x) { return static_cast<int>(clz(x)); }
inline int hs_ctz64(ulong x) { return static_cast<int>(ctz(x)); }

// Metal SIMD wave reduction & wave-uniform helpers (Apple Silicon SIMD width is always 32)
inline float hs_wave_reduce_sum_f32(float v) {
    return simd_sum(v);
}

// Safe 2x32-bit SIMD OR for 64-bit active-body bitmasks (portable across Metal 3.0..4.0 on M1..M5+)
inline ulong hs_wave_or_u64(ulong v) {
    uint lo = simd_or(static_cast<uint>(v & 0xFFFFFFFFul));
    uint hi = simd_or(static_cast<uint>(v >> 32));
    return static_cast<ulong>(lo) | (static_cast<ulong>(hi) << 32);
}

inline int hs_readfirstlane(int v) {
    return simd_broadcast_first(v);
}

// Native Metal 3.0+ hardware atomic float add (with CAS fallback for older compilers)
inline void hs_atomic_add_f32(device float* addr, float val) {
    if (val == 0.0f) return;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 300
    (void)atomic_fetch_add_explicit(
        reinterpret_cast<device atomic_float*>(addr), val, memory_order_relaxed);
#else
    device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);
    uint old_u = atomic_load_explicit(uaddr, memory_order_relaxed);
    for (;;) {
        float next_f = as_type<float>(old_u) + val;
        uint next_u = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                uaddr, &old_u, next_u, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
#endif
}

struct float3s { float x, y, z; };
struct float4s { float w, x, y, z; };

inline float3s v3_add(float3s a, float3s b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline float3s v3_sub(float3s a, float3s b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float3s v3_mul(float3s a, float s)   { return {a.x * s, a.y * s, a.z * s}; }
inline float   v3_dot(float3s a, float3s b) { return fma(a.x, b.x, fma(a.y, b.y, a.z * b.z)); }
inline float3s v3_cross(float3s a, float3s b) {
    return {
        fma(a.y, b.z, -a.z * b.y),
        fma(a.z, b.x, -a.x * b.z),
        fma(a.x, b.y, -a.y * b.x)
    };
}

inline float4s q_norm(float4s q) {
    float n2 = fma(q.w, q.w, fma(q.x, q.x, fma(q.y, q.y, q.z * q.z)));
    float inv = (n2 > 1e-16f) ? rsqrt(n2) : 1.0f;
    return {q.w*inv, q.x*inv, q.y*inv, q.z*inv};
}

inline float4s q_mul(float4s a, float4s b) {
    return {
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w
    };
}

inline float3s q_rot(float4s q, float3s v) {
    float3s u = {q.x, q.y, q.z};
    float3s t = v3_mul(v3_cross(u, v), 2.0f);
    return v3_add(v, v3_add(v3_mul(t, q.w), v3_cross(u, t)));
}

inline float3s q_rot_inv(float4s q, float3s v) {
    float3s u = {-q.x, -q.y, -q.z};
    float3s t = v3_mul(v3_cross(u, v), 2.0f);
    return v3_add(v, v3_add(v3_mul(t, q.w), v3_cross(u, t)));
}

inline float4s q_from_axis_angle(float3s axis, float ang) {
    float ha = 0.5f * ang;
    float c;
    float s = sincos(ha, c);
    return {c, axis.x * s, axis.y * s, axis.z * s};
}

inline float4s q_integrate_local(float4s q, float3s w_loc, float dt) {
    float ang2 = v3_dot(w_loc, w_loc) * dt * dt;
    float4s dq;
    if (ang2 < 1e-10f) {
        dq = {1.0f, 0.5f * w_loc.x * dt, 0.5f * w_loc.y * dt, 0.5f * w_loc.z * dt};
    } else {
        float ang = sqrt(ang2);
        float s = sin(0.5f * ang) / ang;
        dq = {cos(0.5f * ang), w_loc.x * dt * s, w_loc.y * dt * s, w_loc.z * dt * s};
    }
    return q_norm(q_mul(q, dq));
}

inline int sym6_idx(int r, int c) {
    if (r > c) { int t = r; r = c; c = t; }
    return (r * (13 - r)) / 2 + (c - r);
}

inline void sym6_matvec(thread const float M[21], thread const float x[6], thread float y[6]) {
    y[0] = M[0]*x[0] + M[1]*x[1] + M[2]*x[2] + M[3]*x[3] + M[4]*x[4] + M[5]*x[5];
    y[1] = M[1]*x[0] + M[6]*x[1] + M[7]*x[2] + M[8]*x[3] + M[9]*x[4] + M[10]*x[5];
    y[2] = M[2]*x[0] + M[7]*x[1] + M[11]*x[2] + M[12]*x[3] + M[13]*x[4] + M[14]*x[5];
    y[3] = M[3]*x[0] + M[8]*x[1] + M[12]*x[2] + M[15]*x[3] + M[16]*x[4] + M[17]*x[5];
    y[4] = M[4]*x[0] + M[9]*x[1] + M[13]*x[2] + M[16]*x[3] + M[18]*x[4] + M[19]*x[5];
    y[5] = M[5]*x[0] + M[10]*x[1] + M[14]*x[2] + M[17]*x[3] + M[19]*x[4] + M[20]*x[5];
}

inline void sym6_cholesky_factor(thread const float M[21], thread float L[21]) {
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < i; ++j) {
            float s = M[sym6_idx(j, i)];
            for (int k = 0; k < j; ++k) {
                s = fma(-L[sym6_idx(k, i)], L[sym6_idx(k, j)], s);
            }
            L[sym6_idx(j, i)] = s * L[sym6_idx(j, j)];
        }
        float s = M[sym6_idx(i, i)];
        for (int k = 0; k < i; ++k) {
            float lik = L[sym6_idx(k, i)];
            s = fma(-lik, lik, s);
        }
        L[sym6_idx(i, i)] = 1.0f / sqrt(fmax(s, 1e-7f));
    }
}

inline void sym6_cholesky_solve_L(thread const float L[21], thread const float b[6], thread float x[6]) {
    float y[6];
    for (int i = 0; i < 6; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) s = fma(-L[sym6_idx(k, i)], y[k], s);
        y[i] = s * L[sym6_idx(i, i)];
    }
    for (int i = 5; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < 6; ++k) s = fma(-L[sym6_idx(i, k)], x[k], s);
        x[i] = s * L[sym6_idx(i, i)];
    }
}

inline void sym6_cholesky_solve_L_phys32(
    const device float* L_root, uint e, thread const float b[6], thread float x[6])
{
    const device float* L_e = L_root + ((static_cast<ulong>(e >> 5) * 21ul) << 5) + static_cast<ulong>(e & 31u) * 21ul;
    float y[6];
    for (int i = 0; i < 6; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) {
            s = fma(-L_e[sym6_idx(k, i)], y[k], s);
        }
        y[i] = s * L_e[sym6_idx(i, i)];
    }
    for (int i = 5; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < 6; ++k) {
            s = fma(-L_e[sym6_idx(i, k)], x[k], s);
        }
        x[i] = s * L_e[sym6_idx(i, i)];
    }
}

inline void sym6_cholesky_quadform3_phys32(
    const device float* L_root, uint e,
    thread const float b0[6], thread const float b1[6], thread const float b2[6],
    thread float& q0, thread float& q1, thread float& q2)
{
    const device float* L_e = L_root + ((static_cast<ulong>(e >> 5) * 21ul) << 5) + static_cast<ulong>(e & 31u) * 21ul;
    float y0[6], y1[6], y2[6];
    for (int i = 0; i < 6; ++i) {
        float s0 = b0[i], s1 = b1[i], s2 = b2[i];
        for (int k = 0; k < i; ++k) {
            float lki = L_e[sym6_idx(k, i)];
            s0 = fma(-lki, y0[k], s0);
            s1 = fma(-lki, y1[k], s1);
            s2 = fma(-lki, y2[k], s2);
        }
        float inv_d = L_e[sym6_idx(i, i)];
        float v0 = s0 * inv_d, v1 = s1 * inv_d, v2 = s2 * inv_d;
        y0[i] = v0; y1[i] = v1; y2[i] = v2;
        q0 = fma(v0, v0, q0);
        q1 = fma(v1, v1, q1);
        q2 = fma(v2, v2, q2);
    }
}

inline void sym6_cholesky_inv_to_reg_phys32(
    const device float* L_root, uint e, thread float Om[21])
{
    const device float* L_e = L_root + ((static_cast<ulong>(e >> 5) * 21ul) << 5) + static_cast<ulong>(e & 31u) * 21ul;
    for (int i = 0; i < 6; ++i) {
        float inv_d = L_e[sym6_idx(i, i)];
        Om[sym6_idx(i, i)] = inv_d;
        for (int j = 0; j < i; ++j) {
            float s = 0.0f;
            for (int k = j; k < i; ++k) {
                s = fma(L_e[sym6_idx(k, i)], Om[sym6_idx(j, k)], s);
            }
            Om[sym6_idx(j, i)] = -s * inv_d;
        }
    }
    int idx = 0;
    for (int r = 0; r < 6; ++r) {
        for (int c = r; c < 6; ++c) {
            float s = 0.0f;
            for (int k = c; k < 6; ++k) {
                s = fma(Om[sym6_idx(r, k)], Om[sym6_idx(c, k)], s);
            }
            Om[idx++] = s;
        }
    }
}

inline void sym6_cholesky_solve_L_w32(
    const device float* L_root_w, uint lane32, thread const float b[6], thread float x[6])
{
    float y[6];
    for (int i = 0; i < 6; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) {
            float lki = L_root_w[(static_cast<uint>(sym6_idx(k, i)) << 5) + lane32];
            s = fma(-lki, y[k], s);
        }
        float inv_d = L_root_w[(static_cast<uint>(sym6_idx(i, i)) << 5) + lane32];
        y[i] = s * inv_d;
    }
    for (int i = 5; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < 6; ++k) {
            float lik = L_root_w[(static_cast<uint>(sym6_idx(i, k)) << 5) + lane32];
            s = fma(-lik, x[k], s);
        }
        float inv_d = L_root_w[(static_cast<uint>(sym6_idx(i, i)) << 5) + lane32];
        x[i] = s * inv_d;
    }
}

inline void sym6_cholesky_inv_to_reg_w32(
    const device float* L_root_w, uint lane32, thread float Om[21])
{
    for (int i = 0; i < 6; ++i) {
        float inv_d = L_root_w[(static_cast<uint>(sym6_idx(i, i)) << 5) + lane32];
        Om[sym6_idx(i, i)] = inv_d;
        for (int j = 0; j < i; ++j) {
            float s = 0.0f;
            for (int k = j; k < i; ++k) {
                float lki = L_root_w[(static_cast<uint>(sym6_idx(k, i)) << 5) + lane32];
                s = fma(lki, Om[sym6_idx(j, k)], s);
            }
            Om[sym6_idx(j, i)] = -s * inv_d;
        }
    }
    int idx = 0;
    for (int r = 0; r < 6; ++r) {
        for (int c = r; c < 6; ++c) {
            float s = 0.0f;
            for (int k = c; k < 6; ++k) {
                s = fma(Om[sym6_idx(r, k)], Om[sym6_idx(c, k)], s);
            }
            Om[idx++] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Exact C-ABI Mirror of HsModelDev, HsStateDev, HsCfgDev, HsMotionDev, HsEnvDev, HsParamBatch
// Every `device T*` holds a 64-bit MTLBuffer.gpuAddress (or 0 for nullptr)!
// ---------------------------------------------------------------------------
struct HsModelDev {
    int   nb;
    int   n_rob_geom;
    int   n_hold_geom;
    int   n_wall_geom;
    int   has_floor;
    float floor_z;
    float floor_mu;
    float hold_mu;
    float wall_mu;
    float dt;
    float gravity_z;
    float total_mass;
    float grid_min[3];
    float grid_inv_cell[3];

    const device int*   body_parent;
    const device int*   body_jnt_type;
    const device int*   body_act_idx;
    const device float* body_pos;
    const device float* body_quat;
    const device float* body_ipos;
    const device float* body_iquat;
    const device float* body_mass;
    const device float* body_inertia;
    const device float* jnt_axis;

    const device float* jnt_lo;
    const device float* jnt_hi;
    const device float* kp;
    const device float* kd;
    const device float* tau_lim;
    const device float* armature;
    const device float* damping;

    const device int*   rg_body;
    const device int*   rg_type;
    const device float* rg_pos;
    const device float* rg_quat;
    const device float* rg_size;
    const device int*   rg_limb;
    const device int*   rg_part;
    const device int*   rg_finger;
    const device int*   rg_side;
    const device float* rg_palmar_n;

    const device float* hg_pos;
    const device float* hg_quat;
    const device float* hg_size;
    const device int*   hg_slot;

    const device float* wg_pos;
    const device float* wg_quat;
    const device float* wg_size;
    const device int*   grid_counts;
    const device int*   grid_items;

    const device int*   tracked_bodies;
    const device int*   ee_site_bodies;
    const device float* ee_site_pos;
    const device int*   ee_site_offsets;
    const device int*   foot_ankle_b;

    int                 num_clips;
    const device int*   clip_hold_off;
    const device int*   clip_hold_cnt;
    const device int*   clip_wall_cnt;
    const device float* clip_grid_min;
    const device float* clip_grid_inv_cell;
    const device float* clip_floor_z;
    const device int*   clip_has_floor;

    float               hgrid_min[3];
    float               hgrid_inv_cell[3];
    const device int*   hgrid_counts;
    const device int*   hgrid_items;
    const device float* clip_hgrid_min;
    const device float* clip_hgrid_inv_cell;

    int                 nq;
    int                 nv;
    int                 nu;
    const device float* jnt_tau_lim;
    const device float* hg_aabb;
    const device float* wg_aabb;
    ulong               br_lo;
    ulong               br_hi;
    ulong               ch_lo;
    ulong               ch_hi;
    const device int*   body_br_slot;
    int                 n_br_slots;
    int                 _pad_br;

    // Chrono v2.0 --light (0) / --accurate (1) physics mode, ISA atmosphere, Stribeck, viscoelastic & motor tables
    int                 physics_mode;
    float               air_density;
    float               elevation_m;
    float               wind_vel[3];
    float               aero_drag_cd;
    float               stribeck_ratio;
    float               stribeck_vs;
    float               contact_restitution;
    float               contact_rolling_mu;
    int                 _pad_v2;
    const device float* body_aero_area;
    const device float* motor_omega_max;
    const device float* motor_thermal_scale;
    const device float* motor_coulomb_fric;
    const device float* motor_backlash;

    // Chrono v4.2.4 Multi-Free-Body + Full MuJoCo Contact Parameters
    int                 n_free_roots;
    int                 n_dyn_pairs;
    int                 n_rw_pairs;
    int                 _pad_v424;
    const device int*   body_qpos_adr;
    const device int*   body_dof_adr;
    const device int*   body_root_idx;
    const device int*   free_root_body;

    const device int*   rg_floor_active;
    const device float* rg_floor_mu;
    const device float* rg_floor_solref;
    const device float* rg_floor_solimp;
    const device float* rg_floor_margin;

    const device int*   rg_contype;
    const device int*   rg_conaffinity;
    const device float* rg_friction;
    const device float* rg_solref;
    const device float* rg_solimp;
    const device float* rg_margin;
    const device int*   rg_priority;
    const device float* rg_solmix;

    const device int*   wg_contype;
    const device int*   wg_conaffinity;
    const device float* wg_mu_arr;
    const device float* wg_solref;
    const device float* wg_solimp;
    const device float* wg_margin;
    const device int*   wg_priority;
    const device float* wg_solmix;

    const device int*   dp_g1;
    const device int*   dp_g2;
    const device float* dp_mu;
    const device float* dp_solref;
    const device float* dp_solimp;
    const device float* dp_margin;

    const device int*   rw_rg;
    const device int*   rw_wg;
    const device float* rw_mu;
    const device float* rw_solref;
    const device float* rw_solimp;
    const device float* rw_margin;
};

struct HsStateDev {
    device float* qpos;
    device float* qvel;
    device float* ctrl;
    device float* act_force;
    device float* qfrc_bias;

    device float* xpos;
    device float* xquat;
    device float* vel;
    device float* S_ax;
    device float* S_tr;
    device float* c_bias;
    device float* IA;
    device float* pA;
    device float* U_aba;
    device float* D_inv;
    device float* u_aba;
    device float* acc;
    device float* L_root;

    device float* com_pos;
    device float* ee_pos;
    device float* limb_total;
    device float* limb_target;
    device float* limb_ver_hold;
    device float* limb_ver_tgt;
    device float* limb_any_hold;
    device float* limb_floor;
    device float* limb_wall;
    device float* limb_palmar;
    device float* limb_pal_tip;
    device float* limb_dorsal;
    device float* finger_con;
    device float* limb_toe;
    device float* limb_midfoot;
    device float* limb_heel;
    device float* wrist_forearm;
    device float* body_undes;
    device float* body_floor;
    device float* self_col;
    device float* max_pen;
    device int*   ncon;

    device float* dr_friction_scale;
    device float* dr_stiff_scale;
    device float* dr_pd_scale;
    device float* dr_hold_jitter;
    device int*   clip_id;

    device int*   con_i;
    device float* con_f;
    device int*   ws_nc;
    device int*   ws_key;
    device float* ws_lam;
    device float* dr_finger_scale;
    device float* spg_work;

    // Chrono v2.0 GPU-Native Domain Randomization per-env buffers (all nullable)
    device float* dr_mass_scale;
    device float* dr_motor_scale;
    device float* dr_wind_vel;
    device float* dr_air_density;
    device float* dr_gravity_z;
    device float* dr_joint_offset;
};

inline float hs_backlash_deadzone_mtl(float theta, float half_gap) {
    if (half_gap <= 0.0f) return theta;
    if (theta > half_gap) return theta - half_gap;
    if (theta < -half_gap) return theta + half_gap;
    return 0.0f;
}

inline float hs_motor_envelope_mtl(float tau_peak, float thermal_sc, float omega_max, float qd, float tau_cmd) {
    float tau_eff = tau_peak * hs_clampf(thermal_sc, 0.0f, 1.0f);
    if (omega_max <= 0.0f) return hs_clampf(tau_cmd, -tau_eff, tau_eff);
    float inv_w = 1.0f / omega_max;
    float hi_pos = fmin(tau_eff, fmax(0.0f, tau_eff * (1.0f - qd * inv_w)));
    float lo_neg = fmax(-tau_eff, fmin(0.0f, -tau_eff * (1.0f + qd * inv_w)));
    return hs_clampf(tau_cmd, lo_neg, hi_pos);
}

inline float hs_stribeck_mu_mtl(float mu_k, float stribeck_ratio, float v_s, float v_slip) {
    if (stribeck_ratio <= 1.0f || v_s <= 0.0f) return mu_k;
    float r = v_slip / v_s;
    return mu_k * (1.0f + (stribeck_ratio - 1.0f) / (1.0f + r * r));
}

inline float3s hs_rot_contact_couple_mtl(
    float ln, float c_rot, float mu_s, float mu_r,
    float3s nw, float3s t1, float3s t2, float3s wb)
{
    if (ln <= 0.0f || c_rot <= 0.0f || mu_r <= 0.0f) return {0.0f, 0.0f, 0.0f};
    float ms = (mu_s > 1e-6f) ? mu_s : mu_r;
    float wn = v3_dot(wb, nw);
    float w1 = v3_dot(wb, t1);
    float w2 = v3_dot(wb, t2);
    float tn  = -(c_rot * wn);
    float tr1 = -(c_rot * w1);
    float tr2 = -(c_rot * w2);
    float qn = tn / ms, q1 = tr1 / mu_r, q2 = tr2 / mu_r;
    float e2 = fma(qn, qn, fma(q1, q1, q2 * q2));
    if (e2 > ln * ln) {
        float sc = ln * rsqrt(e2);
        tn *= sc; tr1 *= sc; tr2 *= sc;
    }
    return v3_add(v3_mul(nw, tn), v3_add(v3_mul(t1, tr1), v3_mul(t2, tr2)));
}

struct HsParamBatch {
    device float*       p[9];
    const device float* g[9];
    device float*       m[9];
    device float*       v[9];
    uint                off[10];
    uint                count;
};

#define SOA(ptr, idx, B, e) ((ptr)[static_cast<ulong>(idx) * static_cast<ulong>(B) + static_cast<ulong>(e)])
#define PHYS32(ptr, idx, stride_f, e) ((ptr)[((static_cast<ulong>((e) >> 5) * static_cast<ulong>(stride_f) + static_cast<ulong>(idx)) << 5) + ((e) & 31u)])
// Chrono compact 128-bit float4 (64B cache-line aligned, 16-float) per-env contact workspace + warm-start
#define CON_F16(S, fld, c, e) ((S).con_f[(static_cast<ulong>(e) * HS_MAX_CON + static_cast<ulong>(c)) * 16ul + static_cast<ulong>(fld)])
#define WS_KEY(S, c, e) ((S).ws_key[static_cast<ulong>(e) * HS_MAX_CON + static_cast<ulong>(c)])
#define WS_LAM(S, fld, c, e) ((S).ws_lam[(static_cast<ulong>(e) * HS_MAX_CON + static_cast<ulong>(c)) * 3ul + static_cast<ulong>(fld)])

inline float4 hs_make_c3_mujoco_mtl(
    int b2_g2, float sr0, float sr1,
    float d0, float dw, float width, float mid, float power,
    float dt, float depth)
{
    d0 = hs_clampf(d0, 1e-4f, 0.9999f);
    dw = hs_clampf(dw, 1e-4f, 0.9999f);
    mid = hs_clampf(mid, 1e-4f, 0.9999f);
    if (power < 1.0f) power = 1.0f;
    float imp;
    if (width <= 1e-9f || depth >= width) {
        imp = dw;
    } else if (depth <= 0.0f) {
        imp = d0;
    } else {
        float x = depth / width;
        float y;
        if (power == 1.0f) {
            y = x;
        } else if (power == 2.0f) {
            if (x <= mid) {
                y = (x * x) / mid;
            } else {
                float xm = 1.0f - x;
                y = 1.0f - (xm * xm) / (1.0f - mid);
            }
        } else {
            if (x <= mid) {
                y = pow(x, power) / pow(mid, power - 1.0f);
            } else {
                y = 1.0f - pow(1.0f - x, power) / pow(1.0f - mid, power - 1.0f);
            }
        }
        imp = d0 + y * (dw - d0);
    }
    imp = hs_clampf(imp, 1e-4f, 0.9999f);
    float dmax = fmax(d0, dw);
    float K_eff, B_eff;
    if (sr0 > 0.0f && sr1 > 0.0f) {
        float tc = fmax(sr0, 2.0f * dt);
        float inv_d_tc = 1.0f / (dmax * tc);
        B_eff = 2.0f * inv_d_tc;
        float inv_dr = 1.0f / fmax(sr1, 1e-4f);
        K_eff = (inv_d_tc * inv_d_tc) * (inv_dr * inv_dr) * imp;
    } else {
        K_eff = (sr0 <= 0.0f) ? ((-sr0 / (dmax * dmax)) * imp) : 0.0f;
        B_eff = (sr1 <= 0.0f) ? (-sr1 / dmax) : 0.0f;
    }
    return float4(as_type<float>(b2_g2), K_eff, B_eff, imp);
}

inline float4 hs_make_c3_legacy_mtl(int b2_g2) {
    return float4(as_type<float>(b2_g2), 0.0f, 0.0f, 0.0f);
}

inline int hs_pack_b2g2_mtl(int b2, int g2) {
    return (b2 < 0) ? -1 : ((b2 & 0xFFFF) | ((g2 & 0xFFFF) << 16));
}

inline void sym6_cholesky_solve_L_root_mtl(
    const device float* L_root, uint e, int r, int nr, thread const float b[6], thread float x[6])
{
    int nr_eff = (nr > 0) ? nr : 1;
    const device float* L_e = L_root
        + (((static_cast<ulong>(e >> 5) * static_cast<ulong>(nr_eff) + static_cast<ulong>(r)) * 21ul) << 5)
        + static_cast<ulong>(e & 31u) * 21ul;
    float y[6];
    for (int i = 0; i < 6; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) {
            s = fma(-L_e[sym6_idx(k, i)], y[k], s);
        }
        y[i] = s * L_e[sym6_idx(i, i)];
    }
    for (int i = 5; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < 6; ++k) {
            s = fma(-L_e[sym6_idx(i, k)], x[k], s);
        }
        x[i] = s * L_e[sym6_idx(i, i)];
    }
}

inline uint hs_pack_ci_mtl(int b, int g, int etag) {
    return ((static_cast<uint>(b) & 0x3FFu) << 22)
         | ((static_cast<uint>(g) & 0x3FFu) << 12)
         | (static_cast<uint>(etag + 4) & 0xFFFu);
}
inline int hs_unpack_cb_mtl(uint pk)   { return static_cast<int>((pk >> 22) & 0x3FFu); }
inline int hs_unpack_cg_mtl(uint pk)   { return static_cast<int>((pk >> 12) & 0x3FFu); }
inline int hs_unpack_etag_mtl(uint pk) { return static_cast<int>(pk & 0xFFFu) - 4; }

// Hoisted wave-base AoSoA32 indexing helpers (zero 64-bit address recomputation in inner loops!)
#define HS_WAVE32_ID(e) (static_cast<ulong>((e) >> 5))
#define P32(base, idx) ((base)[(static_cast<uint>(idx) << 5) + lane32])
#define R32(row_ptr, k) ((row_ptr)[(static_cast<uint>(k) << 5) + lane32])

// ============================================================================
// Chrono v4.2 Precision Policy, Single-Pass Activations & Wave Primitives (Metal)
// ============================================================================
#define CHRONO_FAST_FP64 0

struct ChronoKahanAcc {
    float sum;
    float comp;
};

inline void kahan_init(thread ChronoKahanAcc& a) { a.sum = 0.0f; a.comp = 0.0f; }
inline void kahan_add(thread ChronoKahanAcc& a, float x) {
    float t = a.sum + x;
    if (fabs(a.sum) >= fabs(x)) a.comp += (a.sum - t) + x;
    else                        a.comp += (x - t) + a.sum;
    a.sum = t;
}
inline float kahan_result(thread const ChronoKahanAcc& a) { return a.sum + a.comp; }

inline float hs_wave_reduce_max_f32(float v) { return simd_max(v); }
inline uint  hs_wave_ballot_u32(bool pred)   { return static_cast<uint>(simd_ballot(pred)); }
inline bool  hs_wave_any(bool pred)          { return simd_any(pred); }

inline float hs_safe_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float hs_safe_softplus_bwd_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return exp(x);
    return 1.0f / (1.0f + exp(-x));
}

inline float hs_gelu_tanh_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCubic       = 0.044715f;
    float x3 = x * x * x;
    float t  = tanh(kSqrt2OverPi * fma(kCubic, x3, x));
    return 0.5f * x * (1.0f + t);
}

inline float hs_gelu_tanh_bwd_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCubic       = 0.044715f;
    float x2    = x * x;
    float u     = kSqrt2OverPi * fma(kCubic, x2 * x, x);
    float t     = tanh(u);
    float sech2 = fma(-t, t, 1.0f);
    float du    = kSqrt2OverPi * fma(3.0f * kCubic, x2, 1.0f);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
}

inline float hs_silu_f32(float x) {
    float sig = 1.0f / (1.0f + exp(-x));
    return x * sig;
}

inline float hs_silu_bwd_f32(float x) {
    float sig = 1.0f / (1.0f + exp(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

inline ushort hs_f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<ushort>((u >> 16) | 0x0040u);
    uint rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<ushort>((u + rb) >> 16);
}

inline float hs_bf16_to_f32(ushort h) {
    return as_type<float>(static_cast<uint>(h) << 16);
}

inline ushort hs_f32_to_f16_rne(float x) {
    half h = static_cast<half>(clamp(x, -65504.0f, 65504.0f));
    return as_type<ushort>(h);
}

inline float hs_f16_to_f32(ushort h) {
    return static_cast<float>(as_type<half>(h));
}
