// metal/gpu_render.metal — Apple Silicon Metal 3.1+ Exact Mirror of Chrono V4.3 Render2Sim2Real Kernels
// License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
//
// Zero C++ lambdas, zero unsupported floating-point types, pure LF, exact ABI lockstep with
// `gpu_render.gpu` & `metal_backend.mm`:
//   0. `chrono_render_mesh_aabb_f32`      ("PPUU")
//   1. `chrono_render_rigid_f32`          ("PPPPPPUUUUUU")
//   2. `chrono_render_mesh_f32`           ("PPPPPPPPPUUUUUU")
//   3. `chrono_render_post_f32`           ("PPPPPUUUUU")
//   4. `chrono_render_bvh_refit_f32`      ("PPPPUUUU")
//   5. `chrono_render_mesh_bvh_f32`       ("PPPPPPPPPUUUUUUU")
//   6. `chrono_render_rigid_post_f32`     ("PPPPPPPPUUUUUUU")
//   7. `chrono_render_seg_stats_init_u32` ("PPU")
//   8. `chrono_render_seg_bboxes_3d_f32`  ("PPPPPUUUU")

#pragma once

#include "chrono_metal_common.h"

#define CRENDER_CAM_STRIDE      16u
#define CRENDER_DR_STRIDE       24u
#define CRENDER_GEOM_STRIDE     20u
#define CRENDER_SMEM_MAX_GEOMS  64u
#define CRENDER_SEG_SMEM_IDS    64u

inline float3s cr_norm(float3s v, float3s fallback) {
    float n2 = v3_dot(v, v);
    if (n2 > 1e-16f) {
        float inv = rsqrt(n2);
        return {v.x * inv, v.y * inv, v.z * inv};
    }
    return fallback;
}

inline float cr_pow_pos(float x, float e) {
    return (x > 1e-7f) ? exp(e * log(x)) : 0.0f;
}

inline float cr_aces_filmic(float x) {
    float num = x * fma(2.51f, x, 0.03f);
    float den = fma(x, fma(2.43f, x, 0.59f), 0.14f);
    return clamp(num / den, 0.0f, 1.0f);
}

inline void cr_tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
    if (val == 0.0f) return;
    uint old_u = atomic_load_explicit(addr, memory_order_relaxed);
    for (;;) {
        float next_f = as_type<float>(old_u) + val;
        uint next_u = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                addr, &old_u, next_u, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline float cr_eval_mat_tex(int mat_mode, float3s p_l) {
    if (mat_mode == 1) {
        float r_w = sqrt(fma(p_l.y, p_l.y, p_l.z * p_l.z)) * 28.0f
                  + 1.8f * sin(fma(p_l.x, 14.0f, p_l.y * 9.0f));
        float ring = 0.5f + 0.5f * sin(r_w * 3.14159265f);
        float grain = 0.5f + 0.5f * sin(fma(p_l.x, 45.0f, 3.0f * ring));
        return fma(0.24f, ring, fma(0.10f, grain, 0.72f));
    } else if (mat_mode == 2) {
        float turb = 0.50f * sin(fma(p_l.x, 17.0f, p_l.y * 23.0f))
                   + 0.30f * sin(fma(p_l.y, 37.0f, -p_l.z * 29.0f))
                   + 0.20f * sin(fma(p_l.z, 53.0f, p_l.x * 41.0f));
        float vein = fabs(sin(p_l.x * 12.0f + p_l.y * 8.0f + p_l.z * 6.0f + 2.4f * turb));
        return fma(0.42f, sqrt(vein), 0.58f);
    } else if (mat_mode == 3) {
        float warp = 0.6f * sin(fma(p_l.x, 24.0f, p_l.y * 24.0f));
        float streak = 0.5f + 0.5f * sin(fma(p_l.z, 160.0f, warp));
        return fma(0.18f, streak, 0.86f);
    } else if (mat_mode == 4) {
        float wx = sin(p_l.x * 95.0f) * sin(p_l.y * 95.0f);
        float wz = sin((p_l.x + p_l.y) * 60.0f) * sin(p_l.z * 95.0f);
        float sp = sin(fma(p_l.x, 131.7f, fma(p_l.y, 217.3f, p_l.z * 173.1f)));
        return fma(0.11f, wx + wz, fma(0.06f, sp, 0.84f));
    }
    return 1.0f;
}

inline void cr_pinhole_ray(
    const device float* cam,
    uint x,
    uint y,
    thread float3s& o_out,
    thread float3s& d_out)
{
    o_out = {cam[0], cam[1], cam[2]};
    float fx = (fabs(cam[12]) > 1e-6f) ? cam[12] : 1.0f;
    float fy = (fabs(cam[13]) > 1e-6f) ? cam[13] : 1.0f;
    float u = (static_cast<float>(x) + 0.5f - cam[14]) / fx;
    float v = (static_cast<float>(y) + 0.5f - cam[15]) / fy;
    float3s fwd = {cam[9], cam[10], cam[11]};
    float3s raw = {
        fma(u, cam[3], fma(-v, cam[6], fwd.x)),
        fma(u, cam[4], fma(-v, cam[7], fwd.y)),
        fma(u, cam[5], fma(-v, cam[8], fwd.z))
    };
    d_out = cr_norm(raw, fwd);
}

inline bool cr_slab_update(float o_k, float d_k, float h_k, thread float& tlo, thread float& thi) {
    if (fabs(d_k) > 1e-8f) {
        float inv = 1.0f / d_k;
        float t0 = (-h_k - o_k) * inv;
        float t1 = ( h_k - o_k) * inv;
        tlo = max(tlo, min(t0, t1));
        thi = min(thi, max(t0, t1));
        return true;
    }
    return fabs(o_k) <= h_k;
}

inline float cr_geom_bound_radius_tg(const threadgroup float* gd) {
    int kind = static_cast<int>(gd[0] + 0.5f);
    float s0 = fabs(gd[8]);
    if (kind == 0) return s0 + 1e-3f;
    float s1 = fabs(gd[9]);
    if (kind == 2) return s0 + s1 + 1e-3f;
    if (kind == 3) return sqrt(fma(s0, s0, s1 * s1)) + 1e-3f;
    float s2 = fabs(gd[10]);
    return sqrt(fma(s0, s0, fma(s1, s1, s2 * s2))) + 1e-3f;
}

inline bool cr_sphere_hits_cone(
    float3s c,
    float r,
    float3s o,
    float3s axis,
    float cos_h,
    float sin_h,
    float depth_max)
{
    if (cos_h <= 0.0f) return true;
    float3s v = v3_sub(c, o);
    float d2 = v3_dot(v, v);
    if (d2 <= r * r) return true;
    float far_lim = depth_max + r;
    if (d2 > far_lim * far_lim) return false;
    float z = v3_dot(v, axis);
    float r_perp = sqrt(max(0.0f, fma(-z, z, d2)));
    float s_in = fma(z, cos_h, r_perp * sin_h);
    if (s_in <= 0.0f) return false;
    float perp_d = fma(r_perp, cos_h, -z * sin_h);
    return perp_d <= r;
}

inline bool cr_sphere_hits_shadow_beam(
    float3s c,
    float r,
    float3s tile_c,
    float tile_r,
    float3s sun_dir)
{
    float3s v = v3_sub(c, tile_c);
    float r_sum = r + tile_r;
    float proj = v3_dot(v, sun_dir);
    if (proj < -r_sum) return false;
    float d2 = v3_dot(v, v);
    float d2_perp = (proj >= 0.0f) ? fma(-proj, proj, d2) : d2;
    return d2_perp <= r_sum * r_sum;
}

inline bool cr_bvh_aabb_hit(
    const device float* ab,
    float3s o,
    float3s inv_d,
    float t_min,
    float t_max)
{
    const float mnx = ab[0];
    const float mxx = ab[3];
    if (mnx > mxx) return false;
    const float mny = ab[1];
    const float mxy = ab[4];
    const float mnz = ab[2];
    const float mxz = ab[5];
    const float kPad = 1e-4f;

    const float tx0 = ((mnx - kPad) - o.x) * inv_d.x;
    const float tx1 = ((mxx + kPad) - o.x) * inv_d.x;
    float tlo = max(t_min, min(tx0, tx1));
    float thi = min(t_max, max(tx0, tx1));

    const float ty0 = ((mny - kPad) - o.y) * inv_d.y;
    const float ty1 = ((mxy + kPad) - o.y) * inv_d.y;
    tlo = max(tlo, min(ty0, ty1));
    thi = min(thi, max(ty0, ty1));

    const float tz0 = ((mnz - kPad) - o.z) * inv_d.z;
    const float tz1 = ((mxz + kPad) - o.z) * inv_d.z;
    tlo = max(tlo, min(tz0, tz1));
    thi = min(thi, max(tz0, tz1));

    return thi >= tlo;
}

inline float cr_geom_intersect_t(
    int kind,
    float3s o,
    float3s d,
    float3s sz,
    float t_min,
    float t_max)
{
    float best = t_max;
    if (kind == 0) {
        float b = v3_dot(o, d);
        float c = v3_dot(o, o) - sz.x * sz.x;
        float disc = fma(b, b, -c);
        if (disc >= 0.0f) {
            float s = sqrt(disc);
            float t = -b - s;
            if (t <= t_min) t = -b + s;
            if (t > t_min && t < best) best = t;
        }
    } else if (kind == 1) {
        float tlo = -1e30f;
        float thi = best;
        if (cr_slab_update(o.x, d.x, sz.x, tlo, thi) &&
            cr_slab_update(o.y, d.y, sz.y, tlo, thi) &&
            cr_slab_update(o.z, d.z, sz.z, tlo, thi)) {
            if (thi >= max(tlo, t_min)) {
                float t = (tlo > t_min) ? tlo : thi;
                if (t > t_min && t < best) best = t;
            }
        }
    } else {
        float r2 = sz.x * sz.x;
        float hl = sz.y;
        float b = fma(o.x, d.x, o.y * d.y);
        float c_xy = fma(o.x, o.x, o.y * o.y) - r2;
        {
            float a = fma(d.x, d.x, d.y * d.y);
            if (a > 1e-10f) {
                float disc = fma(b, b, -a * c_xy);
                if (disc >= 0.0f) {
                    float s = sqrt(disc);
                    float inv_a = 1.0f / a;
                    float t0 = (-b - s) * inv_a;
                    if (t0 > t_min && t0 < best && fabs(fma(t0, d.z, o.z)) <= hl) {
                        best = t0;
                    } else {
                        float t1 = (-b + s) * inv_a;
                        if (t1 > t_min && t1 < best && fabs(fma(t1, d.z, o.z)) <= hl) {
                            best = t1;
                        }
                    }
                }
            }
        }
        if (kind == 2) {
            float oz = o.z + hl;
            float bs = fma(oz, d.z, b);
            float ds = fma(bs, bs, -fma(oz, oz, c_xy));
            if (ds >= 0.0f) {
                float s = sqrt(ds);
                float ts = -bs - s;
                if (ts <= t_min) ts = -bs + s;
                if (ts > t_min && ts < best) best = ts;
            }
            oz = o.z - hl;
            bs = fma(oz, d.z, b);
            ds = fma(bs, bs, -fma(oz, oz, c_xy));
            if (ds >= 0.0f) {
                float s = sqrt(ds);
                float ts = -bs - s;
                if (ts <= t_min) ts = -bs + s;
                if (ts > t_min && ts < best) best = ts;
            }
        } else if (fabs(d.z) > 1e-8f) {
            float inv_dz = 1.0f / d.z;
            float tc = (-hl - o.z) * inv_dz;
            if (tc > t_min && tc < best) {
                float px = fma(tc, d.x, o.x);
                float py = fma(tc, d.y, o.y);
                if (fma(px, px, py * py) <= r2) best = tc;
            }
            tc = (hl - o.z) * inv_dz;
            if (tc > t_min && tc < best) {
                float px = fma(tc, d.x, o.x);
                float py = fma(tc, d.y, o.y);
                if (fma(px, px, py * py) <= r2) best = tc;
            }
        }
    }
    return best;
}

inline float3s cr_geom_local_normal(int kind, float3s p, float3s sz) {
    if (kind == 0) {
        return cr_norm(p, {0.0f, 0.0f, 1.0f});
    } else if (kind == 1) {
        float dx = fabs(p.x) - sz.x;
        float dy = fabs(p.y) - sz.y;
        float dz = fabs(p.z) - sz.z;
        if (dx >= dy && dx >= dz) return {(p.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f};
        if (dy >= dz)             return {0.0f, (p.y >= 0.0f) ? 1.0f : -1.0f, 0.0f};
        return {0.0f, 0.0f, (p.z >= 0.0f) ? 1.0f : -1.0f};
    } else if (kind == 2) {
        float zc = clamp(p.z, -sz.y, sz.y);
        return cr_norm({p.x, p.y, p.z - zc}, {1.0f, 0.0f, 0.0f});
    } else {
        float r_xy = sqrt(fma(p.x, p.x, p.y * p.y));
        float d_side = fabs(r_xy - sz.x);
        float d_cap  = fabs(fabs(p.z) - sz.y);
        if (d_cap < d_side) {
            return {0.0f, 0.0f, (p.z >= 0.0f) ? 1.0f : -1.0f};
        }
        return cr_norm({p.x, p.y, 0.0f}, {1.0f, 0.0f, 0.0f});
    }
}

inline float cr_test_geom_tg(
    const threadgroup float* gd,
    float3s o,
    float3s d,
    float t_min,
    float t_max)
{
    int kind = static_cast<int>(gd[0] + 0.5f);
    float3s o_rel = {o.x - gd[1], o.y - gd[2], o.z - gd[3]};
    if (kind == 0) {
        float r = gd[8];
        float b = v3_dot(o_rel, d);
        float c = v3_dot(o_rel, o_rel) - r * r;
        float disc = fma(b, b, -c);
        if (disc >= 0.0f) {
            float s = sqrt(disc);
            float t = -b - s;
            if (t <= t_min) t = -b + s;
            if (t > t_min && t < t_max) return t;
        }
        return t_max;
    }
    float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
    float3s o_l = q_rot_inv(q, o_rel);
    float3s d_l = q_rot_inv(q, d);
    float3s sz  = {gd[8], gd[9], gd[10]};
    return cr_geom_intersect_t(kind, o_l, d_l, sz, t_min, t_max);
}

inline float3s cr_shade_pbr(
    float3s n,
    float3s view_dir,
    float3s albedo,
    float roughness,
    float metallic,
    float vis,
    const device float* dr)
{
    float3s sun_dir = cr_norm({dr[0], dr[1], dr[2]}, {0.0f, 0.0f, 1.0f});
    float rough = clamp(roughness, 0.04f, 1.0f);
    float metal = clamp(metallic, 0.0f, 1.0f);
    float ndotl = max(0.0f, v3_dot(n, sun_dir));
    float diff_w = (1.0f - metal) * (vis * ndotl);

    float spec_s = 0.0f;
    if (ndotl > 0.0f && vis > 0.0f) {
        float3s h = cr_norm(v3_add(sun_dir, view_dir), n);
        float ndoth = max(0.0f, v3_dot(n, h));
        float shin = max(2.0f, (2.0f / (rough * rough)) - 2.0f);
        float spec_norm = (shin + 8.0f) * 0.03978873577f;
        spec_s = vis * cr_pow_pos(ndoth, shin) * spec_norm * ndotl;
    }

    float hemi = clamp(0.5f * n.z + 0.5f, 0.0f, 1.0f);
    float om_hemi = 1.0f - hemi;
    float amb_s = max(dr[23], 0.0f);
    float f0_base = (1.0f - metal) * 0.04f;

    float amb_lx = fma(hemi, dr[6], om_hemi * dr[9]) * amb_s;
    float lx = fma(dr[3], fma(albedo.x, diff_w, fma(metal, albedo.x, f0_base) * spec_s), albedo.x * amb_lx);

    float amb_ly = fma(hemi, dr[7], om_hemi * dr[10]) * amb_s;
    float ly = fma(dr[4], fma(albedo.y, diff_w, fma(metal, albedo.y, f0_base) * spec_s), albedo.y * amb_ly);

    float amb_lz = fma(hemi, dr[8], om_hemi * dr[11]) * amb_s;
    float lz = fma(dr[5], fma(albedo.z, diff_w, fma(metal, albedo.z, f0_base) * spec_s), albedo.z * amb_lz);

    return {max(lx, 0.0f), max(ly, 0.0f), max(lz, 0.0f)};
}

inline uint cr_hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline void cr_apply_post_fx(
    const device float* dr,
    const device uint*  frame_seed_ptr,
    uint idx,
    uint x,
    uint y,
    uint width,
    uint height,
    uint post_mode,
    float r_hdr,
    float g_hdr,
    float b_hdr,
    float d_raw,
    device uchar* rgb_u8,
    device float* depth_f32)
{
    float exposure = max(dr[12], 0.0f);
    if (post_mode >= 2u) {
        float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(width) - 0.5f;
        float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(height) - 0.5f;
        float vig = clamp(1.0f - 0.35f * fma(nx, nx, ny * ny), 0.78f, 1.0f);
        exposure *= vig;
    }

    float r  = max(r_hdr * exposure, 0.0f);
    float g  = max(g_hdr * exposure, 0.0f);
    float bl = max(b_hdr * exposure, 0.0f);
    float d  = d_raw;

    if (post_mode >= 2u) {
        r  = cr_aces_filmic(r);
        g  = cr_aces_filmic(g);
        bl = cr_aces_filmic(bl);
    } else {
        r  = r  / (1.0f + r);
        g  = g  / (1.0f + g);
        bl = bl / (1.0f + bl);
    }

    const float kInvGamma = 0.4545454545f;
    r  = cr_pow_pos(r,  kInvGamma);
    g  = cr_pow_pos(g,  kInvGamma);
    bl = cr_pow_pos(bl, kInvGamma);

    const float rgb_noise_std   = max(dr[13], 0.0f);
    const float depth_noise_std = max(dr[14], 0.0f);
    if (rgb_noise_std > 0.0f || depth_noise_std > 0.0f) {
        const uint frame_seed = (frame_seed_ptr != nullptr) ? frame_seed_ptr[0] : 0u;
        const uint base = cr_hash_u32(idx ^ cr_hash_u32(frame_seed + 0x9e3779b9u));
        const float u1 = (static_cast<float>(cr_hash_u32(base + 1u) & 0x00FFFFFFu) + 1.0f) * (1.0f / 16777216.0f);
        const float u2 = (static_cast<float>(cr_hash_u32(base + 2u) & 0x00FFFFFFu)) * (1.0f / 16777216.0f);
        const float u3 = (static_cast<float>(cr_hash_u32(base + 3u) & 0x00FFFFFFu) + 1.0f) * (1.0f / 16777216.0f);
        const float u4 = (static_cast<float>(cr_hash_u32(base + 4u) & 0x00FFFFFFu)) * (1.0f / 16777216.0f);

        const float rad1 = sqrt(-2.0f * log(u1));
        const float ang1 = 6.28318530718f * u2;
        float c1;
        float s1 = sincos(ang1, c1);

        const float rad2 = sqrt(-2.0f * log(u3));
        const float ang2 = 6.28318530718f * u4;
        float c2;
        float s2 = sincos(ang2, c2);

        r  += rgb_noise_std * (rad1 * c1);
        g  += rgb_noise_std * (rad1 * s1);
        bl += rgb_noise_std * (rad2 * c2);
        d  += depth_noise_std * (rad2 * s2);
    }

    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
    rgb_u8[rgb_off + 0ul] = static_cast<uchar>(clamp(r,  0.0f, 1.0f) * 255.0f + 0.5f);
    rgb_u8[rgb_off + 1ul] = static_cast<uchar>(clamp(g,  0.0f, 1.0f) * 255.0f + 0.5f);
    rgb_u8[rgb_off + 2ul] = static_cast<uchar>(clamp(bl, 0.0f, 1.0f) * 255.0f + 0.5f);
    depth_f32[idx] = clamp(d, dr[15], dr[16]);
}

// ----------------------------------------------------------------------------
// 0. chrono_render_mesh_aabb_f32 ("PPUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_mesh_aabb_f32 {
    const device float* verts;
    device float*       mesh_aabb;
    uint                B;
    uint                n_verts;
};

kernel void chrono_render_mesh_aabb_f32(
    constant Args_chrono_render_mesh_aabb_f32& a [[buffer(0)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint b = tgid;
    if (b >= a.B || a.n_verts == 0u) return;

    threadgroup float s_min_x[128];
    threadgroup float s_min_y[128];
    threadgroup float s_min_z[128];
    threadgroup float s_max_x[128];
    threadgroup float s_max_y[128];
    threadgroup float s_max_z[128];

    const device float* vb = a.verts + static_cast<ulong>(b) * a.n_verts * 3ul;
    float mnx =  1e30f, mny =  1e30f, mnz =  1e30f;
    float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
    for (uint v = tid; v < a.n_verts; v += 128u) {
        const ulong vo = static_cast<ulong>(v) * 3ul;
        float vx = vb[vo + 0ul];
        float vy = vb[vo + 1ul];
        float vz = vb[vo + 2ul];
        mnx = min(mnx, vx); mny = min(mny, vy); mnz = min(mnz, vz);
        mxx = max(mxx, vx); mxy = max(mxy, vy); mxz = max(mxz, vz);
    }
    s_min_x[tid] = mnx; s_min_y[tid] = mny; s_min_z[tid] = mnz;
    s_max_x[tid] = mxx; s_max_y[tid] = mxy; s_max_z[tid] = mxz;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_min_x[tid] = min(s_min_x[tid], s_min_x[tid + stride]);
            s_min_y[tid] = min(s_min_y[tid], s_min_y[tid + stride]);
            s_min_z[tid] = min(s_min_z[tid], s_min_z[tid + stride]);
            s_max_x[tid] = max(s_max_x[tid], s_max_x[tid + stride]);
            s_max_y[tid] = max(s_max_y[tid], s_max_y[tid + stride]);
            s_max_z[tid] = max(s_max_z[tid], s_max_z[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        device float* dst = a.mesh_aabb + static_cast<ulong>(b) * 6ul;
        dst[0] = s_min_x[0]; dst[1] = s_min_y[0]; dst[2] = s_min_z[0];
        dst[3] = s_max_x[0]; dst[4] = s_max_y[0]; dst[5] = s_max_z[0];
    }
}

// ----------------------------------------------------------------------------
// 1. chrono_render_rigid_f32 ("PPPPPPUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_rigid_f32 {
    const device float* cam_params;
    const device float* dr_params;
    const device float* geom_data;
    device float* rgb_f32;
    device float* depth_f32;
    device int* seg_i32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint n_geoms;
    uint pbr_mode;
};

kernel void chrono_render_rigid_f32(
    constant Args_chrono_render_rigid_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint bc = tgid.z;
    if (bc >= a.B * a.n_cams) return;

    const uint b = (a.n_cams == 1u) ? bc : (bc / a.n_cams);
    const uint tid = lpos.y * 16u + lpos.x;
    const uint x = gpos.x;
    const uint y = gpos.y;
    const bool active = (x < a.width) && (y < a.height);

    const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;
    const device float* dr  = a.dr_params  + static_cast<ulong>(b)  * CRENDER_DR_STRIDE;
    const bool has_geoms = (a.n_geoms > 0u) && (a.geom_data != nullptr);
    const device float* geom_b = has_geoms
        ? (a.geom_data + static_cast<ulong>(b) * a.n_geoms * CRENDER_GEOM_STRIDE)
        : nullptr;

    threadgroup float       s_geoms[CRENDER_SMEM_MAX_GEOMS * CRENDER_GEOM_STRIDE];
    threadgroup float       s_tile[24];
    threadgroup uchar       s_vis_idx[CRENDER_SMEM_MAX_GEOMS];
    threadgroup atomic_uint s_vis_cnt;

    const float depth_max = dr[16];
    if (has_geoms && tid == 0u) {
        const uint x0 = tgid.x * 16u;
        const uint y0 = tgid.y * 8u;
        const uint x1 = (x0 + 15u < a.width)  ? (x0 + 15u) : (a.width  - 1u);
        const uint y1 = (y0 + 7u  < a.height) ? (y0 + 7u)  : (a.height - 1u);
        float3s co, d00, d10, d01, d11;
        cr_pinhole_ray(cam, x0, y0, co, d00);
        cr_pinhole_ray(cam, x1, y0, co, d10);
        cr_pinhole_ray(cam, x0, y1, co, d01);
        cr_pinhole_ray(cam, x1, y1, co, d11);
        float3s ax = cr_norm(v3_add(v3_add(d00, d10), v3_add(d01, d11)), {cam[9], cam[10], cam[11]});
        float mc = min(min(v3_dot(ax, d00), v3_dot(ax, d10)),
                       min(v3_dot(ax, d01), v3_dot(ax, d11)));
        float cos_h = clamp(mc - 2e-3f, -1.0f, 1.0f);
        float sin_h = sqrt(max(0.0f, 1.0f - cos_h * cos_h));
        s_tile[0] = co.x; s_tile[1] = co.y; s_tile[2] = co.z;
        s_tile[3] = ax.x; s_tile[4] = ax.y; s_tile[5] = ax.z;
        s_tile[6] = cos_h; s_tile[7] = sin_h;
    }

    float3s o = {0.0f, 0.0f, 0.0f};
    float3s d = {0.0f, 0.0f, 1.0f};
    float best_t = depth_max;
    int best_hit = -1;
    if (active) {
        cr_pinhole_ray(cam, x, y, o, d);
        float floor_z = dr[17];
        if (floor_z > -1e5f && fabs(d.z) > 1e-7f) {
            float t_fl = (floor_z - o.z) / d.z;
            if (t_fl > 1e-4f && t_fl < best_t) {
                best_t = t_fl;
                best_hit = -2;
            }
        }
    }

    if (has_geoms) {
        for (uint g0 = 0u; g0 < a.n_geoms; g0 += CRENDER_SMEM_MAX_GEOMS) {
            const uint chunk_n = (a.n_geoms - g0 < CRENDER_SMEM_MAX_GEOMS)
                ? (a.n_geoms - g0) : CRENDER_SMEM_MAX_GEOMS;
            const uint total_f = chunk_n * CRENDER_GEOM_STRIDE;
            const device float* src_g = geom_b + static_cast<ulong>(g0) * CRENDER_GEOM_STRIDE;
            for (uint i = tid; i < total_f; i += 128u) {
                s_geoms[i] = src_g[i];
            }
            if (tid == 0u) atomic_store_explicit(&s_vis_cnt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < chunk_n) {
                const threadgroup float* gd = s_geoms + tid * CRENDER_GEOM_STRIDE;
                float r_b = cr_geom_bound_radius_tg(gd);
                float3s co = {s_tile[0], s_tile[1], s_tile[2]};
                float3s ax = {s_tile[3], s_tile[4], s_tile[5]};
                if (cr_sphere_hits_cone({gd[1], gd[2], gd[3]}, r_b, co, ax, s_tile[6], s_tile[7], depth_max)) {
                    uint slot = atomic_fetch_add_explicit(&s_vis_cnt, 1u, memory_order_relaxed);
                    s_vis_idx[slot] = static_cast<uchar>(tid);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint vis_n = atomic_load_explicit(&s_vis_cnt, memory_order_relaxed);
            if (active) {
                for (uint vi = 0u; vi < vis_n; ++vi) {
                    const uint lg = static_cast<uint>(s_vis_idx[vi]);
                    const threadgroup float* gd = s_geoms + lg * CRENDER_GEOM_STRIDE;
                    float th = cr_test_geom_tg(gd, o, d, 1e-4f, best_t);
                    if (th < best_t) {
                        best_t = th;
                        best_hit = static_cast<int>(g0 + lg);
                    }
                }
            }
            if (g0 + CRENDER_SMEM_MAX_GEOMS < a.n_geoms) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint idx = (bc * a.height + y) * a.width + x;
    const bool keep_smem = has_geoms && (a.n_geoms <= CRENDER_SMEM_MAX_GEOMS);
    float3s sun_dir = cr_norm({dr[0], dr[1], dr[2]}, {0.0f, 0.0f, 1.0f});

    float3s o_sh = {0.0f, 0.0f, 0.0f};
    float tex_m = 1.0f;
    float ndotl = 0.0f;
    float ndotv = 0.0f;
    float ndoth = 0.0f;
    float vdoth = 0.0f;
    float nz    = 0.0f;
    bool want_sh = false;

    if (active) {
        a.depth_f32[idx] = best_t;
        if (best_hit == -1) {
            float h_mix = clamp(0.5f * (d.z + 1.0f), 0.0f, 1.0f);
            float om = 1.0f - h_mix;
            const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
            a.rgb_f32[rgb_off + 0ul] = fma(h_mix, dr[6], om * dr[9]);
            a.rgb_f32[rgb_off + 1ul] = fma(h_mix, dr[7], om * dr[10]);
            a.rgb_f32[rgb_off + 2ul] = fma(h_mix, dr[8], om * dr[11]);
            a.seg_i32[idx] = -1;
        } else {
            float3s p_hit = v3_add(o, v3_mul(d, best_t));
            float3s n_w;
            if (best_hit == -2) {
                n_w = {0.0f, 0.0f, (d.z <= 0.0f) ? 1.0f : -1.0f};
                a.seg_i32[idx] = 0;
                float cscale = dr[18];
                int ix = static_cast<int>(floor(p_hit.x * cscale));
                int iy = static_cast<int>(floor(p_hit.y * cscale));
                if (((ix + iy) & 1) != 0) best_hit = -3;
            } else if (keep_smem) {
                const threadgroup float* gd = s_geoms + static_cast<uint>(best_hit) * CRENDER_GEOM_STRIDE;
                int kind = static_cast<int>(gd[0] + 0.5f);
                float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
                float3s p_l = q_rot_inv(q, {p_hit.x - gd[1], p_hit.y - gd[2], p_hit.z - gd[3]});
                float3s sz  = {gd[8], gd[9], gd[10]};
                n_w = q_rot(q, cr_geom_local_normal(kind, p_l, sz));
                if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};
                a.seg_i32[idx] = static_cast<int>(floor(gd[16] + 0.5f));
                int mat_mode = static_cast<int>(gd[17] + 0.5f);
                if (mat_mode > 0) tex_m = cr_eval_mat_tex(mat_mode, p_l);
            } else {
                const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
                int kind = static_cast<int>(gd[0] + 0.5f);
                float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
                float3s p_l = q_rot_inv(q, {p_hit.x - gd[1], p_hit.y - gd[2], p_hit.z - gd[3]});
                float3s sz  = {gd[8], gd[9], gd[10]};
                n_w = q_rot(q, cr_geom_local_normal(kind, p_l, sz));
                if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};
                a.seg_i32[idx] = static_cast<int>(floor(gd[16] + 0.5f));
                int mat_mode = static_cast<int>(gd[17] + 0.5f);
                if (mat_mode > 0) tex_m = cr_eval_mat_tex(mat_mode, p_l);
            }
            ndotl = max(0.0f, v3_dot(n_w, sun_dir));
            ndotv = max(0.0f, -v3_dot(n_w, d));
            if (ndotl > 0.0f) {
                float3s h = cr_norm({sun_dir.x - d.x, sun_dir.y - d.y, sun_dir.z - d.z}, n_w);
                ndoth = max(0.0f, v3_dot(n_w, h));
                vdoth = max(0.0f, -v3_dot(d, h));
                o_sh  = v3_add(p_hit, v3_mul(n_w, 2e-3f));
                want_sh = has_geoms;
            }
            nz = n_w.z;
        }
    }

    float vis = 1.0f;
    if (has_geoms) {
        const uint lane = tid & 31u;
        const uint wid  = tid >> 5u;
        float w_mnx = simd_min(want_sh ? o_sh.x :  1e30f);
        float w_mny = simd_min(want_sh ? o_sh.y :  1e30f);
        float w_mnz = simd_min(want_sh ? o_sh.z :  1e30f);
        float w_mxx = simd_max(want_sh ? o_sh.x : -1e30f);
        float w_mxy = simd_max(want_sh ? o_sh.y : -1e30f);
        float w_mxz = simd_max(want_sh ? o_sh.z : -1e30f);
        if (lane == 0u) {
            s_tile[wid * 6u + 0u] = w_mnx; s_tile[wid * 6u + 1u] = w_mny; s_tile[wid * 6u + 2u] = w_mnz;
            s_tile[wid * 6u + 3u] = w_mxx; s_tile[wid * 6u + 4u] = w_mxy; s_tile[wid * 6u + 5u] = w_mxz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mnx =  1e30f, mny =  1e30f, mnz =  1e30f;
            float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
            for (uint w = 0u; w < 4u; ++w) {
                mnx = min(mnx, s_tile[w * 6u + 0u]);
                mny = min(mny, s_tile[w * 6u + 1u]);
                mnz = min(mnz, s_tile[w * 6u + 2u]);
                mxx = max(mxx, s_tile[w * 6u + 3u]);
                mxy = max(mxy, s_tile[w * 6u + 4u]);
                mxz = max(mxz, s_tile[w * 6u + 5u]);
            }
            if (mnx > mxx) {
                s_tile[3] = -1.0f;
            } else {
                float dx = mxx - mnx, dy = mxy - mny, dz = mxz - mnz;
                s_tile[0] = 0.5f * (mnx + mxx);
                s_tile[1] = 0.5f * (mny + mxy);
                s_tile[2] = 0.5f * (mnz + mxz);
                s_tile[3] = 0.5f * sqrt(fma(dx, dx, fma(dy, dy, dz * dz))) + 2e-3f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tile_r = s_tile[3];
        if (tile_r >= 0.0f) {
            const float3s tile_c = {s_tile[0], s_tile[1], s_tile[2]};
            const int skip_g = (best_hit >= 0) ? best_hit : -1;
            for (uint g0 = 0u; g0 < a.n_geoms; g0 += CRENDER_SMEM_MAX_GEOMS) {
                const uint chunk_n = (a.n_geoms - g0 < CRENDER_SMEM_MAX_GEOMS)
                    ? (a.n_geoms - g0) : CRENDER_SMEM_MAX_GEOMS;
                if (!keep_smem) {
                    const uint total_f = chunk_n * CRENDER_GEOM_STRIDE;
                    const device float* src_g = geom_b + static_cast<ulong>(g0) * CRENDER_GEOM_STRIDE;
                    for (uint i = tid; i < total_f; i += 128u) {
                        s_geoms[i] = src_g[i];
                    }
                }
                if (tid == 0u) atomic_store_explicit(&s_vis_cnt, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < chunk_n) {
                    const threadgroup float* gd = s_geoms + tid * CRENDER_GEOM_STRIDE;
                    float r_b = cr_geom_bound_radius_tg(gd);
                    if (cr_sphere_hits_shadow_beam({gd[1], gd[2], gd[3]}, r_b, tile_c, tile_r, sun_dir)) {
                        uint slot = atomic_fetch_add_explicit(&s_vis_cnt, 1u, memory_order_relaxed);
                        s_vis_idx[slot] = static_cast<uchar>(tid);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint vis_n = atomic_load_explicit(&s_vis_cnt, memory_order_relaxed);
                if (want_sh && vis > 0.5f) {
                    for (uint vi = 0u; vi < vis_n; ++vi) {
                        const uint lg = static_cast<uint>(s_vis_idx[vi]);
                        if (static_cast<int>(g0 + lg) == skip_g) continue;
                        const threadgroup float* gd = s_geoms + lg * CRENDER_GEOM_STRIDE;
                        if (cr_test_geom_tg(gd, o_sh, sun_dir, 1e-3f, 1e19f) < 1e18f) {
                            vis = 0.25f;
                            break;
                        }
                    }
                }
                if (g0 + CRENDER_SMEM_MAX_GEOMS < a.n_geoms) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (!active || best_hit == -1) return;

    float3s albedo;
    float roughness = 0.75f;
    float metallic  = 0.0f;
    int mat_mode = 0;
    if (best_hit < 0) {
        float mult = (best_hit == -3) ? dr[22] : 1.0f;
        albedo = {dr[19] * mult, dr[20] * mult, dr[21] * mult};
    } else if (keep_smem) {
        const threadgroup float* gd = s_geoms + static_cast<uint>(best_hit) * CRENDER_GEOM_STRIDE;
        albedo    = {gd[11] * tex_m, gd[12] * tex_m, gd[13] * tex_m};
        roughness = gd[14];
        metallic  = gd[15];
        mat_mode  = static_cast<int>(gd[17] + 0.5f);
    } else {
        const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
        albedo    = {gd[11] * tex_m, gd[12] * tex_m, gd[13] * tex_m};
        roughness = gd[14];
        metallic  = gd[15];
        mat_mode  = static_cast<int>(gd[17] + 0.5f);
    }
    if (mat_mode == 1)      roughness += (1.0f - tex_m) * 0.25f;
    else if (mat_mode == 2) roughness *= fma(0.35f, 1.0f - tex_m, 0.75f);
    else if (mat_mode == 3) roughness *= fma(0.30f, tex_m - 0.86f, 0.85f);
    else if (mat_mode == 4) roughness += (tex_m - 0.84f) * 0.15f;

    float rough = clamp(roughness, 0.04f, 1.0f);
    float metal = clamp(metallic, 0.0f, 1.0f);
    const bool use_ggx = (a.pbr_mode != 0u) || (mat_mode > 0);
    float diff_w;
    float spec_s = 0.0f;
    float f_sch  = 0.0f;
    if (!use_ggx) {
        diff_w = (1.0f - metal) * (vis * ndotl);
        if (ndotl > 0.0f) {
            float shin = max(2.0f, (2.0f / (rough * rough)) - 2.0f);
            float spec_norm = (shin + 8.0f) * 0.03978873577f;
            spec_s = vis * cr_pow_pos(ndoth, shin) * spec_norm * ndotl;
        }
    } else {
        float omv = clamp(1.0f - vdoth, 0.0f, 1.0f);
        float omv2 = omv * omv;
        f_sch = omv2 * omv2 * omv;
        diff_w = (1.0f - metal) * fma(-0.5f, f_sch, 1.0f) * (vis * ndotl);
        if (ndotl > 0.0f) {
            float alpha = rough * rough;
            float a2 = alpha * alpha;
            float d_den = fma(ndoth * ndoth, a2 - 1.0f, 1.0f);
            float D = a2 / (3.14159265f * d_den * d_den + 1e-7f);
            float rk = rough + 1.0f;
            float k = (rk * rk) * 0.125f;
            float omk = 1.0f - k;
            float v_sm = 0.25f / (fma(ndotl, omk, k) * fma(ndotv, omk, k) + 1e-6f);
            spec_s = vis * D * v_sm * ndotl;
        }
    }

    float hemi = clamp(0.5f * nz + 0.5f, 0.0f, 1.0f);
    float om_hemi = 1.0f - hemi;
    float ao = (a.pbr_mode != 0u && vis < 0.5f) ? 0.82f : 1.0f;
    float amb_s = max(dr[23], 0.0f) * ao;
    float f0_base = (1.0f - metal) * 0.04f;
    float om_f = 1.0f - f_sch;

    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
    float amb_lx = fma(hemi, dr[6], om_hemi * dr[9]) * amb_s;
    float f_x = fma(om_f, fma(metal, albedo.x, f0_base), f_sch);
    a.rgb_f32[rgb_off + 0ul] = max(fma(dr[3], fma(albedo.x, diff_w, f_x * spec_s), albedo.x * amb_lx), 0.0f);
    float amb_ly = fma(hemi, dr[7], om_hemi * dr[10]) * amb_s;
    float f_y = fma(om_f, fma(metal, albedo.y, f0_base), f_sch);
    a.rgb_f32[rgb_off + 1ul] = max(fma(dr[4], fma(albedo.y, diff_w, f_y * spec_s), albedo.y * amb_ly), 0.0f);
    float amb_lz = fma(hemi, dr[8], om_hemi * dr[11]) * amb_s;
    float f_z = fma(om_f, fma(metal, albedo.z, f0_base), f_sch);
    a.rgb_f32[rgb_off + 2ul] = max(fma(dr[5], fma(albedo.z, diff_w, f_z * spec_s), albedo.z * amb_lz), 0.0f);
}

// ----------------------------------------------------------------------------
// 2. chrono_render_mesh_f32 ("PPPPPPPPPUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_mesh_f32 {
    const device float* cam_params;
    const device float* dr_params;
    const device float* verts;
    const device int*   tris;
    const device float* mesh_mat;
    const device float* mesh_aabb;
    device float* rgb_f32;
    device float* depth_f32;
    device int*   seg_i32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint n_verts;
    uint n_tris;
};

kernel void chrono_render_mesh_f32(
    constant Args_chrono_render_mesh_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (a.n_verts == 0u || a.n_tris == 0u) return;

    const uint bc = tgid.z;
    const uint x = gpos.x;
    const uint y = gpos.y;
    if (bc >= a.B * a.n_cams || x >= a.width || y >= a.height) return;

    const uint b = (a.n_cams == 1u) ? bc : (bc / a.n_cams);
    const uint idx = (bc * a.height + y) * a.width + x;

    const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;
    float3s o, d;
    cr_pinhole_ray(cam, x, y, o, d);

    float best_t = a.depth_f32[idx];

    if (a.mesh_aabb != nullptr) {
        const device float* ab = a.mesh_aabb + static_cast<ulong>(b) * 6ul;
        float3s bc_v = {
            0.5f * (ab[0] + ab[3]),
            0.5f * (ab[1] + ab[4]),
            0.5f * (ab[2] + ab[5])
        };
        float3s bh_v = {
            0.5f * (ab[3] - ab[0]) + 1e-3f,
            0.5f * (ab[4] - ab[1]) + 1e-3f,
            0.5f * (ab[5] - ab[2]) + 1e-3f
        };
        float t_bb = cr_geom_intersect_t(1, v3_sub(o, bc_v), d, bh_v, 1e-4f, best_t);
        if (t_bb >= best_t) return;
    }

    const device float* vb = a.verts + static_cast<ulong>(b) * a.n_verts * 3ul;
    const bool two_sided = (a.mesh_mat[6] > 0.5f);

    int best_tri = -1;
    for (uint t_idx = 0u; t_idx < a.n_tris; ++t_idx) {
        const ulong to = static_cast<ulong>(t_idx) * 3ul;
        const ulong i0 = static_cast<ulong>(a.tris[to + 0ul]) * 3ul;
        const ulong i1 = static_cast<ulong>(a.tris[to + 1ul]) * 3ul;
        const ulong i2 = static_cast<ulong>(a.tris[to + 2ul]) * 3ul;

        float3s v0 = {vb[i0 + 0ul], vb[i0 + 1ul], vb[i0 + 2ul]};
        float3s e1 = {vb[i1 + 0ul] - v0.x, vb[i1 + 1ul] - v0.y, vb[i1 + 2ul] - v0.z};
        float3s e2 = {vb[i2 + 0ul] - v0.x, vb[i2 + 1ul] - v0.y, vb[i2 + 2ul] - v0.z};

        float3s pvec = v3_cross(d, e2);
        float det = v3_dot(e1, pvec);
        if (two_sided) {
            if (fabs(det) < 1e-8f) continue;
        } else {
            if (det < 1e-8f) continue;
        }
        float inv_det = 1.0f / det;
        float3s tvec = v3_sub(o, v0);
        float u = v3_dot(tvec, pvec) * inv_det;
        if (u < -1e-6f || u > 1.0f + 1e-6f) continue;
        float3s qvec = v3_cross(tvec, e1);
        float v = v3_dot(d, qvec) * inv_det;
        if (v < -1e-6f || (u + v) > 1.0f + 1e-6f) continue;
        float t = v3_dot(e2, qvec) * inv_det;
        if (t > 1e-4f && t < best_t) {
            best_t = t;
            best_tri = static_cast<int>(t_idx);
        }
    }

    if (best_tri >= 0) {
        const ulong to = static_cast<ulong>(best_tri) * 3ul;
        const ulong i0 = static_cast<ulong>(a.tris[to + 0ul]) * 3ul;
        const ulong i1 = static_cast<ulong>(a.tris[to + 1ul]) * 3ul;
        const ulong i2 = static_cast<ulong>(a.tris[to + 2ul]) * 3ul;
        float3s v0 = {vb[i0 + 0ul], vb[i0 + 1ul], vb[i0 + 2ul]};
        float3s e1 = {vb[i1 + 0ul] - v0.x, vb[i1 + 1ul] - v0.y, vb[i1 + 2ul] - v0.z};
        float3s e2 = {vb[i2 + 0ul] - v0.x, vb[i2 + 1ul] - v0.y, vb[i2 + 2ul] - v0.z};
        float3s n_w = cr_norm(v3_cross(e1, e2), {0.0f, 0.0f, 1.0f});
        if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};

        const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
        float3s albedo = {a.mesh_mat[0], a.mesh_mat[1], a.mesh_mat[2]};
        float3s view_dir = {-d.x, -d.y, -d.z};
        float3s color = cr_shade_pbr(n_w, view_dir, albedo, a.mesh_mat[3], a.mesh_mat[4], 1.0f, dr);

        const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
        a.rgb_f32[rgb_off + 0ul] = color.x;
        a.rgb_f32[rgb_off + 1ul] = color.y;
        a.rgb_f32[rgb_off + 2ul] = color.z;
        a.depth_f32[idx] = best_t;
        a.seg_i32[idx]   = static_cast<int>(floor(a.mesh_mat[5] + 0.5f));
    }
}

// ----------------------------------------------------------------------------
// 3. chrono_render_post_f32 ("PPPPPUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_post_f32 {
    const device float* dr_params;
    const device float* rgb_f32;
    const device uint*  frame_seed_ptr;
    device uchar*       rgb_u8;
    device float*       depth_f32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint post_mode;
};

kernel void chrono_render_post_f32(
    constant Args_chrono_render_post_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint bc = tgid.z;
    const uint x = gpos.x;
    const uint y = gpos.y;
    if (bc >= a.B * a.n_cams || x >= a.width || y >= a.height) return;

    const uint b = (a.n_cams == 1u) ? bc : (bc / a.n_cams);
    const uint idx = (bc * a.height + y) * a.width + x;
    const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;

    cr_apply_post_fx(
        dr, a.frame_seed_ptr, idx, x, y, a.width, a.height, a.post_mode,
        a.rgb_f32[rgb_off + 0ul], a.rgb_f32[rgb_off + 1ul], a.rgb_f32[rgb_off + 2ul],
        a.depth_f32[idx], a.rgb_u8, a.depth_f32);
}

// ----------------------------------------------------------------------------
// 4. chrono_render_bvh_refit_f32 ("PPPPUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_bvh_refit_f32 {
    const device float* verts;
    const device int*   tris;
    device float*       bvh_nodes;
    device float*       mesh_aabb;
    uint B;
    uint n_verts;
    uint n_tris;
    uint n_leaves;
};

kernel void chrono_render_bvh_refit_f32(
    constant Args_chrono_render_bvh_refit_f32& a [[buffer(0)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint b = tgid;
    if (b >= a.B || a.n_leaves == 0u || a.n_verts == 0u) return;

    threadgroup float s_mnx[512];
    threadgroup float s_mny[512];
    threadgroup float s_mnz[512];
    threadgroup float s_mxx[512];
    threadgroup float s_mxy[512];
    threadgroup float s_mxz[512];

    const device float* vb = a.verts + static_cast<ulong>(b) * a.n_verts * 3ul;
    device float* nodes = a.bvh_nodes + static_cast<ulong>(b) * (static_cast<ulong>(a.n_leaves) * 2ul) * 6ul;

    for (uint l = tid; l < a.n_leaves; l += 256u) {
        float mnx =  1e30f, mny =  1e30f, mnz =  1e30f;
        float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
        const uint t_base = l << 2u;
        const uint t_end  = (t_base + 4u < a.n_tris) ? (t_base + 4u) : a.n_tris;
        for (uint ti = t_base; ti < t_end; ++ti) {
            const ulong to = static_cast<ulong>(ti) * 3ul;
            for (uint k = 0u; k < 3u; ++k) {
                const ulong vo = static_cast<ulong>(a.tris[to + k]) * 3ul;
                float vx = vb[vo + 0ul];
                float vy = vb[vo + 1ul];
                float vz = vb[vo + 2ul];
                mnx = min(mnx, vx); mny = min(mny, vy); mnz = min(mnz, vz);
                mxx = max(mxx, vx); mxy = max(mxy, vy); mxz = max(mxz, vz);
            }
        }
        const uint node = a.n_leaves + l;
        device float* dst = nodes + static_cast<ulong>(node) * 6ul;
        dst[0] = mnx; dst[1] = mny; dst[2] = mnz;
        dst[3] = mxx; dst[4] = mxy; dst[5] = mxz;
        if (a.n_leaves <= 256u) {
            s_mnx[node] = mnx; s_mny[node] = mny; s_mnz[node] = mnz;
            s_mxx[node] = mxx; s_mxy[node] = mxy; s_mxz[node] = mxz;
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

    if (a.n_leaves > 256u) {
        for (uint level = a.n_leaves >> 1u; level >= 256u; level >>= 1u) {
            for (uint off = tid; off < level; off += 256u) {
                const uint idx = level + off;
                const device float* lc = nodes + static_cast<ulong>(idx << 1u) * 6ul;
                const device float* rc = nodes + static_cast<ulong>((idx << 1u) + 1u) * 6ul;
                const float mnx = min(lc[0], rc[0]);
                const float mny = min(lc[1], rc[1]);
                const float mnz = min(lc[2], rc[2]);
                const float mxx = max(lc[3], rc[3]);
                const float mxy = max(lc[4], rc[4]);
                const float mxz = max(lc[5], rc[5]);
                device float* dst = nodes + static_cast<ulong>(idx) * 6ul;
                dst[0] = mnx; dst[1] = mny; dst[2] = mnz;
                dst[3] = mxx; dst[4] = mxy; dst[5] = mxz;
                if (level == 256u) {
                    s_mnx[idx] = mnx; s_mny[idx] = mny; s_mnz[idx] = mnz;
                    s_mxx[idx] = mxx; s_mxy[idx] = mxy; s_mxz[idx] = mxz;
                }
            }
            threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
        }
    }

    const uint top_level = (a.n_leaves < 256u) ? a.n_leaves : 256u;
    for (uint level = top_level >> 1u; level > 0u; level >>= 1u) {
        if (tid < level) {
            const uint idx = level + tid;
            const uint lc  = idx << 1u;
            const uint rc  = lc + 1u;
            const float mnx = min(s_mnx[lc], s_mnx[rc]);
            const float mny = min(s_mny[lc], s_mny[rc]);
            const float mnz = min(s_mnz[lc], s_mnz[rc]);
            const float mxx = max(s_mxx[lc], s_mxx[rc]);
            const float mxy = max(s_mxy[lc], s_mxy[rc]);
            const float mxz = max(s_mxz[lc], s_mxz[rc]);
            s_mnx[idx] = mnx; s_mny[idx] = mny; s_mnz[idx] = mnz;
            s_mxx[idx] = mxx; s_mxy[idx] = mxy; s_mxz[idx] = mxz;
            device float* dst = nodes + static_cast<ulong>(idx) * 6ul;
            dst[0] = mnx; dst[1] = mny; dst[2] = mnz;
            dst[3] = mxx; dst[4] = mxy; dst[5] = mxz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && a.mesh_aabb != nullptr) {
        device float* dst = a.mesh_aabb + static_cast<ulong>(b) * 6ul;
        dst[0] = s_mnx[1]; dst[1] = s_mny[1]; dst[2] = s_mnz[1];
        dst[3] = s_mxx[1]; dst[4] = s_mxy[1]; dst[5] = s_mxz[1];
    }
}

// ----------------------------------------------------------------------------
// 5. chrono_render_mesh_bvh_f32 ("PPPPPPPPPUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_mesh_bvh_f32 {
    const device float* cam_params;
    const device float* dr_params;
    const device float* verts;
    const device int*   tris;
    const device float* mesh_mat;
    const device float* bvh_nodes;
    device float* rgb_f32;
    device float* depth_f32;
    device int*   seg_i32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint n_verts;
    uint n_tris;
    uint n_leaves;
};

kernel void chrono_render_mesh_bvh_f32(
    constant Args_chrono_render_mesh_bvh_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (a.n_verts == 0u || a.n_tris == 0u || a.n_leaves == 0u) return;

    const uint bc = tgid.z;
    const uint x = gpos.x;
    const uint y = gpos.y;
    if (bc >= a.B * a.n_cams || x >= a.width || y >= a.height) return;

    const uint b = (a.n_cams == 1u) ? bc : (bc / a.n_cams);
    const uint idx = (bc * a.height + y) * a.width + x;

    const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;
    float3s o, d;
    cr_pinhole_ray(cam, x, y, o, d);

    const float3s inv_d = {
        (fabs(d.x) > 1e-20f) ? (1.0f / d.x) : ((d.x < 0.0f) ? -1e20f : 1e20f),
        (fabs(d.y) > 1e-20f) ? (1.0f / d.y) : ((d.y < 0.0f) ? -1e20f : 1e20f),
        (fabs(d.z) > 1e-20f) ? (1.0f / d.z) : ((d.z < 0.0f) ? -1e20f : 1e20f)
    };

    float best_t = a.depth_f32[idx];
    const device float* nodes = a.bvh_nodes + static_cast<ulong>(b) * (static_cast<ulong>(a.n_leaves) * 2ul) * 6ul;
    const device float* vb = a.verts + static_cast<ulong>(b) * a.n_verts * 3ul;
    const bool two_sided = (a.mesh_mat[6] > 0.5f);

    int best_tri = -1;
    uint node = 1u;
    for (;;) {
        const device float* ab = nodes + static_cast<ulong>(node) * 6ul;
        if (cr_bvh_aabb_hit(ab, o, inv_d, 1e-4f, best_t)) {
            if (node < a.n_leaves) {
                node <<= 1u;
                continue;
            }
            const uint t_base = (node - a.n_leaves) << 2u;
            const uint t_end  = (t_base + 4u < a.n_tris) ? (t_base + 4u) : a.n_tris;
            for (uint t_idx = t_base; t_idx < t_end; ++t_idx) {
                const ulong to = static_cast<ulong>(t_idx) * 3ul;
                const ulong i0 = static_cast<ulong>(a.tris[to + 0ul]) * 3ul;
                const ulong i1 = static_cast<ulong>(a.tris[to + 1ul]) * 3ul;
                const ulong i2 = static_cast<ulong>(a.tris[to + 2ul]) * 3ul;

                float3s v0 = {vb[i0 + 0ul], vb[i0 + 1ul], vb[i0 + 2ul]};
                float3s e1 = {vb[i1 + 0ul] - v0.x, vb[i1 + 1ul] - v0.y, vb[i1 + 2ul] - v0.z};
                float3s e2 = {vb[i2 + 0ul] - v0.x, vb[i2 + 1ul] - v0.y, vb[i2 + 2ul] - v0.z};

                float3s pvec = v3_cross(d, e2);
                float det = v3_dot(e1, pvec);
                if (two_sided) {
                    if (fabs(det) < 1e-8f) continue;
                } else {
                    if (det < 1e-8f) continue;
                }
                float inv_det = 1.0f / det;
                float3s tvec = v3_sub(o, v0);
                float u = v3_dot(tvec, pvec) * inv_det;
                if (u < -1e-6f || u > 1.0f + 1e-6f) continue;
                float3s qvec = v3_cross(tvec, e1);
                float v = v3_dot(d, qvec) * inv_det;
                if (v < -1e-6f || (u + v) > 1.0f + 1e-6f) continue;
                float t = v3_dot(e2, qvec) * inv_det;
                if (t > 1e-4f && t < best_t) {
                    best_t = t;
                    best_tri = static_cast<int>(t_idx);
                }
            }
        }
        const uint tz = ctz(~node);
        node >>= tz;
        if (node == 0u) break;
        node += 1u;
    }

    if (best_tri >= 0) {
        const ulong to = static_cast<ulong>(best_tri) * 3ul;
        const ulong i0 = static_cast<ulong>(a.tris[to + 0ul]) * 3ul;
        const ulong i1 = static_cast<ulong>(a.tris[to + 1ul]) * 3ul;
        const ulong i2 = static_cast<ulong>(a.tris[to + 2ul]) * 3ul;
        float3s v0 = {vb[i0 + 0ul], vb[i0 + 1ul], vb[i0 + 2ul]};
        float3s e1 = {vb[i1 + 0ul] - v0.x, vb[i1 + 1ul] - v0.y, vb[i1 + 2ul] - v0.z};
        float3s e2 = {vb[i2 + 0ul] - v0.x, vb[i2 + 1ul] - v0.y, vb[i2 + 2ul] - v0.z};
        float3s n_w = cr_norm(v3_cross(e1, e2), {0.0f, 0.0f, 1.0f});
        if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};

        const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
        float3s albedo = {a.mesh_mat[0], a.mesh_mat[1], a.mesh_mat[2]};
        float3s view_dir = {-d.x, -d.y, -d.z};
        float3s color = cr_shade_pbr(n_w, view_dir, albedo, a.mesh_mat[3], a.mesh_mat[4], 1.0f, dr);

        const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
        a.rgb_f32[rgb_off + 0ul] = color.x;
        a.rgb_f32[rgb_off + 1ul] = color.y;
        a.rgb_f32[rgb_off + 2ul] = color.z;
        a.depth_f32[idx] = best_t;
        a.seg_i32[idx]   = static_cast<int>(floor(a.mesh_mat[5] + 0.5f));
    }
}

// ----------------------------------------------------------------------------
// 6. chrono_render_rigid_post_f32 ("PPPPPPPPUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_rigid_post_f32 {
    const device float* cam_params;
    const device float* dr_params;
    const device float* geom_data;
    const device uint*  frame_seed_ptr;
    device float*       rgb_f32;
    device uchar*       rgb_u8;
    device float*       depth_f32;
    device int*         seg_i32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint n_geoms;
    uint pbr_mode;
    uint post_mode;
};

kernel void chrono_render_rigid_post_f32(
    constant Args_chrono_render_rigid_post_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint bc = tgid.z;
    if (bc >= a.B * a.n_cams) return;

    const uint b = (a.n_cams == 1u) ? bc : (bc / a.n_cams);
    const uint tid = lpos.y * 16u + lpos.x;
    const uint x = gpos.x;
    const uint y = gpos.y;
    const bool active = (x < a.width) && (y < a.height);

    const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;
    const device float* dr  = a.dr_params  + static_cast<ulong>(b)  * CRENDER_DR_STRIDE;
    const bool has_geoms = (a.n_geoms > 0u) && (a.geom_data != nullptr);
    const device float* geom_b = has_geoms
        ? (a.geom_data + static_cast<ulong>(b) * a.n_geoms * CRENDER_GEOM_STRIDE)
        : nullptr;

    threadgroup float       s_geoms[CRENDER_SMEM_MAX_GEOMS * CRENDER_GEOM_STRIDE];
    threadgroup float       s_tile[24];
    threadgroup uchar       s_vis_idx[CRENDER_SMEM_MAX_GEOMS];
    threadgroup atomic_uint s_vis_cnt;

    const float depth_max = dr[16];
    if (has_geoms && tid == 0u) {
        const uint x0 = tgid.x * 16u;
        const uint y0 = tgid.y * 8u;
        const uint x1 = (x0 + 15u < a.width)  ? (x0 + 15u) : (a.width  - 1u);
        const uint y1 = (y0 + 7u  < a.height) ? (y0 + 7u)  : (a.height - 1u);
        float3s co, d00, d10, d01, d11;
        cr_pinhole_ray(cam, x0, y0, co, d00);
        cr_pinhole_ray(cam, x1, y0, co, d10);
        cr_pinhole_ray(cam, x0, y1, co, d01);
        cr_pinhole_ray(cam, x1, y1, co, d11);
        float3s ax = cr_norm(v3_add(v3_add(d00, d10), v3_add(d01, d11)), {cam[9], cam[10], cam[11]});
        float mc = min(min(v3_dot(ax, d00), v3_dot(ax, d10)),
                       min(v3_dot(ax, d01), v3_dot(ax, d11)));
        float cos_h = clamp(mc - 2e-3f, -1.0f, 1.0f);
        float sin_h = sqrt(max(0.0f, 1.0f - cos_h * cos_h));
        s_tile[0] = co.x; s_tile[1] = co.y; s_tile[2] = co.z;
        s_tile[3] = ax.x; s_tile[4] = ax.y; s_tile[5] = ax.z;
        s_tile[6] = cos_h; s_tile[7] = sin_h;
    }

    float3s o = {0.0f, 0.0f, 0.0f};
    float3s d = {0.0f, 0.0f, 1.0f};
    float best_t = depth_max;
    int best_hit = -1;
    if (active) {
        cr_pinhole_ray(cam, x, y, o, d);
        float floor_z = dr[17];
        if (floor_z > -1e5f && fabs(d.z) > 1e-7f) {
            float t_fl = (floor_z - o.z) / d.z;
            if (t_fl > 1e-4f && t_fl < best_t) {
                best_t = t_fl;
                best_hit = -2;
            }
        }
    }

    if (has_geoms) {
        for (uint g0 = 0u; g0 < a.n_geoms; g0 += CRENDER_SMEM_MAX_GEOMS) {
            const uint chunk_n = (a.n_geoms - g0 < CRENDER_SMEM_MAX_GEOMS)
                ? (a.n_geoms - g0) : CRENDER_SMEM_MAX_GEOMS;
            const uint total_f = chunk_n * CRENDER_GEOM_STRIDE;
            const device float* src_g = geom_b + static_cast<ulong>(g0) * CRENDER_GEOM_STRIDE;
            for (uint i = tid; i < total_f; i += 128u) {
                s_geoms[i] = src_g[i];
            }
            if (tid == 0u) atomic_store_explicit(&s_vis_cnt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < chunk_n) {
                const threadgroup float* gd = s_geoms + tid * CRENDER_GEOM_STRIDE;
                float r_b = cr_geom_bound_radius_tg(gd);
                float3s co = {s_tile[0], s_tile[1], s_tile[2]};
                float3s ax = {s_tile[3], s_tile[4], s_tile[5]};
                if (cr_sphere_hits_cone({gd[1], gd[2], gd[3]}, r_b, co, ax, s_tile[6], s_tile[7], depth_max)) {
                    uint slot = atomic_fetch_add_explicit(&s_vis_cnt, 1u, memory_order_relaxed);
                    s_vis_idx[slot] = static_cast<uchar>(tid);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint vis_n = atomic_load_explicit(&s_vis_cnt, memory_order_relaxed);
            if (active) {
                for (uint vi = 0u; vi < vis_n; ++vi) {
                    const uint lg = static_cast<uint>(s_vis_idx[vi]);
                    const threadgroup float* gd = s_geoms + lg * CRENDER_GEOM_STRIDE;
                    float th = cr_test_geom_tg(gd, o, d, 1e-4f, best_t);
                    if (th < best_t) {
                        best_t = th;
                        best_hit = static_cast<int>(g0 + lg);
                    }
                }
            }
            if (g0 + CRENDER_SMEM_MAX_GEOMS < a.n_geoms) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint idx = (bc * a.height + y) * a.width + x;
    const bool keep_smem = has_geoms && (a.n_geoms <= CRENDER_SMEM_MAX_GEOMS);
    float3s sun_dir = cr_norm({dr[0], dr[1], dr[2]}, {0.0f, 0.0f, 1.0f});

    float3s o_sh = {0.0f, 0.0f, 0.0f};
    float tex_m = 1.0f;
    float ndotl = 0.0f;
    float ndotv = 0.0f;
    float ndoth = 0.0f;
    float vdoth = 0.0f;
    float nz    = d.z;
    bool want_sh = false;

    if (active) {
        if (best_hit == -1) {
            a.seg_i32[idx] = -1;
        } else {
            float3s p_hit = v3_add(o, v3_mul(d, best_t));
            float3s n_w;
            if (best_hit == -2) {
                n_w = {0.0f, 0.0f, (d.z <= 0.0f) ? 1.0f : -1.0f};
                a.seg_i32[idx] = 0;
                float cscale = dr[18];
                int ix = static_cast<int>(floor(p_hit.x * cscale));
                int iy = static_cast<int>(floor(p_hit.y * cscale));
                if (((ix + iy) & 1) != 0) best_hit = -3;
            } else if (keep_smem) {
                const threadgroup float* gd = s_geoms + static_cast<uint>(best_hit) * CRENDER_GEOM_STRIDE;
                int kind = static_cast<int>(gd[0] + 0.5f);
                float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
                float3s p_l = q_rot_inv(q, {p_hit.x - gd[1], p_hit.y - gd[2], p_hit.z - gd[3]});
                float3s sz  = {gd[8], gd[9], gd[10]};
                n_w = q_rot(q, cr_geom_local_normal(kind, p_l, sz));
                if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};
                a.seg_i32[idx] = static_cast<int>(floor(gd[16] + 0.5f));
                int mat_mode = static_cast<int>(gd[17] + 0.5f);
                if (mat_mode > 0) tex_m = cr_eval_mat_tex(mat_mode, p_l);
            } else {
                const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
                int kind = static_cast<int>(gd[0] + 0.5f);
                float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
                float3s p_l = q_rot_inv(q, {p_hit.x - gd[1], p_hit.y - gd[2], p_hit.z - gd[3]});
                float3s sz  = {gd[8], gd[9], gd[10]};
                n_w = q_rot(q, cr_geom_local_normal(kind, p_l, sz));
                if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};
                a.seg_i32[idx] = static_cast<int>(floor(gd[16] + 0.5f));
                int mat_mode = static_cast<int>(gd[17] + 0.5f);
                if (mat_mode > 0) tex_m = cr_eval_mat_tex(mat_mode, p_l);
            }
            ndotl = max(0.0f, v3_dot(n_w, sun_dir));
            ndotv = max(0.0f, -v3_dot(n_w, d));
            if (ndotl > 0.0f) {
                float3s h = cr_norm({sun_dir.x - d.x, sun_dir.y - d.y, sun_dir.z - d.z}, n_w);
                ndoth = max(0.0f, v3_dot(n_w, h));
                vdoth = max(0.0f, -v3_dot(d, h));
                o_sh  = v3_add(p_hit, v3_mul(n_w, 2e-3f));
                want_sh = has_geoms;
            }
            nz = n_w.z;
        }
    }

    float vis = 1.0f;
    if (has_geoms) {
        const uint lane = tid & 31u;
        const uint wid  = tid >> 5u;
        float w_mnx = simd_min(want_sh ? o_sh.x :  1e30f);
        float w_mny = simd_min(want_sh ? o_sh.y :  1e30f);
        float w_mnz = simd_min(want_sh ? o_sh.z :  1e30f);
        float w_mxx = simd_max(want_sh ? o_sh.x : -1e30f);
        float w_mxy = simd_max(want_sh ? o_sh.y : -1e30f);
        float w_mxz = simd_max(want_sh ? o_sh.z : -1e30f);
        if (lane == 0u) {
            s_tile[wid * 6u + 0u] = w_mnx; s_tile[wid * 6u + 1u] = w_mny; s_tile[wid * 6u + 2u] = w_mnz;
            s_tile[wid * 6u + 3u] = w_mxx; s_tile[wid * 6u + 4u] = w_mxy; s_tile[wid * 6u + 5u] = w_mxz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mnx =  1e30f, mny =  1e30f, mnz =  1e30f;
            float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
            for (uint w = 0u; w < 4u; ++w) {
                mnx = min(mnx, s_tile[w * 6u + 0u]);
                mny = min(mny, s_tile[w * 6u + 1u]);
                mnz = min(mnz, s_tile[w * 6u + 2u]);
                mxx = max(mxx, s_tile[w * 6u + 3u]);
                mxy = max(mxy, s_tile[w * 6u + 4u]);
                mxz = max(mxz, s_tile[w * 6u + 5u]);
            }
            if (mnx > mxx) {
                s_tile[3] = -1.0f;
            } else {
                float dx = mxx - mnx, dy = mxy - mny, dz = mxz - mnz;
                s_tile[0] = 0.5f * (mnx + mxx);
                s_tile[1] = 0.5f * (mny + mxy);
                s_tile[2] = 0.5f * (mnz + mxz);
                s_tile[3] = 0.5f * sqrt(fma(dx, dx, fma(dy, dy, dz * dz))) + 2e-3f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tile_r = s_tile[3];
        if (tile_r >= 0.0f) {
            const float3s tile_c = {s_tile[0], s_tile[1], s_tile[2]};
            const int skip_g = (best_hit >= 0) ? best_hit : -1;
            for (uint g0 = 0u; g0 < a.n_geoms; g0 += CRENDER_SMEM_MAX_GEOMS) {
                const uint chunk_n = (a.n_geoms - g0 < CRENDER_SMEM_MAX_GEOMS)
                    ? (a.n_geoms - g0) : CRENDER_SMEM_MAX_GEOMS;
                if (!keep_smem) {
                    const uint total_f = chunk_n * CRENDER_GEOM_STRIDE;
                    const device float* src_g = geom_b + static_cast<ulong>(g0) * CRENDER_GEOM_STRIDE;
                    for (uint i = tid; i < total_f; i += 128u) {
                        s_geoms[i] = src_g[i];
                    }
                }
                if (tid == 0u) atomic_store_explicit(&s_vis_cnt, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < chunk_n) {
                    const threadgroup float* gd = s_geoms + tid * CRENDER_GEOM_STRIDE;
                    float r_b = cr_geom_bound_radius_tg(gd);
                    if (cr_sphere_hits_shadow_beam({gd[1], gd[2], gd[3]}, r_b, tile_c, tile_r, sun_dir)) {
                        uint slot = atomic_fetch_add_explicit(&s_vis_cnt, 1u, memory_order_relaxed);
                        s_vis_idx[slot] = static_cast<uchar>(tid);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint vis_n = atomic_load_explicit(&s_vis_cnt, memory_order_relaxed);
                if (want_sh && vis > 0.5f) {
                    for (uint vi = 0u; vi < vis_n; ++vi) {
                        const uint lg = static_cast<uint>(s_vis_idx[vi]);
                        if (static_cast<int>(g0 + lg) == skip_g) continue;
                        const threadgroup float* gd = s_geoms + lg * CRENDER_GEOM_STRIDE;
                        if (cr_test_geom_tg(gd, o_sh, sun_dir, 1e-3f, 1e19f) < 1e18f) {
                            vis = 0.25f;
                            break;
                        }
                    }
                }
                if (g0 + CRENDER_SMEM_MAX_GEOMS < a.n_geoms) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (!active) return;

    float r_hdr, g_hdr, b_hdr;
    if (best_hit == -1) {
        float h_mix = clamp(0.5f * (nz + 1.0f), 0.0f, 1.0f);
        float om = 1.0f - h_mix;
        r_hdr = fma(h_mix, dr[6], om * dr[9]);
        g_hdr = fma(h_mix, dr[7], om * dr[10]);
        b_hdr = fma(h_mix, dr[8], om * dr[11]);
    } else {
        float3s albedo;
        float roughness = 0.75f;
        float metallic  = 0.0f;
        int mat_mode = 0;
        if (best_hit < 0) {
            float mult = (best_hit == -3) ? dr[22] : 1.0f;
            albedo = {dr[19] * mult, dr[20] * mult, dr[21] * mult};
        } else if (keep_smem) {
            const threadgroup float* gd = s_geoms + static_cast<uint>(best_hit) * CRENDER_GEOM_STRIDE;
            albedo    = {gd[11] * tex_m, gd[12] * tex_m, gd[13] * tex_m};
            roughness = gd[14];
            metallic  = gd[15];
            mat_mode  = static_cast<int>(gd[17] + 0.5f);
        } else {
            const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
            albedo    = {gd[11] * tex_m, gd[12] * tex_m, gd[13] * tex_m};
            roughness = gd[14];
            metallic  = gd[15];
            mat_mode  = static_cast<int>(gd[17] + 0.5f);
        }
        if (mat_mode == 1)      roughness += (1.0f - tex_m) * 0.25f;
        else if (mat_mode == 2) roughness *= fma(0.35f, 1.0f - tex_m, 0.75f);
        else if (mat_mode == 3) roughness *= fma(0.30f, tex_m - 0.86f, 0.85f);
        else if (mat_mode == 4) roughness += (tex_m - 0.84f) * 0.15f;

        float rough = clamp(roughness, 0.04f, 1.0f);
        float metal = clamp(metallic, 0.0f, 1.0f);
        const bool use_ggx = (a.pbr_mode != 0u) || (mat_mode > 0);
        float diff_w;
        float spec_s = 0.0f;
        float f_sch  = 0.0f;
        if (!use_ggx) {
            diff_w = (1.0f - metal) * (vis * ndotl);
            if (ndotl > 0.0f) {
                float shin = max(2.0f, (2.0f / (rough * rough)) - 2.0f);
                float spec_norm = (shin + 8.0f) * 0.03978873577f;
                spec_s = vis * cr_pow_pos(ndoth, shin) * spec_norm * ndotl;
            }
        } else {
            float omv = clamp(1.0f - vdoth, 0.0f, 1.0f);
            float omv2 = omv * omv;
            f_sch = omv2 * omv2 * omv;
            diff_w = (1.0f - metal) * fma(-0.5f, f_sch, 1.0f) * (vis * ndotl);
            if (ndotl > 0.0f) {
                float alpha = rough * rough;
                float a2 = alpha * alpha;
                float d_den = fma(ndoth * ndoth, a2 - 1.0f, 1.0f);
                float D = a2 / (3.14159265f * d_den * d_den + 1e-7f);
                float rk = rough + 1.0f;
                float k = (rk * rk) * 0.125f;
                float omk = 1.0f - k;
                float v_sm = 0.25f / (fma(ndotl, omk, k) * fma(ndotv, omk, k) + 1e-6f);
                spec_s = vis * D * v_sm * ndotl;
            }
        }

        float hemi = clamp(0.5f * nz + 0.5f, 0.0f, 1.0f);
        float om_hemi = 1.0f - hemi;
        float ao = (a.pbr_mode != 0u && vis < 0.5f) ? 0.82f : 1.0f;
        float amb_s = max(dr[23], 0.0f) * ao;
        float f0_base = (1.0f - metal) * 0.04f;
        float om_f = 1.0f - f_sch;

        float amb_lx = fma(hemi, dr[6], om_hemi * dr[9]) * amb_s;
        float f_x = fma(om_f, fma(metal, albedo.x, f0_base), f_sch);
        r_hdr = max(fma(dr[3], fma(albedo.x, diff_w, f_x * spec_s), albedo.x * amb_lx), 0.0f);

        float amb_ly = fma(hemi, dr[7], om_hemi * dr[10]) * amb_s;
        float f_y = fma(om_f, fma(metal, albedo.y, f0_base), f_sch);
        g_hdr = max(fma(dr[4], fma(albedo.y, diff_w, f_y * spec_s), albedo.y * amb_ly), 0.0f);

        float amb_lz = fma(hemi, dr[8], om_hemi * dr[11]) * amb_s;
        float f_z = fma(om_f, fma(metal, albedo.z, f0_base), f_sch);
        b_hdr = max(fma(dr[5], fma(albedo.z, diff_w, f_z * spec_s), albedo.z * amb_lz), 0.0f);
    }

    if (a.rgb_f32 != nullptr) {
        const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
        a.rgb_f32[rgb_off + 0ul] = r_hdr;
        a.rgb_f32[rgb_off + 1ul] = g_hdr;
        a.rgb_f32[rgb_off + 2ul] = b_hdr;
    }

    if (a.post_mode > 0u) {
        cr_apply_post_fx(
            dr, a.frame_seed_ptr, idx, x, y, a.width, a.height, a.post_mode,
            r_hdr, g_hdr, b_hdr, best_t, a.rgb_u8, a.depth_f32);
    } else {
        a.depth_f32[idx] = best_t;
    }
}

// ----------------------------------------------------------------------------
// 7. chrono_render_seg_stats_init_u32 ("PPU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_seg_stats_init_u32 {
    device uint*  out_bbox_u32;
    device float* out_moments_f32;
    uint          total_slots;
};

kernel void chrono_render_seg_stats_init_u32(
    constant Args_chrono_render_seg_stats_init_u32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.total_slots) return;
    const ulong off = static_cast<ulong>(gid) * 6ul;
    a.out_bbox_u32[off + 0ul] = 0u;
    a.out_bbox_u32[off + 1ul] = 0xFFFFFFFFu;
    a.out_bbox_u32[off + 2ul] = 0xFFFFFFFFu;
    a.out_bbox_u32[off + 3ul] = 0u;
    a.out_bbox_u32[off + 4ul] = 0u;
    a.out_bbox_u32[off + 5ul] = 0x7F800000u;
    a.out_moments_f32[off + 0ul] = 0.0f;
    a.out_moments_f32[off + 1ul] = 0.0f;
    a.out_moments_f32[off + 2ul] = 0.0f;
    a.out_moments_f32[off + 3ul] = 0.0f;
    a.out_moments_f32[off + 4ul] = 0.0f;
    a.out_moments_f32[off + 5ul] = 0.0f;
}

// ----------------------------------------------------------------------------
// 8. chrono_render_seg_bboxes_3d_f32 ("PPPPPUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_seg_bboxes_3d_f32 {
    const device int*   seg_i32;
    const device float* depth_f32;
    const device float* cam_params;
    device uint*        out_bbox_u32;
    device float*       out_moments_f32;
    uint B_cams;
    uint width;
    uint height;
    uint max_seg_ids;
};

kernel void chrono_render_seg_bboxes_3d_f32(
    constant Args_chrono_render_seg_bboxes_3d_f32& a [[buffer(0)]],
    uint3 gpos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint bc = tgid.z;
    if (bc >= a.B_cams || a.max_seg_ids == 0u) return;

    const uint tid = lpos.y * 16u + lpos.x;
    const uint smem_ids = (a.max_seg_ids < CRENDER_SEG_SMEM_IDS) ? a.max_seg_ids : CRENDER_SEG_SMEM_IDS;

    threadgroup atomic_uint s_cnt[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_xmin[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_ymin[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_xmax[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_ymax[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_dmin[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_sx[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_sy[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_sd[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_wx[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_wy[CRENDER_SEG_SMEM_IDS];
    threadgroup atomic_uint s_wz[CRENDER_SEG_SMEM_IDS];

    if (tid < smem_ids) {
        atomic_store_explicit(&s_cnt[tid],  0u, memory_order_relaxed);
        atomic_store_explicit(&s_xmin[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&s_ymin[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&s_xmax[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_ymax[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_dmin[tid], 0x7F800000u, memory_order_relaxed);
        atomic_store_explicit(&s_sx[tid],   0u, memory_order_relaxed);
        atomic_store_explicit(&s_sy[tid],   0u, memory_order_relaxed);
        atomic_store_explicit(&s_sd[tid],   0u, memory_order_relaxed);
        atomic_store_explicit(&s_wx[tid],   0u, memory_order_relaxed);
        atomic_store_explicit(&s_wy[tid],   0u, memory_order_relaxed);
        atomic_store_explicit(&s_wz[tid],   0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x = gpos.x;
    const uint y = gpos.y;
    const bool in_bounds = (x < a.width) && (y < a.height);

    int key = -1;
    uint dep_u32 = 0x7F800000u;
    float dep_use = 0.0f;
    float wx = 0.0f, wy = 0.0f, wz = 0.0f;
    if (in_bounds) {
        const uint idx = (bc * a.height + y) * a.width + x;
        int sid = a.seg_i32[idx];
        if (sid >= 0 && static_cast<uint>(sid) < a.max_seg_ids) {
            key = sid;
            float dep = a.depth_f32[idx];
            if (isfinite(dep) && dep >= 0.0f) {
                float dp = (dep > 0.0f) ? dep : 0.0f;
                dep_use = dp;
                dep_u32 = as_type<uint>(dp);
                const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;
                float3s o, d;
                cr_pinhole_ray(cam, x, y, o, d);
                wx = fma(dp, d.x, o.x);
                wy = fma(dp, d.y, o.y);
                wz = fma(dp, d.z, o.z);
            }
        }
    }

    const int min_k = simd_min(key);
    const int max_k = simd_max(key);
    device atomic_uint* g_bbox = reinterpret_cast<device atomic_uint*>(a.out_bbox_u32);
    if (max_k >= 0) {
        const ulong base_slot = static_cast<ulong>(bc) * a.max_seg_ids;
        if (min_k == max_k) {
            const uint lane = tid & 31u;
            const uint w_xmin = simd_min(x);
            const uint w_ymin = simd_min(y);
            const uint w_xmax = simd_max(x);
            const uint w_ymax = simd_max(y);
            const uint w_dmin = simd_min(dep_u32);
            const float w_sx = simd_sum(static_cast<float>(x));
            const float w_sy = simd_sum(static_cast<float>(y));
            const float w_sd = simd_sum(dep_use);
            const float w_wx = simd_sum(wx);
            const float w_wy = simd_sum(wy);
            const float w_wz = simd_sum(wz);
            if (lane == 0u) {
                const uint u = static_cast<uint>(min_k);
                if (u < smem_ids) {
                    atomic_fetch_add_explicit(&s_cnt[u],  32u,    memory_order_relaxed);
                    atomic_fetch_min_explicit(&s_xmin[u], w_xmin, memory_order_relaxed);
                    atomic_fetch_min_explicit(&s_ymin[u], w_ymin, memory_order_relaxed);
                    atomic_fetch_max_explicit(&s_xmax[u], w_xmax, memory_order_relaxed);
                    atomic_fetch_max_explicit(&s_ymax[u], w_ymax, memory_order_relaxed);
                    atomic_fetch_min_explicit(&s_dmin[u], w_dmin, memory_order_relaxed);
                    cr_tg_atomic_add_f32(&s_sx[u], w_sx);
                    cr_tg_atomic_add_f32(&s_sy[u], w_sy);
                    cr_tg_atomic_add_f32(&s_sd[u], w_sd);
                    cr_tg_atomic_add_f32(&s_wx[u], w_wx);
                    cr_tg_atomic_add_f32(&s_wy[u], w_wy);
                    cr_tg_atomic_add_f32(&s_wz[u], w_wz);
                } else {
                    const ulong goff = (base_slot + u) * 6ul;
                    atomic_fetch_add_explicit(&g_bbox[goff + 0ul], 32u,    memory_order_relaxed);
                    atomic_fetch_min_explicit(&g_bbox[goff + 1ul], w_xmin, memory_order_relaxed);
                    atomic_fetch_min_explicit(&g_bbox[goff + 2ul], w_ymin, memory_order_relaxed);
                    atomic_fetch_max_explicit(&g_bbox[goff + 3ul], w_xmax, memory_order_relaxed);
                    atomic_fetch_max_explicit(&g_bbox[goff + 4ul], w_ymax, memory_order_relaxed);
                    atomic_fetch_min_explicit(&g_bbox[goff + 5ul], w_dmin, memory_order_relaxed);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 0ul], w_sx);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 1ul], w_sy);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 2ul], w_sd);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 3ul], w_wx);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 4ul], w_wy);
                    hs_atomic_add_f32(&a.out_moments_f32[goff + 5ul], w_wz);
                }
            }
        } else if (key >= 0) {
            const uint u = static_cast<uint>(key);
            if (u < smem_ids) {
                atomic_fetch_add_explicit(&s_cnt[u],  1u,      memory_order_relaxed);
                atomic_fetch_min_explicit(&s_xmin[u], x,       memory_order_relaxed);
                atomic_fetch_min_explicit(&s_ymin[u], y,       memory_order_relaxed);
                atomic_fetch_max_explicit(&s_xmax[u], x,       memory_order_relaxed);
                atomic_fetch_max_explicit(&s_ymax[u], y,       memory_order_relaxed);
                atomic_fetch_min_explicit(&s_dmin[u], dep_u32, memory_order_relaxed);
                cr_tg_atomic_add_f32(&s_sx[u], static_cast<float>(x));
                cr_tg_atomic_add_f32(&s_sy[u], static_cast<float>(y));
                cr_tg_atomic_add_f32(&s_sd[u], dep_use);
                cr_tg_atomic_add_f32(&s_wx[u], wx);
                cr_tg_atomic_add_f32(&s_wy[u], wy);
                cr_tg_atomic_add_f32(&s_wz[u], wz);
            } else {
                const ulong goff = (base_slot + u) * 6ul;
                atomic_fetch_add_explicit(&g_bbox[goff + 0ul], 1u,      memory_order_relaxed);
                atomic_fetch_min_explicit(&g_bbox[goff + 1ul], x,       memory_order_relaxed);
                atomic_fetch_min_explicit(&g_bbox[goff + 2ul], y,       memory_order_relaxed);
                atomic_fetch_max_explicit(&g_bbox[goff + 3ul], x,       memory_order_relaxed);
                atomic_fetch_max_explicit(&g_bbox[goff + 4ul], y,       memory_order_relaxed);
                atomic_fetch_min_explicit(&g_bbox[goff + 5ul], dep_u32, memory_order_relaxed);
                hs_atomic_add_f32(&a.out_moments_f32[goff + 0ul], static_cast<float>(x));
                hs_atomic_add_f32(&a.out_moments_f32[goff + 1ul], static_cast<float>(y));
                hs_atomic_add_f32(&a.out_moments_f32[goff + 2ul], dep_use);
                hs_atomic_add_f32(&a.out_moments_f32[goff + 3ul], wx);
                hs_atomic_add_f32(&a.out_moments_f32[goff + 4ul], wy);
                hs_atomic_add_f32(&a.out_moments_f32[goff + 5ul], wz);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < smem_ids) {
        const uint cnt = atomic_load_explicit(&s_cnt[tid], memory_order_relaxed);
        if (cnt > 0u) {
            const ulong goff = (static_cast<ulong>(bc) * a.max_seg_ids + tid) * 6ul;
            atomic_fetch_add_explicit(&g_bbox[goff + 0ul], cnt, memory_order_relaxed);
            atomic_fetch_min_explicit(&g_bbox[goff + 1ul], atomic_load_explicit(&s_xmin[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_min_explicit(&g_bbox[goff + 2ul], atomic_load_explicit(&s_ymin[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_max_explicit(&g_bbox[goff + 3ul], atomic_load_explicit(&s_xmax[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_max_explicit(&g_bbox[goff + 4ul], atomic_load_explicit(&s_ymax[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_min_explicit(&g_bbox[goff + 5ul], atomic_load_explicit(&s_dmin[tid], memory_order_relaxed), memory_order_relaxed);
            hs_atomic_add_f32(&a.out_moments_f32[goff + 0ul], as_type<float>(atomic_load_explicit(&s_sx[tid], memory_order_relaxed)));
            hs_atomic_add_f32(&a.out_moments_f32[goff + 1ul], as_type<float>(atomic_load_explicit(&s_sy[tid], memory_order_relaxed)));
            hs_atomic_add_f32(&a.out_moments_f32[goff + 2ul], as_type<float>(atomic_load_explicit(&s_sd[tid], memory_order_relaxed)));
            hs_atomic_add_f32(&a.out_moments_f32[goff + 3ul], as_type<float>(atomic_load_explicit(&s_wx[tid], memory_order_relaxed)));
            hs_atomic_add_f32(&a.out_moments_f32[goff + 4ul], as_type<float>(atomic_load_explicit(&s_wy[tid], memory_order_relaxed)));
            hs_atomic_add_f32(&a.out_moments_f32[goff + 5ul], as_type<float>(atomic_load_explicit(&s_wz[tid], memory_order_relaxed)));
        }
    }
}
