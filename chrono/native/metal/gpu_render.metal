// metal/gpu_render.metal — Apple Silicon Metal 3.1+ Exact Mirror of Chrono V4 Render2Sim2Real Kernels
// License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
//
// Zero C++ lambdas, zero unsupported floating-point types, pure LF, exact ABI lockstep with
// `gpu_render.gpu` & `metal_backend.mm`:
//   1. `chrono_render_rigid_f32` ("PPPPPPUUUUU")
//   2. `chrono_render_mesh_f32`  ("PPPPPPPPUUUUUU")
//   3. `chrono_render_post_f32`  ("PPPPUUUUU")

#pragma once

#include "chrono_metal_common.h"

#define CRENDER_CAM_STRIDE  16u
#define CRENDER_DR_STRIDE   24u
#define CRENDER_GEOM_STRIDE 20u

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

inline float cr_test_geom(
    const device float* gd,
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

// ----------------------------------------------------------------------------
// 1. chrono_render_rigid_f32 ("PPPPPPUUUUU")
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
};

kernel void chrono_render_rigid_f32(
    constant Args_chrono_render_rigid_f32& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    const uint img_px = a.width * a.height;
    const uint env_px = a.n_cams * img_px;
    const uint total_px = a.B * env_px;
    if (idx >= total_px) return;

    const uint b = idx / env_px;
    const uint rem0 = idx - b * env_px;
    const uint c = rem0 / img_px;
    const uint rem1 = rem0 - c * img_px;
    const uint y = rem1 / a.width;
    const uint x = rem1 - y * a.width;

    const device float* cam = a.cam_params + (static_cast<ulong>(b) * a.n_cams + c) * CRENDER_CAM_STRIDE;

    float3s o, d;
    cr_pinhole_ray(cam, x, y, o, d);

    float best_t = a.dr_params[static_cast<ulong>(b) * CRENDER_DR_STRIDE + 16ul];
    int best_hit = -1;

    {
        float floor_z = a.dr_params[static_cast<ulong>(b) * CRENDER_DR_STRIDE + 17ul];
        if (floor_z > -1e5f && fabs(d.z) > 1e-7f) {
            float t_fl = (floor_z - o.z) / d.z;
            if (t_fl > 1e-4f && t_fl < best_t) {
                best_t = t_fl;
                best_hit = -2;
            }
        }
    }

    const bool has_geoms = (a.n_geoms > 0u) && (a.geom_data != nullptr);
    const device float* geom_b = has_geoms
        ? (a.geom_data + static_cast<ulong>(b) * a.n_geoms * CRENDER_GEOM_STRIDE)
        : nullptr;

    if (has_geoms) {
        for (uint g = 0u; g < a.n_geoms; ++g) {
            const device float* gd = geom_b + static_cast<ulong>(g) * CRENDER_GEOM_STRIDE;
            float th = cr_test_geom(gd, o, d, 1e-4f, best_t);
            if (th < best_t) {
                best_t = th;
                best_hit = static_cast<int>(g);
            }
        }
    }

    if (best_hit == -1) {
        const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
        float h_mix = clamp(0.5f * (d.z + 1.0f), 0.0f, 1.0f);
        float om = 1.0f - h_mix;
        const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
        a.rgb_f32[rgb_off + 0ul] = fma(h_mix, dr[6], om * dr[9]);
        a.rgb_f32[rgb_off + 1ul] = fma(h_mix, dr[7], om * dr[10]);
        a.rgb_f32[rgb_off + 2ul] = fma(h_mix, dr[8], om * dr[11]);
        a.depth_f32[idx] = best_t;
        a.seg_i32[idx]   = -1;
        return;
    }

    a.depth_f32[idx] = best_t;
    float3s p_hit = v3_add(o, v3_mul(d, best_t));
    float3s n_w;

    if (best_hit == -2) {
        n_w = {0.0f, 0.0f, (d.z <= 0.0f) ? 1.0f : -1.0f};
        a.seg_i32[idx] = 0;
        float cscale = a.dr_params[static_cast<ulong>(b) * CRENDER_DR_STRIDE + 18ul];
        int ix = static_cast<int>(floor(p_hit.x * cscale));
        int iy = static_cast<int>(floor(p_hit.y * cscale));
        if (((ix + iy) & 1) != 0) best_hit = -3;
    } else {
        const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
        int kind = static_cast<int>(gd[0] + 0.5f);
        float4s q = q_norm({gd[4], gd[5], gd[6], gd[7]});
        float3s p_l = q_rot_inv(q, {p_hit.x - gd[1], p_hit.y - gd[2], p_hit.z - gd[3]});
        float3s sz  = {gd[8], gd[9], gd[10]};
        n_w = q_rot(q, cr_geom_local_normal(kind, p_l, sz));
        if (v3_dot(n_w, d) > 0.0f) n_w = {-n_w.x, -n_w.y, -n_w.z};
        a.seg_i32[idx] = static_cast<int>(floor(gd[16] + 0.5f));
    }

    float3s sun_dir;
    {
        const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
        sun_dir = cr_norm({dr[0], dr[1], dr[2]}, {0.0f, 0.0f, 1.0f});
    }
    const float ndotl = max(0.0f, v3_dot(n_w, sun_dir));
    float ndoth = 0.0f;
    if (ndotl > 0.0f) {
        float3s h = cr_norm({sun_dir.x - d.x, sun_dir.y - d.y, sun_dir.z - d.z}, n_w);
        ndoth = max(0.0f, v3_dot(n_w, h));
    }
    const float nz = n_w.z;

    float vis = 1.0f;
    if (has_geoms && ndotl > 0.0f) {
        float3s o_sh = v3_add(p_hit, v3_mul(n_w, 2e-3f));
        const int skip_g = (best_hit >= 0) ? best_hit : -1;
        for (uint g = 0u; g < a.n_geoms; ++g) {
            if (static_cast<int>(g) == skip_g) continue;
            const device float* gd = geom_b + static_cast<ulong>(g) * CRENDER_GEOM_STRIDE;
            if (cr_test_geom(gd, o_sh, sun_dir, 1e-3f, 1e19f) < 1e18f) {
                vis = 0.25f;
                break;
            }
        }
    }

    const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
    float3s albedo;
    float roughness = 0.75f;
    float metallic  = 0.0f;
    if (best_hit < 0) {
        float mult = (best_hit == -3) ? dr[22] : 1.0f;
        albedo = {dr[19] * mult, dr[20] * mult, dr[21] * mult};
    } else {
        const device float* gd = geom_b + static_cast<ulong>(best_hit) * CRENDER_GEOM_STRIDE;
        albedo    = {gd[11], gd[12], gd[13]};
        roughness = gd[14];
        metallic  = gd[15];
    }

    float rough = clamp(roughness, 0.04f, 1.0f);
    float metal = clamp(metallic, 0.0f, 1.0f);
    float diff_w = (1.0f - metal) * (vis * ndotl);
    float spec_s = 0.0f;
    if (ndotl > 0.0f) {
        float shin = max(2.0f, (2.0f / (rough * rough)) - 2.0f);
        float spec_norm = (shin + 8.0f) * 0.03978873577f;
        spec_s = vis * cr_pow_pos(ndoth, shin) * spec_norm * ndotl;
    }
    float hemi = clamp(0.5f * nz + 0.5f, 0.0f, 1.0f);
    float om_hemi = 1.0f - hemi;
    float amb_s = max(dr[23], 0.0f);
    float f0_base = (1.0f - metal) * 0.04f;

    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
    float amb_lx = fma(hemi, dr[6], om_hemi * dr[9]) * amb_s;
    a.rgb_f32[rgb_off + 0ul] = max(fma(dr[3], fma(albedo.x, diff_w, fma(metal, albedo.x, f0_base) * spec_s), albedo.x * amb_lx), 0.0f);
    float amb_ly = fma(hemi, dr[7], om_hemi * dr[10]) * amb_s;
    a.rgb_f32[rgb_off + 1ul] = max(fma(dr[4], fma(albedo.y, diff_w, fma(metal, albedo.y, f0_base) * spec_s), albedo.y * amb_ly), 0.0f);
    float amb_lz = fma(hemi, dr[8], om_hemi * dr[11]) * amb_s;
    a.rgb_f32[rgb_off + 2ul] = max(fma(dr[5], fma(albedo.z, diff_w, fma(metal, albedo.z, f0_base) * spec_s), albedo.z * amb_lz), 0.0f);
}

// ----------------------------------------------------------------------------
// 2. chrono_render_mesh_f32 ("PPPPPPPPUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_mesh_f32 {
    const device float* cam_params;
    const device float* dr_params;
    const device float* verts;
    const device int* tris;
    const device float* mesh_mat;
    device float* rgb_f32;
    device float* depth_f32;
    device int* seg_i32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint n_verts;
    uint n_tris;
};

kernel void chrono_render_mesh_f32(
    constant Args_chrono_render_mesh_f32& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]])
{
    if (a.n_verts == 0u || a.n_tris == 0u) return;

    const uint img_px = a.width * a.height;
    const uint env_px = a.n_cams * img_px;
    const uint total_px = a.B * env_px;
    const uint blk_start = tgid * tg_sz;

    threadgroup float s_min_x[128];
    threadgroup float s_min_y[128];
    threadgroup float s_min_z[128];
    threadgroup float s_max_x[128];
    threadgroup float s_max_y[128];
    threadgroup float s_max_z[128];

    const uint blk_end = (blk_start + tg_sz - 1u < total_px) ? (blk_start + tg_sz - 1u) : (total_px - 1u);
    const uint b_start = (blk_start < total_px) ? (blk_start / env_px) : 0u;
    const uint b_end   = (blk_start < total_px) ? (blk_end / env_px) : 1u;
    const bool use_aabb = (blk_start < total_px) && (b_start == b_end) && (tg_sz == 128u);

    if (use_aabb) {
        const device float* vb = a.verts + static_cast<ulong>(b_start) * a.n_verts * 3ul;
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
    }

    if (idx >= total_px) return;

    const uint b = idx / env_px;
    const uint rem0 = idx - b * env_px;
    const uint c = rem0 / img_px;
    const uint rem1 = rem0 - c * img_px;
    const uint y = rem1 / a.width;
    const uint x = rem1 - y * a.width;

    const device float* cam = a.cam_params + (static_cast<ulong>(b) * a.n_cams + c) * CRENDER_CAM_STRIDE;
    float3s o, d;
    cr_pinhole_ray(cam, x, y, o, d);

    float best_t = a.depth_f32[idx];

    if (use_aabb) {
        float3s bc = {
            0.5f * (s_min_x[0] + s_max_x[0]),
            0.5f * (s_min_y[0] + s_max_y[0]),
            0.5f * (s_min_z[0] + s_max_z[0])
        };
        float3s bh = {
            0.5f * (s_max_x[0] - s_min_x[0]) + 1e-3f,
            0.5f * (s_max_y[0] - s_min_y[0]) + 1e-3f,
            0.5f * (s_max_z[0] - s_min_z[0]) + 1e-3f
        };
        float t_bb = cr_geom_intersect_t(1, v3_sub(o, bc), d, bh, 1e-4f, best_t);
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
// 3. chrono_render_post_f32 ("PPPPUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_render_post_f32 {
    const device float* dr_params;
    const device float* rgb_f32;
    device uchar* rgb_u8;
    device float* depth_f32;
    uint B;
    uint n_cams;
    uint width;
    uint height;
    uint frame_seed;
};

kernel void chrono_render_post_f32(
    constant Args_chrono_render_post_f32& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    const uint env_px = a.n_cams * a.width * a.height;
    const uint total_px = a.B * env_px;
    if (idx >= total_px) return;

    const uint b = idx / env_px;
    const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;

    const float exposure        = max(dr[12], 0.0f);
    const float rgb_noise_std   = max(dr[13], 0.0f);
    const float depth_noise_std = max(dr[14], 0.0f);
    const float depth_min       = dr[15];
    const float depth_max       = dr[16];

    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
    float r  = max(a.rgb_f32[rgb_off + 0ul] * exposure, 0.0f);
    float g  = max(a.rgb_f32[rgb_off + 1ul] * exposure, 0.0f);
    float bl = max(a.rgb_f32[rgb_off + 2ul] * exposure, 0.0f);
    float d  = a.depth_f32[idx];

    r  = r  / (1.0f + r);
    g  = g  / (1.0f + g);
    bl = bl / (1.0f + bl);

    const float kInvGamma = 0.4545454545f;
    r  = cr_pow_pos(r,  kInvGamma);
    g  = cr_pow_pos(g,  kInvGamma);
    bl = cr_pow_pos(bl, kInvGamma);

    if (rgb_noise_std > 0.0f || depth_noise_std > 0.0f) {
        const uint base = cr_hash_u32(idx ^ cr_hash_u32(a.frame_seed + 0x9e3779b9u));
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

    a.rgb_u8[rgb_off + 0ul] = static_cast<uchar>(clamp(r,  0.0f, 1.0f) * 255.0f + 0.5f);
    a.rgb_u8[rgb_off + 1ul] = static_cast<uchar>(clamp(g,  0.0f, 1.0f) * 255.0f + 0.5f);
    a.rgb_u8[rgb_off + 2ul] = static_cast<uchar>(clamp(bl, 0.0f, 1.0f) * 255.0f + 0.5f);
    a.depth_f32[idx] = clamp(d, depth_min, depth_max);
}
