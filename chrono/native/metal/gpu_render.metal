// metal/gpu_render.metal — Apple Silicon Metal 3.1+ Exact Mirror of Chrono V4.1 Render2Sim2Real Kernels
// License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
//
// Zero C++ lambdas, zero unsupported floating-point types, pure LF, exact ABI lockstep with
// `gpu_render.gpu` & `metal_backend.mm`:
//   0. `chrono_render_mesh_aabb_f32` ("PPUU")
//   1. `chrono_render_rigid_f32`     ("PPPPPPUUUUUU")
//   2. `chrono_render_mesh_f32`      ("PPPPPPPPPUUUUUU")
//   3. `chrono_render_post_f32`      ("PPPPPUUUUU")

#pragma once

#include "chrono_metal_common.h"

#define CRENDER_CAM_STRIDE      16u
#define CRENDER_DR_STRIDE       24u
#define CRENDER_GEOM_STRIDE     20u
#define CRENDER_SMEM_MAX_GEOMS  64u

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
    const bool has_geoms = (a.n_geoms > 0u) && (a.geom_data != nullptr);
    const device float* geom_b = has_geoms
        ? (a.geom_data + static_cast<ulong>(b) * a.n_geoms * CRENDER_GEOM_STRIDE)
        : nullptr;

    threadgroup float s_geoms[CRENDER_SMEM_MAX_GEOMS * CRENDER_GEOM_STRIDE];
    const bool use_smem = has_geoms && (a.n_geoms <= CRENDER_SMEM_MAX_GEOMS);
    if (use_smem) {
        const uint tid = lpos.y * 16u + lpos.x;
        const uint total_f = a.n_geoms * CRENDER_GEOM_STRIDE;
        for (uint i = tid; i < total_f; i += 128u) {
            s_geoms[i] = geom_b[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint x = gpos.x;
    const uint y = gpos.y;
    if (x >= a.width || y >= a.height) return;

    const uint idx = (bc * a.height + y) * a.width + x;
    const device float* cam = a.cam_params + static_cast<ulong>(bc) * CRENDER_CAM_STRIDE;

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

    if (use_smem) {
        for (uint g = 0u; g < a.n_geoms; ++g) {
            const threadgroup float* gd = s_geoms + g * CRENDER_GEOM_STRIDE;
            float th = cr_test_geom_tg(gd, o, d, 1e-4f, best_t);
            if (th < best_t) {
                best_t = th;
                best_hit = static_cast<int>(g);
            }
        }
    } else if (has_geoms) {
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
    float tex_m = 1.0f;

    if (best_hit == -2) {
        n_w = {0.0f, 0.0f, (d.z <= 0.0f) ? 1.0f : -1.0f};
        a.seg_i32[idx] = 0;
        float cscale = a.dr_params[static_cast<ulong>(b) * CRENDER_DR_STRIDE + 18ul];
        int ix = static_cast<int>(floor(p_hit.x * cscale));
        int iy = static_cast<int>(floor(p_hit.y * cscale));
        if (((ix + iy) & 1) != 0) best_hit = -3;
    } else if (use_smem) {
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

    float3s sun_dir;
    {
        const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
        sun_dir = cr_norm({dr[0], dr[1], dr[2]}, {0.0f, 0.0f, 1.0f});
    }
    const float ndotl = max(0.0f, v3_dot(n_w, sun_dir));
    const float ndotv = max(0.0f, -v3_dot(n_w, d));
    float ndoth = 0.0f;
    float vdoth = 0.0f;
    if (ndotl > 0.0f) {
        float3s h = cr_norm({sun_dir.x - d.x, sun_dir.y - d.y, sun_dir.z - d.z}, n_w);
        ndoth = max(0.0f, v3_dot(n_w, h));
        vdoth = max(0.0f, -v3_dot(d, h));
    }
    const float nz = n_w.z;

    float vis = 1.0f;
    if (has_geoms && ndotl > 0.0f) {
        float3s o_sh = v3_add(p_hit, v3_mul(n_w, 2e-3f));
        const int skip_g = (best_hit >= 0) ? best_hit : -1;
        if (use_smem) {
            for (uint g = 0u; g < a.n_geoms; ++g) {
                if (static_cast<int>(g) == skip_g) continue;
                const threadgroup float* gd = s_geoms + g * CRENDER_GEOM_STRIDE;
                if (cr_test_geom_tg(gd, o_sh, sun_dir, 1e-3f, 1e19f) < 1e18f) {
                    vis = 0.25f;
                    break;
                }
            }
        } else {
            for (uint g = 0u; g < a.n_geoms; ++g) {
                if (static_cast<int>(g) == skip_g) continue;
                const device float* gd = geom_b + static_cast<ulong>(g) * CRENDER_GEOM_STRIDE;
                if (cr_test_geom(gd, o_sh, sun_dir, 1e-3f, 1e19f) < 1e18f) {
                    vis = 0.25f;
                    break;
                }
            }
        }
    }

    const device float* dr = a.dr_params + static_cast<ulong>(b) * CRENDER_DR_STRIDE;
    float3s albedo;
    float roughness = 0.75f;
    float metallic  = 0.0f;
    int mat_mode = 0;
    if (best_hit < 0) {
        float mult = (best_hit == -3) ? dr[22] : 1.0f;
        albedo = {dr[19] * mult, dr[20] * mult, dr[21] * mult};
    } else if (use_smem) {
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

    float exposure = max(dr[12], 0.0f);
    if (a.post_mode >= 2u) {
        float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(a.width) - 0.5f;
        float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(a.height) - 0.5f;
        float vig = clamp(1.0f - 0.35f * fma(nx, nx, ny * ny), 0.78f, 1.0f);
        exposure *= vig;
    }

    const ulong rgb_off = static_cast<ulong>(idx) * 3ul;
    float r  = max(a.rgb_f32[rgb_off + 0ul] * exposure, 0.0f);
    float g  = max(a.rgb_f32[rgb_off + 1ul] * exposure, 0.0f);
    float bl = max(a.rgb_f32[rgb_off + 2ul] * exposure, 0.0f);
    float d  = a.depth_f32[idx];

    if (a.post_mode >= 2u) {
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
        const uint frame_seed = (a.frame_seed_ptr != nullptr) ? a.frame_seed_ptr[0] : 0u;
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

    a.rgb_u8[rgb_off + 0ul] = static_cast<uchar>(clamp(r,  0.0f, 1.0f) * 255.0f + 0.5f);
    a.rgb_u8[rgb_off + 1ul] = static_cast<uchar>(clamp(g,  0.0f, 1.0f) * 255.0f + 0.5f);
    a.rgb_u8[rgb_off + 2ul] = static_cast<uchar>(clamp(bl, 0.0f, 1.0f) * 255.0f + 0.5f);
    a.depth_f32[idx] = clamp(d, dr[15], dr[16]);
}
