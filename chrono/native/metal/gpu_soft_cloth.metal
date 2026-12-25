// metal/gpu_soft_cloth.metal — Apple Silicon Metal 3.1+ Exact Mirror of Chrono V3 Soft-Body & Cloth Kernels
//
// Zero C++ lambdas, zero `double`, pure LF, exact ABI lockstep with `gpu_soft_cloth.gpu` & `metal_backend.mm`:
//   1. `chrono_soft_predict_f32`
//   2. `chrono_soft_snh_color_f32`
//   3. `chrono_soft_contact_f32`
//   4. `chrono_soft_update_vel_f32`
//   5. `chrono_cloth_aero_f32`
//   6. `chrono_cloth_predict_f32`
//   7. `chrono_cloth_stretch_color_f32`
//   8. `chrono_cloth_bend_color_f32`
//   9. `chrono_cloth_self_contact_f32`

#pragma once

#include "chrono_metal_common.h"

#define CSOFT_RB_STRIDE 24u

inline float3s csoft_ld3(const device float* p, ulong idx) {
    ulong o = idx * 3ul;
    return {p[o + 0ul], p[o + 1ul], p[o + 2ul]};
}

inline void csoft_st3(device float* p, ulong idx, float3s v) {
    ulong o = idx * 3ul;
    p[o + 0ul] = v.x;
    p[o + 1ul] = v.y;
    p[o + 2ul] = v.z;
}

inline float3s csoft_inv_i_world_mul(float4s q, float3s inv_diag, float3s v) {
    float3s vl = q_rot_inv(q, v);
    float3s wl = {inv_diag.x * vl.x, inv_diag.y * vl.y, inv_diag.z * vl.z};
    return q_rot(q, wl);
}

inline float4s csoft_qintegrate(float4s q, float3s w, float dt) {
    float dq0 = 0.5f * (-w.x * q.x - w.y * q.y - w.z * q.z);
    float dq1 = 0.5f * ( w.x * q.w + w.z * q.y - w.y * q.z);
    float dq2 = 0.5f * ( w.y * q.w - w.z * q.x + w.x * q.z);
    float dq3 = 0.5f * ( w.z * q.w + w.y * q.x - w.x * q.y);
    float4s qn = {q.w + dt * dq0, q.x + dt * dq1, q.y + dt * dq2, q.z + dt * dq3};
    return q_norm(qn);
}

inline float csoft_stribeck_mu(float mu_k, float mu_s, float v_s, float v_slip) {
    float r = v_slip / max(v_s, 1e-6f);
    return mu_k + (mu_s - mu_k) / (1.0f + r * r);
}

inline void csoft_sdf_primitive(
    int kind,
    float3s center,
    float4s q,
    float3s sz,
    float3s p_world,
    thread float& phi_out,
    thread float3s& n_world_out)
{
    float3s p_loc = q_rot_inv(q, v3_sub(p_world, center));
    float3s n_loc = {0.0f, 0.0f, 1.0f};
    if (kind == 0) {
        float d = sqrt(v3_dot(p_loc, p_loc));
        if (d > 1e-12f) {
            float inv_d = 1.0f / d;
            n_loc = {p_loc.x * inv_d, p_loc.y * inv_d, p_loc.z * inv_d};
        }
        phi_out = d - sz.x;
    } else if (kind == 1) {
        float qx = fabs(p_loc.x) - sz.x;
        float qy = fabs(p_loc.y) - sz.y;
        float qz = fabs(p_loc.z) - sz.z;
        float ox = max(qx, 0.0f);
        float oy = max(qy, 0.0f);
        float oz = max(qz, 0.0f);
        float out_n = sqrt(ox * ox + oy * oy + oz * oz);
        if (out_n > 1e-12f) {
            float inv_o = 1.0f / out_n;
            float sx = (p_loc.x > 0.0f) ? 1.0f : ((p_loc.x < 0.0f) ? -1.0f : 0.0f);
            float sy = (p_loc.y > 0.0f) ? 1.0f : ((p_loc.y < 0.0f) ? -1.0f : 0.0f);
            float szg = (p_loc.z > 0.0f) ? 1.0f : ((p_loc.z < 0.0f) ? -1.0f : 0.0f);
            n_loc = {sx * ox * inv_o, sy * oy * inv_o, szg * oz * inv_o};
            phi_out = out_n;
        } else {
            if (qx >= qy && qx >= qz) {
                phi_out = qx;
                n_loc = {(p_loc.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f};
            } else if (qy >= qz) {
                phi_out = qy;
                n_loc = {0.0f, (p_loc.y >= 0.0f) ? 1.0f : -1.0f, 0.0f};
            } else {
                phi_out = qz;
                n_loc = {0.0f, 0.0f, (p_loc.z >= 0.0f) ? 1.0f : -1.0f};
            }
        }
    } else {
        float zc = clamp(p_loc.z, -sz.y, sz.y);
        float3s diff = {p_loc.x, p_loc.y, p_loc.z - zc};
        float d = sqrt(v3_dot(diff, diff));
        if (d > 1e-12f) {
            float inv_d = 1.0f / d;
            n_loc = {diff.x * inv_d, diff.y * inv_d, diff.z * inv_d};
        } else {
            n_loc = {1.0f, 0.0f, 0.0f};
        }
        phi_out = d - sz.x;
    }
    n_world_out = q_rot(q, n_loc);
}

// ----------------------------------------------------------------------------
// 1. chrono_soft_predict_f32 ("PPPPPPPPPPUUUUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_soft_predict_f32 {
    device float* pos;
    device float* x_prev;
    device float* vel;
    const device float* inv_mass;
    device float* lam_d;
    device float* lam_h;
    device float* rb_data;
    device float* rb_pos_prev;
    device float* rb_pos_pred;
    device float* rb_imp_sub;
    uint B;
    uint V;
    uint T;
    uint R;
    float dt_sub;
    float gx;
    float gy;
    float gz;
    float floor_z;
    float ipc_k;
    float ipc_d_hat;
    uint flags;
};

kernel void chrono_soft_predict_f32(
    constant Args_chrono_soft_predict_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;

    const float w = a.inv_mass[v];
    float3s p = csoft_ld3(a.pos, static_cast<ulong>(gid));
    csoft_st3(a.x_prev, static_cast<ulong>(gid), p);

    if (w > 0.0f) {
        float3s vl = csoft_ld3(a.vel, static_cast<ulong>(gid));
        vl.x += a.dt_sub * a.gx;
        vl.y += a.dt_sub * a.gy;
        vl.z += a.dt_sub * a.gz;
        p.x += a.dt_sub * vl.x;
        p.y += a.dt_sub * vl.y;
        p.z += a.dt_sub * vl.z;

        if ((a.flags & 1u) != 0u && a.ipc_k > 0.0f && a.ipc_d_hat > 0.0f) {
            float d = p.z - a.floor_z;
            if (d > 1e-6f && d < a.ipc_d_hat) {
                float f_bar = a.ipc_k * (a.ipc_d_hat * a.ipc_d_hat - d * d) / (d * d);
                float push = min(0.5f * (a.ipc_d_hat - d), w * f_bar * a.dt_sub * a.dt_sub);
                p.z += push;
            }
        }
        csoft_st3(a.vel, static_cast<ulong>(gid), vl);
        csoft_st3(a.pos, static_cast<ulong>(gid), p);
    }

    const ulong t_base = static_cast<ulong>(b) * a.T;
    for (uint t = v; t < a.T; t += a.V) {
        a.lam_d[t_base + t] = 0.0f;
        a.lam_h[t_base + t] = 0.0f;
    }

    const bool upd_rb = (a.flags & 2u) != 0u;
    for (uint r = v; r < a.R; r += a.V) {
        const ulong rb_idx = static_cast<ulong>(b) * a.R + r;
        device float* rd = a.rb_data + rb_idx * CSOFT_RB_STRIDE;
        float3s rpos = {rd[1], rd[2], rd[3]};
        csoft_st3(a.rb_pos_prev, rb_idx, rpos);
        float w_rb = rd[17];
        if (upd_rb && w_rb > 0.0f) {
            float rvx = rd[11] + a.dt_sub * a.gx;
            float rvy = rd[12] + a.dt_sub * a.gy;
            float rvz = rd[13] + a.dt_sub * a.gz;
            rd[11] = rvx; rd[12] = rvy; rd[13] = rvz;
            rpos.x += a.dt_sub * rvx;
            rpos.y += a.dt_sub * rvy;
            rpos.z += a.dt_sub * rvz;
        }
        csoft_st3(a.rb_pos_pred, rb_idx, rpos);
        device float* imp = a.rb_imp_sub + rb_idx * 6ul;
        for (uint k = 0u; k < 6u; ++k) imp[k] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 2. chrono_soft_snh_color_f32 ("PPPPPPPPPUUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_soft_snh_color_f32 {
    device float* pos;
    const device float* x_prev;
    const device float* inv_mass;
    const device int* tets;
    const device float* dm_inv;
    const device float* rest_vol;
    const device int* color_tet_ids;
    device float* lam_d;
    device float* lam_h;
    uint B;
    uint V;
    uint T;
    uint color_off;
    uint color_cnt;
    float dt_sub;
    float mu;
    float lam;
    float alpha_snh;
    float beta;
};

kernel void chrono_soft_snh_color_f32(
    constant Args_chrono_soft_snh_color_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.color_cnt;
    if (gid >= total) return;

    const uint b = gid / a.color_cnt;
    const uint k = gid - b * a.color_cnt;
    const uint ti = static_cast<uint>(a.color_tet_ids[a.color_off + k]);

    const int i0 = a.tets[ti * 4u + 0u];
    const int i1 = a.tets[ti * 4u + 1u];
    const int i2 = a.tets[ti * 4u + 2u];
    const int i3 = a.tets[ti * 4u + 3u];

    const float w0 = a.inv_mass[i0];
    const float w1 = a.inv_mass[i1];
    const float w2 = a.inv_mass[i2];
    const float w3 = a.inv_mass[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    const ulong v_base = static_cast<ulong>(b) * a.V;
    const float3s p0 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i0));
    const float3s p1 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i1));
    const float3s p2 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i2));
    const float3s p3 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i3));

    const float3s e1 = v3_sub(p1, p0);
    const float3s e2 = v3_sub(p2, p0);
    const float3s e3 = v3_sub(p3, p0);

    const device float* d = a.dm_inv + static_cast<ulong>(ti) * 9ul;
    const float d00 = d[0], d01 = d[1], d02 = d[2];
    const float d10 = d[3], d11 = d[4], d12 = d[5];
    const float d20 = d[6], d21 = d[7], d22 = d[8];

    const float3s f0 = {
        fma(e1.x, d00, fma(e2.x, d10, e3.x * d20)),
        fma(e1.y, d00, fma(e2.y, d10, e3.y * d20)),
        fma(e1.z, d00, fma(e2.z, d10, e3.z * d20))
    };
    const float3s f1 = {
        fma(e1.x, d01, fma(e2.x, d11, e3.x * d21)),
        fma(e1.y, d01, fma(e2.y, d11, e3.y * d21)),
        fma(e1.z, d01, fma(e2.z, d11, e3.z * d21))
    };
    const float3s f2 = {
        fma(e1.x, d02, fma(e2.x, d12, e3.x * d22)),
        fma(e1.y, d02, fma(e2.y, d12, e3.y * d22)),
        fma(e1.z, d02, fma(e2.z, d12, e3.z * d22))
    };

    const float ic = v3_dot(f0, f0) + v3_dot(f1, f1) + v3_dot(f2, f2);
    const float r_d = sqrt(max(ic, 1e-16f));
    const float inv_rd = 1.0f / r_d;
    const float c_d = r_d;

    const float3s c0 = v3_cross(f1, f2);
    const float3s c1 = v3_cross(f2, f0);
    const float3s c2 = v3_cross(f0, f1);
    const float c_h = v3_dot(f0, c0) - a.alpha_snh;

    const float3s gd1 = {
        inv_rd * fma(f0.x, d00, fma(f1.x, d01, f2.x * d02)),
        inv_rd * fma(f0.y, d00, fma(f1.y, d01, f2.y * d02)),
        inv_rd * fma(f0.z, d00, fma(f1.z, d01, f2.z * d02))
    };
    const float3s gd2 = {
        inv_rd * fma(f0.x, d10, fma(f1.x, d11, f2.x * d12)),
        inv_rd * fma(f0.y, d10, fma(f1.y, d11, f2.y * d12)),
        inv_rd * fma(f0.z, d10, fma(f1.z, d11, f2.z * d12))
    };
    const float3s gd3 = {
        inv_rd * fma(f0.x, d20, fma(f1.x, d21, f2.x * d22)),
        inv_rd * fma(f0.y, d20, fma(f1.y, d21, f2.y * d22)),
        inv_rd * fma(f0.z, d20, fma(f1.z, d21, f2.z * d22))
    };
    const float3s gd0 = {-(gd1.x + gd2.x + gd3.x), -(gd1.y + gd2.y + gd3.y), -(gd1.z + gd2.z + gd3.z)};

    const float3s gh1 = {
        fma(c0.x, d00, fma(c1.x, d01, c2.x * d02)),
        fma(c0.y, d00, fma(c1.y, d01, c2.y * d02)),
        fma(c0.z, d00, fma(c1.z, d01, c2.z * d02))
    };
    const float3s gh2 = {
        fma(c0.x, d10, fma(c1.x, d11, c2.x * d12)),
        fma(c0.y, d10, fma(c1.y, d11, c2.y * d12)),
        fma(c0.z, d10, fma(c1.z, d11, c2.z * d12))
    };
    const float3s gh3 = {
        fma(c0.x, d20, fma(c1.x, d21, c2.x * d22)),
        fma(c0.y, d20, fma(c1.y, d21, c2.y * d22)),
        fma(c0.z, d20, fma(c1.z, d21, c2.z * d22))
    };
    const float3s gh0 = {-(gh1.x + gh2.x + gh3.x), -(gh1.y + gh2.y + gh3.y), -(gh1.z + gh2.z + gh3.z)};

    const float v0 = a.rest_vol[ti];
    const float inv_v0_dt2 = 1.0f / (v0 * a.dt_sub * a.dt_sub);
    const float alpha_d = inv_v0_dt2 / a.mu;
    const float alpha_h = inv_v0_dt2 / a.lam;
    const float gamma = a.beta / a.dt_sub;

    const float w_dd = w0 * v3_dot(gd0, gd0) + w1 * v3_dot(gd1, gd1)
                     + w2 * v3_dot(gd2, gd2) + w3 * v3_dot(gd3, gd3);
    const float w_hh = w0 * v3_dot(gh0, gh0) + w1 * v3_dot(gh1, gh1)
                     + w2 * v3_dot(gh2, gh2) + w3 * v3_dot(gh3, gh3);
    const float w_dh = w0 * v3_dot(gd0, gh0) + w1 * v3_dot(gd1, gh1)
                     + w2 * v3_dot(gd2, gh2) + w3 * v3_dot(gd3, gh3);

    float damp_d = 0.0f;
    float damp_h = 0.0f;
    if (gamma > 0.0f) {
        const float3s dx0 = v3_sub(p0, csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i0)));
        const float3s dx1 = v3_sub(p1, csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i1)));
        const float3s dx2 = v3_sub(p2, csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i2)));
        const float3s dx3 = v3_sub(p3, csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i3)));
        damp_d = gamma * (v3_dot(gd0, dx0) + v3_dot(gd1, dx1) + v3_dot(gd2, dx2) + v3_dot(gd3, dx3));
        damp_h = gamma * (v3_dot(gh0, dx0) + v3_dot(gh1, dx1) + v3_dot(gh2, dx2) + v3_dot(gh3, dx3));
    }

    const float one_p_g = 1.0f + gamma;
    const float a11 = one_p_g * w_dd + alpha_d;
    const float a22 = one_p_g * w_hh + alpha_h;
    const float a12 = one_p_g * w_dh;
    const float det2 = a11 * a22 - a12 * a12;
    if (det2 <= 1e-30f) return;

    const ulong t_idx = static_cast<ulong>(b) * a.T + ti;
    const float ld_prev = a.lam_d[t_idx];
    const float lh_prev = a.lam_h[t_idx];
    const float rhs_d = -(c_d + alpha_d * ld_prev + damp_d);
    const float rhs_h = -(c_h + alpha_h * lh_prev + damp_h);

    const float inv_det = 1.0f / det2;
    const float dl_d = (a22 * rhs_d - a12 * rhs_h) * inv_det;
    const float dl_h = (a11 * rhs_h - a12 * rhs_d) * inv_det;

    a.lam_d[t_idx] = ld_prev + dl_d;
    a.lam_h[t_idx] = lh_prev + dl_h;

    if (w0 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i0), v3_add(p0, v3_mul(v3_add(v3_mul(gd0, dl_d), v3_mul(gh0, dl_h)), w0)));
    if (w1 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i1), v3_add(p1, v3_mul(v3_add(v3_mul(gd1, dl_d), v3_mul(gh1, dl_h)), w1)));
    if (w2 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i2), v3_add(p2, v3_mul(v3_add(v3_mul(gd2, dl_d), v3_mul(gh2, dl_h)), w2)));
    if (w3 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i3), v3_add(p3, v3_mul(v3_add(v3_mul(gd3, dl_d), v3_mul(gh3, dl_h)), w3)));
}

// ----------------------------------------------------------------------------
// 3. chrono_soft_contact_f32 ("PPPPPPPPPUUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_soft_contact_f32 {
    device float* pos;
    const device float* x_prev;
    const device float* inv_mass;
    device float* dx_in;
    const device float* rb_data;
    const device float* rb_pos_prev;
    const device float* rb_pos_pred;
    device float* rb_imp_sub;
    device float* rb_imp_step;
    uint B;
    uint V;
    uint R;
    float dt_sub;
    float floor_z;
    float half_thick;
    float mu_k;
    float mu_s;
    float stribeck_vs;
    uint has_floor;
};

inline uint csoft_simd_ballot32(bool pred) {
    return static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}

inline float3s csoft_rigid_aabb_ext_mtl(int kind, float4s rq, float3s sz) {
    if (kind == 0) {
        const float r = fabs(sz.x) + 1e-5f;
        return {r, r, r};
    } else if (kind == 1) {
        const float w = rq.w, x = rq.x, y = rq.y, z = rq.z;
        const float r00 = 1.0f - 2.0f * (y * y + z * z);
        const float r01 = 2.0f * (x * y - w * z);
        const float r02 = 2.0f * (x * z + w * y);
        const float r10 = 2.0f * (x * y + w * z);
        const float r11 = 1.0f - 2.0f * (x * x + z * z);
        const float r12 = 2.0f * (y * z - w * x);
        const float r20 = 2.0f * (x * z - w * y);
        const float r21 = 2.0f * (y * z + w * x);
        const float r22 = 1.0f - 2.0f * (x * x + y * y);
        const float sx = fabs(sz.x), sy = fabs(sz.y), szz = fabs(sz.z);
        return {
            fabs(r00) * sx + fabs(r01) * sy + fabs(r02) * szz + 1e-5f,
            fabs(r10) * sx + fabs(r11) * sy + fabs(r12) * szz + 1e-5f,
            fabs(r20) * sx + fabs(r21) * sy + fabs(r22) * szz + 1e-5f
        };
    } else {
        const float w = rq.w, x = rq.x, y = rq.y, z = rq.z;
        const float zx = 2.0f * (x * z + w * y);
        const float zy = 2.0f * (y * z - w * x);
        const float zz = 1.0f - 2.0f * (x * x + y * y);
        const float r = fabs(sz.x) + 1e-5f;
        const float hl = fabs(sz.y);
        return {
            fabs(zx) * hl + r,
            fabs(zy) * hl + r,
            fabs(zz) * hl + r
        };
    }
}

template <typename RdPtr>
inline void csoft_eval_rigid_contact_mtl(
    RdPtr rd,
    float3s p_pred,
    float3s p_prev,
    float4s rq,
    float3s xp,
    float w_v,
    float dt_sub,
    float inv_dt,
    float half_thick,
    float mu_k,
    float mu_s,
    float stribeck_vs,
    thread float3s& p,
    thread float& jx, thread float& jy, thread float& jz,
    thread float& tx, thread float& ty, thread float& tz,
    thread bool& hit)
{
    const float w_rb_lin = rd[17];
    const int kind = static_cast<int>(rd[0] + 0.5f);
    const float3s rsz = {rd[8], rd[9], rd[10]};

    float phi = 0.0f;
    float3s n = {0.0f, 0.0f, 1.0f};
    csoft_sdf_primitive(kind, p_pred, rq, rsz, p, phi, n);
    const float pen = half_thick - phi;
    if (pen > 0.0f) {
        const float3s inv_id = {rd[18], rd[19], rd[20]};
        const float3s r_arm = v3_sub(xp, p_prev);
        const float3s rxn = v3_cross(r_arm, n);
        const float w_rb_n = (w_rb_lin > 0.0f)
            ? (w_rb_lin + v3_dot(rxn, csoft_inv_i_world_mul(rq, inv_id, rxn)))
            : 0.0f;
        const float denom_n = w_v + w_rb_n;
        if (denom_n > 1e-24f) {
            const float lam_n = pen / denom_n;
            const float3s j_n = v3_mul(n, lam_n * inv_dt);

            const float3s v_v = v3_mul(v3_sub(p, xp), inv_dt);
            const float3s rb_vel = {rd[11], rd[12], rd[13]};
            const float3s rb_ang = {rd[14], rd[15], rd[16]};
            const float3s v_rel = v3_sub(v_v, v3_add(rb_vel, v3_cross(rb_ang, r_arm)));
            const float vn = v3_dot(v_rel, n);
            const float3s v_t = v3_sub(v_rel, v3_mul(n, vn));
            const float vt_norm = sqrt(v3_dot(v_t, v_t));

            float3s j_t = {0.0f, 0.0f, 0.0f};
            if (vt_norm > 1e-12f) {
                const float3s t_hat = v3_mul(v_t, 1.0f / vt_norm);
                const float3s rxt = v3_cross(r_arm, t_hat);
                const float w_rb_t = (w_rb_lin > 0.0f)
                    ? (w_rb_lin + v3_dot(rxt, csoft_inv_i_world_mul(rq, inv_id, rxt)))
                    : 0.0f;
                const float mk = min(mu_k, rd[21]);
                const float ms = min(mu_s, rd[22]);
                const float vs = max(stribeck_vs, rd[23]);
                const float mu_eff = csoft_stribeck_mu(mk, ms, vs, vt_norm);
                const float lam_t_stick = (vt_norm * dt_sub) / max(w_v + w_rb_t, 1e-24f);
                const float lam_t = min(lam_t_stick, mu_eff * lam_n);
                j_t = v3_mul(t_hat, -lam_t * inv_dt);
            }

            const float3s j_soft = v3_add(j_n, j_t);
            const float3s j_rb = {-j_soft.x, -j_soft.y, -j_soft.z};
            const float3s tau_rb = v3_cross(r_arm, j_rb);

            p = v3_add(p, v3_mul(j_soft, w_v * dt_sub));
            jx = j_rb.x; jy = j_rb.y; jz = j_rb.z;
            tx = tau_rb.x; ty = tau_rb.y; tz = tau_rb.z;
            hit = true;
        }
    }
}

kernel void chrono_soft_contact_f32(
    constant Args_chrono_soft_contact_f32& a [[buffer(0)]],
    uint gid     [[thread_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tpg     [[threads_per_threadgroup]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]],
    uint wid     [[simdgroup_index_in_threadgroup]],
    uint simd_sz [[threads_per_simdgroup]])
{
    if (a.B == 0u || a.V == 0u) return;

    threadgroup float s_rb[64u * CSOFT_RB_STRIDE];
    threadgroup float s_rpred[64u * 3u];
    threadgroup float s_rprev[64u * 3u];
    threadgroup float s_rext[64u * 3u];
    threadgroup float s_aabb[4u * 6u];
    threadgroup uint  s_ov_mask[2u];
    threadgroup uint  s_tile_hit;

    const uint total = a.B * a.V;
    const bool active = (gid < total);

    const uint b = active ? (gid / a.V) : 0u;
    const uint v = active ? (gid - b * a.V) : 0u;
    const float w_v = active ? a.inv_mass[v] : 0.0f;
    const bool mobile = active && (w_v > 0.0f);

    if (active && !mobile && a.dx_in != nullptr) {
        csoft_st3(a.dx_in, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});
    }

    float3s p = {0.0f, 0.0f, 0.0f};
    float3s xp = {0.0f, 0.0f, 0.0f};
    const float inv_dt = 1.0f / a.dt_sub;
    const bool do_floor = (a.has_floor & 1u) != 0u;
    const bool static_only = (a.has_floor & 2u) != 0u;

    if (mobile) {
        p = csoft_ld3(a.pos, static_cast<ulong>(gid));
        xp = csoft_ld3(a.x_prev, static_cast<ulong>(gid));

        if (a.dx_in != nullptr) {
            float3s dself = csoft_ld3(a.dx_in, static_cast<ulong>(gid));
            p = v3_add(p, dself);
            csoft_st3(a.dx_in, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});
        }

        if (do_floor) {
            const float fz = a.floor_z + a.half_thick;
            const float pen = fz - p.z;
            if (pen > 0.0f) {
                p.z = fz;
                const float dx = p.x - xp.x;
                const float dy = p.y - xp.y;
                const float dist_t = sqrt(dx * dx + dy * dy);
                if (dist_t > 1e-12f) {
                    const float mu_eff = csoft_stribeck_mu(a.mu_k, a.mu_s, a.stribeck_vs, dist_t * inv_dt);
                    const float corr = min(dist_t, mu_eff * pen) / dist_t;
                    p.x -= corr * dx;
                    p.y -= corr * dy;
                }
            }
        }
    }

    if (a.R > 0u) {
        const uint cta_base = tg_id * tpg;
        const uint cta_last = ((cta_base + tpg - 1u) < total)
            ? (cta_base + tpg - 1u)
            : (total - 1u);
        const uint b_cta_first = (cta_base < total) ? (cta_base / a.V) : 0u;
        const uint b_cta_last = (cta_base < total) ? (cta_last / a.V) : 0u;
        const bool single_env_cta = (cta_base < total) && (b_cta_first == b_cta_last) && (tpg == 128u) && (simd_sz == 32u);

        if (single_env_cta) {
            const float pad_h = max(a.half_thick, 0.0f) + 1e-5f;
            float w_min_x = simd_min(mobile ? p.x : 1e30f);
            float w_min_y = simd_min(mobile ? p.y : 1e30f);
            float w_min_z = simd_min(mobile ? p.z : 1e30f);
            float w_max_x = simd_max(mobile ? p.x : -1e30f);
            float w_max_y = simd_max(mobile ? p.y : -1e30f);
            float w_max_z = simd_max(mobile ? p.z : -1e30f);
            if (lane == 0u) {
                s_aabb[wid * 6u + 0u] = w_min_x; s_aabb[wid * 6u + 1u] = w_min_y; s_aabb[wid * 6u + 2u] = w_min_z;
                s_aabb[wid * 6u + 3u] = w_max_x; s_aabb[wid * 6u + 4u] = w_max_y; s_aabb[wid * 6u + 5u] = w_max_z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float cta_min_x = s_aabb[0], cta_min_y = s_aabb[1], cta_min_z = s_aabb[2];
            float cta_max_x = s_aabb[3], cta_max_y = s_aabb[4], cta_max_z = s_aabb[5];
            for (uint wi = 1u; wi < 4u; ++wi) {
                cta_min_x = min(cta_min_x, s_aabb[wi * 6u + 0u]);
                cta_min_y = min(cta_min_y, s_aabb[wi * 6u + 1u]);
                cta_min_z = min(cta_min_z, s_aabb[wi * 6u + 2u]);
                cta_max_x = max(cta_max_x, s_aabb[wi * 6u + 3u]);
                cta_max_y = max(cta_max_y, s_aabb[wi * 6u + 4u]);
                cta_max_z = max(cta_max_z, s_aabb[wi * 6u + 5u]);
            }

            if (cta_min_x <= cta_max_x) {
                cta_min_x -= pad_h; cta_min_y -= pad_h; cta_min_z -= pad_h;
                cta_max_x += pad_h; cta_max_y += pad_h; cta_max_z += pad_h;

                const ulong rb_env_base = static_cast<ulong>(b_cta_first) * a.R;
                for (uint r0 = 0u; r0 < a.R; r0 += 64u) {
                    const uint tile_n = ((a.R - r0) < 64u) ? (a.R - r0) : 64u;
                    bool ov = false;
                    if (tid < tile_n) {
                        const ulong rb_idx = rb_env_base + (r0 + tid);
                        const device float* rd = a.rb_data + rb_idx * CSOFT_RB_STRIDE;
                        const float w_rb_lin = rd[17];
                        if (!(static_only && w_rb_lin > 0.0f)) {
                            const int kind = static_cast<int>(rd[0] + 0.5f);
                            const float4s rq = q_norm({rd[4], rd[5], rd[6], rd[7]});
                            const float3s rsz = {rd[8], rd[9], rd[10]};
                            const float3s p_pred = csoft_ld3(a.rb_pos_pred, rb_idx);
                            const float3s rext = csoft_rigid_aabb_ext_mtl(kind, rq, rsz);
                            ov = (p_pred.x + rext.x >= cta_min_x && p_pred.x - rext.x <= cta_max_x)
                              && (p_pred.y + rext.y >= cta_min_y && p_pred.y - rext.y <= cta_max_y)
                              && (p_pred.z + rext.z >= cta_min_z && p_pred.z - rext.z <= cta_max_z);
                            if (ov) {
                                s_rpred[tid * 3u + 0u] = p_pred.x;
                                s_rpred[tid * 3u + 1u] = p_pred.y;
                                s_rpred[tid * 3u + 2u] = p_pred.z;
                                const float3s p_prev = csoft_ld3(a.rb_pos_prev, rb_idx);
                                s_rprev[tid * 3u + 0u] = p_prev.x;
                                s_rprev[tid * 3u + 1u] = p_prev.y;
                                s_rprev[tid * 3u + 2u] = p_prev.z;
                                s_rext[tid * 3u + 0u] = rext.x;
                                s_rext[tid * 3u + 1u] = rext.y;
                                s_rext[tid * 3u + 2u] = rext.z;
                                threadgroup float* dst = s_rb + tid * CSOFT_RB_STRIDE;
                                dst[0] = rd[0];
                                dst[4] = rq.w; dst[5] = rq.x; dst[6] = rq.y; dst[7] = rq.z;
                                dst[8] = rsz.x; dst[9] = rsz.y; dst[10] = rsz.z;
                                for (uint f = 11u; f < CSOFT_RB_STRIDE; ++f) dst[f] = rd[f];
                            }
                        }
                    }

                    if (wid < 2u) {
                        uint m32 = csoft_simd_ballot32(ov);
                        if (lane == 0u) {
                            s_ov_mask[wid] = m32;
                            if (wid == 0u) s_tile_hit = 0u;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint m0 = s_ov_mask[0];
                    const uint m1 = s_ov_mask[1];
                    if ((m0 | m1) != 0u) {
                        bool any_hit_local = false;
                        for (uint hi = 0u; hi < 2u; ++hi) {
                            uint mask = (hi == 0u) ? m0 : m1;
                            while (mask != 0u) {
                                const uint bit = ctz(mask);
                                mask &= (mask - 1u);
                                const uint loc = (hi << 5) + bit;
                                const uint r = r0 + loc;

                                float jx = 0.0f, jy = 0.0f, jz = 0.0f;
                                float tx = 0.0f, ty = 0.0f, tz = 0.0f;
                                bool hit = false;

                                if (mobile) {
                                    const float3s p_pred = {s_rpred[loc * 3u + 0u], s_rpred[loc * 3u + 1u], s_rpred[loc * 3u + 2u]};
                                    const float ex = s_rext[loc * 3u + 0u] + a.half_thick;
                                    const float ey = s_rext[loc * 3u + 1u] + a.half_thick;
                                    const float ez = s_rext[loc * 3u + 2u] + a.half_thick;
                                    if (fabs(p.x - p_pred.x) <= ex &&
                                        fabs(p.y - p_pred.y) <= ey &&
                                        fabs(p.z - p_pred.z) <= ez) {
                                        const threadgroup float* srd = s_rb + loc * CSOFT_RB_STRIDE;
                                        const float4s rq = {srd[4], srd[5], srd[6], srd[7]};
                                        const float3s p_prev = {s_rprev[loc * 3u + 0u], s_rprev[loc * 3u + 1u], s_rprev[loc * 3u + 2u]};
                                        csoft_eval_rigid_contact_mtl(
                                            srd, p_pred, p_prev, rq, xp, w_v,
                                            a.dt_sub, inv_dt, a.half_thick, a.mu_k, a.mu_s, a.stribeck_vs,
                                            p, jx, jy, jz, tx, ty, tz, hit);
                                    }
                                }

                                if (simd_any(hit)) {
                                    any_hit_local = true;
                                    jx = simd_sum(jx);
                                    jy = simd_sum(jy);
                                    jz = simd_sum(jz);
                                    tx = simd_sum(tx);
                                    ty = simd_sum(ty);
                                    tz = simd_sum(tz);
                                    if (lane == 0u) {
                                        const ulong rb_w = rb_env_base + r;
                                        device float* imp_s = a.rb_imp_sub + rb_w * 6ul;
                                        device float* imp_t = a.rb_imp_step + rb_w * 6ul;
                                        hs_atomic_add_f32(&imp_s[0], jx); hs_atomic_add_f32(&imp_t[0], jx);
                                        hs_atomic_add_f32(&imp_s[1], jy); hs_atomic_add_f32(&imp_t[1], jy);
                                        hs_atomic_add_f32(&imp_s[2], jz); hs_atomic_add_f32(&imp_t[2], jz);
                                        hs_atomic_add_f32(&imp_s[3], tx); hs_atomic_add_f32(&imp_t[3], tx);
                                        hs_atomic_add_f32(&imp_s[4], ty); hs_atomic_add_f32(&imp_t[4], ty);
                                        hs_atomic_add_f32(&imp_s[5], tz); hs_atomic_add_f32(&imp_t[5], tz);
                                    }
                                }
                            }
                        }
                        if (r0 + 64u < a.R && any_hit_local && lane == 0u) {
                            s_tile_hit = 1u;
                        }
                    }

                    if (r0 + 64u < a.R) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (s_tile_hit != 0u) {
                            w_min_x = simd_min(mobile ? p.x : 1e30f);
                            w_min_y = simd_min(mobile ? p.y : 1e30f);
                            w_min_z = simd_min(mobile ? p.z : 1e30f);
                            w_max_x = simd_max(mobile ? p.x : -1e30f);
                            w_max_y = simd_max(mobile ? p.y : -1e30f);
                            w_max_z = simd_max(mobile ? p.z : -1e30f);
                            if (lane == 0u) {
                                s_aabb[wid * 6u + 0u] = w_min_x; s_aabb[wid * 6u + 1u] = w_min_y; s_aabb[wid * 6u + 2u] = w_min_z;
                                s_aabb[wid * 6u + 3u] = w_max_x; s_aabb[wid * 6u + 4u] = w_max_y; s_aabb[wid * 6u + 5u] = w_max_z;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            cta_min_x = s_aabb[0]; cta_min_y = s_aabb[1]; cta_min_z = s_aabb[2];
                            cta_max_x = s_aabb[3]; cta_max_y = s_aabb[4]; cta_max_z = s_aabb[5];
                            for (uint wi = 1u; wi < 4u; ++wi) {
                                cta_min_x = min(cta_min_x, s_aabb[wi * 6u + 0u]);
                                cta_min_y = min(cta_min_y, s_aabb[wi * 6u + 1u]);
                                cta_min_z = min(cta_min_z, s_aabb[wi * 6u + 2u]);
                                cta_max_x = max(cta_max_x, s_aabb[wi * 6u + 3u]);
                                cta_max_y = max(cta_max_y, s_aabb[wi * 6u + 4u]);
                                cta_max_z = max(cta_max_z, s_aabb[wi * 6u + 5u]);
                            }
                            cta_min_x -= pad_h; cta_min_y -= pad_h; cta_min_z -= pad_h;
                            cta_max_x += pad_h; cta_max_y += pad_h; cta_max_z += pad_h;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }
        } else {
            const uint warp_base = gid - lane;
            const uint warp_end = (warp_base + simd_sz - 1u < total)
                ? (warp_base + simd_sz - 1u)
                : (total - 1u);
            const uint b_first = (warp_base < total) ? (warp_base / a.V) : 0u;
            const bool single_env_warp = (warp_base < total) && (b_first == (warp_end / a.V));
            const float pad_h = max(a.half_thick, 0.0f) + 1e-5f;

            for (uint r = 0u; r < a.R; ++r) {
                float jx = 0.0f, jy = 0.0f, jz = 0.0f;
                float tx = 0.0f, ty = 0.0f, tz = 0.0f;
                bool hit = false;

                if (mobile) {
                    const ulong rb_idx = static_cast<ulong>(b) * a.R + r;
                    const device float* rd = a.rb_data + rb_idx * CSOFT_RB_STRIDE;
                    const float w_rb_lin = rd[17];
                    if (!(static_only && w_rb_lin > 0.0f)) {
                        const float3s p_pred = csoft_ld3(a.rb_pos_pred, rb_idx);
                        const int kind = static_cast<int>(rd[0] + 0.5f);
                        const float3s rsz = {rd[8], rd[9], rd[10]};
                        const float r_bound = (kind == 0) ? fabs(rsz.x)
                            : ((kind == 1) ? sqrt(rsz.x * rsz.x + rsz.y * rsz.y + rsz.z * rsz.z)
                                           : (fabs(rsz.x) + fabs(rsz.y)));
                        const float r_lim = r_bound + pad_h;
                        const float3s dp_b = v3_sub(p, p_pred);
                        if (v3_dot(dp_b, dp_b) <= r_lim * r_lim) {
                            const float4s rq = q_norm({rd[4], rd[5], rd[6], rd[7]});
                            const float3s p_prev = csoft_ld3(a.rb_pos_prev, rb_idx);
                            csoft_eval_rigid_contact_mtl(
                                rd, p_pred, p_prev, rq, xp, w_v,
                                a.dt_sub, inv_dt, a.half_thick, a.mu_k, a.mu_s, a.stribeck_vs,
                                p, jx, jy, jz, tx, ty, tz, hit);
                        }
                    }
                }

                if (single_env_warp) {
                    if (simd_any(hit)) {
                        jx = simd_sum(jx);
                        jy = simd_sum(jy);
                        jz = simd_sum(jz);
                        tx = simd_sum(tx);
                        ty = simd_sum(ty);
                        tz = simd_sum(tz);
                        if (lane == 0u) {
                            const ulong rb_w = static_cast<ulong>(b_first) * a.R + r;
                            device float* imp_s = a.rb_imp_sub + rb_w * 6ul;
                            device float* imp_t = a.rb_imp_step + rb_w * 6ul;
                            hs_atomic_add_f32(&imp_s[0], jx); hs_atomic_add_f32(&imp_t[0], jx);
                            hs_atomic_add_f32(&imp_s[1], jy); hs_atomic_add_f32(&imp_t[1], jy);
                            hs_atomic_add_f32(&imp_s[2], jz); hs_atomic_add_f32(&imp_t[2], jz);
                            hs_atomic_add_f32(&imp_s[3], tx); hs_atomic_add_f32(&imp_t[3], tx);
                            hs_atomic_add_f32(&imp_s[4], ty); hs_atomic_add_f32(&imp_t[4], ty);
                            hs_atomic_add_f32(&imp_s[5], tz); hs_atomic_add_f32(&imp_t[5], tz);
                        }
                    }
                } else if (hit) {
                    const ulong rb_idx = static_cast<ulong>(b) * a.R + r;
                    device float* imp_s = a.rb_imp_sub + rb_idx * 6ul;
                    device float* imp_t = a.rb_imp_step + rb_idx * 6ul;
                    hs_atomic_add_f32(&imp_s[0], jx); hs_atomic_add_f32(&imp_t[0], jx);
                    hs_atomic_add_f32(&imp_s[1], jy); hs_atomic_add_f32(&imp_t[1], jy);
                    hs_atomic_add_f32(&imp_s[2], jz); hs_atomic_add_f32(&imp_t[2], jz);
                    hs_atomic_add_f32(&imp_s[3], tx); hs_atomic_add_f32(&imp_t[3], tx);
                    hs_atomic_add_f32(&imp_s[4], ty); hs_atomic_add_f32(&imp_t[4], ty);
                    hs_atomic_add_f32(&imp_s[5], tz); hs_atomic_add_f32(&imp_t[5], tz);
                }
            }
        }
    }

    if (mobile) {
        csoft_st3(a.pos, static_cast<ulong>(gid), p);
    }
}

// ----------------------------------------------------------------------------
// 4. chrono_soft_update_vel_f32 ("PPPPPPPUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_soft_update_vel_f32 {
    const device float* pos;
    const device float* x_prev;
    device float* vel;
    const device float* inv_mass;
    device float* rb_data;
    const device float* rb_pos_prev;
    const device float* rb_imp_sub;
    uint B;
    uint V;
    uint R;
    float dt_sub;
    uint update_dyn_rb;
};

kernel void chrono_soft_update_vel_f32(
    constant Args_chrono_soft_update_vel_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;
    const float inv_dt = 1.0f / a.dt_sub;

    if (a.inv_mass[v] > 0.0f) {
        const float3s p = csoft_ld3(a.pos, static_cast<ulong>(gid));
        const float3s xp = csoft_ld3(a.x_prev, static_cast<ulong>(gid));
        csoft_st3(a.vel, static_cast<ulong>(gid), v3_mul(v3_sub(p, xp), inv_dt));
    }

    if (a.update_dyn_rb != 0u) {
        for (uint r = v; r < a.R; r += a.V) {
            const ulong rb_idx = static_cast<ulong>(b) * a.R + r;
            device float* rd = a.rb_data + rb_idx * CSOFT_RB_STRIDE;
            const float w_rb = rd[17];
            if (w_rb <= 0.0f) continue;

            const device float* imp = a.rb_imp_sub + rb_idx * 6ul;
            const float3s j_rb = {imp[0], imp[1], imp[2]};
            const float3s tau_rb = {imp[3], imp[4], imp[5]};
            const float4s rq = q_norm({rd[4], rd[5], rd[6], rd[7]});
            const float3s inv_id = {rd[18], rd[19], rd[20]};
            const float3s dw = csoft_inv_i_world_mul(rq, inv_id, tau_rb);

            float3s rvel = {rd[11] + w_rb * j_rb.x, rd[12] + w_rb * j_rb.y, rd[13] + w_rb * j_rb.z};
            float3s rang = {rd[14] + dw.x, rd[15] + dw.y, rd[16] + dw.z};
            const float3s p_prev = csoft_ld3(a.rb_pos_prev, rb_idx);
            const float3s p_new = v3_add(p_prev, v3_mul(rvel, a.dt_sub));
            const float4s q_new = csoft_qintegrate(rq, rang, a.dt_sub);

            rd[1] = p_new.x; rd[2] = p_new.y; rd[3] = p_new.z;
            rd[4] = q_new.w; rd[5] = q_new.x; rd[6] = q_new.y; rd[7] = q_new.z;
            rd[11] = rvel.x; rd[12] = rvel.y; rd[13] = rvel.z;
            rd[14] = rang.x; rd[15] = rang.y; rd[16] = rang.z;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. chrono_cloth_aero_f32 ("PPPPUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_aero_f32 {
    const device float* pos;
    const device float* vel;
    const device int* tris;
    device float* f_ext;
    uint B;
    uint V;
    uint Tr;
    float rho_air;
    float cd;
    float cl;
    float wx;
    float wy;
    float wz;
};

kernel void chrono_cloth_aero_f32(
    constant Args_chrono_cloth_aero_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.Tr;
    if (gid >= total || a.rho_air <= 0.0f) return;

    const uint b = gid / a.Tr;
    const uint ti = gid - b * a.Tr;
    const ulong v_base = static_cast<ulong>(b) * a.V;

    const ulong ia = v_base + static_cast<ulong>(a.tris[ti * 3u + 0u]);
    const ulong ib = v_base + static_cast<ulong>(a.tris[ti * 3u + 1u]);
    const ulong ic = v_base + static_cast<ulong>(a.tris[ti * 3u + 2u]);

    const float3s va = csoft_ld3(a.vel, ia);
    const float3s vb = csoft_ld3(a.vel, ib);
    const float3s vc = csoft_ld3(a.vel, ic);
    const float3s v_rel = {
        (va.x + vb.x + vc.x) * (1.0f / 3.0f) - a.wx,
        (va.y + vb.y + vc.y) * (1.0f / 3.0f) - a.wy,
        (va.z + vb.z + vc.z) * (1.0f / 3.0f) - a.wz
    };
    const float v_norm = sqrt(v3_dot(v_rel, v_rel));
    if (v_norm < 1e-10f) return;

    const float3s pa = csoft_ld3(a.pos, ia);
    const float3s pb = csoft_ld3(a.pos, ib);
    const float3s pc = csoft_ld3(a.pos, ic);
    const float3s n_vec = v3_cross(v3_sub(pb, pa), v3_sub(pc, pa));
    const float two_area = sqrt(v3_dot(n_vec, n_vec));
    if (two_area < 1e-12f) return;

    const float area = 0.5f * two_area;
    const float3s n_hat = v3_mul(n_vec, 1.0f / two_area);
    const float v_n = v3_dot(v_rel, n_hat);
    const float drag_s = -0.5f * a.rho_air * area * a.cd * fabs(v_n) * v_n;
    const float tang_s = -0.5f * a.rho_air * area * a.cl * v_norm;
    const float3s v_tang = v3_sub(v_rel, v3_mul(n_hat, v_n));
    const float3s f_third = v3_mul(v3_add(v3_mul(n_hat, drag_s), v3_mul(v_tang, tang_s)), 1.0f / 3.0f);

    hs_atomic_add_f32(&a.f_ext[ia * 3ul + 0ul], f_third.x);
    hs_atomic_add_f32(&a.f_ext[ia * 3ul + 1ul], f_third.y);
    hs_atomic_add_f32(&a.f_ext[ia * 3ul + 2ul], f_third.z);
    hs_atomic_add_f32(&a.f_ext[ib * 3ul + 0ul], f_third.x);
    hs_atomic_add_f32(&a.f_ext[ib * 3ul + 1ul], f_third.y);
    hs_atomic_add_f32(&a.f_ext[ib * 3ul + 2ul], f_third.z);
    hs_atomic_add_f32(&a.f_ext[ic * 3ul + 0ul], f_third.x);
    hs_atomic_add_f32(&a.f_ext[ic * 3ul + 1ul], f_third.y);
    hs_atomic_add_f32(&a.f_ext[ic * 3ul + 2ul], f_third.z);
}

// ----------------------------------------------------------------------------
// 5b. chrono_cloth_aero_gather_f32 ("PPPPPPUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_aero_gather_f32 {
    const device float* pos;
    const device float* vel;
    const device int*   tris;
    const device int*   v2t_off;
    const device int*   v2t_ids;
    device float*       f_ext;
    uint B;
    uint V;
    uint Tr;
    float rho_air;
    float cd;
    float cl;
    float wx;
    float wy;
    float wz;
};

kernel void chrono_cloth_aero_gather_f32(
    constant Args_chrono_cloth_aero_gather_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    if (a.rho_air <= 0.0f || a.Tr == 0u) {
        csoft_st3(a.f_ext, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});
        return;
    }

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;
    const ulong v_base = static_cast<ulong>(b) * a.V;
    const int t_beg = a.v2t_off[v];
    const int t_end = a.v2t_off[v + 1u];

    float3s acc = {0.0f, 0.0f, 0.0f};
    for (int k = t_beg; k < t_end; ++k) {
        const uint ti = static_cast<uint>(a.v2t_ids[k]);
        const ulong ia = v_base + static_cast<ulong>(a.tris[ti * 3u + 0u]);
        const ulong ib = v_base + static_cast<ulong>(a.tris[ti * 3u + 1u]);
        const ulong ic = v_base + static_cast<ulong>(a.tris[ti * 3u + 2u]);

        const float3s va = csoft_ld3(a.vel, ia);
        const float3s vb = csoft_ld3(a.vel, ib);
        const float3s vc = csoft_ld3(a.vel, ic);
        const float3s v_rel = {
            (va.x + vb.x + vc.x) * (1.0f / 3.0f) - a.wx,
            (va.y + vb.y + vc.y) * (1.0f / 3.0f) - a.wy,
            (va.z + vb.z + vc.z) * (1.0f / 3.0f) - a.wz
        };
        const float v_norm = sqrt(v3_dot(v_rel, v_rel));
        if (v_norm < 1e-10f) continue;

        const float3s pa = csoft_ld3(a.pos, ia);
        const float3s pb = csoft_ld3(a.pos, ib);
        const float3s pc = csoft_ld3(a.pos, ic);
        const float3s n_vec = v3_cross(v3_sub(pb, pa), v3_sub(pc, pa));
        const float two_area = sqrt(v3_dot(n_vec, n_vec));
        if (two_area < 1e-12f) continue;

        const float area = 0.5f * two_area;
        const float3s n_hat = v3_mul(n_vec, 1.0f / two_area);
        const float v_n = v3_dot(v_rel, n_hat);
        const float drag_s = -0.5f * a.rho_air * area * a.cd * fabs(v_n) * v_n;
        const float tang_s = -0.5f * a.rho_air * area * a.cl * v_norm;
        const float3s v_tang = v3_sub(v_rel, v3_mul(n_hat, v_n));
        const float3s f_third = v3_mul(v3_add(v3_mul(n_hat, drag_s), v3_mul(v_tang, tang_s)), 1.0f / 3.0f);
        acc = v3_add(acc, f_third);
    }
    csoft_st3(a.f_ext, static_cast<ulong>(gid), acc);
}

// ----------------------------------------------------------------------------
// 6. chrono_cloth_predict_f32 ("PPPPPPPPPPPUUUUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_predict_f32 {
    device float* pos;
    device float* x_prev;
    device float* vel;
    const device float* inv_mass;
    device float* f_ext;
    device float* lam_e;
    device float* lam_b;
    device float* rb_data;
    device float* rb_pos_prev;
    device float* rb_pos_pred;
    device float* rb_imp_sub;
    uint B;
    uint V;
    uint E;
    uint Nb;
    uint R;
    float dt_sub;
    float gx;
    float gy;
    float gz;
    uint update_dyn_rb;
};

kernel void chrono_cloth_predict_f32(
    constant Args_chrono_cloth_predict_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;

    const float w = a.inv_mass[v];
    float3s p = csoft_ld3(a.pos, static_cast<ulong>(gid));
    csoft_st3(a.x_prev, static_cast<ulong>(gid), p);

    const float3s fa = csoft_ld3(a.f_ext, static_cast<ulong>(gid));
    csoft_st3(a.f_ext, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});

    if (w > 0.0f) {
        float3s vl = csoft_ld3(a.vel, static_cast<ulong>(gid));
        vl.x += a.dt_sub * (a.gx + w * fa.x);
        vl.y += a.dt_sub * (a.gy + w * fa.y);
        vl.z += a.dt_sub * (a.gz + w * fa.z);
        p.x += a.dt_sub * vl.x;
        p.y += a.dt_sub * vl.y;
        p.z += a.dt_sub * vl.z;
        csoft_st3(a.vel, static_cast<ulong>(gid), vl);
        csoft_st3(a.pos, static_cast<ulong>(gid), p);
    }

    const ulong e_base = static_cast<ulong>(b) * a.E;
    for (uint ei = v; ei < a.E; ei += a.V) a.lam_e[e_base + ei] = 0.0f;

    const ulong nb_base = static_cast<ulong>(b) * a.Nb;
    for (uint bi = v; bi < a.Nb; bi += a.V) a.lam_b[nb_base + bi] = 0.0f;

    for (uint r = v; r < a.R; r += a.V) {
        const ulong rb_idx = static_cast<ulong>(b) * a.R + r;
        device float* rd = a.rb_data + rb_idx * CSOFT_RB_STRIDE;
        float3s rpos = {rd[1], rd[2], rd[3]};
        csoft_st3(a.rb_pos_prev, rb_idx, rpos);
        float w_rb = rd[17];
        if (a.update_dyn_rb != 0u && w_rb > 0.0f) {
            float rvx = rd[11] + a.dt_sub * a.gx;
            float rvy = rd[12] + a.dt_sub * a.gy;
            float rvz = rd[13] + a.dt_sub * a.gz;
            rd[11] = rvx; rd[12] = rvy; rd[13] = rvz;
            rpos.x += a.dt_sub * rvx;
            rpos.y += a.dt_sub * rvy;
            rpos.z += a.dt_sub * rvz;
        }
        csoft_st3(a.rb_pos_pred, rb_idx, rpos);
        device float* imp = a.rb_imp_sub + rb_idx * 6ul;
        for (uint k = 0u; k < 6u; ++k) imp[k] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 7. chrono_cloth_stretch_color_f32 ("PPPPPPPUUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_stretch_color_f32 {
    device float* pos;
    const device float* x_prev;
    const device float* inv_mass;
    const device int* edges;
    const device float* edge_rest_len;
    const device int* edge_color_ids;
    device float* lam_e;
    uint B;
    uint V;
    uint E;
    uint color_off;
    uint color_cnt;
    float alpha_e;
    float gamma;
};

kernel void chrono_cloth_stretch_color_f32(
    constant Args_chrono_cloth_stretch_color_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.color_cnt;
    if (gid >= total) return;

    const uint b = gid / a.color_cnt;
    const uint k = gid - b * a.color_cnt;
    const uint ei = static_cast<uint>(a.edge_color_ids[a.color_off + k]);

    const int i0 = a.edges[ei * 2u + 0u];
    const int i1 = a.edges[ei * 2u + 1u];
    const float w0 = a.inv_mass[i0];
    const float w1 = a.inv_mass[i1];
    const float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    const ulong v_base = static_cast<ulong>(b) * a.V;
    const float3s p0 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i0));
    const float3s p1 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i1));
    const float3s diff = v3_sub(p1, p0);
    const float dist = sqrt(v3_dot(diff, diff));
    if (dist < 1e-12f) return;

    const float3s n = v3_mul(diff, 1.0f / dist);
    const float c_val = dist - a.edge_rest_len[ei];
    float damp = 0.0f;
    if (a.gamma > 0.0f) {
        const float3s xp0 = csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i0));
        const float3s xp1 = csoft_ld3(a.x_prev, v_base + static_cast<ulong>(i1));
        const float3s d_rel = v3_sub(v3_sub(p1, xp1), v3_sub(p0, xp0));
        damp = a.gamma * v3_dot(n, d_rel);
    }

    const ulong e_idx = static_cast<ulong>(b) * a.E + ei;
    const float le_prev = a.lam_e[e_idx];
    const float denom = (1.0f + a.gamma) * w_sum + a.alpha_e;
    const float dl = -(c_val + a.alpha_e * le_prev + damp) / denom;
    a.lam_e[e_idx] = le_prev + dl;

    if (w0 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i0), v3_sub(p0, v3_mul(n, w0 * dl)));
    if (w1 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i1), v3_add(p1, v3_mul(n, w1 * dl)));
}

// ----------------------------------------------------------------------------
// 8. chrono_cloth_bend_color_f32 ("PPPPPPUUUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_bend_color_f32 {
    device float* pos;
    const device float* inv_mass;
    const device int* bends;
    const device float* bend_rest_angle;
    const device int* bend_color_ids;
    device float* lam_b;
    uint B;
    uint V;
    uint Nb;
    uint color_off;
    uint color_cnt;
    float alpha_b;
};

kernel void chrono_cloth_bend_color_f32(
    constant Args_chrono_cloth_bend_color_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.color_cnt;
    if (gid >= total) return;

    const uint b = gid / a.color_cnt;
    const uint k = gid - b * a.color_cnt;
    const uint qi = static_cast<uint>(a.bend_color_ids[a.color_off + k]);

    const int i0 = a.bends[qi * 4u + 0u];
    const int i1 = a.bends[qi * 4u + 1u];
    const int i2 = a.bends[qi * 4u + 2u];
    const int i3 = a.bends[qi * 4u + 3u];
    const float w0 = a.inv_mass[i0];
    const float w1 = a.inv_mass[i1];
    const float w2 = a.inv_mass[i2];
    const float w3 = a.inv_mass[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    const ulong v_base = static_cast<ulong>(b) * a.V;
    const float3s x0 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i0));
    const float3s x1 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i1));
    const float3s x2 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i2));
    const float3s x3 = csoft_ld3(a.pos, v_base + static_cast<ulong>(i3));

    const float3s p1 = v3_sub(x1, x0);
    const float3s p2 = v3_sub(x2, x0);
    const float3s p3 = v3_sub(x3, x0);

    const float3s n1_raw = v3_cross(p2, p1);
    const float3s n2_raw = v3_cross(p1, p3);
    const float l1 = sqrt(v3_dot(n1_raw, n1_raw));
    const float l2 = sqrt(v3_dot(n2_raw, n2_raw));
    if (l1 < 1e-10f || l2 < 1e-10f) return;

    const float inv_l1 = 1.0f / l1;
    const float inv_l2 = 1.0f / l2;
    const float3s n1 = v3_mul(n1_raw, inv_l1);
    const float3s n2 = v3_mul(n2_raw, inv_l2);

    const float d = clamp(v3_dot(n1, n2), -0.999999f, 0.999999f);
    const float c_val = acos(d) - a.bend_rest_angle[qi];
    if (fabs(c_val) < 1e-9f) return;

    const float inv_sin = rsqrt(max(1.0f - d * d, 1e-8f));

    const float3s q2 = v3_mul(v3_add(v3_cross(p1, n2), v3_mul(v3_cross(n1, p1), d)), inv_l1);
    const float3s q3 = v3_mul(v3_add(v3_cross(n1, p1), v3_mul(v3_cross(p1, n2), d)), inv_l2);
    const float3s q1a = v3_mul(v3_add(v3_cross(p2, n2), v3_mul(v3_cross(n1, p2), d)), -inv_l1);
    const float3s q1b = v3_mul(v3_add(v3_cross(n1, p3), v3_mul(v3_cross(p3, n2), d)), -inv_l2);
    const float3s q1 = v3_add(q1a, q1b);
    const float3s q0 = {-(q1.x + q2.x + q3.x), -(q1.y + q2.y + q3.y), -(q1.z + q2.z + q3.z)};

    const float3s g0 = v3_mul(q0, -inv_sin);
    const float3s g1 = v3_mul(q1, -inv_sin);
    const float3s g2 = v3_mul(q2, -inv_sin);
    const float3s g3 = v3_mul(q3, -inv_sin);

    const float w_sum = w0 * v3_dot(g0, g0) + w1 * v3_dot(g1, g1)
                      + w2 * v3_dot(g2, g2) + w3 * v3_dot(g3, g3);
    const float denom = w_sum + a.alpha_b;
    if (denom <= 1e-24f) return;

    const ulong b_idx = static_cast<ulong>(b) * a.Nb + qi;
    const float lb_prev = a.lam_b[b_idx];
    const float dl = -(c_val + a.alpha_b * lb_prev) / denom;
    a.lam_b[b_idx] = lb_prev + dl;

    if (w0 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i0), v3_add(x0, v3_mul(g0, w0 * dl)));
    if (w1 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i1), v3_add(x1, v3_mul(g1, w1 * dl)));
    if (w2 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i2), v3_add(x2, v3_mul(g2, w2 * dl)));
    if (w3 > 0.0f) csoft_st3(a.pos, v_base + static_cast<ulong>(i3), v3_add(x3, v3_mul(g3, w3 * dl)));
}

inline bool ccloth_is_adj_bsearch_mtl(
    const device int* adj_ids, int lo, int hi, int target)
{
    int len = hi - lo;
    if (len <= 0) return false;
    while (len > 1) {
        int half = len >> 1;
        int mid = lo + half;
        lo = (adj_ids[mid] <= target) ? mid : lo;
        len -= half;
    }
    return adj_ids[lo] == target;
}

// ----------------------------------------------------------------------------
// 9. chrono_cloth_self_contact_f32 ("PPPPPPUUUU")
// ----------------------------------------------------------------------------
struct Args_chrono_cloth_self_contact_f32 {
    const device float* pos;
    const device float* x_prev;
    const device float* inv_mass;
    const device int* adj_off;
    const device int* adj_ids;
    device float* dx_out;
    uint B;
    uint V;
    float thickness;
    float mu_k;
};

kernel void chrono_cloth_self_contact_f32(
    constant Args_chrono_cloth_self_contact_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;
    const float wi = a.inv_mass[v];
    if (wi <= 0.0f || a.thickness <= 1e-9f) {
        csoft_st3(a.dx_out, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});
        return;
    }

    const ulong v_base = static_cast<ulong>(b) * a.V;
    const float3s xi = csoft_ld3(a.pos, static_cast<ulong>(gid));
    const float3s xpi = csoft_ld3(a.x_prev, static_cast<ulong>(gid));
    const float h2 = a.thickness * a.thickness;
    const int a_beg = a.adj_off[v];
    const int a_end = a.adj_off[v + 1u];

    float3s acc = {0.0f, 0.0f, 0.0f};
    int hits = 0;

    for (uint j = 0u; j < a.V; ++j) {
        if (j == v) continue;
        const float3s xj = csoft_ld3(a.pos, v_base + j);
        const float3s diff = v3_sub(xj, xi);
        const float d2 = v3_dot(diff, diff);
        if (d2 >= h2) continue;

        if (ccloth_is_adj_bsearch_mtl(a.adj_ids, a_beg, a_end, static_cast<int>(j))) continue;

        const float wj = a.inv_mass[j];
        const float w_sum = wi + wj;
        if (w_sum <= 0.0f) continue;

        const float d = sqrt(max(d2, 1e-18f));
        const float3s n = (d > 1e-9f) ? v3_mul(diff, 1.0f / d) : float3s{0.0f, 0.0f, 1.0f};
        const float pen = a.thickness - d;
        const float corr = pen / w_sum;
        acc = v3_sub(acc, v3_mul(n, wi * corr));

        const float3s xpj = csoft_ld3(a.x_prev, v_base + j);
        const float3s d_rel = v3_sub(v3_sub(xj, xpj), v3_sub(xi, xpi));
        const float3s d_t = v3_sub(d_rel, v3_mul(n, v3_dot(d_rel, n)));
        const float dt_n = sqrt(v3_dot(d_t, d_t));
        if (dt_n > 1e-12f) {
            const float fric = min(0.5f * dt_n, a.mu_k * pen);
            acc = v3_add(acc, v3_mul(d_t, wi * fric / (dt_n * w_sum)));
        }
        ++hits;
    }

    if (hits > 1) {
        acc = v3_mul(acc, 1.0f / static_cast<float>(hits));
    }
    csoft_st3(a.dx_out, static_cast<ulong>(gid), acc);
}

// ============================================================================
// 10 & 11. Exact O(V) 27-Neighbor Spatial-Hash Cloth Self-Collision (Metal)
// ============================================================================
inline uint ccloth_shash_cell_mtl(int cx, int cy, int cz, uint mask) {
    const uint hx = static_cast<uint>(cx) * 73856093u;
    const uint hy = static_cast<uint>(cy) * 19349663u;
    const uint hz = static_cast<uint>(cz) * 83492791u;
    return (hx ^ hy ^ hz) & mask;
}

inline int ccloth_floor_cell_mtl(float v, float inv_cell) {
    const float s = v * inv_cell;
    int c = static_cast<int>(s);
    return (s < static_cast<float>(c)) ? (c - 1) : c;
}

struct ClothShashBuildArgs {
    const device float* pos;
    device atomic_int*  cell_head;
    device int*         vert_next;
    uint B, V, H;
    float inv_cell;
};

kernel void chrono_cloth_shash_build_f32(
    constant ClothShashBuildArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total || a.H == 0u) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;
    const float3s xi = csoft_ld3(a.pos, static_cast<ulong>(gid));
    const int cx = ccloth_floor_cell_mtl(xi.x, a.inv_cell);
    const int cy = ccloth_floor_cell_mtl(xi.y, a.inv_cell);
    const int cz = ccloth_floor_cell_mtl(xi.z, a.inv_cell);
    const uint bucket = ccloth_shash_cell_mtl(cx, cy, cz, a.H - 1u);

    const ulong h_idx = static_cast<ulong>(b) * a.H + bucket;
    const int prev = atomic_exchange_explicit(&a.cell_head[h_idx], static_cast<int>(v), memory_order_relaxed);
    a.vert_next[gid] = prev;
}

struct ClothShashContactArgs {
    const device float* pos;
    const device float* x_prev;
    const device float* inv_mass;
    const device int*   adj_off;
    const device int*   adj_ids;
    const device int*   cell_head;
    const device int*   vert_next;
    device float*       dx_out;
    uint B, V, H;
    float thickness, mu_k;
};

kernel void chrono_cloth_shash_contact_f32(
    constant ClothShashContactArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.V;
    if (gid >= total) return;

    const uint b = gid / a.V;
    const uint v = gid - b * a.V;
    const float wi = a.inv_mass[v];
    if (wi <= 0.0f || a.thickness <= 1e-9f || a.H == 0u) {
        csoft_st3(a.dx_out, static_cast<ulong>(gid), {0.0f, 0.0f, 0.0f});
        return;
    }

    const ulong v_base = static_cast<ulong>(b) * a.V;
    const ulong h_base = static_cast<ulong>(b) * a.H;
    const float3s xi = csoft_ld3(a.pos, static_cast<ulong>(gid));
    const float3s xpi = csoft_ld3(a.x_prev, static_cast<ulong>(gid));
    const float h2 = a.thickness * a.thickness;
    const float inv_cell = 1.0f / a.thickness;
    const int cx = ccloth_floor_cell_mtl(xi.x, inv_cell);
    const int cy = ccloth_floor_cell_mtl(xi.y, inv_cell);
    const int cz = ccloth_floor_cell_mtl(xi.z, inv_cell);
    const uint h_mask = a.H - 1u;
    const int a_beg = a.adj_off[v];
    const int a_end = a.adj_off[v + 1u];

    float3s acc = {0.0f, 0.0f, 0.0f};
    int hits = 0;

    for (int dz = -1; dz <= 1; ++dz) {
        const int nz = cz + dz;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = cy + dy;
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = cx + dx;
                const uint bucket = ccloth_shash_cell_mtl(nx, ny, nz, h_mask);
                for (int j = a.cell_head[h_base + bucket]; j >= 0; j = a.vert_next[v_base + static_cast<uint>(j)]) {
                    if (static_cast<uint>(j) == v) continue;
                    const float3s xj = csoft_ld3(a.pos, v_base + static_cast<uint>(j));
                    if (ccloth_floor_cell_mtl(xj.x, inv_cell) != nx ||
                        ccloth_floor_cell_mtl(xj.y, inv_cell) != ny ||
                        ccloth_floor_cell_mtl(xj.z, inv_cell) != nz) {
                        continue;
                    }
                    const float3s diff = v3_sub(xj, xi);
                    const float d2 = v3_dot(diff, diff);
                    if (d2 >= h2) continue;

                    if (ccloth_is_adj_bsearch_mtl(a.adj_ids, a_beg, a_end, j)) continue;

                    const float wj = a.inv_mass[j];
                    const float w_sum = wi + wj;
                    if (w_sum <= 0.0f) continue;

                    const float d = sqrt(max(d2, 1e-18f));
                    const float3s n = (d > 1e-9f) ? v3_mul(diff, 1.0f / d) : float3s{0.0f, 0.0f, 1.0f};
                    const float pen = a.thickness - d;
                    const float corr = pen / w_sum;
                    acc = v3_sub(acc, v3_mul(n, wi * corr));

                    const float3s xpj = csoft_ld3(a.x_prev, v_base + static_cast<uint>(j));
                    const float3s d_rel = v3_sub(v3_sub(xj, xpj), v3_sub(xi, xpi));
                    const float3s d_t = v3_sub(d_rel, v3_mul(n, v3_dot(d_rel, n)));
                    const float dt_n = sqrt(v3_dot(d_t, d_t));
                    if (dt_n > 1e-12f) {
                        const float fric = min(0.5f * dt_n, a.mu_k * pen);
                        acc = v3_add(acc, v3_mul(d_t, wi * fric / (dt_n * w_sum)));
                    }
                    ++hits;
                }
            }
        }
    }

    if (hits > 1) {
        acc = v3_mul(acc, 1.0f / static_cast<float>(hits));
    }
    csoft_st3(a.dx_out, static_cast<ulong>(gid), acc);
}
