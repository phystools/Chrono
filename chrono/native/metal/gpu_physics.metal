// metal/gpu_physics.metal — Project HyperSim World-Origin Featherstone ABA + Narrowphase + SPG + RecordContacts
// Apple Silicon Metal 3/4 (M1..M5+, compiled with MTLMathModeSafe for <= 0.50 mm MuJoCo parity!)

#pragma once

#include "chrono_metal_common.h"

inline void hs_st_f4(device float* p, float x, float y, float z, float w) {
    *reinterpret_cast<device float4*>(p) = float4(x, y, z, w);
}
inline float4 hs_ld_f4(const device float* p) {
    return *reinterpret_cast<const device float4*>(p);
}
inline void hs_st_f2(device float* p, float x, float y) {
    *reinterpret_cast<device float2*>(p) = float2(x, y);
}
inline float2 hs_ld_f2(const device float* p) {
    return *reinterpret_cast<const device float2*>(p);
}

inline device float* hs_conf_ptr_mtl(const device HsStateDev& S, uint e, int c) {
    const ulong w32 = static_cast<ulong>(e >> 5);
    const ulong l32 = static_cast<ulong>(e & 31u);
    return S.con_f + (((w32 * HS_MAX_CON + static_cast<ulong>(c)) << 5) + l32) * 16ul;
}
inline device int* hs_wsk_ptr_mtl(const device HsStateDev& S, uint e, int c) {
    const ulong w32 = static_cast<ulong>(e >> 5);
    const ulong l32 = static_cast<ulong>(e & 31u);
    return S.ws_key + ((w32 * HS_MAX_CON + static_cast<ulong>(c)) << 5) + l32;
}
inline device float* hs_wsl_ptr_mtl(const device HsStateDev& S, uint e, int c) {
    const ulong w32 = static_cast<ulong>(e >> 5);
    const ulong l32 = static_cast<ulong>(e & 31u);
    return S.ws_lam + (((w32 * HS_MAX_CON + static_cast<ulong>(c)) << 5) + l32) * 3ul;
}

inline ulong hs_bpad(uint B) {
    return static_cast<ulong>((B + 31u) & ~31u);
}
inline device uint* hs_spg_masks_ptr(const device HsStateDev& S) {
    return reinterpret_cast<device uint*>(S.spg_work);
}
inline device int* hs_spg_active_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device int*>(S.spg_work + hs_bpad(B) * 8ul);
}
inline device uint* hs_q5_ids_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device uint*>(S.spg_work + hs_bpad(B) * 9ul);
}
inline device uint* hs_q10_ids_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device uint*>(S.spg_work + hs_bpad(B) * 10ul);
}
inline device uint* hs_q21_ids_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device uint*>(S.spg_work + hs_bpad(B) * 11ul);
}
inline device uint* hs_q32_ids_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device uint*>(S.spg_work + hs_bpad(B) * 12ul);
}
inline device atomic_uint* hs_q_cnts_ptr(const device HsStateDev& S, uint B) {
    return reinterpret_cast<device atomic_uint*>(S.spg_work + hs_bpad(B) * 13ul);
}
inline uint hs_simd_ballot32(bool pred) {
    return static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}
inline void hs_sw32_push_q(
    bool pred, uint e, uint lane,
    device atomic_uint* q_cnt_ptr, device uint* q_ids)
{
    uint m = hs_simd_ballot32(pred);
    if (m != 0u) {
        const uint first = ctz(m);
        const uint total = popcount(m);
        uint base = 0u;
        if (lane == first) base = atomic_fetch_add_explicit(q_cnt_ptr, total, memory_order_relaxed);
        base = simd_broadcast(base, static_cast<ushort>(first));
        if (pred) {
            const uint rank = popcount(m & ((1u << lane) - 1u));
            q_ids[base + rank] = e;
        }
    }
}

struct Args_hypersim_aba_substep_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    uint B;
    uint e_off;
    uint e_end;
};

kernel void hypersim_aba_substep_f32(
    constant Args_hypersim_aba_substep_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    const bool skip_diag = ((a.e_end & 0x80000000u) != 0u);
    const uint e_end_lim = a.e_end & 0x7FFFFFFFu;
    uint e = a.e_off + gid.x;
    uint B = a.B;
    const bool valid_e = (e < e_end_lim && e < B);
    const device HsModelDev& M = *a.Mp;
    const device HsStateDev& S = *a.Sp;

    const int NB = M.nb;
    const int NU = (M.nq > 0) ? M.nu : HS_NU;
    const int NB6 = NB * 6, NB15 = NB * 15, NB21 = NB * 21;
    const bool is_free = (M.body_jnt_type[0] == 0);
    const int q0_off = is_free ? 7 : 0;
    const int v0_off = is_free ? 6 : 0;
    const int NR = (M.n_free_roots > 0) ? M.n_free_roots : (is_free ? 1 : 0);
    const float dt = M.dt;
    const float gz = (valid_e && S.dr_gravity_z) ? S.dr_gravity_z[e] : M.gravity_z;
    const float mass_sc = (valid_e && S.dr_mass_scale) ? S.dr_mass_scale[e] : 1.0f;
    const float motor_sc = (valid_e && S.dr_motor_scale) ? S.dr_motor_scale[e] : 1.0f;
    const float pd_sc = (valid_e && S.dr_pd_scale) ? S.dr_pd_scale[e] : 1.0f;
    const bool use_mask = (NB <= 128);
    const int NBR = (M.n_br_slots > 0 && M.body_br_slot != nullptr) ? M.n_br_slots : NB;
    const int NBR6 = NBR * 6, NBR21 = NBR * 21;
    const device int* m_br_s = (M.n_br_slots > 0 && M.body_br_slot != nullptr) ? M.body_br_slot : nullptr;
    const device int* m_qadr = M.body_qpos_adr;
    const device int* m_vadr = M.body_dof_adr;
    const device int* m_ridx = M.body_root_idx;

    const ulong w32 = static_cast<ulong>(e >> 5);
    const uint lane32 = e & 31u;
    const int NB3 = NB * 3, NB4 = NB * 4;
    device float* p_xpos  = S.xpos  + ((w32 * static_cast<ulong>(NB3))   << 5);
    device float* p_xquat = S.xquat + ((w32 * static_cast<ulong>(NB4))   << 5);
    device float* p_vel   = S.vel   + ((w32 * static_cast<ulong>(NB6))   << 5);
    device float* p_su    = S.U_aba + ((w32 * static_cast<ulong>(NB15))  << 5);
    device float* p_IA    = S.IA    + ((w32 * static_cast<ulong>(NBR21)) << 5);
    device float* p_pA    = S.pA    + ((w32 * static_cast<ulong>(NBR6))  << 5);
    device float* p_acc   = S.acc   + ((w32 * static_cast<ulong>(NBR6))  << 5);
    ulong sp_lo = 0ul, sp_hi = 0ul;
    float IAb[21];
    float pAb[6];
    float acc_prev[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (valid_e) {
    // PASS 1 (Forward 0..NB-1): Register-carried FK, World-Origin S_b, vel, c_bias ONLY
    int prev_b = -1;
    float3s x_prev = {0.0f, 0.0f, 0.0f};
    float4s q_prev = {1.0f, 0.0f, 0.0f, 0.0f};
    float v_prev[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < NB; ++b) {
        int p  = M.body_parent[b];
        int jt = M.body_jnt_type[b];
        float3s xb;
        float4s qb;
        float vb[6];

        if (p < 0) {
            if (jt == 0) {
                int qa = m_qadr ? m_qadr[b] : 0;
                int va = m_vadr ? m_vadr[b] : 0;
                xb = {SOA(S.qpos, qa + 0, B, e), SOA(S.qpos, qa + 1, B, e), SOA(S.qpos, qa + 2, B, e)};
                qb = q_norm({SOA(S.qpos, qa + 3, B, e), SOA(S.qpos, qa + 4, B, e), SOA(S.qpos, qa + 5, B, e), SOA(S.qpos, qa + 6, B, e)});
                SOA(S.qpos, qa + 3, B, e) = qb.w; SOA(S.qpos, qa + 4, B, e) = qb.x;
                SOA(S.qpos, qa + 5, B, e) = qb.y; SOA(S.qpos, qa + 6, B, e) = qb.z;

                float3s vp_w = {SOA(S.qvel, va + 0, B, e), SOA(S.qvel, va + 1, B, e), SOA(S.qvel, va + 2, B, e)};
                float3s w_loc = {SOA(S.qvel, va + 3, B, e), SOA(S.qvel, va + 4, B, e), SOA(S.qvel, va + 5, B, e)};
                float3s w_w = q_rot(qb, w_loc);
                float3s vO = v3_sub(vp_w, v3_cross(w_w, xb));
                vb[0] = w_w.x; vb[1] = w_w.y; vb[2] = w_w.z;
                vb[3] = vO.x;  vb[4] = vO.y;  vb[5] = vO.z;
            } else {
                xb = {M.body_pos[b*3+0], M.body_pos[b*3+1], M.body_pos[b*3+2]};
                float4s q_fixed = {M.body_quat[b*4+0], M.body_quat[b*4+1], M.body_quat[b*4+2], M.body_quat[b*4+3]};
                if (jt == 1) {
                    int j  = M.body_act_idx[b];
                    int qa = m_qadr ? m_qadr[b] : (q0_off + j);
                    int va = m_vadr ? m_vadr[b] : (v0_off + j);
                    float q_j = SOA(S.qpos, qa, B, e);
                    float qd_j = SOA(S.qvel, va, B, e);
                    float3s ax_loc = {M.jnt_axis[b*3+0], M.jnt_axis[b*3+1], M.jnt_axis[b*3+2]};
                    qb = q_norm(q_mul(q_fixed, q_from_axis_angle(ax_loc, q_j)));
                    float3s ax_w = q_rot(qb, ax_loc);
                    float3s tr_w = v3_cross(xb, ax_w);
                    device float* su_b = p_su + static_cast<ulong>(b) * 480ul;
                    P32(su_b, 0) = ax_w.x; P32(su_b, 1) = ax_w.y; P32(su_b, 2) = ax_w.z;
                    P32(su_b, 3) = tr_w.x; P32(su_b, 4) = tr_w.y; P32(su_b, 5) = tr_w.z;
                    vb[0] = ax_w.x * qd_j; vb[1] = ax_w.y * qd_j; vb[2] = ax_w.z * qd_j;
                    vb[3] = tr_w.x * qd_j; vb[4] = tr_w.y * qd_j; vb[5] = tr_w.z * qd_j;
                } else {
                    qb = q_norm(q_fixed);
                    for (int k = 0; k < 6; ++k) vb[k] = 0.0f;
                }
            }
        } else {
            float3s xp;
            float4s qp;
            float vp[6];
            if (p == prev_b) {
                xp = x_prev;
                qp = q_prev;
                for (int k = 0; k < 6; ++k) vp[k] = v_prev[k];
            } else {
                xp = {P32(p_xpos, p*3+0), P32(p_xpos, p*3+1), P32(p_xpos, p*3+2)};
                qp = {P32(p_xquat, p*4+0), P32(p_xquat, p*4+1), P32(p_xquat, p*4+2), P32(p_xquat, p*4+3)};
                for (int k = 0; k < 6; ++k) vp[k] = P32(p_vel, p*6 + k);
            }
            float3s bpos = {M.body_pos[b*3+0], M.body_pos[b*3+1], M.body_pos[b*3+2]};
            float4s bq   = {M.body_quat[b*4+0], M.body_quat[b*4+1], M.body_quat[b*4+2], M.body_quat[b*4+3]};

            xb = v3_add(xp, q_rot(qp, bpos));
            float4s q_fixed = q_mul(qp, bq);

            if (jt == 1) {
                int j  = M.body_act_idx[b];
                int qa = m_qadr ? m_qadr[b] : (q0_off + j);
                int va = m_vadr ? m_vadr[b] : (v0_off + j);
                float q_j = SOA(S.qpos, qa, B, e);
                float qd_j = SOA(S.qvel, va, B, e);
                float3s ax_loc = {M.jnt_axis[b*3+0], M.jnt_axis[b*3+1], M.jnt_axis[b*3+2]};
                qb = q_norm(q_mul(q_fixed, q_from_axis_angle(ax_loc, q_j)));
                float3s ax_w = q_rot(qb, ax_loc);
                float3s tr_w = v3_cross(xb, ax_w);
                device float* su_b = p_su + static_cast<ulong>(b) * 480ul;
                P32(su_b, 0) = ax_w.x; P32(su_b, 1) = ax_w.y; P32(su_b, 2) = ax_w.z;
                P32(su_b, 3) = tr_w.x; P32(su_b, 4) = tr_w.y; P32(su_b, 5) = tr_w.z;

                float3s vJw = v3_mul(ax_w, qd_j);
                float3s vJv = v3_mul(tr_w, qd_j);
                vb[0] = vp[0] + vJw.x; vb[1] = vp[1] + vJw.y; vb[2] = vp[2] + vJw.z;
                vb[3] = vp[3] + vJv.x; vb[4] = vp[4] + vJv.y; vb[5] = vp[5] + vJv.z;
            } else {
                qb = q_norm(q_fixed);
                for (int k = 0; k < 6; ++k) vb[k] = vp[k];
            }
        }

        P32(p_xpos, b*3+0) = xb.x; P32(p_xpos, b*3+1) = xb.y; P32(p_xpos, b*3+2) = xb.z;
        P32(p_xquat, b*4+0) = qb.w; P32(p_xquat, b*4+1) = qb.x; P32(p_xquat, b*4+2) = qb.y; P32(p_xquat, b*4+3) = qb.z;
        for (int k = 0; k < 6; ++k) {
            P32(p_vel, b*6 + k) = vb[k];
            v_prev[k] = vb[k];
        }
        x_prev = xb;
        q_prev = qb;
        prev_b = b;

        if (!use_mask) {
            for (int k = 0; k < 21; ++k) P32(p_IA, b*21 + k) = 0.0f;
            for (int k = 0; k < 6; ++k) {
                P32(p_pA, b*6 + k) = 0.0f;
                P32(p_acc, b*6 + k) = 0.0f;
            }
        }
    }

    // PASS 2 (Backward NB-1..0): Register-Carried Chain Elimination + Branch-Slot S.IA / S.acc!
    int carry_b = -1;
    float f_rnea[6];

    for (int b = NB - 1; b >= 0; --b) {
        const bool has_c = (carry_b == b);
        const bool has_s = (!use_mask) || ((b < 64) ? (((sp_lo >> b) & 1ul) != 0ul) : (((sp_hi >> (b - 64)) & 1ul) != 0ul));
        if (!has_c) {
            if (has_s) {
                const int sb = m_br_s ? m_br_s[b] : b;
                for (int k = 0; k < 21; ++k) IAb[k] = P32(p_IA, sb*21 + k);
                for (int k = 0; k < 6; ++k)  pAb[k] = P32(p_pA, sb*6 + k);
                if (!skip_diag) {
                    for (int k = 0; k < 6; ++k) f_rnea[k] = P32(p_acc, sb*6 + k);
                }
            } else {
                for (int k = 0; k < 21; ++k) IAb[k] = 0.0f;
                for (int k = 0; k < 6; ++k)  pAb[k] = 0.0f;
                if (!skip_diag) {
                    for (int k = 0; k < 6; ++k) f_rnea[k] = 0.0f;
                }
            }
        } else if (has_s) {
            const int sb = m_br_s ? m_br_s[b] : b;
            for (int k = 0; k < 21; ++k) IAb[k] += P32(p_IA, sb*21 + k);
            for (int k = 0; k < 6; ++k)  pAb[k] += P32(p_pA, sb*6 + k);
            if (!skip_diag) {
                for (int k = 0; k < 6; ++k) f_rnea[k] += P32(p_acc, sb*6 + k);
            }
        }

        float m = M.body_mass[b] * mass_sc;
        float3s wb = {0.0f, 0.0f, 0.0f}, vOb = {0.0f, 0.0f, 0.0f};
        if (m > 0.0f) {
            float3s xb = {P32(p_xpos, b*3+0), P32(p_xpos, b*3+1), P32(p_xpos, b*3+2)};
            float4s qb = {P32(p_xquat, b*4+0), P32(p_xquat, b*4+1), P32(p_xquat, b*4+2), P32(p_xquat, b*4+3)};
            float3s ipos = {M.body_ipos[b*3+0], M.body_ipos[b*3+1], M.body_ipos[b*3+2]};
            float4s iq   = {M.body_iquat[b*4+0], M.body_iquat[b*4+1], M.body_iquat[b*4+2], M.body_iquat[b*4+3]};
            float3s cw = v3_add(xb, q_rot(qb, ipos));

            float4s qiw = (iq.x == 0.0f && iq.y == 0.0f && iq.z == 0.0f) ? qb : q_norm(q_mul(qb, iq));
            float w = qiw.w, x = qiw.x, y = qiw.y, z = qiw.z;
            float r00 = 1.0f - 2.0f*(y*y + z*z), r01 = 2.0f*(x*y - w*z), r02 = 2.0f*(x*z + w*y);
            float r10 = 2.0f*(x*y + w*z), r11 = 1.0f - 2.0f*(x*x + z*z), r12 = 2.0f*(y*z - w*x);
            float r20 = 2.0f*(x*z - w*y), r21 = 2.0f*(y*z + w*x), r22 = 1.0f - 2.0f*(x*x + y*y);
            float ix = M.body_inertia[b*3+0] * mass_sc, iy = M.body_inertia[b*3+1] * mass_sc, iz = M.body_inertia[b*3+2] * mass_sc;

            float cx = cw.x, cy = cw.y, cz = cw.z;
            float c2 = cx*cx + cy*cy + cz*cz;
            float I00 = r00*r00*ix + r01*r01*iy + r02*r02*iz + m*(c2 - cx*cx);
            float I01 = r00*r10*ix + r01*r11*iy + r02*r12*iz - m*cx*cy;
            float I02 = r00*r20*ix + r01*r21*iy + r02*r22*iz - m*cx*cz;
            float I11 = r10*r10*ix + r11*r11*iy + r12*r12*iz + m*(c2 - cy*cy);
            float I12 = r10*r20*ix + r11*r21*iy + r12*r22*iz - m*cy*cz;
            float I22 = r20*r20*ix + r21*r21*iy + r22*r22*iz + m*(c2 - cz*cz);
            float mcx = m * cx, mcy = m * cy, mcz = m * cz;

            IAb[0]  += I00; IAb[1]  += I01; IAb[2]  += I02;
            IAb[4]  -= mcz; IAb[5]  += mcy;
            IAb[6]  += I11; IAb[7]  += I12;
            IAb[8]  += mcz; IAb[10] -= mcx;
            IAb[11] += I22;
            IAb[12] -= mcy; IAb[13] += mcx;
            IAb[15] += m;   IAb[18] += m;   IAb[20] += m;

            wb  = {P32(p_vel, b*6+0), P32(p_vel, b*6+1), P32(p_vel, b*6+2)};
            vOb = {P32(p_vel, b*6+3), P32(p_vel, b*6+4), P32(p_vel, b*6+5)};
            float3s Iv_a = {
                I00*wb.x + I01*wb.y + I02*wb.z + mcy*vOb.z - mcz*vOb.y,
                I01*wb.x + I11*wb.y + I12*wb.z + mcz*vOb.x - mcx*vOb.z,
                I02*wb.x + I12*wb.y + I22*wb.z + mcx*vOb.y - mcy*vOb.x
            };
            float3s Iv_v = {
                m*vOb.x + mcz*wb.y - mcy*wb.z,
                m*vOb.y + mcx*wb.z - mcz*wb.x,
                m*vOb.z + mcy*wb.x - mcx*wb.y
            };
            float3s pa_a = v3_add(v3_cross(wb, Iv_a), v3_cross(vOb, Iv_v));
            float3s pa_v = v3_cross(wb, Iv_v);

            float mgz = m * gz;
            float r0 = pa_a.x - cy * mgz;
            float r1 = pa_a.y + cx * mgz;
            float r2 = pa_a.z;
            float r3 = pa_v.x;
            float r4 = pa_v.y;
            float r5 = pa_v.z - mgz;
            pAb[0] += r0; pAb[1] += r1; pAb[2] += r2; pAb[3] += r3; pAb[4] += r4; pAb[5] += r5;
            if (M.physics_mode != 0) {
                float rho = S.dr_air_density ? S.dr_air_density[e] : M.air_density;
                if (rho > 0.0f && M.aero_drag_cd > 0.0f) {
                    float area = M.body_aero_area ? M.body_aero_area[b] : 0.02f;
                    float wx = S.dr_wind_vel ? SOA(S.dr_wind_vel, 0, B, e) : M.wind_vel[0];
                    float wy = S.dr_wind_vel ? SOA(S.dr_wind_vel, 1, B, e) : M.wind_vel[1];
                    float wz = S.dr_wind_vel ? SOA(S.dr_wind_vel, 2, B, e) : M.wind_vel[2];
                    float3s v_com = v3_add(vOb, v3_cross(wb, cw));
                    float3s v_rel = {v_com.x - wx, v_com.y - wy, v_com.z - wz};
                    float v2 = v3_dot(v_rel, v_rel);
                    float coeff = (0.5f * M.aero_drag_cd * sqrt(v2) + 0.01f) * rho * area;
                    float3s fd_neg = v3_mul(v_rel, coeff);
                    float3s td_neg = v3_cross(cw, fd_neg);
                    pAb[0] += td_neg.x; pAb[1] += td_neg.y; pAb[2] += td_neg.z;
                    pAb[3] += fd_neg.x; pAb[4] += fd_neg.y; pAb[5] += fd_neg.z;
                }
            }
            if (!skip_diag) {
                f_rnea[0] += r0; f_rnea[1] += r1; f_rnea[2] += r2; f_rnea[3] += r3; f_rnea[4] += r4; f_rnea[5] += r5;
            }
        }

        int p = M.body_parent[b];
        int jt = M.body_jnt_type[b];
        if (jt == 1) {
            int j  = M.body_act_idx[b];
            int qa = m_qadr ? m_qadr[b] : (q0_off + j);
            int va = m_vadr ? m_vadr[b] : (v0_off + j);
            device float* su_b = p_su + static_cast<ulong>(b) * 480ul;
            float Sb[6];
            for (int k = 0; k < 6; ++k) Sb[k] = P32(su_b, k);
            if (!skip_diag) {
                SOA(S.qfrc_bias, va, B, e) =
                    Sb[0]*f_rnea[0] + Sb[1]*f_rnea[1] + Sb[2]*f_rnea[2] +
                    Sb[3]*f_rnea[3] + Sb[4]*f_rnea[4] + Sb[5]*f_rnea[5];
            }

            float q_j = SOA(S.qpos, qa, B, e);
            if (S.dr_joint_offset != nullptr) q_j += SOA(S.dr_joint_offset, j, B, e);
            float qd_j = SOA(S.qvel, va, B, e);
            bool is_hand_j = (NU == HS_NU) && ((j >= 22 && j < 44) || (j >= 51 && j < 73));
            float f_sc = (is_hand_j && S.dr_finger_scale) ? S.dr_finger_scale[e] : 1.0f;
            float kp_j = M.kp[j] * pd_sc * f_sc;
            float kd_j = M.kd[j] * pd_sc * f_sc;
            float err_q = SOA(S.ctrl, j, B, e) - q_j;
            if (M.physics_mode != 0 && M.motor_backlash != nullptr) {
                err_q = hs_backlash_deadzone_mtl(err_q, M.motor_backlash[j]);
            }
            float raw_act = kp_j * err_q - kd_j * qd_j;
            float tlim = M.tau_lim[j] * f_sc * motor_sc;
            float jlim = M.jnt_tau_lim ? (M.jnt_tau_lim[j] * f_sc * motor_sc) : tlim;
            float eff_lim = fmin(tlim, jlim);
            float tau_jnt;
            if (M.physics_mode != 0) {
                float th_sc = M.motor_thermal_scale ? M.motor_thermal_scale[j] : 1.0f;
                float om_max = M.motor_omega_max ? M.motor_omega_max[j] : 0.0f;
                tau_jnt = hs_motor_envelope_mtl(eff_lim, th_sc, om_max, qd_j, raw_act);
            } else {
                tau_jnt = hs_clampf(raw_act, -eff_lim, eff_lim);
            }
            if (!skip_diag) {
                SOA(S.act_force, j, B, e) = (M.physics_mode != 0) ? tau_jnt : hs_clampf(raw_act, -tlim, tlim);
            }

            float st_pa = Sb[0]*pAb[0] + Sb[1]*pAb[1] + Sb[2]*pAb[2] + Sb[3]*pAb[3] + Sb[4]*pAb[4] + Sb[5]*pAb[5];
            float tau_fric = M.damping[j] * qd_j;
            if (M.physics_mode != 0 && M.motor_coulomb_fric != nullptr) {
                float fc = M.motor_coulomb_fric[j];
                if (fc > 0.0f) tau_fric += fc * qd_j * rsqrt(qd_j * qd_j + 1e-4f);
            }
            float tau_net = tau_jnt - tau_fric;
            float kd_impl = M.damping[j] + ((fabs(raw_act) < eff_lim) ? kd_j : 0.0f);

            float U[6];
            sym6_matvec(IAb, Sb, U);
            float D = Sb[0]*U[0] + Sb[1]*U[1] + Sb[2]*U[2] + Sb[3]*U[3] + Sb[4]*U[4] + Sb[5]*U[5]
                      + M.armature[j] + dt * kd_impl;
            float Dinv = 1.0f / fmax(D, 1e-6f);
            float u_d = (tau_net - st_pa) * Dinv;
            for (int k = 0; k < 6; ++k) P32(su_b, 6 + k) = U[k] * Dinv;
            P32(su_b, 12) = Dinv;
            P32(su_b, 14) = u_d;

            if (p >= 0) {
                int idx = 0;
                for (int r = 0; r < 6; ++r) {
                    float ur_d = U[r] * Dinv;
                    for (int c = r; c < 6; ++c) {
                        IAb[idx] = fma(-ur_d, U[c], IAb[idx]);
                        ++idx;
                    }
                }
                if (m <= 0.0f) {
                    wb  = {P32(p_vel, b*6+0), P32(p_vel, b*6+1), P32(p_vel, b*6+2)};
                    vOb = {P32(p_vel, b*6+3), P32(p_vel, b*6+4), P32(p_vel, b*6+5)};
                }
                float3s vJw = {Sb[0] * qd_j, Sb[1] * qd_j, Sb[2] * qd_j};
                float3s vJv = {Sb[3] * qd_j, Sb[4] * qd_j, Sb[5] * qd_j};
                float3s cb_w = v3_cross(wb, vJw);
                float3s cb_v = v3_add(v3_cross(wb, vJv), v3_cross(vOb, vJw));
                float cb[6] = {cb_w.x, cb_w.y, cb_w.z, cb_v.x, cb_v.y, cb_v.z};
                float Icb[6];
                sym6_matvec(IAb, cb, Icb);
                for (int k = 0; k < 6; ++k) pAb[k] += Icb[k] + U[k] * u_d;
            }
        }

        if (p >= 0 && p == b - 1) {
            carry_b = p;
        } else {
            const int dst = (p >= 0) ? p : ((jt == 0) ? b : -1);
            if (dst >= 0) {
                const int sp = m_br_s ? m_br_s[dst] : dst;
                const bool p_sp = (p >= 0) && ((!use_mask) || ((dst < 64) ? (((sp_lo >> dst) & 1ul) != 0ul) : (((sp_hi >> (dst - 64)) & 1ul) != 0ul)));
                if (p_sp) {
                    for (int k = 0; k < 21; ++k) P32(p_IA, sp*21 + k) += IAb[k];
                    for (int k = 0; k < 6; ++k)  P32(p_pA, sp*6 + k)  += pAb[k];
                    if (!skip_diag) {
                        for (int k = 0; k < 6; ++k) P32(p_acc, sp*6 + k) += f_rnea[k];
                    }
                } else {
                    for (int k = 0; k < 21; ++k) P32(p_IA, sp*21 + k) = IAb[k];
                    for (int k = 0; k < 6; ++k)  P32(p_pA, sp*6 + k)  = pAb[k];
                    if (p >= 0 && !skip_diag) {
                        for (int k = 0; k < 6; ++k) P32(p_acc, sp*6 + k) = f_rnea[k];
                    }
                    if (p >= 0) {
                        if (dst < 64) sp_lo |= (1ul << dst);
                        else sp_hi |= (1ul << (dst - 64));
                    }
                }
            }
            carry_b = -1;
        }
    }

    } // end if (valid_e) Pass 1 + Pass 2

    if (!valid_e) return;

    // PASS 2b (Post-Pass-2 Free-Root Cholesky Solve)
    if (NR > 0) {
        device float* p_IA_r = S.IA + ((w32 * static_cast<ulong>(NBR21)) << 5);
        device float* p_pA_r = S.pA + ((w32 * static_cast<ulong>(NBR6))  << 5);
        for (int r = 0; r < NR; ++r) {
            int rb = M.free_root_body ? M.free_root_body[r] : 0;
            int va = m_vadr ? m_vadr[rb] : 0;
            const int sb = m_br_s ? m_br_s[rb] : rb;
            device float* p_Lroot_er = S.L_root
                + (((w32 * static_cast<ulong>(NR) + static_cast<ulong>(r)) * 21ul) << 5)
                + static_cast<ulong>(lane32) * 21ul;
            device float* su_rb = p_su + static_cast<ulong>(rb) * 480ul;
            float IAr[21], rhs_r[6], acc_r[6];
            for (int k = 0; k < 21; ++k) IAr[k] = P32(p_IA_r, sb*21 + k);
            for (int k = 0; k < 6; ++k)  rhs_r[k] = -P32(p_pA_r, sb*6 + k);
            sym6_cholesky_factor(IAr, IAr);
            sym6_cholesky_solve_L(IAr, rhs_r, acc_r);
            for (int k = 0; k < 21; ++k) p_Lroot_er[k] = IAr[k];
            for (int k = 0; k < 6; ++k)  P32(su_rb, 6 + k) = acc_r[k];
            for (int k = 0; k < 6; ++k)  P32(p_acc, sb*6 + k) = acc_r[k];

            float3s xr  = {P32(p_xpos, rb*3+0), P32(p_xpos, rb*3+1), P32(p_xpos, rb*3+2)};
            float4s qr  = {P32(p_xquat, rb*4+0), P32(p_xquat, rb*4+1), P32(p_xquat, rb*4+2), P32(p_xquat, rb*4+3)};
            float3s wr  = {P32(p_vel, rb*6+0), P32(p_vel, rb*6+1), P32(p_vel, rb*6+2)};
            float3s vpr = {SOA(S.qvel, va + 0, B, e), SOA(S.qvel, va + 1, B, e), SOA(S.qvel, va + 2, B, e)};
            float3s alpha0   = {acc_r[0], acc_r[1], acc_r[2]};
            float3s a0_O     = {acc_r[3], acc_r[4], acc_r[5]};
            float3s a_pelvis = v3_add(a0_O, v3_add(v3_cross(alpha0, xr), v3_cross(wr, vpr)));
            float3s alpha_loc = q_rot_inv(qr, alpha0);

            SOA(S.qvel, va + 0, B, e) += dt * a_pelvis.x;
            SOA(S.qvel, va + 1, B, e) += dt * a_pelvis.y;
            SOA(S.qvel, va + 2, B, e) += dt * a_pelvis.z;
            SOA(S.qvel, va + 3, B, e) += dt * alpha_loc.x;
            SOA(S.qvel, va + 4, B, e) += dt * alpha_loc.y;
            SOA(S.qvel, va + 5, B, e) += dt * alpha_loc.z;
        }
    }

    // PASS 3 (Forward 0..NB-1): Register-Carried vel_prev + acc_prev + Branch-Slot S.acc!
    float vel_prev[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < NB; ++b) {
        int p  = M.body_parent[b];
        int jt = M.body_jnt_type[b];
        if (p < 0 && jt == 0) {
            device float* su_rb = p_su + static_cast<ulong>(b) * 480ul;
            for (int k = 0; k < 6; ++k) acc_prev[k] = P32(su_rb, 6 + k);
            for (int k = 0; k < 6; ++k) vel_prev[k] = P32(p_vel, b*6 + k);
            continue;
        }
        float apc[6], vp[6];
        if (p < 0) {
            for (int k = 0; k < 6; ++k) { apc[k] = 0.0f; vp[k] = 0.0f; }
        } else if (p == b - 1) {
            for (int k = 0; k < 6; ++k) { apc[k] = acc_prev[k]; vp[k] = vel_prev[k]; }
        } else {
            const int sp = m_br_s ? m_br_s[p] : p;
            for (int k = 0; k < 6; ++k) { apc[k] = P32(p_acc, sp*6 + k); vp[k] = P32(p_vel, p*6 + k); }
        }
        if (jt == 1) {
            int j  = M.body_act_idx[b];
            int va = m_vadr ? m_vadr[b] : (v0_off + j);
            device float* su_b = p_su + static_cast<ulong>(b) * 480ul;
            float Sb[6], Ud[6];
            for (int k = 0; k < 6; ++k) Sb[k] = P32(su_b, k);
            for (int k = 0; k < 6; ++k) Ud[k] = P32(su_b, 6 + k);
            float qd_j = SOA(S.qvel, va, B, e);
            float3s wp  = {vp[0], vp[1], vp[2]};
            float3s vOp = {vp[3], vp[4], vp[5]};
            float3s vJw = {Sb[0] * qd_j, Sb[1] * qd_j, Sb[2] * qd_j};
            float3s vJv = {Sb[3] * qd_j, Sb[4] * qd_j, Sb[5] * qd_j};
            float3s cb_w = v3_cross(wp, vJw);
            float3s cb_v = v3_add(v3_cross(wp, vJv), v3_cross(vOp, vJw));
            apc[0] += cb_w.x; apc[1] += cb_w.y; apc[2] += cb_w.z;
            apc[3] += cb_v.x; apc[4] += cb_v.y; apc[5] += cb_v.z;
            vel_prev[0] = vp[0] + vJw.x; vel_prev[1] = vp[1] + vJw.y; vel_prev[2] = vp[2] + vJw.z;
            vel_prev[3] = vp[3] + vJv.x; vel_prev[4] = vp[4] + vJv.y; vel_prev[5] = vp[5] + vJv.z;
            float dot_u = 0.0f;
            for (int k = 0; k < 6; ++k) dot_u = fma(Ud[k], apc[k], dot_u);
            float qdd = hs_clampf(P32(su_b, 14) - dot_u, -2000.0f, 2000.0f);
            for (int k = 0; k < 6; ++k) acc_prev[k] = fma(Sb[k], qdd, apc[k]);
            float qv_free = qd_j + dt * qdd;
            SOA(S.qvel, va, B, e) = qv_free;
            P32(su_b, 13) = qv_free;
        } else {
            for (int k = 0; k < 6; ++k) { acc_prev[k] = apc[k]; vel_prev[k] = vp[k]; }
        }
        const bool b_sp = (!use_mask) || ((b < 64) ? (((sp_lo >> b) & 1ul) != 0ul) : (((sp_hi >> (b - 64)) & 1ul) != 0ul));
        if (b_sp || (p < 0 && m_br_s != nullptr && m_br_s[b] >= 0)) {
            const int sb = m_br_s ? m_br_s[b] : b;
            if (sb >= 0) {
                for (int k = 0; k < 6; ++k) P32(p_acc, sb*6 + k) = acc_prev[k];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Analytical Narrowphase Helpers (Lambda-Free Idiomatic MSL!)
// ---------------------------------------------------------------------------
inline float sphere_vs_obb_mtl(
    float3s p_w, float r,
    float3s bc, float4s bq, float3s bh,
    thread float3s& n_w, thread float3s& cp_w)
{
    float3s d_w = v3_sub(p_w, bc);
    float3s p_l = q_rot_inv(bq, d_w);
    float3s q_l = {hs_clampf(p_l.x, -bh.x, bh.x), hs_clampf(p_l.y, -bh.y, bh.y), hs_clampf(p_l.z, -bh.z, bh.z)};
    float3s diff = v3_sub(p_l, q_l);
    float d2 = v3_dot(diff, diff);
    if (d2 >= r * r) return -1.0f;

    float3s n_l;
    float depth;
    if (d2 > 1e-12f) {
        float dist = sqrt(d2);
        n_l = v3_mul(diff, 1.0f / dist);
        depth = r - dist;
    } else {
        float px = bh.x - fabs(p_l.x);
        float py = bh.y - fabs(p_l.y);
        float pz = bh.z - fabs(p_l.z);
        if (px <= py && px <= pz) {
            n_l = {(p_l.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f};
            depth = r + px;
        } else if (py <= pz) {
            n_l = {0.0f, (p_l.y >= 0.0f) ? 1.0f : -1.0f, 0.0f};
            depth = r + py;
        } else {
            n_l = {0.0f, 0.0f, (p_l.z >= 0.0f) ? 1.0f : -1.0f};
            depth = r + pz;
        }
    }
    n_w = q_rot(bq, n_l);
    cp_w = v3_sub(p_w, v3_mul(n_w, r - 0.5f * depth));
    return depth;
}

inline void eval_cap_obb_gh(float3s c_l, float3s u_l, float3s bh, float s, thread float& g_out, thread float& h_out) {
    float px = c_l.x + s * u_l.x;
    float py = c_l.y + s * u_l.y;
    float pz = c_l.z + s * u_l.z;
    float dx = px - hs_clampf(px, -bh.x, bh.x);
    float dy = py - hs_clampf(py, -bh.y, bh.y);
    float dz = pz - hs_clampf(pz, -bh.z, bh.z);
    g_out = dx * u_l.x + dy * u_l.y + dz * u_l.z;
    h_out = ((dx != 0.0f) ? (u_l.x * u_l.x) : 0.0f)
          + ((dy != 0.0f) ? (u_l.y * u_l.y) : 0.0f)
          + ((dz != 0.0f) ? (u_l.z * u_l.z) : 0.0f);
}

inline float rob_geom_vs_obb_mtl(
    int gtype, float3s gpos, float4s gquat, float3s zax_w, float3s gsz,
    float3s dc, float3s bc, float4s bq, float3s bh,
    thread float3s& best_n, thread float3s& best_cp)
{
    if (gtype == 2) return sphere_vs_obb_mtl(gpos, gsz.x, bc, bq, bh, best_n, best_cp);

    float best_d = -1.0f;
    if (gtype == 3 || gtype == 5) {
        float rad = gsz.x;
        float3s c_l = q_rot_inv(bq, dc);
        float3s u_l = q_rot_inv(bq, zax_w);
        if (fabs(c_l.x) >= bh.x + fabs(u_l.x) + rad ||
            fabs(c_l.y) >= bh.y + fabs(u_l.y) + rad ||
            fabs(c_l.z) >= bh.z + fabs(u_l.z) + rad) return -1.0f;

        float g_lo, h_lo, g_hi, h_hi;
        eval_cap_obb_gh(c_l, u_l, bh, -1.0f, g_lo, h_lo);
        eval_cap_obb_gh(c_l, u_l, bh,  1.0f, g_hi, h_hi);
        float s_opt = 0.0f;
        if (g_lo > 0.0f) {
            s_opt = -1.0f;
        } else if (g_hi < 0.0f) {
            s_opt = 1.0f;
        } else {
            float lo = -1.0f, hi = 1.0f, s = 0.0f;
            for (int it = 0; it < 7; ++it) {
                float g, h;
                eval_cap_obb_gh(c_l, u_l, bh, s, g, h);
                if (fabs(g) < 1e-8f) { s_opt = s; break; }
                if (g < 0.0f) lo = s; else hi = s;
                float sn = (h > 1e-12f) ? (s - g / h) : (0.5f * (lo + hi));
                s = (sn > lo && sn < hi) ? sn : (0.5f * (lo + hi));
                s_opt = s;
            }
        }
        float3s p_l = {c_l.x + s_opt * u_l.x, c_l.y + s_opt * u_l.y, c_l.z + s_opt * u_l.z};
        float3s q_l = {hs_clampf(p_l.x, -bh.x, bh.x), hs_clampf(p_l.y, -bh.y, bh.y), hs_clampf(p_l.z, -bh.z, bh.z)};
        float3s diff = v3_sub(p_l, q_l);
        float d2 = v3_dot(diff, diff);
        if (d2 >= rad * rad) return -1.0f;

        float3s n_l;
        float depth;
        if (d2 > 1e-12f) {
            float dist = sqrt(d2);
            n_l = v3_mul(diff, 1.0f / dist);
            depth = rad - dist;
        } else {
            float px = bh.x - fabs(p_l.x);
            float py = bh.y - fabs(p_l.y);
            float pz = bh.z - fabs(p_l.z);
            if (px <= py && px <= pz) {
                n_l = {(p_l.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f};
                depth = rad + px;
            } else if (py <= pz) {
                n_l = {0.0f, (p_l.y >= 0.0f) ? 1.0f : -1.0f, 0.0f};
                depth = rad + py;
            } else {
                n_l = {0.0f, 0.0f, (p_l.z >= 0.0f) ? 1.0f : -1.0f};
                depth = rad + pz;
            }
        }
        float3s p_w = v3_add(gpos, v3_mul(zax_w, s_opt));
        best_n = q_rot(bq, n_l);
        best_cp = v3_sub(p_w, v3_mul(best_n, rad - 0.5f * depth));
        return depth;
    }

    float r_min = fmin(gsz.x, fmin(gsz.y, gsz.z));
    float3s ex = {gsz.x - r_min, gsz.y - r_min, gsz.z - r_min};
    float3s ax = q_rot(gquat, {ex.x, 0.0f, 0.0f});
    float3s ay = q_rot(gquat, {0.0f, ex.y, 0.0f});
    float3s az = q_rot(gquat, {0.0f, 0.0f, ex.z});
    for (int ci = 0; ci < 8; ++ci) {
        float sx = (ci & 1) ? 1.0f : -1.0f;
        float sy = (ci & 2) ? 1.0f : -1.0f;
        float sz = (ci & 4) ? 1.0f : -1.0f;
        float3s pt = v3_add(gpos, v3_add(v3_mul(ax, sx), v3_add(v3_mul(ay, sy), v3_mul(az, sz))));
        float3s n_w, cp_w;
        float d = sphere_vs_obb_mtl(pt, r_min, bc, bq, bh, n_w, cp_w);
        if (d > best_d) { best_d = d; best_n = n_w; best_cp = cp_w; }
    }
    return best_d;
}

inline float rob_geom_vs_floor_mtl(
    int gtype, float3s gpos, float4s gquat, float3s gsz, float floor_z,
    thread float3s& best_cp)
{
    float min_z = gpos.z;
    float3s low_p = gpos;
    if (gtype == 2) {
        min_z = gpos.z - gsz.x;
        low_p = {gpos.x, gpos.y, floor_z};
    } else if (gtype == 3 || gtype == 5) {
        float3s zax = q_rot(gquat, {0.0f, 0.0f, gsz.y});
        float3s ep = (zax.z >= 0.0f) ? v3_sub(gpos, zax) : v3_add(gpos, zax);
        min_z = ep.z - gsz.x;
        low_p = {ep.x, ep.y, floor_z};
    } else {
        float3s ax = q_rot(gquat, {gsz.x, 0.0f, 0.0f});
        float3s ay = q_rot(gquat, {0.0f, gsz.y, 0.0f});
        float3s az = q_rot(gquat, {0.0f, 0.0f, gsz.z});
        float3s off = {
            (ax.z > 0.0f ? -ax.x : ax.x) + (ay.z > 0.0f ? -ay.x : ay.x) + (az.z > 0.0f ? -az.x : az.x),
            (ax.z > 0.0f ? -ax.y : ax.y) + (ay.z > 0.0f ? -ay.y : ay.y) + (az.z > 0.0f ? -az.y : az.y),
            -(fabs(ax.z) + fabs(ay.z) + fabs(az.z))
        };
        min_z = gpos.z + off.z;
        low_p = {gpos.x + off.x, gpos.y + off.y, floor_z};
    }
    float depth = floor_z - min_z;
    best_cp = low_p;
    return (depth > 0.0f) ? depth : -1.0f;
}

inline void build_tangent_basis_mtl(float3s n, thread float3s& t1, thread float3s& t2) {
    float3s ref = (fabs(n.z) < 0.9f) ? float3s{0.0f, 0.0f, 1.0f} : float3s{1.0f, 0.0f, 0.0f};
    t1 = v3_cross(ref, n);
    float inv = rsqrt(fmax(v3_dot(t1, t1), 1e-12f));
    t1 = v3_mul(t1, inv);
    t2 = v3_cross(n, t1);
}

struct HsConAcc {
    int   nc;
    int   min_i;
    float min_sc;
};

inline void push_con_mtl(
    const device HsStateDev& S, uint B, uint e, thread HsConAcc& acc,
    int b, int g, int etag, float3s cp, float3s nw, float depth, float mu, float4 c3)
{
    (void)B;
    if (depth <= 0.0f) return;
    const float new_sc = depth + ((etag >= 0) ? 0.05f : 0.0f);
    int slot = acc.nc;
    if (acc.nc >= HS_MAX_CON) {
        if (new_sc <= acc.min_sc) return;
        if (acc.min_i < 0) {
            int min_i = 0;
            device float* cf0 = hs_conf_ptr_mtl(S, e, 0);
            float min_score = cf0[3] + ((hs_unpack_etag_mtl(as_type<uint>(cf0[8])) >= 0) ? 0.05f : 0.0f);
            for (int k = 1; k < HS_MAX_CON; ++k) {
                device float* cfk = hs_conf_ptr_mtl(S, e, k);
                float sc = cfk[3] + ((hs_unpack_etag_mtl(as_type<uint>(cfk[8])) >= 0) ? 0.05f : 0.0f);
                if (sc < min_score) { min_score = sc; min_i = k; }
            }
            acc.min_sc = min_score;
            acc.min_i  = min_i;
            if (new_sc <= min_score) return;
        }
        slot = acc.min_i;
        acc.min_i = -1;
    } else {
        if (acc.min_i < 0 || new_sc < acc.min_sc) {
            acc.min_sc = new_sc;
            acc.min_i  = slot;
        }
        acc.nc += 1;
    }
    device float* cf = hs_conf_ptr_mtl(S, e, slot);
    *(device float4*)(cf + 0)  = float4(cp.x, cp.y, cp.z, depth);
    *(device float4*)(cf + 4)  = float4(nw.x, nw.y, nw.z, mu);
    cf[8] = as_type<float>(hs_pack_ci_mtl(b, g, etag));
    *(device float4*)(cf + 12) = c3;
}

inline void box_vs_floor_mtl(
    const device HsStateDev& S, uint B, uint e, thread HsConAcc& acc,
    int b, int g, float3s gpos, float4s gquat, float3s gsz, float fl_z, float mu,
    float margin, const device float* sr, const device float* si, float dt)
{
    float3s ax = q_rot(gquat, {gsz.x, 0.0f, 0.0f});
    float3s ay = q_rot(gquat, {0.0f, gsz.y, 0.0f});
    float3s az = q_rot(gquat, {0.0f, 0.0f, gsz.z});
    float az_a = fabs(az.z), ay_a = fabs(ay.z), ax_a = fabs(ax.z);
    float3s n_ax, u_ax, v_ax;
    if (az_a >= ax_a && az_a >= ay_a) {
        n_ax = (az.z >= 0.0f) ? float3s{-az.x, -az.y, -az.z} : az;
        u_ax = ax; v_ax = ay;
    } else if (ay_a >= ax_a) {
        n_ax = (ay.z >= 0.0f) ? float3s{-ay.x, -ay.y, -ay.z} : ay;
        u_ax = ax; v_ax = az;
    } else {
        n_ax = (ax.z >= 0.0f) ? float3s{-ax.x, -ax.y, -ax.z} : ax;
        u_ax = ay; v_ax = az;
    }
    float3s base = v3_add(gpos, n_ax);
    for (int ci = 0; ci < 4; ++ci) {
        float su = (ci & 1) ? 1.0f : -1.0f;
        float sv = (ci & 2) ? 1.0f : -1.0f;
        float3s pt = v3_add(base, v3_add(v3_mul(u_ax, su), v3_mul(v_ax, sv)));
        float pen = fl_z - pt.z;
        float d = pen + margin;
        if (d > 0.0f) {
            float4 c3 = (sr && si)
                ? hs_make_c3_mujoco_mtl(-1, sr[0], sr[1], si[0], si[1], si[2], si[3], si[4], dt, d)
                : hs_make_c3_legacy_mtl(-1);
            push_con_mtl(S, B, e, acc, b, g, HS_ENV_FLOOR, {pt.x, pt.y, fl_z - 0.5f * pen}, {0.0f, 0.0f, 1.0f}, d, mu, c3);
        }
    }
}

struct BoxObbHitMtl { float d; float3s n; float3s cp; };

inline void closest_pts_seg_seg_mtl(
    float3s p1, float3s d1, float3s p2, float3s d2,
    thread float& s1_out, thread float& s2_out)
{
    float3s r = v3_sub(p1, p2);
    float a = v3_dot(d1, d1);
    float e = v3_dot(d2, d2);
    float f = v3_dot(d2, r);
    float s = 0.0f, t = 0.0f;
    if (a <= 1e-12f && e <= 1e-12f) {
        s = 0.0f; t = 0.0f;
    } else if (a <= 1e-12f) {
        s = 0.0f;
        t = hs_clampf(f / e, -1.0f, 1.0f);
    } else {
        float c = v3_dot(d1, r);
        if (e <= 1e-12f) {
            t = 0.0f;
            s = hs_clampf(-c / a, -1.0f, 1.0f);
        } else {
            float b = v3_dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > 1e-12f) ? hs_clampf((b * f - c * e) / denom, -1.0f, 1.0f) : 0.0f;
            float tnom = b * s + f;
            if (tnom < -e) {
                t = -1.0f;
                s = hs_clampf((-b - c) / a, -1.0f, 1.0f);
            } else if (tnom > e) {
                t = 1.0f;
                s = hs_clampf((b - c) / a, -1.0f, 1.0f);
            } else {
                t = tnom / e;
            }
        }
    }
    s1_out = s;
    s2_out = t;
}

inline BoxObbHitMtl rob_geom_vs_rob_geom_mtl(
    int t1, float3s p1, float4s q1, float3s sz1,
    int t2, float3s p2, float4s q2, float3s sz2,
    float margin)
{
    BoxObbHitMtl res = {-1.0f, {0.0f, 0.0f, 1.0f}, p1};
    const float m_pos = fmax(margin, 0.0f);
    if (t1 != 6 && t2 != 6) {
        float3s d1 = (t1 == 2) ? float3s{0.0f, 0.0f, 0.0f} : q_rot(q1, {0.0f, 0.0f, sz1.y});
        float3s d2 = (t2 == 2) ? float3s{0.0f, 0.0f, 0.0f} : q_rot(q2, {0.0f, 0.0f, sz2.y});
        float s1, s2;
        closest_pts_seg_seg_mtl(p1, d1, p2, d2, s1, s2);
        float3s c1 = v3_add(p1, v3_mul(d1, s1));
        float3s c2 = v3_add(p2, v3_mul(d2, s2));
        float3s diff = v3_sub(c1, c2);
        float d2v = v3_dot(diff, diff);
        float rsum = sz1.x + sz2.x;
        float rlim = rsum + margin;
        if (rlim <= 0.0f || d2v >= rlim * rlim) return res;
        float3s nw;
        float dist;
        if (d2v > 1e-12f) {
            float inv_d = rsqrt(d2v);
            dist = d2v * inv_d;
            nw = v3_mul(diff, inv_d);
        } else {
            dist = 0.0f;
            nw = {0.0f, 0.0f, 1.0f};
        }
        float pen = rsum - dist;
        res.d  = pen + margin;
        res.n  = nw;
        res.cp = v3_add(c2, v3_mul(nw, sz2.x - 0.5f * pen));
        return res;
    }
    if (t2 == 6 && t1 != 6) {
        float3s sz1_m = sz1;
        sz1_m.x += m_pos;
        float3s z1 = (t1 == 2) ? float3s{0.0f, 0.0f, 0.0f} : q_rot(q1, {0.0f, 0.0f, sz1.y});
        float3s nw, cp;
        float d = rob_geom_vs_obb_mtl(t1, p1, q1, z1, sz1_m, v3_sub(p1, p2), p2, q2, sz2, nw, cp);
        if (margin < 0.0f) d += margin;
        if (d > 0.0f) { res.d = d; res.n = nw; res.cp = cp; }
        return res;
    }
    if (t1 == 6 && t2 != 6) {
        float3s sz2_m = sz2;
        sz2_m.x += m_pos;
        float3s z2 = (t2 == 2) ? float3s{0.0f, 0.0f, 0.0f} : q_rot(q2, {0.0f, 0.0f, sz2.y});
        float3s nw, cp;
        float d = rob_geom_vs_obb_mtl(t2, p2, q2, z2, sz2_m, v3_sub(p2, p1), p1, q1, sz1, nw, cp);
        if (margin < 0.0f) d += margin;
        if (d > 0.0f) { res.d = d; res.n = {-nw.x, -nw.y, -nw.z}; res.cp = cp; }
        return res;
    }
    float3s sz2_m = {sz2.x + m_pos, sz2.y + m_pos, sz2.z + m_pos};
    float3s sz1_m = {sz1.x + m_pos, sz1.y + m_pos, sz1.z + m_pos};
    float3s n12, cp12, n21, cp21;
    float d12 = rob_geom_vs_obb_mtl(6, p1, q1, {0.0f, 0.0f, 0.0f}, sz1, v3_sub(p1, p2), p2, q2, sz2_m, n12, cp12);
    float d21 = rob_geom_vs_obb_mtl(6, p2, q2, {0.0f, 0.0f, 0.0f}, sz2, v3_sub(p2, p1), p1, q1, sz1_m, n21, cp21);
    if (margin < 0.0f) { d12 += margin; d21 += margin; }
    if (d12 >= d21) {
        res.d = d12; res.n = n12; res.cp = cp12;
        return res;
    }
    res.d = d21; res.n = {-n21.x, -n21.y, -n21.z}; res.cp = cp21;
    return res;
}

struct Args_hypersim_narrowphase_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    uint B;
    uint e_off;
    uint e_end;
};

kernel void hypersim_narrowphase_f32(
    constant Args_hypersim_narrowphase_f32& a [[buffer(0)]],
    uint3 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint e = a.e_off + gid.x;
    uint B = a.B;
    const bool valid_e = (e < a.e_end && e < B);
    const device HsModelDev& M = *a.Mp;
    const device HsStateDev& S = *a.Sp;
    int nc = 0;

    if (valid_e) {
    HsConAcc acc = {0, -1, 1e30f};
    const float fric_sc = S.dr_friction_scale ? S.dr_friction_scale[e] : 1.0f;
    const int cid_env   = (S.clip_id && M.num_clips > 1) ? S.clip_id[e] : 0;
    const int h_off     = (M.num_clips > 1 && M.clip_hold_off) ? M.clip_hold_off[cid_env] : 0;
    const int h_cnt     = (M.num_clips > 1 && M.clip_hold_cnt) ? M.clip_hold_cnt[cid_env] : M.n_hold_geom;
    const int w_cnt     = (M.num_clips > 1 && M.clip_wall_cnt) ? M.clip_wall_cnt[cid_env] : M.n_wall_geom;
    const int has_fl    = (M.num_clips > 1 && M.clip_has_floor) ? M.clip_has_floor[cid_env] : M.has_floor;
    const float fl_z    = (M.num_clips > 1 && M.clip_floor_z) ? M.clip_floor_z[cid_env] : M.floor_z;
    const device float* gmin = (M.num_clips > 1 && M.clip_grid_min) ? (M.clip_grid_min + cid_env * 3) : M.grid_min;
    const device float* ginv = (M.num_clips > 1 && M.clip_grid_inv_cell) ? (M.clip_grid_inv_cell + cid_env * 3) : M.grid_inv_cell;
    const device int* g_cnts  = M.grid_counts ? (M.grid_counts + static_cast<ulong>(cid_env) * (HS_GRID_NX * HS_GRID_NY * HS_GRID_NZ)) : nullptr;
    const device int* g_items = M.grid_items  ? (M.grid_items  + static_cast<ulong>(cid_env) * (HS_GRID_NX * HS_GRID_NY * HS_GRID_NZ * HS_GRID_MAX_CELL)) : nullptr;
    const bool has_hgrid = (M.hgrid_counts != nullptr && M.hgrid_items != nullptr);
    const device float* hgmin = (M.num_clips > 1 && M.clip_hgrid_min) ? (M.clip_hgrid_min + cid_env * 3) : M.hgrid_min;
    const device float* hginv = (M.num_clips > 1 && M.clip_hgrid_inv_cell) ? (M.clip_hgrid_inv_cell + cid_env * 3) : M.hgrid_inv_cell;
    const device int* hg_cnts  = has_hgrid ? (M.hgrid_counts + static_cast<ulong>(cid_env) * (HS_GRID_NX * HS_GRID_NY * HS_GRID_NZ)) : nullptr;
    const device int* hg_items = has_hgrid ? (M.hgrid_items + static_cast<ulong>(cid_env) * (HS_GRID_NX * HS_GRID_NY * HS_GRID_NZ * HS_HGRID_MAX_CELL)) : nullptr;
    const float env_jit_pm = S.dr_hold_jitter ? SOA(S.dr_hold_jitter, 0, B, e) : 0.0f;
    const uint env_jit_seed = (env_jit_pm > 0.0f) ? as_type<uint>(SOA(S.dr_hold_jitter, 1, B, e)) : 0u;

    const ulong w32 = static_cast<ulong>(e >> 5);
    const uint lane32 = e & 31u;
    const device float* p_xpos_n  = S.xpos  + ((w32 * static_cast<ulong>(M.nb) * 3ul) << 5);
    const device float* p_xquat_n = S.xquat + ((w32 * static_cast<ulong>(M.nb) * 4ul) << 5);
    int last_b = -1;
    float3s xb = {0.0f, 0.0f, 0.0f};
    float4s qb = {1.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < M.n_rob_geom; ++g) {
        int b = M.rg_body[g];
        if (b != last_b) {
            xb = {P32(p_xpos_n, b*3+0), P32(p_xpos_n, b*3+1), P32(p_xpos_n, b*3+2)};
            qb = {P32(p_xquat_n, b*4+0), P32(p_xquat_n, b*4+1), P32(p_xquat_n, b*4+2), P32(p_xquat_n, b*4+3)};
            last_b = b;
        }
        float3s gp_l = {M.rg_pos[g*3+0], M.rg_pos[g*3+1], M.rg_pos[g*3+2]};
        float3s gsz  = {M.rg_size[g*3+0], M.rg_size[g*3+1], M.rg_size[g*3+2]};
        int gtype = M.rg_type[g];
        float r_rob_l1 = (gtype == 2) ? gsz.x : ((gtype == 6) ? (gsz.x + gsz.y + gsz.z) : (gsz.x + gsz.y));
        float r_rob2   = (gtype == 2) ? (gsz.x * gsz.x)
                       : ((gtype == 6) ? (gsz.x*gsz.x + gsz.y*gsz.y + gsz.z*gsz.z)
                                       : ((gsz.x + gsz.y) * (gsz.x + gsz.y)));

        float3s gpos = (gp_l.x == 0.0f && gp_l.y == 0.0f && gp_l.z == 0.0f) ? xb : v3_add(xb, q_rot(qb, gp_l));
        float4s gquat = {1.0f, 0.0f, 0.0f, 0.0f};
        float3s zax_w = {0.0f, 0.0f, 0.0f};
        bool gquat_valid = (gtype == 2);

        const int fl_act = (M.rg_floor_active != nullptr) ? M.rg_floor_active[g] : 1;
        const float fl_mg = (M.rg_floor_margin != nullptr) ? M.rg_floor_margin[g] : 0.0f;
        if (has_fl && fl_act && (gpos.z - r_rob_l1 < fl_z + fmax(fl_mg, 0.0f))) {
            const float base_mu = (M.rg_floor_mu != nullptr) ? M.rg_floor_mu[g] : M.floor_mu;
            const float fl_mu = base_mu * fric_sc;
            const device float* fl_sr = M.rg_floor_solref ? (M.rg_floor_solref + g * 2) : nullptr;
            const device float* fl_si = M.rg_floor_solimp ? (M.rg_floor_solimp + g * 5) : nullptr;
            if (!gquat_valid) {
                gquat = q_mul(qb, {M.rg_quat[g*4+0], M.rg_quat[g*4+1], M.rg_quat[g*4+2], M.rg_quat[g*4+3]});
                if (gtype == 3 || gtype == 5) zax_w = q_rot(gquat, {0.0f, 0.0f, gsz.y});
                gquat_valid = true;
            }
            if (gtype == 3 || gtype == 5) {
                float3s ep0 = v3_sub(gpos, zax_w);
                float3s ep1 = v3_add(gpos, zax_w);
                float pen0 = fl_z - (ep0.z - gsz.x);
                float pen1 = fl_z - (ep1.z - gsz.x);
                float d0 = pen0 + fl_mg;
                float d1 = pen1 + fl_mg;
                if (d0 > 0.0f) {
                    float4 c3 = (fl_sr && fl_si)
                        ? hs_make_c3_mujoco_mtl(-1, fl_sr[0], fl_sr[1], fl_si[0], fl_si[1], fl_si[2], fl_si[3], fl_si[4], M.dt, d0)
                        : hs_make_c3_legacy_mtl(-1);
                    push_con_mtl(S, B, e, acc, b, g, HS_ENV_FLOOR, {ep0.x, ep0.y, fl_z - 0.5f * pen0}, {0.0f, 0.0f, 1.0f}, d0, fl_mu, c3);
                }
                if (d1 > 0.0f) {
                    float4 c3 = (fl_sr && fl_si)
                        ? hs_make_c3_mujoco_mtl(-1, fl_sr[0], fl_sr[1], fl_si[0], fl_si[1], fl_si[2], fl_si[3], fl_si[4], M.dt, d1)
                        : hs_make_c3_legacy_mtl(-1);
                    push_con_mtl(S, B, e, acc, b, g, HS_ENV_FLOOR, {ep1.x, ep1.y, fl_z - 0.5f * pen1}, {0.0f, 0.0f, 1.0f}, d1, fl_mu, c3);
                }
            } else if (gtype == 6) {
                box_vs_floor_mtl(S, B, e, acc, b, g, gpos, gquat, gsz, fl_z, fl_mu, fl_mg, fl_sr, fl_si, M.dt);
            } else {
                float pen = fl_z - (gpos.z - gsz.x);
                float d = pen + fl_mg;
                if (d > 0.0f) {
                    float4 c3 = (fl_sr && fl_si)
                        ? hs_make_c3_mujoco_mtl(-1, fl_sr[0], fl_sr[1], fl_si[0], fl_si[1], fl_si[2], fl_si[3], fl_si[4], M.dt, d)
                        : hs_make_c3_legacy_mtl(-1);
                    push_con_mtl(S, B, e, acc, b, g, HS_ENV_FLOOR, {gpos.x, gpos.y, fl_z - 0.5f * pen}, {0.0f, 0.0f, 1.0f}, d, fl_mu, c3);
                }
            }
        }

        // (b)+(c) Unified OBB Narrowphase (Holds pass=0, Walls pass=1) -> fast-skip when floor-only!
        if (h_cnt > 0 || w_cnt > 0) for (int pass = 0; pass < 2; ++pass) {
            const device int* idx_list = nullptr;
            int n_cand = 0;
            bool linear_scan = false;
            int lin_off = 0;
            if (pass == 0) {
                if (h_cnt <= 0) continue;
                if (has_hgrid) {
                    int hix = int(floor((gpos.x - hgmin[0]) * hginv[0]));
                    int hiy = int(floor((gpos.y - hgmin[1]) * hginv[1]));
                    int hiz = int(floor((gpos.z - hgmin[2]) * hginv[2]));
                    if (hix >= 0 && hix < HS_GRID_NX && hiy >= 0 && hiy < HS_GRID_NY && hiz >= 0 && hiz < HS_GRID_NZ) {
                        int hcid = (hix * HS_GRID_NY + hiy) * HS_GRID_NZ + hiz;
                        int cell_cnt = hg_cnts[hcid];
                        if (cell_cnt > 0) {
                            idx_list = hg_items + hcid * HS_HGRID_MAX_CELL;
                            n_cand = cell_cnt;
                        } else if (cell_cnt < 0) {
                            linear_scan = true;
                            lin_off = h_off;
                            n_cand = h_cnt;
                        }
                    }
                } else {
                    linear_scan = true;
                    lin_off = h_off;
                    n_cand = h_cnt;
                }
            } else {
                if (w_cnt <= 0 || g_cnts == nullptr || g_items == nullptr) continue;
                int ix = int(floor((gpos.x - gmin[0]) * ginv[0]));
                int iy = int(floor((gpos.y - gmin[1]) * ginv[1]));
                int iz = int(floor((gpos.z - gmin[2]) * ginv[2]));
                if (ix >= 0 && ix < HS_GRID_NX && iy >= 0 && iy < HS_GRID_NY && iz >= 0 && iz < HS_GRID_NZ) {
                    int cid = (ix * HS_GRID_NY + iy) * HS_GRID_NZ + iz;
                    int cell_cnt = g_cnts[cid];
                    if (cell_cnt > 0) {
                        n_cand = cell_cnt;
                        idx_list = g_items + cid * HS_GRID_MAX_CELL;
                    } else if (cell_cnt < 0) {
                        linear_scan = true;
                        int w_off = 0;
                        if (M.num_clips > 1 && M.clip_wall_cnt != nullptr) {
                            for (int ci = 0; ci < cid_env; ++ci) w_off += M.clip_wall_cnt[ci];
                        }
                        lin_off = w_off;
                        n_cand = w_cnt;
                    }
                }
            }
            if (n_cand <= 0) continue;

            const device float* m_oa = (pass == 0) ? M.hg_aabb : M.wg_aabb;
            const float jit_pm = (pass == 0) ? env_jit_pm : 0.0f;
            const uint jit_seed = (pass == 0) ? env_jit_seed : 0u;
            float best_wd = -1.0f;
            float best_wmu = M.wall_mu;
            float4 best_wc3 = hs_make_c3_legacy_mtl(-1);
            float3s best_wn = {0.0f, -1.0f, 0.0f}, best_wcp = gpos;
            for (int k = 0; k < n_cand; ++k) {
                int oi = linear_scan ? (lin_off + k) : idx_list[k];
                int rw_pid = -1;
                float pair_mg = 0.0f;
                if (pass == 1) {
                    if (M.n_rw_pairs > 0 && M.rw_rg != nullptr && M.rw_wg != nullptr) {
                        const uint target = (static_cast<uint>(g) << 16) | (static_cast<uint>(oi) & 0xFFFFu);
                        int lo = 0, hi = M.n_rw_pairs;
                        while (lo < hi) {
                            int mid = (lo + hi) >> 1;
                            uint mk = (static_cast<uint>(M.rw_rg[mid]) << 16) | (static_cast<uint>(M.rw_wg[mid]) & 0xFFFFu);
                            if (mk < target) lo = mid + 1;
                            else             hi = mid;
                        }
                        if (lo < M.n_rw_pairs && M.rw_rg[lo] == g && M.rw_wg[lo] == oi) {
                            rw_pid = lo;
                        }
                    }
                    if (rw_pid >= 0) {
                        pair_mg = M.rw_margin ? M.rw_margin[rw_pid] : 0.0f;
                    } else {
                        if (M.rg_contype != nullptr && M.rg_conaffinity != nullptr &&
                            M.wg_contype != nullptr && M.wg_conaffinity != nullptr) {
                            int rct = M.rg_contype[g], rca = M.rg_conaffinity[g];
                            int wct = M.wg_contype[oi], wca = M.wg_conaffinity[oi];
                            if (((rct & wca) == 0) && ((wct & rca) == 0)) continue;
                        }
                        float rm = M.rg_margin ? M.rg_margin[g] : 0.0f;
                        float wm = M.wg_margin ? M.wg_margin[oi] : 0.0f;
                        pair_mg = fmax(rm, wm);
                    }
                }
                const float mg_pad = fmax(pair_mg, 0.0f);
                float3s oc = (pass == 0)
                    ? float3s{M.hg_pos[oi*3+0], M.hg_pos[oi*3+1], M.hg_pos[oi*3+2]}
                    : float3s{M.wg_pos[oi*3+0], M.wg_pos[oi*3+1], M.wg_pos[oi*3+2]};
                float3s dc = v3_sub(gpos, oc);
                float3s oh;
                int hslot = -1;
                if (m_oa != nullptr) {
                    float4 ab = *(const device float4*)(m_oa + oi * 4);
                    if (fabs(dc.x) >= r_rob_l1 + ab.x + jit_pm + mg_pad ||
                        fabs(dc.y) >= r_rob_l1 + ab.y + jit_pm + mg_pad ||
                        fabs(dc.z) >= r_rob_l1 + ab.z + jit_pm + mg_pad) continue;
                    if (pass == 0) {
                        hslot = M.hg_slot[oi];
                        if (jit_pm > 0.0f && hslot >= 0) {
                            uint h = jit_seed ^ (uint(hslot & 63) * 0x9E3779B9u);
                            h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
                            oc.x += (float(h & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            oc.y += (float((h >> 10) & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            oc.z += (float((h >> 20) & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            dc = v3_sub(gpos, oc);
                            if (fabs(dc.x) >= r_rob_l1 + ab.x ||
                                fabs(dc.y) >= r_rob_l1 + ab.y ||
                                fabs(dc.z) >= r_rob_l1 + ab.z) continue;
                        }
                    }
                    if (mg_pad == 0.0f) {
                        float dc2 = v3_dot(dc, dc);
                        float diff_r = dc2 - r_rob2 - ab.w;
                        if (diff_r >= 0.0f && diff_r * diff_r >= 4.0f * r_rob2 * ab.w) continue;
                    }
                    oh = (pass == 0)
                        ? float3s{M.hg_size[oi*3+0] + mg_pad, M.hg_size[oi*3+1] + mg_pad, M.hg_size[oi*3+2] + mg_pad}
                        : float3s{M.wg_size[oi*3+0] + mg_pad, M.wg_size[oi*3+1] + mg_pad, M.wg_size[oi*3+2] + mg_pad};
                } else {
                    if (pass == 0) {
                        hslot = M.hg_slot[oi];
                        if (jit_pm > 0.0f && hslot >= 0) {
                            uint h = jit_seed ^ (uint(hslot & 63) * 0x9E3779B9u);
                            h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
                            oc.x += (float(h & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            oc.y += (float((h >> 10) & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            oc.z += (float((h >> 20) & 0x3FFu) * (1.0f / 512.0f) - 1.0f) * jit_pm;
                            dc = v3_sub(gpos, oc);
                        }
                    }
                    oh = (pass == 0)
                        ? float3s{M.hg_size[oi*3+0] + mg_pad, M.hg_size[oi*3+1] + mg_pad, M.hg_size[oi*3+2] + mg_pad}
                        : float3s{M.wg_size[oi*3+0] + mg_pad, M.wg_size[oi*3+1] + mg_pad, M.wg_size[oi*3+2] + mg_pad};
                    float r_l1 = r_rob_l1 + oh.x + oh.y + oh.z;
                    if (fabs(dc.x) >= r_l1 || fabs(dc.y) >= r_l1 || fabs(dc.z) >= r_l1) continue;
                    float dc2 = v3_dot(dc, dc);
                    float b2 = oh.x*oh.x + oh.y*oh.y + oh.z*oh.z;
                    float diff_r = dc2 - r_rob2 - b2;
                    if (diff_r >= 0.0f && diff_r * diff_r >= 4.0f * r_rob2 * b2) continue;
                }

                if (!gquat_valid) {
                    gquat = q_mul(qb, {M.rg_quat[g*4+0], M.rg_quat[g*4+1], M.rg_quat[g*4+2], M.rg_quat[g*4+3]});
                    if (gtype == 3 || gtype == 5) zax_w = q_rot(gquat, {0.0f, 0.0f, gsz.y});
                    gquat_valid = true;
                }
                float4s oq = (pass == 0)
                    ? float4s{M.hg_quat[oi*4+0], M.hg_quat[oi*4+1], M.hg_quat[oi*4+2], M.hg_quat[oi*4+3]}
                    : float4s{M.wg_quat[oi*4+0], M.wg_quat[oi*4+1], M.wg_quat[oi*4+2], M.wg_quat[oi*4+3]};
                float3s nw, cp;
                float d = rob_geom_vs_obb_mtl(gtype, gpos, gquat, zax_w, gsz, dc, oc, oq, oh, nw, cp);
                if (pair_mg < 0.0f) d += pair_mg;
                if (d > 0.0f) {
                    if (pass == 0) {
                        push_con_mtl(S, B, e, acc, b, g, hslot, cp, nw, d, M.hold_mu * fric_sc, hs_make_c3_legacy_mtl(-1));
                    } else if (d > best_wd) {
                        best_wd = d; best_wn = nw; best_wcp = cp;
                        if (rw_pid >= 0) {
                            best_wmu = (M.rw_mu ? M.rw_mu[rw_pid] : M.wall_mu) * fric_sc;
                            const device float* sr = M.rw_solref + rw_pid * 2;
                            const device float* si = M.rw_solimp + rw_pid * 5;
                            best_wc3 = hs_make_c3_mujoco_mtl(-1, sr[0], sr[1], si[0], si[1], si[2], si[3], si[4], M.dt, d);
                        } else if (M.rg_solref != nullptr && M.wg_solref != nullptr) {
                            int rp = M.rg_priority ? M.rg_priority[g] : 0;
                            int wp = M.wg_priority ? M.wg_priority[oi] : 0;
                            float rmu = M.rg_friction ? M.rg_friction[g * 3] : M.wall_mu;
                            float wmu = M.wg_mu_arr ? M.wg_mu_arr[oi] : M.wall_mu;
                            const device float* rsr = M.rg_solref + g * 2;
                            const device float* wsr = M.wg_solref + oi * 2;
                            const device float* rsi = M.rg_solimp + g * 5;
                            const device float* wsi = M.wg_solimp + oi * 5;
                            float sr0, sr1, s0, s1, s2, s3, s4;
                            if (rp > wp) {
                                best_wmu = rmu * fric_sc;
                                sr0 = rsr[0]; sr1 = rsr[1];
                                s0 = rsi[0]; s1 = rsi[1]; s2 = rsi[2]; s3 = rsi[3]; s4 = rsi[4];
                            } else if (wp > rp) {
                                best_wmu = wmu * fric_sc;
                                sr0 = wsr[0]; sr1 = wsr[1];
                                s0 = wsi[0]; s1 = wsi[1]; s2 = wsi[2]; s3 = wsi[3]; s4 = wsi[4];
                            } else {
                                best_wmu = fmax(rmu, wmu) * fric_sc;
                                float rm_w = M.rg_solmix ? M.rg_solmix[g] : 1.0f;
                                float wm_w = M.wg_solmix ? M.wg_solmix[oi] : 1.0f;
                                float mix = (rm_w + wm_w > 1e-12f) ? (rm_w / (rm_w + wm_w)) : 0.5f;
                                if (rsr[0] > 0.0f && wsr[0] > 0.0f && rsr[1] > 0.0f && wsr[1] > 0.0f) {
                                    sr0 = mix * rsr[0] + (1.0f - mix) * wsr[0];
                                    sr1 = mix * rsr[1] + (1.0f - mix) * wsr[1];
                                } else {
                                    sr0 = fmin(rsr[0], wsr[0]);
                                    sr1 = fmin(rsr[1], wsr[1]);
                                }
                                s0 = mix * rsi[0] + (1.0f - mix) * wsi[0];
                                s1 = mix * rsi[1] + (1.0f - mix) * wsi[1];
                                s2 = mix * rsi[2] + (1.0f - mix) * wsi[2];
                                s3 = mix * rsi[3] + (1.0f - mix) * wsi[3];
                                s4 = mix * rsi[4] + (1.0f - mix) * wsi[4];
                            }
                            best_wc3 = hs_make_c3_mujoco_mtl(-1, sr0, sr1, s0, s1, s2, s3, s4, M.dt, d);
                        } else {
                            best_wmu = M.wall_mu;
                            best_wc3 = hs_make_c3_legacy_mtl(-1);
                        }
                    }
                }
            }
            if (pass == 1 && best_wd > 0.0f) {
                push_con_mtl(S, B, e, acc, b, g, HS_ENV_WALL, best_wcp, best_wn, best_wd, best_wmu, best_wc3);
            }
        }
    }
    if (M.n_dyn_pairs > 0 && M.dp_g1 != nullptr && M.dp_g2 != nullptr) {
        int last_b1 = -1;
        float3s xb1 = {0.0f, 0.0f, 0.0f};
        float4s qb1 = {1.0f, 0.0f, 0.0f, 0.0f};
        int last_g1 = -1;
        float3s p1 = {0.0f, 0.0f, 0.0f};
        float4s q1 = {1.0f, 0.0f, 0.0f, 0.0f};
        int t1 = 0;
        float3s sz1 = {0.0f, 0.0f, 0.0f};
        float r1 = 0.0f;
        bool q1_valid = false;
        for (int pi = 0; pi < M.n_dyn_pairs; ++pi) {
            int g1 = M.dp_g1[pi], g2 = M.dp_g2[pi];
            int b1 = M.rg_body[g1], b2 = M.rg_body[g2];
            if (b1 != last_b1) {
                xb1 = {P32(p_xpos_n, b1*3+0), P32(p_xpos_n, b1*3+1), P32(p_xpos_n, b1*3+2)};
                qb1 = {P32(p_xquat_n, b1*4+0), P32(p_xquat_n, b1*4+1), P32(p_xquat_n, b1*4+2), P32(p_xquat_n, b1*4+3)};
                last_b1 = b1;
                last_g1 = -1;
            }
            if (g1 != last_g1) {
                float3s gp1 = {M.rg_pos[g1*3+0], M.rg_pos[g1*3+1], M.rg_pos[g1*3+2]};
                p1 = (gp1.x == 0.0f && gp1.y == 0.0f && gp1.z == 0.0f) ? xb1 : v3_add(xb1, q_rot(qb1, gp1));
                t1 = M.rg_type[g1];
                sz1 = {M.rg_size[g1*3+0], M.rg_size[g1*3+1], M.rg_size[g1*3+2]};
                r1 = (t1 == 2) ? sz1.x : ((t1 == 6) ? (sz1.x + sz1.y + sz1.z) : (sz1.x + sz1.y));
                q1_valid = false;
                last_g1 = g1;
            }
            float3s xb2 = {P32(p_xpos_n, b2*3+0), P32(p_xpos_n, b2*3+1), P32(p_xpos_n, b2*3+2)};
            float4s qb2 = {P32(p_xquat_n, b2*4+0), P32(p_xquat_n, b2*4+1), P32(p_xquat_n, b2*4+2), P32(p_xquat_n, b2*4+3)};
            float3s gp2 = {M.rg_pos[g2*3+0], M.rg_pos[g2*3+1], M.rg_pos[g2*3+2]};
            float3s p2 = (gp2.x == 0.0f && gp2.y == 0.0f && gp2.z == 0.0f) ? xb2 : v3_add(xb2, q_rot(qb2, gp2));
            int t2 = M.rg_type[g2];
            float3s sz2 = {M.rg_size[g2*3+0], M.rg_size[g2*3+1], M.rg_size[g2*3+2]};
            float r2 = (t2 == 2) ? sz2.x : ((t2 == 6) ? (sz2.x + sz2.y + sz2.z) : (sz2.x + sz2.y));
            float mg = M.dp_margin ? M.dp_margin[pi] : 0.0f;
            float rlim = r1 + r2 + fmax(mg, 0.0f);
            float3s dc = v3_sub(p1, p2);
            if (v3_dot(dc, dc) >= rlim * rlim) continue;
            if (!q1_valid) {
                q1 = (t1 == 2) ? qb1 : q_mul(qb1, {M.rg_quat[g1*4+0], M.rg_quat[g1*4+1], M.rg_quat[g1*4+2], M.rg_quat[g1*4+3]});
                q1_valid = true;
            }
            float4s q2 = (t2 == 2) ? qb2 : q_mul(qb2, {M.rg_quat[g2*4+0], M.rg_quat[g2*4+1], M.rg_quat[g2*4+2], M.rg_quat[g2*4+3]});
            BoxObbHitMtl h = rob_geom_vs_rob_geom_mtl(t1, p1, q1, sz1, t2, p2, q2, sz2, mg);
            if (h.d > 0.0f) {
                float mu_p = (M.dp_mu ? M.dp_mu[pi] : 1.0f) * fric_sc;
                float4 c3 = (M.dp_solref && M.dp_solimp)
                    ? hs_make_c3_mujoco_mtl(hs_pack_b2g2_mtl(b2, g2), M.dp_solref[pi*2+0], M.dp_solref[pi*2+1],
                                            M.dp_solimp[pi*5+0], M.dp_solimp[pi*5+1], M.dp_solimp[pi*5+2], M.dp_solimp[pi*5+3], M.dp_solimp[pi*5+4], M.dt, h.d)
                    : hs_make_c3_legacy_mtl(hs_pack_b2g2_mtl(b2, g2));
                push_con_mtl(S, B, e, acc, b1, g1, HS_ENV_DYN, h.cp, h.n, h.d, mu_p, c3);
            }
        }
    }
    nc = acc.nc;
    S.ncon[e] = nc;
    if (nc <= 0) {
        if (S.ws_nc != nullptr) S.ws_nc[e] = 0;
        hs_spg_active_ptr(S, B)[e] = 0;
    }
    } // end if (valid_e)

    device atomic_uint* qcnt = hs_q_cnts_ptr(S, B);
    hs_sw32_push_q(valid_e && nc >= 1  && nc <= 5,  e, lane, &qcnt[0], hs_q5_ids_ptr(S, B));
    hs_sw32_push_q(valid_e && nc >= 6  && nc <= 10, e, lane, &qcnt[1], hs_q10_ids_ptr(S, B));
    hs_sw32_push_q(valid_e && nc >= 11 && nc <= 21, e, lane, &qcnt[2], hs_q21_ids_ptr(S, B));
    hs_sw32_push_q(valid_e && nc >= 22,             e, lane, &qcnt[3], hs_q32_ids_ptr(S, B));
}

// ---------------------------------------------------------------------------
// Project HyperSim v5.5: 3-Tier Persistent Work-Stealing Exact FP32 Delassus SPG
//                        + Pre-Scattered Zero-con_f Lean 0-TG Epilogue / Fused Euler
// Strict MSL 3.1+ (Apple7..Apple10 / M1..M5+, Metal 3 & 4, C++14, ZERO lambdas!)
// ---------------------------------------------------------------------------
struct Args_hypersim_delassus_reg10_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    int                      pg_iters;
    uint                     B;
    uint                     e_off;
    uint                     e_end;
};

struct Args_hypersim_delassus_tier_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    int                      pg_iters;
    uint                     B;
};

struct Args_hypersim_epilogue_euler_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    uint                     B;
    uint                     e_off;
    uint                     e_end;
};

template <int BLK_T>
struct alignas(16) HsDelassusRegTG {
    static constexpr int N_WARPS = BLK_T / 32;
    static constexpr int NC_PAD  = (BLK_T == 32) ? 12 : ((BLK_T == 64) ? 24 : 32);

    float cp[NC_PAD * 3];
    float u_dir[BLK_T * 3];
    float v_des[BLK_T];
    int   cb[NC_PAD];
    int   cd[NC_PAD];
    int   cb2[NC_PAD];
    int   cd2[NC_PAD];

    union {
        struct {
            alignas(16) float f2[6][BLK_T];
            union {
                struct {
                    alignas(16) float   sf[BLK_T];
                    alignas(16) int     sb[BLK_T];
                    alignas(16) float   sf2[BLK_T];
                    alignas(16) int     sb2[BLK_T];
                    float               su[21];
                } p1;
                struct {
                    alignas(16) float   y[6][BLK_T];
                } p1b;
            } sub;
        } ph1;
        struct {
            alignas(16) float   x[BLK_T];
            float               sf[BLK_T];
            float               pinv[NC_PAD];
            float               p_sc[NC_PAD];
            float               cf[NC_PAD];
        } p2;
        struct {
            int  hkey[64];
            uint wsk_mask[64];
            uint ck_mask[64];
        } ws_hash;
    } s;

    int   red_i[4];
    uint  wmask[4];
    float red4[4][4];
    float root_v[6];
    uint  work_idx;
};

inline int hs_div3_u7(int k) {
    return (k * 43) >> 7;
}

inline float hs_sw32_proj_cone_lane_mtl(float x_in, float mu_k, int c_me, uint lane, bool valid_k) {
    const ushort base = static_cast<ushort>(c_me * 3);
    float xn  = simd_shuffle(x_in, static_cast<ushort>(base + 0u));
    float xt1 = simd_shuffle(x_in, static_cast<ushort>(base + 1u));
    float xt2 = simd_shuffle(x_in, static_cast<ushort>(base + 2u));
    if (!valid_k) return 0.0f;
    float ln = fmax(0.0f, xn);
    if (lane == static_cast<uint>(base)) return ln;
    float max_ft = mu_k * ln;
    float lt_m2  = fma(xt1, xt1, xt2 * xt2);
    if (lt_m2 > max_ft * max_ft) {
        return x_in * (max_ft * rsqrt(fmax(lt_m2, 1e-16f)));
    }
    return x_in;
}

inline void hs_proj_cone_3(float mu_c, thread float& ln, thread float& lt1, thread float& lt2) {
    ln = fmax(0.0f, ln);
    float max_ft = mu_c * ln;
    float lt_m2 = fma(lt1, lt1, lt2 * lt2);
    if (lt_m2 > max_ft * max_ft) {
        float sc = max_ft * rsqrt(fmax(lt_m2, 1e-16f));
        lt1 *= sc;
        lt2 *= sc;
    }
}

template <int N_WARPS>
inline void hs_blk_sync() {
    if (N_WARPS == 1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int N_WARPS, int BLK_T>
inline int hs_blk_reduce_max_i32(int v, uint wid, uint lane, threadgroup HsDelassusRegTG<BLK_T>& sm) {
    int wm = simd_max(v);
    if (N_WARPS == 1) return simd_broadcast_first(wm);
    if (lane == 0u) sm.red_i[wid] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r = max(sm.red_i[0], sm.red_i[1]);
    if (N_WARPS >= 3) r = max(r, sm.red_i[2]);
    return r;
}

template <int N_WARPS, int BLK_T>
inline float hs_blk_reduce_sum_f32(float v, uint wid, uint lane, threadgroup HsDelassusRegTG<BLK_T>& sm) {
    float ws = simd_sum(v);
    if (N_WARPS == 1) return ws;
    if (lane == 0u) sm.red4[wid][0] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = sm.red4[0][0] + sm.red4[1][0];
    if (N_WARPS >= 3) r += sm.red4[2][0];
    return r;
}

template <int N_WARPS, int BLK_T>
inline void hs_blk_reduce_sum2_f32(
    thread float& a, thread float& b, uint wid, uint lane, threadgroup HsDelassusRegTG<BLK_T>& sm)
{
    a = simd_sum(a);
    b = simd_sum(b);
    if (N_WARPS == 1) return;
    if (lane == 0u) { sm.red4[wid][0] = a; sm.red4[wid][1] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a = sm.red4[0][0] + sm.red4[1][0];
    b = sm.red4[0][1] + sm.red4[1][1];
    if (N_WARPS >= 3) { a += sm.red4[2][0]; b += sm.red4[2][1]; }
}

template <int N_WARPS, int BLK_T>
inline void hs_blk_reduce_sum4_f32(
    thread float& a, thread float& b, thread float& c, thread float& d,
    uint wid, uint lane, threadgroup HsDelassusRegTG<BLK_T>& sm)
{
    a = simd_sum(a); b = simd_sum(b); c = simd_sum(c); d = simd_sum(d);
    if (N_WARPS == 1) return;
    if (lane == 0u) {
        sm.red4[wid][0] = a; sm.red4[wid][1] = b;
        sm.red4[wid][2] = c; sm.red4[wid][3] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a = sm.red4[0][0] + sm.red4[1][0];
    b = sm.red4[0][1] + sm.red4[1][1];
    c = sm.red4[0][2] + sm.red4[1][2];
    d = sm.red4[0][3] + sm.red4[1][3];
    if (N_WARPS >= 3) {
        a += sm.red4[2][0]; b += sm.red4[2][1];
        c += sm.red4[2][2]; d += sm.red4[2][3];
    }
}

template <int IDX, int LIM, bool IN_BOUNDS = (IDX < LIM)>
struct HsFmaElem {
    static inline void rank1(thread float* w, float a, float b) { w[IDX] = fma(a, b, w[IDX]); }
    static inline void mv(thread const float* w, float xv, thread float& Ax) { Ax = fma(w[IDX], xv, Ax); }
};
template <int IDX, int LIM>
struct HsFmaElem<IDX, LIM, false> {
    static inline void rank1(thread float*, float, float) {}
    static inline void mv(thread const float*, float, thread float&) {}
};

template <int BASE, int LIM, bool ACTIVE = (BASE < LIM)>
struct HsChunk4 {
    static inline void rank1_sb(thread float* w, float dsf, const threadgroup float4* sf4, const threadgroup int4* sb4, int my_b, int n_d) {
        if (BASE >= n_d) return;
        int4 b4 = sb4[BASE >> 2];
        uint mb = (b4.x == my_b ? 1u : 0u)
                | (b4.y == my_b ? 2u : 0u)
                | (b4.z == my_b ? 4u : 0u)
                | (b4.w == my_b ? 8u : 0u);
        if (mb != 0u) {
            float4 s = sf4[BASE >> 2];
            if (mb & 1u) HsFmaElem<BASE + 0, LIM>::rank1(w, dsf, s.x);
            if (mb & 2u) HsFmaElem<BASE + 1, LIM>::rank1(w, dsf, s.y);
            if (mb & 4u) HsFmaElem<BASE + 2, LIM>::rank1(w, dsf, s.z);
            if (mb & 8u) HsFmaElem<BASE + 3, LIM>::rank1(w, dsf, s.w);
        }
    }
    static inline void root1m(thread float* w, float ym, const threadgroup float4* ym4, int n_d) {
        if (BASE >= n_d) return;
        float4 s = ym4[BASE >> 2];
        HsFmaElem<BASE + 0, LIM>::rank1(w, ym, s.x);
        HsFmaElem<BASE + 1, LIM>::rank1(w, ym, s.y);
        HsFmaElem<BASE + 2, LIM>::rank1(w, ym, s.z);
        HsFmaElem<BASE + 3, LIM>::rank1(w, ym, s.w);
    }
    static inline void matvec(thread const float* w, const threadgroup float4* sx4, int n_d, thread float& Ax) {
        if (BASE >= n_d) return;
        float4 xv = sx4[BASE >> 2];
        HsFmaElem<BASE + 0, LIM>::mv(w, xv.x, Ax);
        HsFmaElem<BASE + 1, LIM>::mv(w, xv.y, Ax);
        HsFmaElem<BASE + 2, LIM>::mv(w, xv.z, Ax);
        HsFmaElem<BASE + 3, LIM>::mv(w, xv.w, Ax);
    }
};
template <int BASE, int LIM>
struct HsChunk4<BASE, LIM, false> {
    static inline void rank1_sb(thread float*, float, const threadgroup float4*, const threadgroup int4*, int, int) {}
    static inline void root1m(thread float*, float, const threadgroup float4*, int) {}
    static inline void matvec(thread const float*, const threadgroup float4*, int, thread float&) {}
};

template <int W_OFF, int LIM, bool ACTIVE = (W_OFF < LIM)>
struct HsWarp32 {
    static inline void rank1_sb(thread float* w, float dsf, const threadgroup float4* sf4, const threadgroup int4* sb4, int my_b, int n_d) {
        if (W_OFF >= n_d) return;
        HsChunk4<W_OFF +  0, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF +  4, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF +  8, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF + 12, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF + 16, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF + 20, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF + 24, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
        HsChunk4<W_OFF + 28, LIM>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
    }
    static inline void root1m(thread float* w, float ym, const threadgroup float4* ym4, int n_d) {
        if (W_OFF >= n_d) return;
        HsChunk4<W_OFF +  0, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF +  4, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF +  8, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF + 12, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF + 16, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF + 20, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF + 24, LIM>::root1m(w, ym, ym4, n_d);
        HsChunk4<W_OFF + 28, LIM>::root1m(w, ym, ym4, n_d);
    }
    static inline void matvec(thread const float* w, const threadgroup float4* sx4, int n_d, thread float& Ax) {
        if (W_OFF >= n_d) return;
        HsChunk4<W_OFF +  0, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF +  4, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF +  8, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF + 12, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF + 16, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF + 20, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF + 24, LIM>::matvec(w, sx4, n_d, Ax);
        HsChunk4<W_OFF + 28, LIM>::matvec(w, sx4, n_d, Ax);
    }
};
template <int W_OFF, int LIM>
struct HsWarp32<W_OFF, LIM, false> {
    static inline void rank1_sb(thread float*, float, const threadgroup float4*, const threadgroup int4*, int, int) {}
    static inline void root1m(thread float*, float, const threadgroup float4*, int) {}
    static inline void matvec(thread const float*, const threadgroup float4*, int, thread float&) {}
};

inline void hs_flush_imp_p32_mtl(
    device float* p_pA_w32, uint l32, bool use_mask,
    int cb, float3s tO, float3s F,
    thread ulong& act_lo, thread ulong& act_hi,
    thread ulong& dirty_lo, thread ulong& dirty_hi,
    const device int* m_parent)
{
    if (cb < 0) return;
    if (tO.x == 0.0f && tO.y == 0.0f && tO.z == 0.0f && F.x == 0.0f && F.y == 0.0f && F.z == 0.0f) return;
    const bool is_d = (!use_mask) || ((cb < 64) ? (((dirty_lo >> cb) & 1ul) != 0ul) : (((dirty_hi >> (cb - 64)) & 1ul) != 0ul));
    const ulong base = static_cast<ulong>(cb) * 192ul;
    if (is_d) {
        p_pA_w32[base + (0u << 5) + l32] += tO.x; p_pA_w32[base + (1u << 5) + l32] += tO.y; p_pA_w32[base + (2u << 5) + l32] += tO.z;
        p_pA_w32[base + (3u << 5) + l32] += F.x;  p_pA_w32[base + (4u << 5) + l32] += F.y;  p_pA_w32[base + (5u << 5) + l32] += F.z;
    } else {
        p_pA_w32[base + (0u << 5) + l32] = tO.x; p_pA_w32[base + (1u << 5) + l32] = tO.y; p_pA_w32[base + (2u << 5) + l32] = tO.z;
        p_pA_w32[base + (3u << 5) + l32] = F.x;  p_pA_w32[base + (4u << 5) + l32] = F.y;  p_pA_w32[base + (5u << 5) + l32] = F.z;
        if (cb < 64) dirty_lo |= (1ul << cb); else dirty_hi |= (1ul << (cb - 64));
        int cur = cb;
        while (cur >= 0) {
            if (cur < 64) {
                ulong bit = 1ul << cur;
                if (act_lo & bit) break;
                act_lo |= bit;
            } else {
                ulong bit = 1ul << (cur - 64);
                if (act_hi & bit) break;
                act_hi |= bit;
            }
            cur = m_parent[cur];
        }
    }
}

template <int MAX_NC_T, int BLK_T>
inline void hs_delassus_spg_reg_core(
    const device HsModelDev& M,
    const device HsStateDev& S,
    threadgroup HsDelassusRegTG<BLK_T>& sm,
    int nc,
    int pg_iters,
    uint B,
    uint e,
    uint tid)
{
    constexpr int N_WARPS = BLK_T / 32;
    constexpr int MAX_ND  = MAX_NC_T * 3;
    const uint wid  = tid >> 5;
    const uint lane = tid & 31u;

    const int NB = M.nb;
    const device int* m_parent   = M.body_parent;
    const device int* m_jnt_type = M.body_jnt_type;
    const int NR = (M.n_free_roots > 0) ? M.n_free_roots : ((m_jnt_type[0] == 0) ? 1 : 0);
    const float stiff_sc  = S.dr_stiff_scale ? S.dr_stiff_scale[e] : 1.0f;
    const float cfm_rel   = 0.032f / fmax(stiff_sc, 0.5f);
    const float baum_gain = clamp(22.0f * stiff_sc, 12.0f, 32.0f);

    const int n_d = nc * 3;
    const bool valid_k = (static_cast<int>(tid) < n_d);
    const int c_me = valid_k ? hs_div3_u7(static_cast<int>(tid)) : 0;

    const ulong w32_e = static_cast<ulong>(e >> 5);
    const uint  l32_e = e & 31u;
    const device float* p_su_e = S.U_aba + ((w32_e * static_cast<ulong>(NB) * 15ul) << 5) + l32_e;

    float my_depth = 0.0f;
    float my_mu    = 1.0f;
    float my_imp_d = 0.0f;
    int   my_ckey  = 0;
    int   my_has_b2 = 0;

    if (static_cast<int>(tid) < nc) {
        int c  = static_cast<int>(tid);
        const device float* cf_c = hs_conf_ptr_mtl(S, e, c);
        float4 c0 = *(const device float4*)(cf_c + 0);
        float4 c1 = *(const device float4*)(cf_c + 4);
        float4 c3 = *(const device float4*)(cf_c + 12);
        uint pk = as_type<uint>(cf_c[8]);
        int b2_g2 = as_type<int>(c3.x);
        int cb_c  = hs_unpack_cb_mtl(pk);
        int cb2_c = (b2_g2 >= 0) ? (b2_g2 & 0xFFFF) : -1;
        my_ckey = (b2_g2 >= 0) ? static_cast<int>(pk ^ (static_cast<uint>(b2_g2) * 2654435761u)) : static_cast<int>(pk);
        my_has_b2 = (cb2_c >= 0) ? 1 : 0;
        sm.cb[c]  = cb_c;
        sm.cb2[c] = cb2_c;
        int d_c = 0;
        for (int cur = cb_c; cur >= 0 && m_jnt_type[cur] != 0; cur = m_parent[cur]) ++d_c;
        sm.cd[c] = d_c;
        int d2_c = 0;
        if (cb2_c >= 0) {
            for (int cur = cb2_c; cur >= 0 && m_jnt_type[cur] != 0; cur = m_parent[cur]) ++d2_c;
        }
        sm.cd2[c] = d2_c;

        float3s P  = {c0.x, c0.y, c0.z};
        float3s nw = {c1.x, c1.y, c1.z};
        my_depth = c0.w;
        my_mu    = c1.w;
        my_imp_d = c3.w;
        float3s t1, t2;
        build_tangent_basis_mtl(nw, t1, t2);

        sm.cp[c * 3 + 0] = P.x;  sm.cp[c * 3 + 1] = P.y;  sm.cp[c * 3 + 2] = P.z;
        int d0 = c * 9;
        sm.u_dir[d0 + 0] = nw.x; sm.u_dir[d0 + 1] = nw.y; sm.u_dir[d0 + 2] = nw.z;
        sm.u_dir[d0 + 3] = t1.x; sm.u_dir[d0 + 4] = t1.y; sm.u_dir[d0 + 5] = t1.z;
        sm.u_dir[d0 + 6] = t2.x; sm.u_dir[d0 + 7] = t2.y; sm.u_dir[d0 + 8] = t2.z;

        if (my_imp_d > 0.0f) {
            const device float* p_vel_e = S.vel + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5) + l32_e;
            float3s w1  = {p_vel_e[static_cast<ulong>(cb_c*6+0) << 5], p_vel_e[static_cast<ulong>(cb_c*6+1) << 5], p_vel_e[static_cast<ulong>(cb_c*6+2) << 5]};
            float3s vO1 = {p_vel_e[static_cast<ulong>(cb_c*6+3) << 5], p_vel_e[static_cast<ulong>(cb_c*6+4) << 5], p_vel_e[static_cast<ulong>(cb_c*6+5) << 5]};
            float3s v_pt = v3_add(vO1, v3_cross(w1, P));
            if (cb2_c >= 0) {
                float3s w2  = {p_vel_e[static_cast<ulong>(cb2_c*6+0) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+1) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+2) << 5]};
                float3s vO2 = {p_vel_e[static_cast<ulong>(cb2_c*6+3) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+4) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+5) << 5]};
                v_pt = v3_sub(v_pt, v3_add(vO2, v3_cross(w2, P)));
            }
            float one_m_dtB = 1.0f - M.dt * c3.z;
            sm.v_des[c * 3 + 0] = one_m_dtB * v3_dot(nw, v_pt) + M.dt * (c3.y * stiff_sc) * my_depth;
            sm.v_des[c * 3 + 1] = one_m_dtB * v3_dot(t1, v_pt);
            sm.v_des[c * 3 + 2] = one_m_dtB * v3_dot(t2, v_pt);
        } else {
            sm.v_des[c * 3 + 0] = clamp(baum_gain * my_depth, 0.0f, 1.0f);
            sm.v_des[c * 3 + 1] = 0.0f;
            sm.v_des[c * 3 + 2] = 0.0f;
        }
    }
    const bool has_dyn2 = (hs_blk_reduce_max_i32<N_WARPS>(my_has_b2, wid, lane, sm) > 0);
    hs_blk_sync<N_WARPS>();

    float w[MAX_ND];
    for (int j = 0; j < MAX_ND; ++j) w[j] = 0.0f;
    float w_diag = 0.0f;
    float jv = 0.0f;

    // PHASE 1: Level-Synchronous Concurrent-Branch Bottom-Up Sweep -> Exact W in registers + Exact Jv_free
    {
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f;
        int cur_b = -1;
        int cur_d = 0;
        int cur_b2 = -1;
        int cur_d2 = 0;
        float3s P_me = {0.0f, 0.0f, 0.0f};
        float3s u_me = {0.0f, 0.0f, 0.0f};

        if (valid_k) {
            cur_b = sm.cb[c_me];
            cur_d = sm.cd[c_me];
            P_me = {sm.cp[c_me * 3 + 0], sm.cp[c_me * 3 + 1], sm.cp[c_me * 3 + 2]};
            u_me = {sm.u_dir[tid * 3 + 0], sm.u_dir[tid * 3 + 1], sm.u_dir[tid * 3 + 2]};
            float3s tO = v3_cross(P_me, u_me);
            f0 = tO.x; f1 = tO.y; f2 = tO.z;
            f3 = u_me.x; f4 = u_me.y; f5 = u_me.z;
            if (has_dyn2) {
                cur_b2 = sm.cb2[c_me];
                cur_d2 = sm.cd2[c_me];
                if (cur_b2 >= 0) {
                    sm.s.ph1.f2[0][tid] = -f0; sm.s.ph1.f2[1][tid] = -f1; sm.s.ph1.f2[2][tid] = -f2;
                    sm.s.ph1.f2[3][tid] = -f3; sm.s.ph1.f2[4][tid] = -f4; sm.s.ph1.f2[5][tid] = -f5;
                }
            }
        }

        for (;;) {
            int my_dmax = (cur_d > cur_d2) ? cur_d : cur_d2;
            int d = hs_blk_reduce_max_i32<N_WARPS>(my_dmax, wid, lane, sm);
            if (d <= 0) break;

            if (has_dyn2 && cur_b2 >= 0 && cur_b == cur_b2 && cur_d == d && cur_d2 == d) {
                f0 += sm.s.ph1.f2[0][tid]; f1 += sm.s.ph1.f2[1][tid]; f2 += sm.s.ph1.f2[2][tid];
                f3 += sm.s.ph1.f2[3][tid]; f4 += sm.s.ph1.f2[4][tid]; f5 += sm.s.ph1.f2[5][tid];
                cur_b2 = -1;
                cur_d2 = 0;
            }

            const bool act = (cur_d == d);
            const int my_b = cur_b;
            const int jt   = act ? m_jnt_type[my_b] : 0;
            const int par  = act ? m_parent[my_b]   : -1;
            const bool act_jnt = (act && jt == 1);
            float sf = 0.0f, dsf = 0.0f;
            if (act_jnt) {
                const device float* su_b = p_su_e + static_cast<ulong>(my_b) * 480ul;
                const float S0 = su_b[0u << 5], S1 = su_b[1u << 5], S2 = su_b[2u << 5];
                const float S3 = su_b[3u << 5], S4 = su_b[4u << 5], S5 = su_b[5u << 5];
                sf = fma(S0, f0, fma(S1, f1, fma(S2, f2, fma(S3, f3, fma(S4, f4, S5 * f5)))));
                float3s S_ax = {S0, S1, S2};
                float3s S_tr = {S3, S4, S5};
                const float qdf = su_b[13u << 5];
                jv = fma(v3_dot(u_me, v3_add(S_tr, v3_cross(S_ax, P_me))), qdf, jv);
                f0 = fma(-su_b[6u  << 5], sf, f0);
                f1 = fma(-su_b[7u  << 5], sf, f1);
                f2 = fma(-su_b[8u  << 5], sf, f2);
                f3 = fma(-su_b[9u  << 5], sf, f3);
                f4 = fma(-su_b[10u << 5], sf, f4);
                f5 = fma(-su_b[11u << 5], sf, f5);
                dsf = su_b[12u << 5] * sf;
                w_diag = fma(dsf, sf, w_diag);
            }
            if (act) {
                cur_b = par;
                cur_d = (par >= 0 && m_jnt_type[par] != 0) ? (cur_d - 1) : 0;
            }

            const bool act2 = (has_dyn2 && cur_d2 == d);
            const int my_b2 = cur_b2;
            const int jt2   = act2 ? m_jnt_type[my_b2] : 0;
            const int par2  = act2 ? m_parent[my_b2]   : -1;
            const bool act2_jnt = (act2 && jt2 == 1);
            float sf2 = 0.0f, dsf2 = 0.0f;
            if (act2_jnt) {
                const device float* su_b = p_su_e + static_cast<ulong>(my_b2) * 480ul;
                const float S0 = su_b[0u << 5], S1 = su_b[1u << 5], S2 = su_b[2u << 5];
                const float S3 = su_b[3u << 5], S4 = su_b[4u << 5], S5 = su_b[5u << 5];
                float g0 = sm.s.ph1.f2[0][tid], g1 = sm.s.ph1.f2[1][tid], g2 = sm.s.ph1.f2[2][tid];
                float g3 = sm.s.ph1.f2[3][tid], g4 = sm.s.ph1.f2[4][tid], g5 = sm.s.ph1.f2[5][tid];
                sf2 = fma(S0, g0, fma(S1, g1, fma(S2, g2, fma(S3, g3, fma(S4, g4, S5 * g5)))));
                float3s S_ax = {S0, S1, S2};
                float3s S_tr = {S3, S4, S5};
                const float qdf = su_b[13u << 5];
                jv = fma(-v3_dot(u_me, v3_add(S_tr, v3_cross(S_ax, P_me))), qdf, jv);
                sm.s.ph1.f2[0][tid] = fma(-su_b[6u  << 5], sf2, g0);
                sm.s.ph1.f2[1][tid] = fma(-su_b[7u  << 5], sf2, g1);
                sm.s.ph1.f2[2][tid] = fma(-su_b[8u  << 5], sf2, g2);
                sm.s.ph1.f2[3][tid] = fma(-su_b[9u  << 5], sf2, g3);
                sm.s.ph1.f2[4][tid] = fma(-su_b[10u << 5], sf2, g4);
                sm.s.ph1.f2[5][tid] = fma(-su_b[11u << 5], sf2, g5);
                dsf2 = su_b[12u << 5] * sf2;
                w_diag = fma(dsf2, sf2, w_diag);
            }
            if (act2) {
                cur_b2 = par2;
                cur_d2 = (par2 >= 0 && m_jnt_type[par2] != 0) ? (cur_d2 - 1) : 0;
            }

            if (!has_dyn2) {
                if (N_WARPS == 1) {
                    uint m_any = hs_simd_ballot32(act_jnt);
                    if (m_any != 0u) {
                        sm.s.ph1.sub.p1.sf[tid] = act_jnt ? sf : 0.0f;
                        sm.s.ph1.sub.p1.sb[tid] = act_jnt ? my_b : -1;
                        hs_blk_sync<1>();
                        if (act_jnt) {
                            const threadgroup float4* sf4 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf);
                            const threadgroup int4*   sb4 = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb);
                            HsWarp32<0, MAX_ND>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        }
                        hs_blk_sync<1>();
                    }
                } else {
                    sm.s.ph1.sub.p1.sf[tid] = act_jnt ? sf : 0.0f;
                    sm.s.ph1.sub.p1.sb[tid] = act_jnt ? my_b : -1;
                    hs_blk_sync<N_WARPS>();
                    if (act_jnt) {
                        const threadgroup float4* sf4 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf);
                        const threadgroup int4*   sb4 = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb);
                        HsWarp32<0,  MAX_ND>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        HsWarp32<32, MAX_ND>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        HsWarp32<64, MAX_ND>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                    }
                    hs_blk_sync<N_WARPS>();
                }
            } else {
                sm.s.ph1.sub.p1.sf[tid]  = act_jnt  ? sf    : 0.0f;
                sm.s.ph1.sub.p1.sb[tid]  = act_jnt  ? my_b  : -1;
                sm.s.ph1.sub.p1.sf2[tid] = act2_jnt ? sf2   : 0.0f;
                sm.s.ph1.sub.p1.sb2[tid] = act2_jnt ? my_b2 : -1;
                hs_blk_sync<N_WARPS>();
                const threadgroup float4* sf4  = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf);
                const threadgroup int4*   sb4  = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb);
                const threadgroup float4* sf24 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf2);
                const threadgroup int4*   sb24 = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb2);
                if (act_jnt) {
                    HsWarp32<0,  MAX_ND>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsWarp32<0,  MAX_ND>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                    HsWarp32<32, MAX_ND>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsWarp32<32, MAX_ND>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                    HsWarp32<64, MAX_ND>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsWarp32<64, MAX_ND>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                }
                if (act2_jnt) {
                    HsWarp32<0,  MAX_ND>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsWarp32<0,  MAX_ND>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                    HsWarp32<32, MAX_ND>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsWarp32<32, MAX_ND>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                    HsWarp32<64, MAX_ND>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsWarp32<64, MAX_ND>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                }
                hs_blk_sync<N_WARPS>();
            }
        }

        if (NR > 0) {
            const device int* m_vadr = M.body_dof_adr;
            for (int r = 0; r < NR; ++r) {
                const int rb = (M.free_root_body != nullptr) ? M.free_root_body[r] : 0;
                const bool t1 = (valid_k && cur_b == rb);
                const bool t2 = (valid_k && has_dyn2 && cur_b2 == rb);
                if (NR > 1) {
                    if (hs_blk_reduce_max_i32<N_WARPS>((t1 || t2) ? 1 : 0, wid, lane, sm) == 0) continue;
                }
                if (tid < 21u) {
                    const device float* p_Lroot_er = S.L_root
                        + (((w32_e * static_cast<ulong>(NR) + static_cast<ulong>(r)) * 21ul) << 5)
                        + static_cast<ulong>(l32_e) * 21ul;
                    sm.s.ph1.sub.p1.su[tid] = p_Lroot_er[tid];
                }
                if (tid == 0u) {
                    const device float* p_xp = S.xpos  + ((w32_e * static_cast<ulong>(NB) * 3ul) << 5) + l32_e;
                    const device float* p_xq = S.xquat + ((w32_e * static_cast<ulong>(NB) * 4ul) << 5) + l32_e;
                    int va = m_vadr ? m_vadr[rb] : 0;
                    float3s xr   = {p_xp[static_cast<ulong>(rb*3+0) << 5], p_xp[static_cast<ulong>(rb*3+1) << 5], p_xp[static_cast<ulong>(rb*3+2) << 5]};
                    float4s qr   = {p_xq[static_cast<ulong>(rb*4+0) << 5], p_xq[static_cast<ulong>(rb*4+1) << 5], p_xq[static_cast<ulong>(rb*4+2) << 5], p_xq[static_cast<ulong>(rb*4+3) << 5]};
                    float3s vpr  = {SOA(S.qvel, va + 0, B, e), SOA(S.qvel, va + 1, B, e), SOA(S.qvel, va + 2, B, e)};
                    float3s wr_w = q_rot(qr, {SOA(S.qvel, va + 3, B, e), SOA(S.qvel, va + 4, B, e), SOA(S.qvel, va + 5, B, e)});
                    float3s vOr  = v3_sub(vpr, v3_cross(wr_w, xr));
                    sm.root_v[0] = wr_w.x; sm.root_v[1] = wr_w.y; sm.root_v[2] = wr_w.z;
                    sm.root_v[3] = vOr.x;  sm.root_v[4] = vOr.y;  sm.root_v[5] = vOr.z;
                }
                hs_blk_sync<N_WARPS>();
                float3s wr_w = {sm.root_v[0], sm.root_v[1], sm.root_v[2]};
                float3s vOr  = {sm.root_v[3], sm.root_v[4], sm.root_v[5]};

                float yv[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (t1 || t2) {
                    float vr_dot = v3_dot(u_me, v3_add(vOr, v3_cross(wr_w, P_me)));
                    float fr0 = 0.0f, fr1 = 0.0f, fr2 = 0.0f, fr3 = 0.0f, fr4 = 0.0f, fr5 = 0.0f;
                    if (t1) {
                        jv += vr_dot;
                        fr0 += f0; fr1 += f1; fr2 += f2; fr3 += f3; fr4 += f4; fr5 += f5;
                    }
                    if (t2) {
                        jv -= vr_dot;
                        fr0 += sm.s.ph1.f2[0][tid]; fr1 += sm.s.ph1.f2[1][tid]; fr2 += sm.s.ph1.f2[2][tid];
                        fr3 += sm.s.ph1.f2[3][tid]; fr4 += sm.s.ph1.f2[4][tid]; fr5 += sm.s.ph1.f2[5][tid];
                    }
                    const threadgroup float* L = sm.s.ph1.sub.p1.su;
                    yv[0] = fr0 * L[0];
                    yv[1] = fma(-L[1], yv[0], fr1) * L[6];
                    yv[2] = fma(-L[7], yv[1], fma(-L[2], yv[0], fr2)) * L[11];
                    yv[3] = fma(-L[12], yv[2], fma(-L[8], yv[1], fma(-L[3], yv[0], fr3))) * L[15];
                    yv[4] = fma(-L[16], yv[3], fma(-L[13], yv[2], fma(-L[9], yv[1], fma(-L[4], yv[0], fr4)))) * L[18];
                    yv[5] = fma(-L[19], yv[4], fma(-L[17], yv[3], fma(-L[14], yv[2], fma(-L[10], yv[1], fma(-L[5], yv[0], fr5))))) * L[20];
                    w_diag = fma(yv[0], yv[0], fma(yv[1], yv[1], fma(yv[2], yv[2],
                             fma(yv[3], yv[3], fma(yv[4], yv[4], fma(yv[5], yv[5], w_diag))))));
                }
                hs_blk_sync<N_WARPS>();
                sm.s.ph1.sub.p1b.y[0][tid] = yv[0]; sm.s.ph1.sub.p1b.y[1][tid] = yv[1]; sm.s.ph1.sub.p1b.y[2][tid] = yv[2];
                sm.s.ph1.sub.p1b.y[3][tid] = yv[3]; sm.s.ph1.sub.p1b.y[4][tid] = yv[4]; sm.s.ph1.sub.p1b.y[5][tid] = yv[5];
                hs_blk_sync<N_WARPS>();

                if (valid_k) {
                    for (int m = 0; m < 6; ++m) {
                        float ym = yv[m];
                        const threadgroup float4* ym4 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1b.y[m]);
                        HsWarp32<0, MAX_ND>::root1m(w, ym, ym4, n_d);
                        HsWarp32<32, MAX_ND>::root1m(w, ym, ym4, n_d);
                        HsWarp32<64, MAX_ND>::root1m(w, ym, ym4, n_d);
                    }
                }
                hs_blk_sync<N_WARPS>();
            }
        }
    }

    // PHASE 2: Exact MuJoCo solref/solimp Regularization + Warm-Start + Register-Resident SPG!
    sm.s.p2.sf[tid] = w_diag;
    sm.s.p2.x[tid]  = (M.physics_mode != 0 && valid_k) ? jv : 0.0f;
    hs_blk_sync<N_WARPS>();

    if (static_cast<int>(tid) < nc) {
        int c = static_cast<int>(tid);
        float wn = sm.s.p2.sf[c * 3 + 0], w1 = sm.s.p2.sf[c * 3 + 1], w2 = sm.s.p2.sf[c * 3 + 2];
        float w_blk = fmax(wn, 0.5f * (w1 + w2));
        float cf_c = (my_imp_d > 0.0f)
            ? (((1.0f - my_imp_d) / my_imp_d) * fmax(wn, 1e-6f) / fmax(stiff_sc, 0.5f) + 1e-7f)
            : (w_blk * cfm_rel + 1e-6f);
        if (M.physics_mode != 0) {
            float vn_c = sm.s.p2.x[c * 3 + 0];
            float vt1  = sm.s.p2.x[c * 3 + 1];
            float vt2  = sm.s.p2.x[c * 3 + 2];
            float v_slip = sqrt(vt1 * vt1 + vt2 * vt2);
            my_mu = hs_stribeck_mu_mtl(my_mu, M.stribeck_ratio, M.stribeck_vs, v_slip);
            if (M.contact_restitution > 0.0f) {
                float v_app = fmax(0.0f, -vn_c);
                cf_c *= (1.0f + M.contact_restitution * fmin(v_app, 5.0f) * 0.25f);
                if (my_imp_d <= 0.0f) {
                    sm.v_des[c * 3 + 0] = fmax(0.0f, sm.v_des[c * 3 + 0] - M.contact_restitution * fmax(0.0f, vn_c) * 0.15f);
                } else {
                    sm.v_des[c * 3 + 0] -= M.contact_restitution * fmax(0.0f, vn_c) * 0.15f;
                }
            }
        }
        sm.s.p2.cf[c]   = cf_c;
        sm.s.p2.pinv[c] = 1.0f / (w_blk + cf_c);
        sm.s.p2.p_sc[c] = w_blk + cf_c;
    }
    hs_blk_sync<N_WARPS>();
    if (M.physics_mode != 0) {
        sm.s.p2.x[tid] = 0.0f;
        hs_blk_sync<N_WARPS>();
    }

    float b_rhs = 0.0f, pinv_r = 0.0f, psc_r = 0.0f, cf_r = 0.0f;
    if (valid_k) {
        b_rhs  = sm.v_des[tid] - jv;
        pinv_r = sm.s.p2.pinv[c_me];
        psc_r  = sm.s.p2.p_sc[c_me];
        cf_r   = sm.s.p2.cf[c_me];
    }

    const bool has_ws = (S.ws_nc != nullptr && S.ws_key != nullptr && S.ws_lam != nullptr);
    int prev_nc = 0;
    if (has_ws) {
        prev_nc = clamp(S.ws_nc[e], 0, HS_MAX_CON);
    }

    bool use_ws = false;
    if (prev_nc > 0) {
        hs_blk_sync<N_WARPS>();

        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, my_ws_n2 = 0.0f;
        if (wid == 0u) {
            const int my_wsk = (static_cast<int>(tid) < prev_nc) ? *hs_wsk_ptr_mtl(S, e, static_cast<int>(tid)) : 0;
            const bool key_ok = (static_cast<int>(tid) >= nc) || (static_cast<int>(tid) < prev_nc && my_wsk == my_ckey);
            const bool exact_order = (prev_nc == nc) && (hs_simd_ballot32(key_ok) == 0xFFFFFFFFu);

            int match_k = -1;
            if (exact_order) {
                if (static_cast<int>(tid) < nc) match_k = static_cast<int>(tid);
            } else {
                sm.s.ws_hash.wsk_mask[tid]       = 0u;
                sm.s.ws_hash.wsk_mask[tid + 32u] = 0u;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                uint slot = (static_cast<uint>(my_wsk) * 2654435761u) >> 26;
                bool ins_act = (static_cast<int>(tid) < prev_nc);
                while (hs_simd_ballot32(ins_act) != 0u) {
                    uint same = hs_simd_ballot32(ins_act);
                    const uint s_key = ins_act ? slot : 0u;
                    for (int bit_i = 0; bit_i < 6; ++bit_i) {
                        const uint bm = hs_simd_ballot32(ins_act && (((s_key >> bit_i) & 1u) != 0u));
                        same &= (((s_key >> bit_i) & 1u) != 0u) ? bm : ~bm;
                    }
                    if (ins_act && sm.s.ws_hash.wsk_mask[slot] == 0u && tid == ctz(same)) {
                        sm.s.ws_hash.hkey[slot] = my_wsk;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const bool matched = ins_act && (sm.s.ws_hash.hkey[slot] == my_wsk);
                    const uint m_all = hs_simd_ballot32(matched);
                    if (matched) {
                        const uint match_here = same & m_all;
                        if (tid == ctz(match_here)) {
                            sm.s.ws_hash.wsk_mask[slot] |= match_here;
                        }
                        ins_act = false;
                    } else if (ins_act) {
                        slot = (slot + 1u) & 63u;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                int match_slot = -1;
                if (static_cast<int>(tid) < nc) {
                    uint s = (static_cast<uint>(my_ckey) * 2654435761u) >> 26;
                    for (int probe = 0; probe < 64; ++probe) {
                        if (sm.s.ws_hash.wsk_mask[s] == 0u) break;
                        if (sm.s.ws_hash.hkey[s] == my_ckey) { match_slot = static_cast<int>(s); break; }
                        s = (s + 1u) & 63u;
                    }
                }
                const bool found = (match_slot >= 0);
                uint same_c = hs_simd_ballot32(found);
                const uint ms_u = found ? static_cast<uint>(match_slot) : 0u;
                for (int bit_i = 0; bit_i < 6; ++bit_i) {
                    const uint bm = hs_simd_ballot32(found && (((ms_u >> bit_i) & 1u) != 0u));
                    same_c &= (((ms_u >> bit_i) & 1u) != 0u) ? bm : ~bm;
                }
                if (found) {
                    const int rank_c = static_cast<int>(popcount(same_c & ((1u << tid) - 1u)));
                    uint wm = sm.s.ws_hash.wsk_mask[match_slot];
                    for (int r = 0; r < rank_c && wm != 0u; ++r) {
                        wm &= (wm - 1u);
                    }
                    if (wm != 0u) {
                        match_k = static_cast<int>(ctz(wm));
                    }
                }
            }
            if (static_cast<int>(tid) < nc) {
                if (match_k >= 0) {
                    const device float* p_wsl_k = hs_wsl_ptr_mtl(S, e, match_k);
                    x0 = p_wsl_k[0];
                    x1 = p_wsl_k[1];
                    x2 = p_wsl_k[2];
                    hs_proj_cone_3(my_mu, x0, x1, x2);
                }
                my_ws_n2 = fma(x0, x0, fma(x1, x1, x2 * x2));
            }
        }
        hs_blk_sync<N_WARPS>();
        sm.s.p2.x[tid] = 0.0f;
        hs_blk_sync<N_WARPS>();
        if (static_cast<int>(tid) < nc) {
            int c = static_cast<int>(tid);
            sm.s.p2.x[c * 3 + 0] = x0;
            sm.s.p2.x[c * 3 + 1] = x1;
            sm.s.p2.x[c * 3 + 2] = x2;
        }
        use_ws = (hs_blk_reduce_sum_f32<N_WARPS>(my_ws_n2, wid, lane, sm) > 1e-12f);
        hs_blk_sync<N_WARPS>();
    }

    if (N_WARPS == 1) my_mu = simd_shuffle(my_mu, static_cast<ushort>(c_me));
    float xp = 0.0f, gp = 0.0f, bd0 = 0.0f, x_cur = 0.0f;
    if (!use_ws) {
        gp = -b_rhs;
        if (N_WARPS == 1) {
            float x_try = valid_k ? (pinv_r * b_rhs) : 0.0f;
            x_cur = hs_sw32_proj_cone_lane_mtl(x_try, my_mu, c_me, lane, valid_k);
            sm.s.p2.x[tid] = x_cur;
            bd0 = simd_sum(valid_k ? (b_rhs * x_cur) : 0.0f);
            hs_blk_sync<1>();
        } else {
            if (valid_k) sm.s.p2.x[tid] = pinv_r * b_rhs;
            hs_blk_sync<N_WARPS>();
            if (static_cast<int>(tid) < nc) {
                int c = static_cast<int>(tid);
                float d0 = sm.s.p2.x[c * 3 + 0], d1 = sm.s.p2.x[c * 3 + 1], d2 = sm.s.p2.x[c * 3 + 2];
                hs_proj_cone_3(my_mu, d0, d1, d2);
                sm.s.p2.x[c * 3 + 0] = d0; sm.s.p2.x[c * 3 + 1] = d1; sm.s.p2.x[c * 3 + 2] = d2;
            }
            hs_blk_sync<N_WARPS>();
            bd0 = hs_blk_reduce_sum_f32<N_WARPS>(valid_k ? (b_rhs * sm.s.p2.x[tid]) : 0.0f, wid, lane, sm);
            hs_blk_sync<N_WARPS>();
        }
    } else if (N_WARPS == 1) {
        x_cur = sm.s.p2.x[tid];
    }

    const bool skip_conf_w = ((pg_iters & 0x40000000) != 0);
    const int  n_pg_iters  = pg_iters & 0x3FFFFFFF;
    const bool lane_spg = (use_ws || bd0 > 1e-12f) && (n_pg_iters > 0);
    if (lane_spg) {
        const int n_spg = n_pg_iters;
        const int min_it = use_ws ? 2 : 3;

        for (int it = 0; it < n_spg; ++it) {
            const threadgroup float4* sx4 = reinterpret_cast<const threadgroup float4*>(sm.s.p2.x);
            float xk = (N_WARPS == 1) ? x_cur : sm.s.p2.x[tid];
            float Ax = cf_r * xk;
            HsWarp32<0, MAX_ND>::matvec(w, sx4, n_d, Ax);
            HsWarp32<32, MAX_ND>::matvec(w, sx4, n_d, Ax);
            HsWarp32<64, MAX_ND>::matvec(w, sx4, n_d, Ax);

            float alpha = 0.25f;
            bool stop_now = false;

            if (it == 0 && !use_ws) {
                float dAd0 = hs_blk_reduce_sum_f32<N_WARPS>(valid_k ? (xk * Ax) : 0.0f, wid, lane, sm);
                alpha = (dAd0 > 1e-12f) ? clamp(bd0 / dAd0, 0.05f, 1.5f) : 0.5f;
            } else if (it == 0 && use_ws) {
                if (N_WARPS == 1) {
                    float gk = valid_k ? (Ax - b_rhs) : 0.0f;
                    if (valid_k) { xp = xk; gp = gk; }
                    float xn = hs_sw32_proj_cone_lane_mtl(valid_k ? fma(-pinv_r, gk, xk) : 0.0f, my_mu, c_me, lane, valid_k);
                    float dk = valid_k ? (xn - xk) : 0.0f;
                    float my_pg2 = simd_sum(dk * dk);
                    float my_x2  = simd_sum(valid_k ? (xk * xk) : 0.0f);
                    if (my_pg2 <= 1e-7f * (my_x2 + 1e-6f)) stop_now = true;
                    else alpha = 0.25f;
                } else {
                    if (valid_k) {
                        float gk = Ax - b_rhs;
                        xp = xk; gp = gk;
                        sm.s.p2.sf[tid] = fma(-pinv_r, gk, xk);
                    }
                    hs_blk_sync<N_WARPS>();
                    float my_pg2 = 0.0f, my_x2 = 0.0f;
                    if (static_cast<int>(tid) < nc) {
                        int c = static_cast<int>(tid);
                        float xn0 = sm.s.p2.sf[c * 3 + 0], xn1 = sm.s.p2.sf[c * 3 + 1], xn2 = sm.s.p2.sf[c * 3 + 2];
                        hs_proj_cone_3(my_mu, xn0, xn1, xn2);
                        float x0 = sm.s.p2.x[c * 3 + 0], x1 = sm.s.p2.x[c * 3 + 1], x2 = sm.s.p2.x[c * 3 + 2];
                        float d0 = xn0 - x0, d1 = xn1 - x1, d2 = xn2 - x2;
                        my_pg2 = d0 * d0 + d1 * d1 + d2 * d2;
                        my_x2  = x0 * x0 + x1 * x1 + x2 * x2;
                    }
                    hs_blk_reduce_sum2_f32<N_WARPS>(my_pg2, my_x2, wid, lane, sm);
                    if (my_pg2 <= 1e-7f * (my_x2 + 1e-6f)) stop_now = true;
                    else alpha = 0.25f;
                }
            } else {
                const bool odd_it = ((it & 1) != 0);
                float my_step2 = 0.0f, my_xn2 = 0.0f, my_sy = 0.0f, my_bb = 0.0f;
                if (valid_k) {
                    float gk = Ax - b_rhs;
                    float sk = xk - xp;
                    float yk = gk - gp;
                    float s2 = sk * sk;
                    my_step2 = s2; my_xn2 = xk * xk; my_sy = sk * yk;
                    my_bb = odd_it ? (s2 * psc_r) : (yk * yk * pinv_r);
                    xp = xk; gp = gk;
                }
                hs_blk_reduce_sum4_f32<N_WARPS>(my_step2, my_xn2, my_sy, my_bb, wid, lane, sm);
                if (it >= min_it && my_step2 <= 1e-6f * (my_xn2 + 1e-5f)) {
                    stop_now = true;
                } else {
                    if (odd_it) alpha = (my_sy > 1e-12f) ? clamp(my_bb / my_sy, 0.05f, 3.0f) : 0.25f;
                    else        alpha = (my_bb > 1e-12f && my_sy > 1e-12f) ? clamp(my_sy / my_bb, 0.05f, 3.0f) : 0.25f;
                    if (it == n_spg - 1) alpha = fmin(alpha, 0.85f);
                }
            }

            if (stop_now) break;

            if (N_WARPS == 1) {
                float x_try = valid_k ? fma(-(alpha * pinv_r), gp, xp) : 0.0f;
                x_cur = hs_sw32_proj_cone_lane_mtl(x_try, my_mu, c_me, lane, valid_k);
                sm.s.p2.x[tid] = x_cur;
                hs_blk_sync<1>();
            } else {
                if (valid_k) sm.s.p2.x[tid] = fma(-(alpha * pinv_r), gp, xp);
                hs_blk_sync<N_WARPS>();
                if (static_cast<int>(tid) < nc) {
                    int c = static_cast<int>(tid);
                    float x0 = sm.s.p2.x[c * 3 + 0], x1 = sm.s.p2.x[c * 3 + 1], x2 = sm.s.p2.x[c * 3 + 2];
                    hs_proj_cone_3(my_mu, x0, x1, x2);
                    sm.s.p2.x[c * 3 + 0] = x0; sm.s.p2.x[c * 3 + 1] = x1; sm.s.p2.x[c * 3 + 2] = x2;
                }
                hs_blk_sync<N_WARPS>();
            }
        }
    }

    float x0_fin = 0.0f, x1_fin = 0.0f, x2_fin = 0.0f;
    if (static_cast<int>(tid) < nc) {
        int c = static_cast<int>(tid);
        x0_fin = lane_spg ? sm.s.p2.x[c * 3 + 0] : 0.0f;
        x1_fin = lane_spg ? sm.s.p2.x[c * 3 + 1] : 0.0f;
        x2_fin = lane_spg ? sm.s.p2.x[c * 3 + 2] : 0.0f;
        if (!skip_conf_w || (lane_spg && NB > 128)) {
            device float* cf_c = hs_conf_ptr_mtl(S, e, c);
            cf_c[9] = x0_fin; cf_c[10] = x1_fin; cf_c[11] = x2_fin;
        }
        if (has_ws) {
            *hs_wsk_ptr_mtl(S, e, c) = my_ckey;
            device float* p_wsl_c = hs_wsl_ptr_mtl(S, e, c);
            p_wsl_c[0] = x0_fin; p_wsl_c[1] = x1_fin; p_wsl_c[2] = x2_fin;
        }
    }
    if (tid == 0u && has_ws) S.ws_nc[e] = nc;

    if (lane_spg && NB <= 128) {
        hs_blk_sync<N_WARPS>();
        const bool has_imp = (static_cast<int>(tid) < nc) && (x0_fin != 0.0f || x1_fin != 0.0f || x2_fin != 0.0f);
        int my_cb_pre = -1;
        if (static_cast<int>(tid) < nc) {
            my_cb_pre = has_imp ? sm.cb[tid] : -1;
            sm.cb[tid] = my_cb_pre;
        }
        hs_blk_sync<N_WARPS>();
        if (has_imp) {
            int c = static_cast<int>(tid);
            const int d0 = c * 9;
            float3s P  = {sm.cp[c * 3 + 0], sm.cp[c * 3 + 1], sm.cp[c * 3 + 2]};
            float3s nw = {sm.u_dir[d0 + 0], sm.u_dir[d0 + 1], sm.u_dir[d0 + 2]};
            float3s t1 = {sm.u_dir[d0 + 3], sm.u_dir[d0 + 4], sm.u_dir[d0 + 5]};
            float3s t2 = {sm.u_dir[d0 + 6], sm.u_dir[d0 + 7], sm.u_dir[d0 + 8]};
            float3s F  = v3_add(v3_mul(nw, x0_fin), v3_add(v3_mul(t1, x1_fin), v3_mul(t2, x2_fin)));
            float3s tO = v3_cross(P, F);
            if (M.physics_mode != 0 && M.contact_rolling_mu > 0.0f && x0_fin > 0.0f) {
                int cb_rot = my_cb_pre;
                if (cb_rot >= 0 && cb_rot < NB) {
                    const device float* p_vel_e = S.vel + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5) + l32_e;
                    float3s wb = {
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 0) << 5],
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 1) << 5],
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 2) << 5]
                    };
                    float i_min = fmin(M.body_inertia[cb_rot * 3 + 0], fmin(M.body_inertia[cb_rot * 3 + 1], M.body_inertia[cb_rot * 3 + 2]));
                    float m_sc = S.dr_mass_scale ? S.dr_mass_scale[e] : 1.0f;
                    int k_same = 0;
                    for (int q = 0; q < nc; ++q) { if (sm.cb[q] == cb_rot) ++k_same; }
                    float c_rot = 0.5f * fmax(i_min * m_sc, 1e-6f) / static_cast<float>(k_same > 0 ? k_same : 1);
                    float mu_r = M.contact_rolling_mu * (S.dr_friction_scale ? S.dr_friction_scale[e] : 1.0f);
                    tO = v3_add(tO, hs_rot_contact_couple_mtl(x0_fin, c_rot, 1.5f * mu_r, mu_r, nw, t1, t2, wb));
                }
            }
            sm.s.ph1.sub.p1b.y[0][c] = tO.x; sm.s.ph1.sub.p1b.y[1][c] = tO.y; sm.s.ph1.sub.p1b.y[2][c] = tO.z;
            sm.s.ph1.sub.p1b.y[3][c] = F.x;  sm.s.ph1.sub.p1b.y[4][c] = F.y;  sm.s.ph1.sub.p1b.y[5][c] = F.z;
        }
        hs_blk_sync<N_WARPS>();
        if (tid == 0u) {
            device float* p_pA_w32 = S.pA + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5);
            ulong act_lo = 0ul, act_hi = 0ul;
            ulong dirty_lo = 0ul, dirty_hi = 0ul;
            int acc_cb = -1;
            float3s acc_tO = {0.0f, 0.0f, 0.0f}, acc_F = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < nc; ++c) {
                int cb = sm.cb[c];
                if (cb < 0) continue;
                float3s tO = {sm.s.ph1.sub.p1b.y[0][c], sm.s.ph1.sub.p1b.y[1][c], sm.s.ph1.sub.p1b.y[2][c]};
                float3s F  = {sm.s.ph1.sub.p1b.y[3][c], sm.s.ph1.sub.p1b.y[4][c], sm.s.ph1.sub.p1b.y[5][c]};
                if (cb == acc_cb) {
                    acc_tO = v3_add(acc_tO, tO);
                    acc_F  = v3_add(acc_F,  F);
                } else {
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                    acc_cb = cb; acc_tO = tO; acc_F = F;
                }
                int cb2 = sm.cb2[c];
                if (cb2 >= 0) {
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                    acc_cb = -1; acc_tO = {0.0f, 0.0f, 0.0f}; acc_F = {0.0f, 0.0f, 0.0f};
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, cb2, {-tO.x, -tO.y, -tO.z}, {-F.x, -F.y, -F.z}, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                }
            }
            hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
            if (dirty_lo != 0ul || dirty_hi != 0ul) {
                device uint* p_msk = hs_spg_masks_ptr(S) + ((w32_e * 8ul) << 5);
                p_msk[(0u << 5) + l32_e] = static_cast<uint>(act_lo);
                p_msk[(1u << 5) + l32_e] = static_cast<uint>(act_lo >> 32);
                p_msk[(4u << 5) + l32_e] = static_cast<uint>(dirty_lo);
                p_msk[(5u << 5) + l32_e] = static_cast<uint>(dirty_lo >> 32);
                if (NB > 64) {
                    p_msk[(2u << 5) + l32_e] = static_cast<uint>(act_hi);
                    p_msk[(3u << 5) + l32_e] = static_cast<uint>(act_hi >> 32);
                    p_msk[(6u << 5) + l32_e] = static_cast<uint>(dirty_hi);
                    p_msk[(7u << 5) + l32_e] = static_cast<uint>(dirty_hi >> 32);
                }
                hs_spg_active_ptr(S, B)[e] = 1;
            } else {
                hs_spg_active_ptr(S, B)[e] = 0;
            }
        }
    } else {
        if (tid == 0u) hs_spg_active_ptr(S, B)[e] = lane_spg ? 2 : 0;
    }
}

struct HsDelassusReg5TG {
    float cp[6 * 3];
    float u_dir[16 * 3];
    float v_des[16];
    int   cb[6];
    int   cd[6];
    int   cb2[6];
    int   cd2[6];
    float root_v[6];
    union {
        struct {
            alignas(16) float f2[6][16];
            union {
                struct {
                    alignas(16) float sf[16];
                    alignas(16) int   sb[16];
                    alignas(16) float sf2[16];
                    alignas(16) int   sb2[16];
                    float             su[21];
                } p1;
                struct {
                    alignas(16) float y[6][16];
                } p1b;
            } sub;
        } ph1;
        struct {
            alignas(16) float x[16];
            float             sf[16];
            float             pinv[6];
            float             p_sc[6];
            float             cf[6];
        } p2;
        struct {
            int wsk[32];
            int ckey[6];
        } ws_buf;
    } s;
};

inline uint hs_sw16_ballot_mtl(bool pred, uint half_in_w32) {
    return (hs_simd_ballot32(pred) >> (half_in_w32 << 4)) & 0xFFFFu;
}
inline int hs_sw16_reduce_max_i32_mtl(int v) {
    int t;
    t = simd_shuffle_xor(v, 1u); v = (t > v) ? t : v;
    t = simd_shuffle_xor(v, 2u); v = (t > v) ? t : v;
    t = simd_shuffle_xor(v, 4u); v = (t > v) ? t : v;
    t = simd_shuffle_xor(v, 8u); v = (t > v) ? t : v;
    return v;
}
inline float hs_sw16_reduce_sum_f32_mtl(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 8u);
    return v;
}
inline void hs_sw16_reduce_sum2_f32_mtl(thread float& a, thread float& b) {
    a += simd_shuffle_xor(a, 1u); b += simd_shuffle_xor(b, 1u);
    a += simd_shuffle_xor(a, 2u); b += simd_shuffle_xor(b, 2u);
    a += simd_shuffle_xor(a, 4u); b += simd_shuffle_xor(b, 4u);
    a += simd_shuffle_xor(a, 8u); b += simd_shuffle_xor(b, 8u);
}
inline void hs_sw16_reduce_sum4_f32_mtl(thread float& a, thread float& b, thread float& c, thread float& d) {
    a += simd_shuffle_xor(a, 1u); b += simd_shuffle_xor(b, 1u); c += simd_shuffle_xor(c, 1u); d += simd_shuffle_xor(d, 1u);
    a += simd_shuffle_xor(a, 2u); b += simd_shuffle_xor(b, 2u); c += simd_shuffle_xor(c, 2u); d += simd_shuffle_xor(d, 2u);
    a += simd_shuffle_xor(a, 4u); b += simd_shuffle_xor(b, 4u); c += simd_shuffle_xor(c, 4u); d += simd_shuffle_xor(d, 4u);
    a += simd_shuffle_xor(a, 8u); b += simd_shuffle_xor(b, 8u); c += simd_shuffle_xor(c, 8u); d += simd_shuffle_xor(d, 8u);
}

inline float hs_sw16_proj_cone_lane_mtl(float x_in, float mu_k, int c_me, uint stid, bool valid_k, uint half_in_w32) {
    const ushort base = static_cast<ushort>((half_in_w32 << 4) + static_cast<uint>(c_me * 3));
    float xn  = simd_shuffle(x_in, static_cast<ushort>(base + 0u));
    float xt1 = simd_shuffle(x_in, static_cast<ushort>(base + 1u));
    float xt2 = simd_shuffle(x_in, static_cast<ushort>(base + 2u));
    if (!valid_k) return 0.0f;
    float ln = fmax(0.0f, xn);
    if (static_cast<int>(stid) == c_me * 3) return ln;
    float max_ft = mu_k * ln;
    float lt_m2  = fma(xt1, xt1, xt2 * xt2);
    if (lt_m2 > max_ft * max_ft) {
        return x_in * (max_ft * rsqrt(fmax(lt_m2, 1e-16f)));
    }
    return x_in;
}

inline void hs_delassus_spg_reg5_core_mtl(
    const device HsModelDev& M,
    const device HsStateDev& S,
    threadgroup HsDelassusReg5TG& sm,
    int nc,
    int pg_iters,
    uint B,
    uint e,
    uint stid,
    uint half_in_w32)
{
    const int NB = M.nb;
    const device int* m_parent   = M.body_parent;
    const device int* m_jnt_type = M.body_jnt_type;
    const int NR = (M.n_free_roots > 0) ? M.n_free_roots : ((m_jnt_type[0] == 0) ? 1 : 0);
    const float stiff_sc  = S.dr_stiff_scale ? S.dr_stiff_scale[e] : 1.0f;
    const float cfm_rel   = 0.032f / fmax(stiff_sc, 0.5f);
    const float baum_gain = clamp(22.0f * stiff_sc, 12.0f, 32.0f);

    const int n_d = nc * 3;
    const bool valid_k = (static_cast<int>(stid) < n_d);
    const int c_me = valid_k ? hs_div3_u7(static_cast<int>(stid)) : 0;

    const ulong w32_e = static_cast<ulong>(e >> 5);
    const uint  l32_e = e & 31u;

    float my_depth = 0.0f;
    float my_mu    = 1.0f;
    float my_imp_d = 0.0f;
    int   my_ckey  = 0;
    int   my_has_b2 = 0;

    if (static_cast<int>(stid) < nc) {
        int c = static_cast<int>(stid);
        const device float* cf_c = hs_conf_ptr_mtl(S, e, c);
        float4 c0 = hs_ld_f4(cf_c + 0);
        float4 c1 = hs_ld_f4(cf_c + 4);
        float4 c3 = hs_ld_f4(cf_c + 12);
        uint pk = as_type<uint>(cf_c[8]);
        int b2_g2 = as_type<int>(c3.x);
        int cb_c  = hs_unpack_cb_mtl(pk);
        int cb2_c = (b2_g2 >= 0) ? (b2_g2 & 0xFFFF) : -1;
        my_ckey = (b2_g2 >= 0) ? static_cast<int>(pk ^ (static_cast<uint>(b2_g2) * 2654435761u)) : static_cast<int>(pk);
        my_has_b2 = (cb2_c >= 0) ? 1 : 0;
        sm.cb[c]  = cb_c;
        sm.cb2[c] = cb2_c;
        int d_c = 0;
        for (int cur = cb_c; cur >= 0 && m_jnt_type[cur] != 0; cur = m_parent[cur]) ++d_c;
        sm.cd[c] = d_c;
        int d2_c = 0;
        if (cb2_c >= 0) {
            for (int cur = cb2_c; cur >= 0 && m_jnt_type[cur] != 0; cur = m_parent[cur]) ++d2_c;
        }
        sm.cd2[c] = d2_c;

        float3s P  = {c0.x, c0.y, c0.z};
        float3s nw = {c1.x, c1.y, c1.z};
        my_depth = c0.w;
        my_mu    = c1.w;
        my_imp_d = c3.w;
        float3s t1, t2;
        build_tangent_basis_mtl(nw, t1, t2);

        sm.cp[c * 3 + 0] = P.x;  sm.cp[c * 3 + 1] = P.y;  sm.cp[c * 3 + 2] = P.z;
        int d0 = c * 9;
        sm.u_dir[d0 + 0] = nw.x; sm.u_dir[d0 + 1] = nw.y; sm.u_dir[d0 + 2] = nw.z;
        sm.u_dir[d0 + 3] = t1.x; sm.u_dir[d0 + 4] = t1.y; sm.u_dir[d0 + 5] = t1.z;
        sm.u_dir[d0 + 6] = t2.x; sm.u_dir[d0 + 7] = t2.y; sm.u_dir[d0 + 8] = t2.z;

        if (my_imp_d > 0.0f) {
            const device float* p_vel_e = S.vel + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5) + l32_e;
            float3s w1  = {p_vel_e[static_cast<ulong>(cb_c*6+0) << 5], p_vel_e[static_cast<ulong>(cb_c*6+1) << 5], p_vel_e[static_cast<ulong>(cb_c*6+2) << 5]};
            float3s vO1 = {p_vel_e[static_cast<ulong>(cb_c*6+3) << 5], p_vel_e[static_cast<ulong>(cb_c*6+4) << 5], p_vel_e[static_cast<ulong>(cb_c*6+5) << 5]};
            float3s v_pt = v3_add(vO1, v3_cross(w1, P));
            if (cb2_c >= 0) {
                float3s w2  = {p_vel_e[static_cast<ulong>(cb2_c*6+0) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+1) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+2) << 5]};
                float3s vO2 = {p_vel_e[static_cast<ulong>(cb2_c*6+3) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+4) << 5], p_vel_e[static_cast<ulong>(cb2_c*6+5) << 5]};
                v_pt = v3_sub(v_pt, v3_add(vO2, v3_cross(w2, P)));
            }
            float one_m_dtB = 1.0f - M.dt * c3.z;
            sm.v_des[c * 3 + 0] = one_m_dtB * v3_dot(nw, v_pt) + M.dt * (c3.y * stiff_sc) * my_depth;
            sm.v_des[c * 3 + 1] = one_m_dtB * v3_dot(t1, v_pt);
            sm.v_des[c * 3 + 2] = one_m_dtB * v3_dot(t2, v_pt);
        } else {
            sm.v_des[c * 3 + 0] = clamp(baum_gain * my_depth, 0.0f, 1.0f);
            sm.v_des[c * 3 + 1] = 0.0f;
            sm.v_des[c * 3 + 2] = 0.0f;
        }
    }
    const bool has_dyn2 = (hs_sw16_reduce_max_i32_mtl(my_has_b2) > 0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w[15];
    for (int j = 0; j < 15; ++j) w[j] = 0.0f;
    float w_diag = 0.0f;
    float jv = 0.0f;

    {
        const device float* p_su_e = S.U_aba + ((w32_e * static_cast<ulong>(NB) * 15ul) << 5) + l32_e;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f;
        int cur_b = -1;
        int cur_d = 0;
        int cur_b2 = -1;
        int cur_d2 = 0;
        float3s P_me = {0.0f, 0.0f, 0.0f};
        float3s u_me = {0.0f, 0.0f, 0.0f};

        if (valid_k) {
            cur_b = sm.cb[c_me];
            cur_d = sm.cd[c_me];
            P_me = {sm.cp[c_me * 3 + 0], sm.cp[c_me * 3 + 1], sm.cp[c_me * 3 + 2]};
            u_me = {sm.u_dir[stid * 3 + 0], sm.u_dir[stid * 3 + 1], sm.u_dir[stid * 3 + 2]};
            float3s tO = v3_cross(P_me, u_me);
            f0 = tO.x; f1 = tO.y; f2 = tO.z;
            f3 = u_me.x; f4 = u_me.y; f5 = u_me.z;
            if (has_dyn2) {
                cur_b2 = sm.cb2[c_me];
                cur_d2 = sm.cd2[c_me];
                if (cur_b2 >= 0) {
                    sm.s.ph1.f2[0][stid] = -f0; sm.s.ph1.f2[1][stid] = -f1; sm.s.ph1.f2[2][stid] = -f2;
                    sm.s.ph1.f2[3][stid] = -f3; sm.s.ph1.f2[4][stid] = -f4; sm.s.ph1.f2[5][stid] = -f5;
                }
            }
        }

        for (;;) {
            int my_dmax = (cur_d > cur_d2) ? cur_d : cur_d2;
            int d = hs_sw16_reduce_max_i32_mtl(my_dmax);
            if (d <= 0) break;

            if (has_dyn2 && cur_b2 >= 0 && cur_b == cur_b2 && cur_d == d && cur_d2 == d) {
                f0 += sm.s.ph1.f2[0][stid]; f1 += sm.s.ph1.f2[1][stid]; f2 += sm.s.ph1.f2[2][stid];
                f3 += sm.s.ph1.f2[3][stid]; f4 += sm.s.ph1.f2[4][stid]; f5 += sm.s.ph1.f2[5][stid];
                cur_b2 = -1;
                cur_d2 = 0;
            }

            const bool act = (cur_d == d);
            const int my_b = cur_b;
            const int jt   = act ? m_jnt_type[my_b] : 0;
            const int par  = act ? m_parent[my_b]   : -1;
            const bool act_jnt = (act && jt == 1);
            float sf = 0.0f, dsf = 0.0f;
            if (act_jnt) {
                const device float* su_b = p_su_e + static_cast<ulong>(my_b) * 480ul;
                const float S0 = su_b[0u << 5], S1 = su_b[1u << 5], S2 = su_b[2u << 5];
                const float S3 = su_b[3u << 5], S4 = su_b[4u << 5], S5 = su_b[5u << 5];
                sf = fma(S0, f0, fma(S1, f1, fma(S2, f2, fma(S3, f3, fma(S4, f4, S5 * f5)))));
                float3s S_ax = {S0, S1, S2};
                float3s S_tr = {S3, S4, S5};
                const float qdf = su_b[13u << 5];
                jv = fma(v3_dot(u_me, v3_add(S_tr, v3_cross(S_ax, P_me))), qdf, jv);
                f0 = fma(-su_b[6u  << 5], sf, f0);
                f1 = fma(-su_b[7u  << 5], sf, f1);
                f2 = fma(-su_b[8u  << 5], sf, f2);
                f3 = fma(-su_b[9u  << 5], sf, f3);
                f4 = fma(-su_b[10u << 5], sf, f4);
                f5 = fma(-su_b[11u << 5], sf, f5);
                dsf = su_b[12u << 5] * sf;
                w_diag = fma(dsf, sf, w_diag);
            }
            if (act) {
                cur_b = par;
                cur_d = (par >= 0 && m_jnt_type[par] != 0) ? (cur_d - 1) : 0;
            }

            const bool act2 = (has_dyn2 && cur_d2 == d);
            const int my_b2 = cur_b2;
            const int jt2   = act2 ? m_jnt_type[my_b2] : 0;
            const int par2  = act2 ? m_parent[my_b2]   : -1;
            const bool act2_jnt = (act2 && jt2 == 1);
            float sf2 = 0.0f, dsf2 = 0.0f;
            if (act2_jnt) {
                const device float* su_b = p_su_e + static_cast<ulong>(my_b2) * 480ul;
                const float S0 = su_b[0u << 5], S1 = su_b[1u << 5], S2 = su_b[2u << 5];
                const float S3 = su_b[3u << 5], S4 = su_b[4u << 5], S5 = su_b[5u << 5];
                float g0 = sm.s.ph1.f2[0][stid], g1 = sm.s.ph1.f2[1][stid], g2 = sm.s.ph1.f2[2][stid];
                float g3 = sm.s.ph1.f2[3][stid], g4 = sm.s.ph1.f2[4][stid], g5 = sm.s.ph1.f2[5][stid];
                sf2 = fma(S0, g0, fma(S1, g1, fma(S2, g2, fma(S3, g3, fma(S4, g4, S5 * g5)))));
                float3s S_ax = {S0, S1, S2};
                float3s S_tr = {S3, S4, S5};
                const float qdf = su_b[13u << 5];
                jv = fma(-v3_dot(u_me, v3_add(S_tr, v3_cross(S_ax, P_me))), qdf, jv);
                sm.s.ph1.f2[0][stid] = fma(-su_b[6u  << 5], sf2, g0);
                sm.s.ph1.f2[1][stid] = fma(-su_b[7u  << 5], sf2, g1);
                sm.s.ph1.f2[2][stid] = fma(-su_b[8u  << 5], sf2, g2);
                sm.s.ph1.f2[3][stid] = fma(-su_b[9u  << 5], sf2, g3);
                sm.s.ph1.f2[4][stid] = fma(-su_b[10u << 5], sf2, g4);
                sm.s.ph1.f2[5][stid] = fma(-su_b[11u << 5], sf2, g5);
                dsf2 = su_b[12u << 5] * sf2;
                w_diag = fma(dsf2, sf2, w_diag);
            }
            if (act2) {
                cur_b2 = par2;
                cur_d2 = (par2 >= 0 && m_jnt_type[par2] != 0) ? (cur_d2 - 1) : 0;
            }

            if (!has_dyn2) {
                uint m_any = hs_sw16_ballot_mtl(act_jnt, half_in_w32);
                if (m_any != 0u) {
                    sm.s.ph1.sub.p1.sf[stid] = act_jnt ? sf : 0.0f;
                    sm.s.ph1.sub.p1.sb[stid] = act_jnt ? my_b : -1;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (act_jnt) {
                        const threadgroup float4* sf4 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf);
                        const threadgroup int4*   sb4 = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb);
                        HsChunk4<0,  15>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        HsChunk4<4,  15>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        HsChunk4<8,  15>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                        HsChunk4<12, 15>::rank1_sb(w, dsf, sf4, sb4, my_b, n_d);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                sm.s.ph1.sub.p1.sf[stid]  = act_jnt  ? sf    : 0.0f;
                sm.s.ph1.sub.p1.sb[stid]  = act_jnt  ? my_b  : -1;
                sm.s.ph1.sub.p1.sf2[stid] = act2_jnt ? sf2   : 0.0f;
                sm.s.ph1.sub.p1.sb2[stid] = act2_jnt ? my_b2 : -1;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const threadgroup float4* sf4  = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf);
                const threadgroup int4*   sb4  = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb);
                const threadgroup float4* sf24 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1.sf2);
                const threadgroup int4*   sb24 = reinterpret_cast<const threadgroup int4*>(sm.s.ph1.sub.p1.sb2);
                if (act_jnt) {
                    HsChunk4<0,  15>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsChunk4<4,  15>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsChunk4<8,  15>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsChunk4<12, 15>::rank1_sb(w, dsf, sf4,  sb4,  my_b, n_d);
                    HsChunk4<0,  15>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                    HsChunk4<4,  15>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                    HsChunk4<8,  15>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                    HsChunk4<12, 15>::rank1_sb(w, dsf, sf24, sb24, my_b, n_d);
                }
                if (act2_jnt) {
                    HsChunk4<0,  15>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsChunk4<4,  15>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsChunk4<8,  15>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsChunk4<12, 15>::rank1_sb(w, dsf2, sf4,  sb4,  my_b2, n_d);
                    HsChunk4<0,  15>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                    HsChunk4<4,  15>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                    HsChunk4<8,  15>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                    HsChunk4<12, 15>::rank1_sb(w, dsf2, sf24, sb24, my_b2, n_d);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (NR > 0) {
            const device int* m_vadr = M.body_dof_adr;
            for (int r = 0; r < NR; ++r) {
                const int rb = (M.free_root_body != nullptr) ? M.free_root_body[r] : 0;
                const bool t1 = (valid_k && cur_b == rb);
                const bool t2 = (valid_k && has_dyn2 && cur_b2 == rb);
                if (NR > 1) {
                    if (hs_sw16_reduce_max_i32_mtl((t1 || t2) ? 1 : 0) == 0) continue;
                }
                const device float* p_Lroot_er = S.L_root
                    + (((w32_e * static_cast<ulong>(NR) + static_cast<ulong>(r)) * 21ul) << 5)
                    + static_cast<ulong>(l32_e) * 21ul;
                sm.s.ph1.sub.p1.su[stid] = p_Lroot_er[stid];
                if (stid < 5u) sm.s.ph1.sub.p1.su[16u + stid] = p_Lroot_er[16u + stid];
                if (stid == 0u) {
                    const device float* p_xp = S.xpos  + ((w32_e * static_cast<ulong>(NB) * 3ul) << 5) + l32_e;
                    const device float* p_xq = S.xquat + ((w32_e * static_cast<ulong>(NB) * 4ul) << 5) + l32_e;
                    int va = m_vadr ? m_vadr[rb] : 0;
                    float3s xr   = {p_xp[static_cast<ulong>(rb*3+0) << 5], p_xp[static_cast<ulong>(rb*3+1) << 5], p_xp[static_cast<ulong>(rb*3+2) << 5]};
                    float4s qr   = {p_xq[static_cast<ulong>(rb*4+0) << 5], p_xq[static_cast<ulong>(rb*4+1) << 5], p_xq[static_cast<ulong>(rb*4+2) << 5], p_xq[static_cast<ulong>(rb*4+3) << 5]};
                    float3s vpr  = {SOA(S.qvel, va + 0, B, e), SOA(S.qvel, va + 1, B, e), SOA(S.qvel, va + 2, B, e)};
                    float3s wr_w = q_rot(qr, {SOA(S.qvel, va + 3, B, e), SOA(S.qvel, va + 4, B, e), SOA(S.qvel, va + 5, B, e)});
                    float3s vOr  = v3_sub(vpr, v3_cross(wr_w, xr));
                    sm.root_v[0] = wr_w.x; sm.root_v[1] = wr_w.y; sm.root_v[2] = wr_w.z;
                    sm.root_v[3] = vOr.x;  sm.root_v[4] = vOr.y;  sm.root_v[5] = vOr.z;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float3s wr_w = {sm.root_v[0], sm.root_v[1], sm.root_v[2]};
                float3s vOr  = {sm.root_v[3], sm.root_v[4], sm.root_v[5]};

                float yv[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (t1 || t2) {
                    float vr_dot = v3_dot(u_me, v3_add(vOr, v3_cross(wr_w, P_me)));
                    float fr0 = 0.0f, fr1 = 0.0f, fr2 = 0.0f, fr3 = 0.0f, fr4 = 0.0f, fr5 = 0.0f;
                    if (t1) {
                        jv += vr_dot;
                        fr0 += f0; fr1 += f1; fr2 += f2; fr3 += f3; fr4 += f4; fr5 += f5;
                    }
                    if (t2) {
                        jv -= vr_dot;
                        fr0 += sm.s.ph1.f2[0][stid]; fr1 += sm.s.ph1.f2[1][stid]; fr2 += sm.s.ph1.f2[2][stid];
                        fr3 += sm.s.ph1.f2[3][stid]; fr4 += sm.s.ph1.f2[4][stid]; fr5 += sm.s.ph1.f2[5][stid];
                    }
                    const threadgroup float* L = sm.s.ph1.sub.p1.su;
                    yv[0] = fr0 * L[0];
                    yv[1] = fma(-L[1], yv[0], fr1) * L[6];
                    yv[2] = fma(-L[7], yv[1], fma(-L[2], yv[0], fr2)) * L[11];
                    yv[3] = fma(-L[12], yv[2], fma(-L[8], yv[1], fma(-L[3], yv[0], fr3))) * L[15];
                    yv[4] = fma(-L[16], yv[3], fma(-L[13], yv[2], fma(-L[9], yv[1], fma(-L[4], yv[0], fr4)))) * L[18];
                    yv[5] = fma(-L[19], yv[4], fma(-L[17], yv[3], fma(-L[14], yv[2], fma(-L[10], yv[1], fma(-L[5], yv[0], fr5))))) * L[20];
                    w_diag = fma(yv[0], yv[0], fma(yv[1], yv[1], fma(yv[2], yv[2],
                             fma(yv[3], yv[3], fma(yv[4], yv[4], fma(yv[5], yv[5], w_diag))))));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                sm.s.ph1.sub.p1b.y[0][stid] = yv[0]; sm.s.ph1.sub.p1b.y[1][stid] = yv[1]; sm.s.ph1.sub.p1b.y[2][stid] = yv[2];
                sm.s.ph1.sub.p1b.y[3][stid] = yv[3]; sm.s.ph1.sub.p1b.y[4][stid] = yv[4]; sm.s.ph1.sub.p1b.y[5][stid] = yv[5];
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (valid_k) {
                    for (int m = 0; m < 6; ++m) {
                        const float ym = yv[m];
                        const threadgroup float4* ym4 = reinterpret_cast<const threadgroup float4*>(sm.s.ph1.sub.p1b.y[m]);
                        { float4 s = ym4[0]; w[0]  = fma(ym, s.x, w[0]);  w[1]  = fma(ym, s.y, w[1]);  w[2]  = fma(ym, s.z, w[2]);  w[3]  = fma(ym, s.w, w[3]); }
                        { float4 s = ym4[1]; w[4]  = fma(ym, s.x, w[4]);  w[5]  = fma(ym, s.y, w[5]);  w[6]  = fma(ym, s.z, w[6]);  w[7]  = fma(ym, s.w, w[7]); }
                        { float4 s = ym4[2]; w[8]  = fma(ym, s.x, w[8]);  w[9]  = fma(ym, s.y, w[9]);  w[10] = fma(ym, s.z, w[10]); w[11] = fma(ym, s.w, w[11]); }
                        if (n_d > 12) {
                            float4 s = ym4[3]; w[12] = fma(ym, s.x, w[12]); w[13] = fma(ym, s.y, w[13]); w[14] = fma(ym, s.z, w[14]);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    sm.s.p2.sf[stid] = w_diag;
    sm.s.p2.x[stid]  = (M.physics_mode != 0 && valid_k) ? jv : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (static_cast<int>(stid) < nc) {
        int c = static_cast<int>(stid);
        float wn = sm.s.p2.sf[c * 3 + 0];
        float w1 = sm.s.p2.sf[c * 3 + 1];
        float w2 = sm.s.p2.sf[c * 3 + 2];
        float w_blk = fmax(wn, 0.5f * (w1 + w2));
        float cf_c = (my_imp_d > 0.0f)
            ? (((1.0f - my_imp_d) / my_imp_d) * fmax(wn, 1e-6f) / fmax(stiff_sc, 0.5f) + 1e-7f)
            : (w_blk * cfm_rel + 1e-6f);
        if (M.physics_mode != 0) {
            float vn_c = sm.s.p2.x[c * 3 + 0];
            float vt1  = sm.s.p2.x[c * 3 + 1];
            float vt2  = sm.s.p2.x[c * 3 + 2];
            float v_slip = sqrt(vt1 * vt1 + vt2 * vt2);
            my_mu = hs_stribeck_mu_mtl(my_mu, M.stribeck_ratio, M.stribeck_vs, v_slip);
            if (M.contact_restitution > 0.0f) {
                float v_app = fmax(0.0f, -vn_c);
                cf_c *= (1.0f + M.contact_restitution * fmin(v_app, 5.0f) * 0.25f);
                if (my_imp_d <= 0.0f) {
                    sm.v_des[c * 3 + 0] = fmax(0.0f, sm.v_des[c * 3 + 0] - M.contact_restitution * fmax(0.0f, vn_c) * 0.15f);
                } else {
                    sm.v_des[c * 3 + 0] -= M.contact_restitution * fmax(0.0f, vn_c) * 0.15f;
                }
            }
        }
        sm.s.p2.cf[c]   = cf_c;
        sm.s.p2.pinv[c] = 1.0f / (w_blk + cf_c);
        sm.s.p2.p_sc[c] = w_blk + cf_c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (M.physics_mode != 0) {
        sm.s.p2.x[stid] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float b_rhs = 0.0f, pinv_r = 0.0f, psc_r = 0.0f, cf_r = 0.0f;
    if (valid_k) {
        b_rhs  = sm.v_des[stid] - jv;
        pinv_r = sm.s.p2.pinv[c_me];
        psc_r  = sm.s.p2.p_sc[c_me];
        cf_r   = sm.s.p2.cf[c_me];
    }

    const bool has_ws = (S.ws_nc != nullptr && S.ws_key != nullptr && S.ws_lam != nullptr);
    int prev_nc = 0;
    if (has_ws) {
        prev_nc = S.ws_nc[e];
        if (prev_nc > HS_MAX_CON) prev_nc = HS_MAX_CON;
        if (prev_nc < 0) prev_nc = 0;
    }

    bool use_ws = false;
    if (prev_nc > 0) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (static_cast<int>(stid) < nc) sm.s.ws_buf.ckey[stid] = my_ckey;
        if (static_cast<int>(stid) < prev_nc) sm.s.ws_buf.wsk[stid] = *hs_wsk_ptr_mtl(S, e, static_cast<int>(stid));
        if (static_cast<int>(stid + 16u) < prev_nc) sm.s.ws_buf.wsk[stid + 16u] = *hs_wsk_ptr_mtl(S, e, static_cast<int>(stid + 16u));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool exact_order = (prev_nc == nc) &&
            (hs_sw16_ballot_mtl(static_cast<int>(stid) >= nc || sm.s.ws_buf.wsk[stid] == my_ckey, half_in_w32) == 0xFFFFu);

        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, my_ws_n2 = 0.0f;
        if (static_cast<int>(stid) < nc) {
            int c = static_cast<int>(stid);
            int match_k = -1;
            if (exact_order) {
                match_k = c;
            } else {
                int rank_c = 0;
                for (int p = 0; p < c; ++p) {
                    if (sm.s.ws_buf.ckey[p] == my_ckey) ++rank_c;
                }
                int seen = 0;
                for (int k = 0; k < prev_nc; ++k) {
                    if (sm.s.ws_buf.wsk[k] == my_ckey) {
                        if (seen == rank_c) { match_k = k; break; }
                        ++seen;
                    }
                }
            }
            if (match_k >= 0) {
                const device float* p_wsl_k = hs_wsl_ptr_mtl(S, e, match_k);
                x0 = p_wsl_k[0];
                x1 = p_wsl_k[1];
                x2 = p_wsl_k[2];
                hs_proj_cone_3(my_mu, x0, x1, x2);
            }
            my_ws_n2 = fma(x0, x0, fma(x1, x1, x2 * x2));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        sm.s.p2.x[stid] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (static_cast<int>(stid) < nc) {
            int c = static_cast<int>(stid);
            sm.s.p2.x[c * 3 + 0] = x0;
            sm.s.p2.x[c * 3 + 1] = x1;
            sm.s.p2.x[c * 3 + 2] = x2;
        }
        float tot_ws = hs_sw16_reduce_sum_f32_mtl(my_ws_n2);
        use_ws = (tot_ws > 1e-12f);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    my_mu = simd_shuffle(my_mu, static_cast<ushort>((half_in_w32 << 4) + static_cast<uint>(c_me)));
    float xp = 0.0f, gp = 0.0f, bd0 = 0.0f, x_cur = 0.0f;
    if (!use_ws) {
        gp = -b_rhs;
        float x_try = valid_k ? (pinv_r * b_rhs) : 0.0f;
        x_cur = hs_sw16_proj_cone_lane_mtl(x_try, my_mu, c_me, stid, valid_k, half_in_w32);
        sm.s.p2.x[stid] = x_cur;
        bd0 = hs_sw16_reduce_sum_f32_mtl(valid_k ? (b_rhs * x_cur) : 0.0f);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        x_cur = sm.s.p2.x[stid];
    }

    const bool skip_conf_w = ((pg_iters & 0x40000000) != 0);
    const int  n_pg_iters  = pg_iters & 0x3FFFFFFF;
    const bool lane_spg = (use_ws || bd0 > 1e-12f) && (n_pg_iters > 0);
    if (lane_spg) {
        const int n_spg = n_pg_iters;
        const int min_it = use_ws ? 2 : 3;

        for (int it = 0; it < n_spg; ++it) {
            const threadgroup float4* sx4 = reinterpret_cast<const threadgroup float4*>(sm.s.p2.x);
            float xk = x_cur;
            float Ax = cf_r * xk;
            { float4 s = sx4[0]; Ax = fma(w[0],  s.x, fma(w[1],  s.y, fma(w[2],  s.z, fma(w[3],  s.w, Ax)))); }
            { float4 s = sx4[1]; Ax = fma(w[4],  s.x, fma(w[5],  s.y, fma(w[6],  s.z, fma(w[7],  s.w, Ax)))); }
            { float4 s = sx4[2]; Ax = fma(w[8],  s.x, fma(w[9],  s.y, fma(w[10], s.z, fma(w[11], s.w, Ax)))); }
            if (n_d > 12) {
                float4 s = sx4[3]; Ax = fma(w[12], s.x, fma(w[13], s.y, fma(w[14], s.z, Ax)));
            }

            float alpha = 0.25f;
            bool stop_now = false;

            if (it == 0 && !use_ws) {
                float dAd0 = hs_sw16_reduce_sum_f32_mtl(valid_k ? (xk * Ax) : 0.0f);
                alpha = (dAd0 > 1e-12f) ? clamp(bd0 / dAd0, 0.05f, 1.5f) : 0.5f;
            } else if (it == 0 && use_ws) {
                float gk = valid_k ? (Ax - b_rhs) : 0.0f;
                if (valid_k) { xp = xk; gp = gk; }
                float xn = hs_sw16_proj_cone_lane_mtl(valid_k ? fma(-pinv_r, gk, xk) : 0.0f, my_mu, c_me, stid, valid_k, half_in_w32);
                float dk = valid_k ? (xn - xk) : 0.0f;
                float my_pg2 = dk * dk;
                float my_x2  = valid_k ? (xk * xk) : 0.0f;
                hs_sw16_reduce_sum2_f32_mtl(my_pg2, my_x2);
                if (my_pg2 <= 1e-7f * (my_x2 + 1e-6f)) stop_now = true;
                else alpha = 0.25f;
            } else {
                const bool odd_it = ((it & 1) != 0);
                float my_step2 = 0.0f, my_xn2 = 0.0f, my_sy = 0.0f, my_bb = 0.0f;
                if (valid_k) {
                    float gk = Ax - b_rhs;
                    float sk = xk - xp;
                    float yk = gk - gp;
                    float s2 = sk * sk;
                    my_step2 = s2; my_xn2 = xk * xk; my_sy = sk * yk;
                    my_bb = odd_it ? (s2 * psc_r) : (yk * yk * pinv_r);
                    xp = xk; gp = gk;
                }
                hs_sw16_reduce_sum4_f32_mtl(my_step2, my_xn2, my_sy, my_bb);
                if (it >= min_it && my_step2 <= 1e-6f * (my_xn2 + 1e-5f)) {
                    stop_now = true;
                } else {
                    if (odd_it) alpha = (my_sy > 1e-12f) ? clamp(my_bb / my_sy, 0.05f, 3.0f) : 0.25f;
                    else        alpha = (my_bb > 1e-12f && my_sy > 1e-12f) ? clamp(my_sy / my_bb, 0.05f, 3.0f) : 0.25f;
                    if (it == n_spg - 1) alpha = fmin(alpha, 0.85f);
                }
            }

            if (stop_now) break;

            float x_try = valid_k ? fma(-(alpha * pinv_r), gp, xp) : 0.0f;
            x_cur = hs_sw16_proj_cone_lane_mtl(x_try, my_mu, c_me, stid, valid_k, half_in_w32);
            sm.s.p2.x[stid] = x_cur;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float x0_fin = 0.0f, x1_fin = 0.0f, x2_fin = 0.0f;
    if (static_cast<int>(stid) < nc) {
        int c = static_cast<int>(stid);
        x0_fin = lane_spg ? sm.s.p2.x[c * 3 + 0] : 0.0f;
        x1_fin = lane_spg ? sm.s.p2.x[c * 3 + 1] : 0.0f;
        x2_fin = lane_spg ? sm.s.p2.x[c * 3 + 2] : 0.0f;
        if (!skip_conf_w || (lane_spg && NB > 128)) {
            device float* cf_c = hs_conf_ptr_mtl(S, e, c);
            cf_c[9] = x0_fin; cf_c[10] = x1_fin; cf_c[11] = x2_fin;
        }
        if (has_ws) {
            *hs_wsk_ptr_mtl(S, e, c) = my_ckey;
            device float* p_wsl_c = hs_wsl_ptr_mtl(S, e, c);
            p_wsl_c[0] = x0_fin; p_wsl_c[1] = x1_fin; p_wsl_c[2] = x2_fin;
        }
    }
    if (stid == 0u && has_ws) S.ws_nc[e] = nc;

    if (lane_spg && NB <= 128) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool has_imp = (static_cast<int>(stid) < nc) && (x0_fin != 0.0f || x1_fin != 0.0f || x2_fin != 0.0f);
        int my_cb_pre = -1;
        if (static_cast<int>(stid) < nc) {
            my_cb_pre = has_imp ? sm.cb[stid] : -1;
            sm.cb[stid] = my_cb_pre;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (has_imp) {
            int c = static_cast<int>(stid);
            const int d0 = c * 9;
            float3s P  = {sm.cp[c * 3 + 0], sm.cp[c * 3 + 1], sm.cp[c * 3 + 2]};
            float3s nw = {sm.u_dir[d0 + 0], sm.u_dir[d0 + 1], sm.u_dir[d0 + 2]};
            float3s t1 = {sm.u_dir[d0 + 3], sm.u_dir[d0 + 4], sm.u_dir[d0 + 5]};
            float3s t2 = {sm.u_dir[d0 + 6], sm.u_dir[d0 + 7], sm.u_dir[d0 + 8]};
            float3s F  = v3_add(v3_mul(nw, x0_fin), v3_add(v3_mul(t1, x1_fin), v3_mul(t2, x2_fin)));
            float3s tO = v3_cross(P, F);
            if (M.physics_mode != 0 && M.contact_rolling_mu > 0.0f && x0_fin > 0.0f) {
                int cb_rot = my_cb_pre;
                if (cb_rot >= 0 && cb_rot < NB) {
                    const device float* p_vel_e = S.vel + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5) + l32_e;
                    float3s wb = {
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 0) << 5],
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 1) << 5],
                        p_vel_e[static_cast<ulong>(cb_rot * 6 + 2) << 5]
                    };
                    float i_min = fmin(M.body_inertia[cb_rot * 3 + 0], fmin(M.body_inertia[cb_rot * 3 + 1], M.body_inertia[cb_rot * 3 + 2]));
                    float m_sc = S.dr_mass_scale ? S.dr_mass_scale[e] : 1.0f;
                    int k_same = 0;
                    for (int q = 0; q < nc; ++q) { if (sm.cb[q] == cb_rot) ++k_same; }
                    float c_rot = 0.5f * fmax(i_min * m_sc, 1e-6f) / static_cast<float>(k_same > 0 ? k_same : 1);
                    float mu_r = M.contact_rolling_mu * (S.dr_friction_scale ? S.dr_friction_scale[e] : 1.0f);
                    tO = v3_add(tO, hs_rot_contact_couple_mtl(x0_fin, c_rot, 1.5f * mu_r, mu_r, nw, t1, t2, wb));
                }
            }
            sm.s.ph1.sub.p1b.y[0][c] = tO.x; sm.s.ph1.sub.p1b.y[1][c] = tO.y; sm.s.ph1.sub.p1b.y[2][c] = tO.z;
            sm.s.ph1.sub.p1b.y[3][c] = F.x;  sm.s.ph1.sub.p1b.y[4][c] = F.y;  sm.s.ph1.sub.p1b.y[5][c] = F.z;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (stid == 0u) {
            device float* p_pA_w32 = S.pA + ((w32_e * static_cast<ulong>(NB) * 6ul) << 5);
            ulong act_lo = 0ul, act_hi = 0ul;
            ulong dirty_lo = 0ul, dirty_hi = 0ul;
            int acc_cb = -1;
            float3s acc_tO = {0.0f, 0.0f, 0.0f}, acc_F = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < nc; ++c) {
                int cb = sm.cb[c];
                if (cb < 0) continue;
                float3s tO = {sm.s.ph1.sub.p1b.y[0][c], sm.s.ph1.sub.p1b.y[1][c], sm.s.ph1.sub.p1b.y[2][c]};
                float3s F  = {sm.s.ph1.sub.p1b.y[3][c], sm.s.ph1.sub.p1b.y[4][c], sm.s.ph1.sub.p1b.y[5][c]};
                if (cb == acc_cb) {
                    acc_tO = v3_add(acc_tO, tO);
                    acc_F  = v3_add(acc_F,  F);
                } else {
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                    acc_cb = cb; acc_tO = tO; acc_F = F;
                }
                int cb2 = sm.cb2[c];
                if (cb2 >= 0) {
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                    acc_cb = -1; acc_tO = {0.0f, 0.0f, 0.0f}; acc_F = {0.0f, 0.0f, 0.0f};
                    hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, cb2, {-tO.x, -tO.y, -tO.z}, {-F.x, -F.y, -F.z}, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                }
            }
            hs_flush_imp_p32_mtl(p_pA_w32, l32_e, true, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
            if (dirty_lo != 0ul || dirty_hi != 0ul) {
                device uint* p_msk = hs_spg_masks_ptr(S) + ((w32_e * 8ul) << 5);
                p_msk[(0u << 5) + l32_e] = static_cast<uint>(act_lo);
                p_msk[(1u << 5) + l32_e] = static_cast<uint>(act_lo >> 32);
                p_msk[(4u << 5) + l32_e] = static_cast<uint>(dirty_lo);
                p_msk[(5u << 5) + l32_e] = static_cast<uint>(dirty_lo >> 32);
                if (NB > 64) {
                    p_msk[(2u << 5) + l32_e] = static_cast<uint>(act_hi);
                    p_msk[(3u << 5) + l32_e] = static_cast<uint>(act_hi >> 32);
                    p_msk[(6u << 5) + l32_e] = static_cast<uint>(dirty_hi);
                    p_msk[(7u << 5) + l32_e] = static_cast<uint>(dirty_hi >> 32);
                }
                hs_spg_active_ptr(S, B)[e] = 1;
            } else {
                hs_spg_active_ptr(S, B)[e] = 0;
            }
        }
    } else {
        if (stid == 0u) hs_spg_active_ptr(S, B)[e] = lane_spg ? 2 : 0;
    }
}

kernel void hypersim_delassus_reg5_pack2_w32_f32(
    constant Args_hypersim_delassus_reg10_f32& a [[buffer(0)]],
    uint3 tg_id  [[threadgroup_position_in_grid]],
    uint3 n_tg   [[threadgroups_per_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const device HsStateDev& S = *a.Sp;
    device atomic_uint* qcnt = hs_q_cnts_ptr(S, a.B);
    const uint cnt = atomic_load_explicit(&qcnt[0], memory_order_relaxed);
    if (cnt == 0u) return;

    threadgroup HsDelassusReg5TG sm[4];
    const uint sm_slot     = tid >> 4;
    const uint stid        = tid & 15u;
    const uint half_in_w32 = sm_slot & 1u;
    const uint my_slot     = tg_id.x * 4u + sm_slot;
    const uint total_slots = n_tg.x * 4u;

    for (uint idx = my_slot; idx < cnt; idx += total_slots) {
        const uint e = hs_q5_ids_ptr(S, a.B)[idx];
        int nc = min(S.ncon[e], 5);
        hs_delassus_spg_reg5_core_mtl(*a.Mp, S, sm[sm_slot], nc, a.pg_iters, a.B, e, stid, half_in_w32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hypersim_delassus_reg10_blk32_w32_f32(
    constant Args_hypersim_delassus_reg10_f32& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]],
    uint  lane  [[thread_index_in_threadgroup]])
{
    const device HsStateDev& S = *a.Sp;
    device atomic_uint* qcnt = hs_q_cnts_ptr(S, a.B);
    const uint cnt = atomic_load_explicit(&qcnt[1], memory_order_relaxed);
    if (cnt == 0u) return;

    threadgroup HsDelassusRegTG<32> sm;
    const uint l32 = lane & 31u;
    for (uint idx = tg_id.x; idx < cnt; idx += n_tg.x) {
        const uint e = hs_q10_ids_ptr(S, a.B)[idx];
        int nc = min(S.ncon[e], 10);
        hs_delassus_spg_reg_core<10, 32>(*a.Mp, S, sm, nc, a.pg_iters, a.B, e, l32);
        hs_blk_sync<1>();
    }
}

kernel void hypersim_delassus_reg10_w32_f32(
    constant Args_hypersim_delassus_reg10_f32& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    const device HsStateDev& S = *a.Sp;
    device atomic_uint* qcnt = hs_q_cnts_ptr(S, a.B);
    const uint cnt = atomic_load_explicit(&qcnt[1], memory_order_relaxed);
    if (cnt == 0u) return;

    threadgroup HsDelassusRegTG<32> sm[2];
    const uint sw   = tid >> 5;
    const uint lane = tid & 31u;
    const uint my_slot = tg_id.x * 2u + sw;
    const uint total_slots = n_tg.x * 2u;
    for (uint idx = my_slot; idx < cnt; idx += total_slots) {
        const uint e = hs_q10_ids_ptr(S, a.B)[idx];
        int nc = min(S.ncon[e], 10);
        hs_delassus_spg_reg_core<10, 32>(*a.Mp, S, sm[sw], nc, a.pg_iters, a.B, e, lane);
        hs_blk_sync<1>();
    }
}

kernel void hypersim_delassus_reg21_w32_f32(
    constant Args_hypersim_delassus_tier_f32& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    const device HsStateDev& S = *a.Sp;
    device atomic_uint* qcnt = hs_q_cnts_ptr(S, a.B);
    const uint cnt = atomic_load_explicit(&qcnt[2], memory_order_relaxed);
    if (cnt == 0u) return;

    threadgroup HsDelassusRegTG<64> sm;
    for (uint idx = tg_id.x; idx < cnt; idx += n_tg.x) {
        const uint e = hs_q21_ids_ptr(S, a.B)[idx];
        int nc = min(S.ncon[e], 21);
        hs_delassus_spg_reg_core<21, 64>(*a.Mp, S, sm, nc, a.pg_iters, a.B, e, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hypersim_delassus_reg32_w32_f32(
    constant Args_hypersim_delassus_tier_f32& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    const device HsStateDev& S = *a.Sp;
    device atomic_uint* qcnt = hs_q_cnts_ptr(S, a.B);
    const uint cnt = atomic_load_explicit(&qcnt[3], memory_order_relaxed);
    if (cnt == 0u) return;

    threadgroup HsDelassusRegTG<96> sm;
    for (uint idx = tg_id.x; idx < cnt; idx += n_tg.x) {
        const uint e = hs_q32_ids_ptr(S, a.B)[idx];
        int nc = min(S.ncon[e], HS_MAX_CON);
        hs_delassus_spg_reg_core<32, 96>(*a.Mp, S, sm, nc, a.pg_iters, a.B, e, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hypersim_epilogue_euler_f32(
    constant Args_hypersim_epilogue_euler_f32& a [[buffer(0)]],
    uint3 tg_id  [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]])
{
    const uint e = a.e_off + tg_id.x * tg_dim.x + tid;
    const uint B = a.B;
    const device HsModelDev& M = *a.Mp;
    const device HsStateDev& S = *a.Sp;

    if (tg_id.x == 0u && tid < 8u) {
        atomic_store_explicit(&hs_q_cnts_ptr(S, B)[tid], 0u, memory_order_relaxed);
    }

    const bool valid_e = (e < a.e_end && e < B);
    const int NB = M.nb;
    const int NB6 = NB * 6, NB15 = NB * 15;
    const bool is_free = (M.body_jnt_type[0] == 0);
    const int q0_off = is_free ? 7 : 0;
    const int v0_off = is_free ? 6 : 0;
    const int NR = (M.n_free_roots > 0) ? M.n_free_roots : (is_free ? 1 : 0);
    const float dt = M.dt;
    const bool use_mask = (NB <= 128);
    const bool has_lim = (M.jnt_lo != nullptr && M.jnt_hi != nullptr);

    const uint lane32 = e & 31u;
    const ulong w32 = ((a.e_off & 31u) == 0u)
        ? static_cast<ulong>(simd_broadcast_first(static_cast<int>(e >> 5)))
        : static_cast<ulong>(e >> 5);

    const device int* m_parent   = M.body_parent;
    const device int* m_jnt_type = M.body_jnt_type;
    const device int* m_act_idx  = M.body_act_idx;
    const device int* m_qadr     = M.body_qpos_adr;
    const device int* m_vadr     = M.body_dof_adr;
    const device int* m_ridx     = M.body_root_idx;

    const int spg_act = valid_e ? hs_spg_active_ptr(S, B)[e] : 0;
    const bool do_apply = (spg_act != 0);
    const ulong wave_any = hs_wave_or_u64(do_apply ? 1ul : 0ul);

    if (wave_any != 0ul) {
        const int NBR = (M.n_br_slots > 0 && M.body_br_slot != nullptr) ? M.n_br_slots : NB;
        const int NBR6 = NBR * 6;
        const device int* m_br_s = (M.n_br_slots > 0 && M.body_br_slot != nullptr) ? M.body_br_slot : nullptr;
        device float* p_su   = S.U_aba + ((w32 * static_cast<ulong>(NB15)) << 5);
        device float* p_pA   = S.pA    + ((w32 * static_cast<ulong>(NB6))  << 5);
        device float* p_acc  = S.acc   + ((w32 * static_cast<ulong>(NBR6)) << 5);

        ulong act_lo = 0ul, act_hi = 0ul;
        ulong dirty_lo = 0ul, dirty_hi = 0ul;

        if (do_apply) {
            if (spg_act == 1 && use_mask) {
                const device uint* p_msk = hs_spg_masks_ptr(S) + ((w32 * 8ul) << 5);
                act_lo   = static_cast<ulong>(p_msk[(0u << 5) + lane32]) | (static_cast<ulong>(p_msk[(1u << 5) + lane32]) << 32);
                dirty_lo = static_cast<ulong>(p_msk[(4u << 5) + lane32]) | (static_cast<ulong>(p_msk[(5u << 5) + lane32]) << 32);
                if (NB > 64) {
                    act_hi   = static_cast<ulong>(p_msk[(2u << 5) + lane32]) | (static_cast<ulong>(p_msk[(3u << 5) + lane32]) << 32);
                    dirty_hi = static_cast<ulong>(p_msk[(6u << 5) + lane32]) | (static_cast<ulong>(p_msk[(7u << 5) + lane32]) << 32);
                }
            } else {
                if (!use_mask) {
                    for (int b = 0; b < NB; ++b) {
                        for (int k = 0; k < 6; ++k) p_pA[(static_cast<ulong>(b * 6 + k) << 5) + lane32] = 0.0f;
                        P32(p_su, b * 15 + 14) = 0.0f;
                    }
                }
                int nc = min(S.ncon[e], HS_MAX_CON);

                int acc_cb = -1;
                float3s acc_tO = {0.0f, 0.0f, 0.0f}, acc_F = {0.0f, 0.0f, 0.0f};
                for (int c = 0; c < nc; ++c) {
                    const device float* cf_c = hs_conf_ptr_mtl(S, e, c);
                    float x0 = cf_c[9], x1 = cf_c[10], x2 = cf_c[11];
                    if (x0 == 0.0f && x1 == 0.0f && x2 == 0.0f) continue;
                    int cb = hs_unpack_cb_mtl(as_type<uint>(cf_c[8]));
                    int b2_g2 = as_type<int>(cf_c[12]);
                    int cb2 = (b2_g2 >= 0) ? (b2_g2 & 0xFFFF) : -1;
                    float3s P  = {cf_c[0], cf_c[1], cf_c[2]};
                    float3s nw = {cf_c[4], cf_c[5], cf_c[6]};
                    float3s t1, t2;
                    build_tangent_basis_mtl(nw, t1, t2);
                    float3s F  = v3_add(v3_mul(nw, x0), v3_add(v3_mul(t1, x1), v3_mul(t2, x2)));
                    float3s tO = v3_cross(P, F);
                    if (M.physics_mode != 0 && M.contact_rolling_mu > 0.0f && x0 > 0.0f && cb >= 0 && cb < NB) {
                        const device float* p_vel_e = S.vel + ((w32 * static_cast<ulong>(NB6)) << 5);
                        float3s wb = {
                            p_vel_e[(static_cast<ulong>(cb * 6 + 0) << 5) + lane32],
                            p_vel_e[(static_cast<ulong>(cb * 6 + 1) << 5) + lane32],
                            p_vel_e[(static_cast<ulong>(cb * 6 + 2) << 5) + lane32]
                        };
                        float i_min = fmin(M.body_inertia[cb * 3 + 0], fmin(M.body_inertia[cb * 3 + 1], M.body_inertia[cb * 3 + 2]));
                        float m_sc = S.dr_mass_scale ? S.dr_mass_scale[e] : 1.0f;
                        float c_rot = 0.5f * fmax(i_min * m_sc, 1e-6f) / static_cast<float>(nc > 0 ? nc : 1);
                        float mu_r = M.contact_rolling_mu * (S.dr_friction_scale ? S.dr_friction_scale[e] : 1.0f);
                        tO = v3_add(tO, hs_rot_contact_couple_mtl(x0, c_rot, 1.5f * mu_r, mu_r, nw, t1, t2, wb));
                    }
                    if (cb == acc_cb) {
                        acc_tO = v3_add(acc_tO, tO);
                        acc_F  = v3_add(acc_F,  F);
                    } else {
                        hs_flush_imp_p32_mtl(p_pA, lane32, use_mask, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                        acc_cb = cb; acc_tO = tO; acc_F = F;
                    }
                    if (cb2 >= 0) {
                        hs_flush_imp_p32_mtl(p_pA, lane32, use_mask, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                        acc_cb = -1; acc_tO = {0.0f, 0.0f, 0.0f}; acc_F = {0.0f, 0.0f, 0.0f};
                        hs_flush_imp_p32_mtl(p_pA, lane32, use_mask, cb2, {-tO.x, -tO.y, -tO.z}, {-F.x, -F.y, -F.z}, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
                    }
                }
                hs_flush_imp_p32_mtl(p_pA, lane32, use_mask, acc_cb, acc_tO, acc_F, act_lo, act_hi, dirty_lo, dirty_hi, m_parent);
            }
        }

        const ulong w_lo = use_mask ? hs_wave_or_u64(act_lo) : hs_wave_or_u64(do_apply ? 1ul : 0ul);
        const ulong w_hi = use_mask ? hs_wave_or_u64(act_hi) : 0ul;

        int fb_body = -1;
        float fb_reg[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            ulong m1 = use_mask ? w_hi : 0ul;
            ulong m0 = use_mask ? w_lo : 0ul;
            int b_lin = NB - 1;
            while (use_mask ? (m1 || m0) : (b_lin >= 0)) {
                int b;
                bool lane_do;
                if (!use_mask) {
                    b = b_lin--; lane_do = do_apply;
                } else if (m1) {
                    int bi = simd_broadcast_first(63 - hs_clz64(m1));
                    m1 &= ~(1ul << bi);
                    b = 64 + bi;
                    lane_do = do_apply && (((act_hi >> bi) & 1ul) != 0ul);
                } else {
                    b = simd_broadcast_first(63 - hs_clz64(m0));
                    m0 &= ~(1ul << b);
                    lane_do = do_apply && (((act_lo >> b) & 1ul) != 0ul);
                }
                if (!lane_do) continue;
                const uint bu = static_cast<uint>(simd_broadcast_first(b));
                int jt = simd_broadcast_first(m_jnt_type[bu]);
                if (jt == 0) continue;
                int p  = simd_broadcast_first(m_parent[bu]);
                bool has_c_fb = (fb_body == b);
                bool has_d_fb = (!use_mask) || ((b < 64) ? (((dirty_lo >> b) & 1ul) != 0ul) : (((dirty_hi >> (b - 64)) & 1ul) != 0ul));
                if (!has_c_fb && !has_d_fb) {
                    if (jt == 1) {
                        P32(p_su, bu * 15u + 14u) = 0.0f;
                    }
                    fb_body = -1;
                    continue;
                }
                device float* pa_b = p_pA + static_cast<ulong>(bu) * 192ul;
                float fb[6];
                if (has_c_fb) {
                    for (int k = 0; k < 6; ++k) fb[k] = fb_reg[k];
                    if (has_d_fb) {
                        for (int k = 0; k < 6; ++k) fb[k] += pa_b[(static_cast<uint>(k) << 5) + lane32];
                        if (use_mask) { if (b < 64) dirty_lo &= ~(1ul << b); else dirty_hi &= ~(1ul << (b - 64)); }
                    }
                } else {
                    for (int k = 0; k < 6; ++k) fb[k] = pa_b[(static_cast<uint>(k) << 5) + lane32];
                    if (use_mask) { if (b < 64) dirty_lo &= ~(1ul << b); else dirty_hi &= ~(1ul << (b - 64)); }
                }
                if (jt == 1) {
                    device float* su_b = p_su + static_cast<ulong>(bu) * 480ul;
                    float sf = P32(su_b, 0) * fb[0] + P32(su_b, 1) * fb[1] + P32(su_b, 2) * fb[2]
                             + P32(su_b, 3) * fb[3] + P32(su_b, 4) * fb[4] + P32(su_b, 5) * fb[5];
                    P32(su_b, 14) = sf * P32(su_b, 12);
                    if (p >= 0) {
                        for (int k = 0; k < 6; ++k) fb[k] = fma(-P32(su_b, 6 + k), sf, fb[k]);
                    }
                }
                if (p >= 0) {
                    if (p == b - 1 && m_jnt_type[p] != 0) {
                        for (int k = 0; k < 6; ++k) fb_reg[k] = fb[k];
                        fb_body = p;
                    } else {
                        device float* pa_p = p_pA + static_cast<ulong>(p) * 192ul;
                        bool p_d = (!use_mask) || ((p < 64) ? (((dirty_lo >> p) & 1ul) != 0ul) : (((dirty_hi >> (p - 64)) & 1ul) != 0ul));
                        if (p_d) {
                            for (int k = 0; k < 6; ++k) pa_p[(static_cast<uint>(k) << 5) + lane32] += fb[k];
                        } else {
                            for (int k = 0; k < 6; ++k) pa_p[(static_cast<uint>(k) << 5) + lane32] = fb[k];
                            if (p < 64) dirty_lo |= (1ul << p); else dirty_hi |= (1ul << (p - 64));
                        }
                        fb_body = -1;
                    }
                } else {
                    fb_body = -1;
                }
            }
        }

        if (do_apply) {
            const device float* p_xp = S.xpos  + ((w32 * static_cast<ulong>(NB) * 3ul) << 5);
            const device float* p_xq = S.xquat + ((w32 * static_cast<ulong>(NB) * 4ul) << 5);
            const int nr_eff = (NR > 0) ? NR : 1;

            ulong br_lo = M.br_lo, br_hi = M.br_hi;
            ulong ch_lo = M.ch_lo, ch_hi = M.ch_hi;
            if (use_mask && br_lo == 0ul && ch_lo == 0ul && NB > 1) {
                br_lo = 1ul;
                for (int bb = 1; bb < NB; ++bb) {
                    int pp = m_parent[bb];
                    if (pp >= 0) {
                        if (pp < 64) ch_lo |= (1ul << pp); else ch_hi |= (1ul << (pp - 64));
                        if (pp != bb - 1) {
                            if (pp < 64) br_lo |= (1ul << pp); else br_hi |= (1ul << (pp - 64));
                        }
                    } else {
                        if (bb < 64) br_lo |= (1ul << bb); else br_hi |= (1ul << (bb - 64));
                    }
                }
            }

            float dv_prev[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < NB; ++b) {
                int jt = m_jnt_type[b];
                int p  = m_parent[b];
                float dvb[6];
                const bool has_ch = (!use_mask) || ((b < 64) ? (((ch_lo >> b) & 1ul) != 0ul) : (((ch_hi >> (b - 64)) & 1ul) != 0ul));

                if (jt == 0) {
                    int qa = m_qadr ? m_qadr[b] : 0;
                    int va = m_vadr ? m_vadr[b] : 0;
                    int r  = m_ridx ? m_ridx[b] : 0;
                    bool has_db = (!use_mask) || ((b < 64) ? (((dirty_lo >> b) & 1ul) != 0ul) : (((dirty_hi >> (b - 64)) & 1ul) != 0ul));
                    float3s xb = {P32(p_xp, b*3+0), P32(p_xp, b*3+1), P32(p_xp, b*3+2)};
                    float4s qb = {P32(p_xq, b*4+0), P32(p_xq, b*4+1), P32(p_xq, b*4+2), P32(p_xq, b*4+3)};
                    float vx = SOA(S.qvel, va + 0, B, e);
                    float vy = SOA(S.qvel, va + 1, B, e);
                    float vz = SOA(S.qvel, va + 2, B, e);
                    float wx = SOA(S.qvel, va + 3, B, e);
                    float wy = SOA(S.qvel, va + 4, B, e);
                    float wz = SOA(S.qvel, va + 5, B, e);
                    if (has_db) {
                        const device float* pa_b = p_pA + static_cast<ulong>(b) * 192ul;
                        float fr[6] = {
                            pa_b[(0u << 5) + lane32], pa_b[(1u << 5) + lane32], pa_b[(2u << 5) + lane32],
                            pa_b[(3u << 5) + lane32], pa_b[(4u << 5) + lane32], pa_b[(5u << 5) + lane32]
                        };
                        sym6_cholesky_solve_L_root_mtl(S.L_root, e, r, nr_eff, fr, dvb);
                        float3s dwr_w   = {dvb[0], dvb[1], dvb[2]};
                        float3s dvr_O   = {dvb[3], dvb[4], dvb[5]};
                        float3s dvpr    = v3_add(dvr_O, v3_cross(dwr_w, xb));
                        float3s dwr_loc = q_rot_inv(qb, dwr_w);
                        vx += dvpr.x; vy += dvpr.y; vz += dvpr.z;
                        wx += dwr_loc.x; wy += dwr_loc.y; wz += dwr_loc.z;
                        SOA(S.qvel, va + 0, B, e) = vx; SOA(S.qvel, va + 1, B, e) = vy; SOA(S.qvel, va + 2, B, e) = vz;
                        SOA(S.qvel, va + 3, B, e) = wx; SOA(S.qvel, va + 4, B, e) = wy; SOA(S.qvel, va + 5, B, e) = wz;
                    } else {
                        for (int k = 0; k < 6; ++k) dvb[k] = 0.0f;
                    }
                    SOA(S.qpos, qa + 0, B, e) = xb.x + dt * vx;
                    SOA(S.qpos, qa + 1, B, e) = xb.y + dt * vy;
                    SOA(S.qpos, qa + 2, B, e) = xb.z + dt * vz;
                    float4s qb_n = q_integrate_local(qb, {wx, wy, wz}, dt);
                    SOA(S.qpos, qa + 3, B, e) = qb_n.w; SOA(S.qpos, qa + 4, B, e) = qb_n.x;
                    SOA(S.qpos, qa + 5, B, e) = qb_n.y; SOA(S.qpos, qa + 6, B, e) = qb_n.z;
                } else {
                    if (p < 0) {
                        for (int k = 0; k < 6; ++k) dvb[k] = 0.0f;
                    } else if (p == b - 1) {
                        for (int k = 0; k < 6; ++k) dvb[k] = dv_prev[k];
                    } else {
                        const int sp = m_br_s ? m_br_s[p] : p;
                        for (int k = 0; k < 6; ++k) dvb[k] = p_acc[(static_cast<ulong>(sp * 6 + k) << 5) + lane32];
                    }
                    if (jt == 1) {
                        int j  = m_act_idx[b];
                        int qa = m_qadr ? m_qadr[b] : (q0_off + j);
                        int va = m_vadr ? m_vadr[b] : (v0_off + j);
                        const device float* su_b = p_su + static_cast<ulong>(b) * 480ul;
                        float dot_u = fma(P32(su_b, 6), dvb[0], fma(P32(su_b, 7), dvb[1], fma(P32(su_b, 8), dvb[2],
                                      fma(P32(su_b, 9), dvb[3], fma(P32(su_b, 10), dvb[4], P32(su_b, 11) * dvb[5])))));
                        bool act_b = (!use_mask) || ((b < 64) ? (((act_lo >> b) & 1ul) != 0ul) : (((act_hi >> (b - 64)) & 1ul) != 0ul));
                        float ub = act_b ? P32(su_b, 14) : 0.0f;
                        float dqj = ub - dot_u;
                        float qv = clamp(SOA(S.qvel, va, B, e) + dqj, -40.0f, 40.0f);
                        float qn = SOA(S.qpos, qa, B, e) + dt * qv;
                        if (has_lim) {
                            float lo = M.jnt_lo[j], hi = M.jnt_hi[j];
                            if (qn < lo) { qn = lo; if (qv < 0.0f) qv = 0.0f; }
                            else if (qn > hi) { qn = hi; if (qv > 0.0f) qv = 0.0f; }
                        }
                        SOA(S.qpos, qa, B, e) = qn;
                        SOA(S.qvel, va, B, e) = qv;
                        if (has_ch) {
                            for (int k = 0; k < 6; ++k) dvb[k] = fma(P32(su_b, k), dqj, dvb[k]);
                        }
                    }
                }
                if (has_ch) {
                    for (int k = 0; k < 6; ++k) dv_prev[k] = dvb[k];
                    const bool is_br = (!use_mask) || ((b < 64) ? (((br_lo >> b) & 1ul) != 0ul) : (((br_hi >> (b - 64)) & 1ul) != 0ul));
                    if (is_br) {
                        const int sb = m_br_s ? m_br_s[b] : b;
                        if (sb >= 0) {
                            for (int k = 0; k < 6; ++k) p_acc[(static_cast<ulong>(sb * 6 + k) << 5) + lane32] = dvb[k];
                        }
                    }
                }
            }
            return;
        }
    }

    if (!valid_e) return;

    for (int b = 0; b < NB; ++b) {
        int jt = m_jnt_type[b];
        if (jt == 0) {
            int qa = m_qadr ? m_qadr[b] : 0;
            int va = m_vadr ? m_vadr[b] : 0;
            SOA(S.qpos, qa + 0, B, e) += dt * SOA(S.qvel, va + 0, B, e);
            SOA(S.qpos, qa + 1, B, e) += dt * SOA(S.qvel, va + 1, B, e);
            SOA(S.qpos, qa + 2, B, e) += dt * SOA(S.qvel, va + 2, B, e);
            float4s q0_c = {SOA(S.qpos, qa + 3, B, e), SOA(S.qpos, qa + 4, B, e), SOA(S.qpos, qa + 5, B, e), SOA(S.qpos, qa + 6, B, e)};
            float3s w0_c = {SOA(S.qvel, va + 3, B, e), SOA(S.qvel, va + 4, B, e), SOA(S.qvel, va + 5, B, e)};
            float4s q0_n = q_integrate_local(q0_c, w0_c, dt);
            SOA(S.qpos, qa + 3, B, e) = q0_n.w; SOA(S.qpos, qa + 4, B, e) = q0_n.x;
            SOA(S.qpos, qa + 5, B, e) = q0_n.y; SOA(S.qpos, qa + 6, B, e) = q0_n.z;
        } else if (jt == 1) {
            int j  = m_act_idx[b];
            int qa = m_qadr ? m_qadr[b] : (q0_off + j);
            int va = m_vadr ? m_vadr[b] : (v0_off + j);
            float qv = clamp(SOA(S.qvel, va, B, e), -40.0f, 40.0f);
            float qn = SOA(S.qpos, qa, B, e) + dt * qv;
            if (has_lim) {
                float lo = M.jnt_lo[j], hi = M.jnt_hi[j];
                if (qn < lo) { qn = lo; if (qv < 0.0f) qv = 0.0f; }
                else if (qn > hi) { qn = hi; if (qv > 0.0f) qv = 0.0f; }
            }
            SOA(S.qpos, qa, B, e) = qn;
            SOA(S.qvel, va, B, e) = qv;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2c: Post-Kinematics + Contact Force Recording
// ---------------------------------------------------------------------------
struct Args_hypersim_record_contacts_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    const device int*        target_slot;
    const device int*        target_is_smear;
    const device float*      target_pos;
    uint                     B;
    uint                     e_off;
    uint                     e_end;
};

kernel void hypersim_record_contacts_f32(
    constant Args_hypersim_record_contacts_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint e = a.e_off + gid.x;
    uint B = a.B;
    if (e >= a.e_end || e >= B) return;
    const device HsModelDev& M = *a.Mp;
    const device HsStateDev& S = *a.Sp;
    const bool is_free = (M.body_jnt_type[0] == 0);
    const int q0_off = is_free ? 7 : 0;
    const float dt = M.dt;
    const int nc = S.ncon[e];
    const ulong w32 = static_cast<ulong>(e >> 5);
    const uint lane32 = e & 31u;
    device float* p_xpos  = S.xpos  + ((w32 * static_cast<ulong>(M.nb) * 3ul) << 5);
    device float* p_xquat = S.xquat + ((w32 * static_cast<ulong>(M.nb) * 4ul) << 5);

    float3s com_n = {0.0f, 0.0f, 0.0f};
    float com_d = 0.0f;
    int prev_b = -1;
    float3s x_prev = {0.0f, 0.0f, 0.0f};
    float4s q_prev = {1.0f, 0.0f, 0.0f, 0.0f};
    const device int* m_qadr_r = M.body_qpos_adr;
    for (int b = 0; b < M.nb; ++b) {
        int p  = M.body_parent[b];
        int jt = M.body_jnt_type[b];
        float3s xb;
        float4s qb;
        if (p < 0) {
            if (jt == 0) {
                int qa = m_qadr_r ? m_qadr_r[b] : 0;
                xb = {SOA(S.qpos, qa + 0, B, e), SOA(S.qpos, qa + 1, B, e), SOA(S.qpos, qa + 2, B, e)};
                qb = q_norm({SOA(S.qpos, qa + 3, B, e), SOA(S.qpos, qa + 4, B, e), SOA(S.qpos, qa + 5, B, e), SOA(S.qpos, qa + 6, B, e)});
            } else {
                xb = {M.body_pos[b*3+0], M.body_pos[b*3+1], M.body_pos[b*3+2]};
                float4s qf = {M.body_quat[b*4+0], M.body_quat[b*4+1], M.body_quat[b*4+2], M.body_quat[b*4+3]};
                if (jt == 1) {
                    int j  = M.body_act_idx[b];
                    int qa = m_qadr_r ? m_qadr_r[b] : (q0_off + j);
                    qb = q_norm(q_mul(qf, q_from_axis_angle({M.jnt_axis[b*3+0], M.jnt_axis[b*3+1], M.jnt_axis[b*3+2]}, SOA(S.qpos, qa, B, e))));
                } else {
                    qb = q_norm(qf);
                }
            }
        } else {
            float3s xp = (p == prev_b) ? x_prev : float3s{P32(p_xpos, p*3+0), P32(p_xpos, p*3+1), P32(p_xpos, p*3+2)};
            float4s qp = (p == prev_b) ? q_prev : float4s{P32(p_xquat, p*4+0), P32(p_xquat, p*4+1), P32(p_xquat, p*4+2), P32(p_xquat, p*4+3)};
            xb = v3_add(xp, q_rot(qp, {M.body_pos[b*3+0], M.body_pos[b*3+1], M.body_pos[b*3+2]}));
            float4s qf = q_mul(qp, {M.body_quat[b*4+0], M.body_quat[b*4+1], M.body_quat[b*4+2], M.body_quat[b*4+3]});
            if (jt == 1) {
                int j  = M.body_act_idx[b];
                int qa = m_qadr_r ? m_qadr_r[b] : (q0_off + j);
                qb = q_norm(q_mul(qf, q_from_axis_angle({M.jnt_axis[b*3+0], M.jnt_axis[b*3+1], M.jnt_axis[b*3+2]}, SOA(S.qpos, qa, B, e))));
            } else {
                qb = q_norm(qf);
            }
        }
        P32(p_xpos, b*3+0) = xb.x; P32(p_xpos, b*3+1) = xb.y; P32(p_xpos, b*3+2) = xb.z;
        P32(p_xquat, b*4+0) = qb.w; P32(p_xquat, b*4+1) = qb.x; P32(p_xquat, b*4+2) = qb.y; P32(p_xquat, b*4+3) = qb.z;
        x_prev = xb; q_prev = qb; prev_b = b;
        float m = M.body_mass[b];
        if (m > 0.0f) {
            float3s cw = v3_add(xb, q_rot(qb, {M.body_ipos[b*3+0], M.body_ipos[b*3+1], M.body_ipos[b*3+2]}));
            com_n = v3_add(com_n, v3_mul(cw, m));
            com_d += m;
        }
    }
    float inv_m = (com_d > 1e-6f) ? (1.0f / com_d) : 1.0f;
    SOA(S.com_pos, 0, B, e) = com_n.x * inv_m;
    SOA(S.com_pos, 1, B, e) = com_n.y * inv_m;
    SOA(S.com_pos, 2, B, e) = com_n.z * inv_m;

    if (M.ee_site_offsets && M.ee_site_bodies && M.ee_site_pos) {
        for (int l = 0; l < 4; ++l) {
            int s0 = M.ee_site_offsets[l], s1 = M.ee_site_offsets[l + 1];
            float3s acc_e = {0.0f, 0.0f, 0.0f};
            for (int si = s0; si < s1; ++si) {
                int sb = M.ee_site_bodies[si];
                float3s xb = {P32(p_xpos, sb*3+0), P32(p_xpos, sb*3+1), P32(p_xpos, sb*3+2)};
                float4s qb = {P32(p_xquat, sb*4+0), P32(p_xquat, sb*4+1), P32(p_xquat, sb*4+2), P32(p_xquat, sb*4+3)};
                acc_e = v3_add(acc_e, v3_add(xb, q_rot(qb, {M.ee_site_pos[si*3+0], M.ee_site_pos[si*3+1], M.ee_site_pos[si*3+2]})));
            }
            float inv_s = 1.0f / float(s1 > s0 ? (s1 - s0) : 1);
            SOA(S.ee_pos, l*3+0, B, e) = acc_e.x * inv_s;
            SOA(S.ee_pos, l*3+1, B, e) = acc_e.y * inv_s;
            SOA(S.ee_pos, l*3+2, B, e) = acc_e.z * inv_s;
        }
    }

    for (int l = 0; l < 4; ++l) {
        for (int ax = 0; ax < 3; ++ax) {
            SOA(S.limb_total, l*3 + ax, B, e)    = 0.0f;
            SOA(S.limb_target, l*3 + ax, B, e)   = 0.0f;
            SOA(S.limb_ver_hold, l*3 + ax, B, e) = 0.0f;
            SOA(S.limb_ver_tgt, l*3 + ax, B, e)  = 0.0f;
        }
        SOA(S.limb_any_hold, l, B, e) = 0.0f;
        SOA(S.limb_floor, l, B, e)    = 0.0f;
        SOA(S.limb_wall, l, B, e)     = 0.0f;
    }
    for (int s = 0; s < 2; ++s) {
        SOA(S.limb_palmar, s, B, e)   = 0.0f;
        SOA(S.limb_pal_tip, s, B, e)  = 0.0f;
        SOA(S.limb_dorsal, s, B, e)   = 0.0f;
        SOA(S.limb_toe, s, B, e)      = 0.0f;
        SOA(S.limb_midfoot, s, B, e)  = 0.0f;
        SOA(S.limb_heel, s, B, e)     = 0.0f;
        SOA(S.wrist_forearm, s, B, e) = 0.0f;
        for (int fi = 0; fi < 5; ++fi) SOA(S.finger_con, s*5 + fi, B, e) = 0.0f;
    }
    float bundes = 0.0f, bfloor = 0.0f, mpen = 0.0f;

    const float inv_dt = 1.0f / dt;
    const device int* tslot = a.target_slot ? (a.target_slot + static_cast<ulong>(e) * 4) : nullptr;
    const device int* tsmear = a.target_is_smear ? (a.target_is_smear + static_cast<ulong>(e) * 4) : nullptr;
    const device float* tpos = a.target_pos ? (a.target_pos + static_cast<ulong>(e) * 12) : nullptr;

    for (int c = 0; c < nc; ++c) {
        const device float* cf_c = hs_conf_ptr_mtl(S, e, c);
        float4 c0 = *(const device float4*)(cf_c + 0);
        float4 c1 = *(const device float4*)(cf_c + 4);
        float4 c2 = *(const device float4*)(cf_c + 8);
        float cdepth = c0.w;
        if (cdepth > mpen) mpen = cdepth;
        float3s nw = {c1.x, c1.y, c1.z};
        float3s t1, t2;
        build_tangent_basis_mtl(nw, t1, t2);
        float ln = c2.y, lt1 = c2.z, lt2 = c2.w;
        float3s F = {
            (nw.x * ln + t1.x * lt1 + t2.x * lt2) * inv_dt,
            (nw.y * ln + t1.y * lt1 + t2.y * lt2) * inv_dt,
            (nw.z * ln + t1.z * lt1 + t2.z * lt2) * inv_dt
        };
        float fmag = sqrt(v3_dot(F, F));
        if (fmag < 1e-6f) continue;

        uint pk = as_type<uint>(c2.x);
        int b = hs_unpack_cb_mtl(pk);
        int g = hs_unpack_cg_mtl(pk);
        int etag = hs_unpack_etag_mtl(pk);
        float cpx = c0.x, cpy = c0.y, cpz = c0.z;
        int limb = M.rg_limb[g];
        int part = M.rg_part[g];
        int side = M.rg_side[g];

        if (part == HS_PART_WRIST && side >= 0 && side < 2) SOA(S.wrist_forearm, side, B, e) += fmag;

        if (limb >= 0 && limb < 4) {
            SOA(S.limb_total, limb*3+0, B, e) += F.x;
            SOA(S.limb_total, limb*3+1, B, e) += F.y;
            SOA(S.limb_total, limb*3+2, B, e) += F.z;
            if (etag >= 0) SOA(S.limb_any_hold, limb, B, e) += fmag;
            else if (etag == HS_ENV_FLOOR) SOA(S.limb_floor, limb, B, e) += fmag;
            else if (etag == HS_ENV_WALL) SOA(S.limb_wall, limb, B, e) += fmag;

            bool is_smear_hit = false;
            if (etag == HS_ENV_WALL && tsmear && tsmear[limb] && tpos) {
                float dx = cpx - tpos[limb*3+0], dy = cpy - tpos[limb*3+1], dz = cpz - tpos[limb*3+2];
                is_smear_hit = (dx*dx + dy*dy + dz*dz) <= (0.14f * 0.14f);
            }
            bool is_tgt = (tslot && tslot[limb] >= 0 && etag == tslot[limb]) || is_smear_hit;
            if (is_tgt) {
                SOA(S.limb_target, limb*3+0, B, e) += F.x;
                SOA(S.limb_target, limb*3+1, B, e) += F.y;
                SOA(S.limb_target, limb*3+2, B, e) += F.z;
            }

            if (etag >= 0 || is_smear_hit) {
                if (limb < 2) {
                    float4s qb = {P32(p_xquat, b*4+0), P32(p_xquat, b*4+1), P32(p_xquat, b*4+2), P32(p_xquat, b*4+3)};
                    float3s pn_l = {M.rg_palmar_n[g*3+0], M.rg_palmar_n[g*3+1], M.rg_palmar_n[g*3+2]};
                    float3s pn_w = q_rot(qb, pn_l);
                    float dot_p = -(pn_w.x * nw.x + pn_w.y * nw.y + pn_w.z * nw.z);
                    if (dot_p >= 0.0f) {
                        SOA(S.limb_palmar, limb, B, e) += fmag;
                        if (part == HS_PART_FINGERTIP) SOA(S.limb_pal_tip, limb, B, e) += fmag;
                        int fid = M.rg_finger[g];
                        if (fid >= 0 && fid < 5) SOA(S.finger_con, limb*5 + fid, B, e) += fmag;
                        SOA(S.limb_ver_hold, limb*3+0, B, e) += F.x;
                        SOA(S.limb_ver_hold, limb*3+1, B, e) += F.y;
                        SOA(S.limb_ver_hold, limb*3+2, B, e) += F.z;
                        if (is_tgt) {
                            SOA(S.limb_ver_tgt, limb*3+0, B, e) += F.x;
                            SOA(S.limb_ver_tgt, limb*3+1, B, e) += F.y;
                            SOA(S.limb_ver_tgt, limb*3+2, B, e) += F.z;
                        }
                    } else {
                        SOA(S.limb_dorsal, limb, B, e) += fmag;
                    }
                } else {
                    int fs = limb - 2;
                    if (M.foot_ankle_b) {
                        int ab = M.foot_ankle_b[fs];
                        if (ab >= 0 && ab < M.nb) {
                            float3s ax_p = {P32(p_xpos, ab*3+0), P32(p_xpos, ab*3+1), P32(p_xpos, ab*3+2)};
                            float4s ax_q = {P32(p_xquat, ab*4+0), P32(p_xquat, ab*4+1), P32(p_xquat, ab*4+2), P32(p_xquat, ab*4+3)};
                            float3s rel = q_rot_inv(ax_q, {cpx - ax_p.x, cpy - ax_p.y, cpz - ax_p.z});
                            if (rel.x > 0.055f) SOA(S.limb_toe, fs, B, e) += fmag;
                            else if (rel.x < -0.015f) SOA(S.limb_heel, fs, B, e) += fmag;
                            else SOA(S.limb_midfoot, fs, B, e) += fmag;
                        }
                    }
                    SOA(S.limb_ver_hold, limb*3+0, B, e) += F.x;
                    SOA(S.limb_ver_hold, limb*3+1, B, e) += F.y;
                    SOA(S.limb_ver_hold, limb*3+2, B, e) += F.z;
                    if (is_tgt) {
                        SOA(S.limb_ver_tgt, limb*3+0, B, e) += F.x;
                        SOA(S.limb_ver_tgt, limb*3+1, B, e) += F.y;
                        SOA(S.limb_ver_tgt, limb*3+2, B, e) += F.z;
                    }
                }
            }
        } else {
            if (etag == HS_ENV_FLOOR) bfloor += fmag;
            else bundes += fmag;
        }
    }

    SOA(S.body_undes, 0, B, e) = bundes;
    SOA(S.body_floor, 0, B, e) = bfloor;
    SOA(S.self_col, 0, B, e)   = 0.0f;
    SOA(S.max_pen, 0, B, e)    = mpen;
}

// ---------------------------------------------------------------------------
// Kernel 2d: Selective Partial-Reset Delassus Warm-Start Mask (D5) ("PPU")
// ---------------------------------------------------------------------------
struct Args_hypersim_reset_ws_mask_f32 {
    device int*       ws_nc;
    const device int* mask_b;
    uint              B;
};

kernel void hypersim_reset_ws_mask_f32(
    constant Args_hypersim_reset_ws_mask_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint e = gid.x;
    if (e >= a.B) return;
    if (a.mask_b[e] != 0) {
        a.ws_nc[e] = 0;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2e: Zero-Copy GPU Physics-to-Render Pose Packing ("PPPPUU", 0 B TG)
// ---------------------------------------------------------------------------
struct Args_hypersim_pack_render_geoms_f32 {
    const device HsModelDev* Mp;
    const device HsStateDev* Sp;
    const device float*      geom_vis_meta;
    device float*            out_geom_data;
    uint                     B;
    uint                     G_total;
};

kernel void hypersim_pack_render_geoms_f32(
    constant Args_hypersim_pack_render_geoms_f32& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = a.B * a.G_total;
    if (gid >= total || a.G_total == 0u) return;

    const uint e = gid / a.G_total;
    const uint g = gid - e * a.G_total;
    const device float* meta = a.geom_vis_meta + static_cast<ulong>(g) * 20ul;

    float3s pos_out  = {meta[1], meta[2], meta[3]};
    float4s quat_out = {meta[4], meta[5], meta[6], meta[7]};
    const float body_f = meta[18];
    const int bid = (body_f >= -0.5f) ? static_cast<int>(body_f + 0.5f) : -1;

    const device HsModelDev& M = *a.Mp;
    const device HsStateDev& S = *a.Sp;
    if (bid >= 0 && bid < M.nb) {
        const ulong w32 = static_cast<ulong>(e >> 5);
        const uint lane32 = e & 31u;
        const ulong nb = static_cast<ulong>(M.nb);
        const device float* p_xpos  = S.xpos  + ((w32 * nb * 3ul) << 5);
        const device float* p_xquat = S.xquat + ((w32 * nb * 4ul) << 5);
        const float3s xb = {P32(p_xpos, bid * 3 + 0), P32(p_xpos, bid * 3 + 1), P32(p_xpos, bid * 3 + 2)};
        const float4s qb = {P32(p_xquat, bid * 4 + 0), P32(p_xquat, bid * 4 + 1), P32(p_xquat, bid * 4 + 2), P32(p_xquat, bid * 4 + 3)};
        pos_out  = v3_add(xb, q_rot(qb, pos_out));
        quat_out = q_norm(q_mul(qb, quat_out));
    }

    device float* dst = a.out_geom_data + (static_cast<ulong>(e) * a.G_total + g) * 20ul;
    dst[0]  = meta[0];
    dst[1]  = pos_out.x;  dst[2]  = pos_out.y;  dst[3]  = pos_out.z;
    dst[4]  = quat_out.w; dst[5]  = quat_out.x; dst[6]  = quat_out.y; dst[7]  = quat_out.z;
    dst[8]  = meta[8];    dst[9]  = meta[9];    dst[10] = meta[10];
    dst[11] = meta[11];   dst[12] = meta[12];   dst[13] = meta[13];
    dst[14] = meta[14];   dst[15] = meta[15];   dst[16] = meta[16];   dst[17] = meta[17];
    dst[18] = 0.0f;       dst[19] = 0.0f;
}
