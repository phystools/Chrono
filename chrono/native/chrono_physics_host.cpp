// chrono_physics_host.cpp — Chrono GPU Physics Host Runtime Dual-Backend (ROCm HIP 6.4 + NVIDIA CUDA Driver) Host Runtime
//
// Manages 100% VRAM-resident SoA physics state & model tables for B = 1..65536+ parallel articulated worlds.
// Zero compile-time HIP/CUDA SDK dependency; zero OpenMP; never loads amdhip64_7.dll.

#define _CRT_SECURE_NO_WARNINGS
#include "gpu_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
    #define HS_EXPORT extern "C" __declspec(dllexport)
#else
    #define HS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int HS_NB = 78;
constexpr int HS_NQ = 80;
constexpr int HS_NV = 79;
constexpr int HS_NU = 73;
constexpr int HS_MAX_CON = 32;
constexpr int HS_GRID_CELLS = 24 * 12 * 32;
constexpr int HS_GRID_MAX_CELL = 16;
constexpr int HS_HGRID_MAX_CELL = 24;

// Must match `HsModelDev` in `gpu_physics.gpu` layout byte-for-byte!
struct HsModelDev {
    int32_t nb;
    int32_t n_rob_geom;
    int32_t n_hold_geom;
    int32_t n_wall_geom;
    int32_t has_floor;
    float floor_z;
    float floor_mu;
    float hold_mu;
    float wall_mu;
    float dt;
    float gravity_z;
    float total_mass;
    float grid_min[3];
    float grid_inv_cell[3];

    const int32_t* body_parent;
    const int32_t* body_jnt_type;
    const int32_t* body_act_idx;
    const float*   body_pos;
    const float*   body_quat;
    const float*   body_ipos;
    const float*   body_iquat;
    const float*   body_mass;
    const float*   body_inertia;
    const float*   jnt_axis;

    const float*   jnt_lo;
    const float*   jnt_hi;
    const float*   kp;
    const float*   kd;
    const float*   tau_lim;
    const float*   armature;
    const float*   damping;

    const int32_t* rg_body;
    const int32_t* rg_type;
    const float*   rg_pos;
    const float*   rg_quat;
    const float*   rg_size;
    const int32_t* rg_limb;
    const int32_t* rg_part;
    const int32_t* rg_finger;
    const int32_t* rg_side;
    const float*   rg_palmar_n;

    const float*   hg_pos;
    const float*   hg_quat;
    const float*   hg_size;
    const int32_t* hg_slot;

    const float*   wg_pos;
    const float*   wg_quat;
    const float*   wg_size;
    const int32_t* grid_counts;
    const int32_t* grid_items;

    const int32_t* tracked_bodies;
    const int32_t* ee_site_bodies;
    const float*   ee_site_pos;
    const int32_t* ee_site_offsets;
    const int32_t* foot_ankle_b;

    int32_t        num_clips;
    const int32_t* clip_hold_off;
    const int32_t* clip_hold_cnt;
    const int32_t* clip_wall_cnt;
    const float*   clip_grid_min;
    const float*   clip_grid_inv_cell;
    const float*   clip_floor_z;
    const int32_t* clip_has_floor;
    float          hgrid_min[3];
    float          hgrid_inv_cell[3];
    const int32_t* hgrid_counts;
    const int32_t* hgrid_items;
    const float*   clip_hgrid_min;
    const float*   clip_hgrid_inv_cell;

    int32_t        nq;
    int32_t        nv;
    int32_t        nu;
    const float*   jnt_tau_lim;
    const float*   hg_aabb;
    const float*   wg_aabb;
    uint64_t       br_lo;
    uint64_t       br_hi;
    uint64_t       ch_lo;
    uint64_t       ch_hi;
    const int32_t* body_br_slot;
    int32_t        n_br_slots;
    int32_t        _pad_br;

    // Chrono v2.0 --light (0) / --accurate (1) physics mode, ISA atmosphere, Stribeck, viscoelastic & motor tables
    int32_t        physics_mode;
    float          air_density;
    float          elevation_m;
    float          wind_vel[3];
    float          aero_drag_cd;
    float          stribeck_ratio;
    float          stribeck_vs;
    float          contact_restitution;
    float          contact_rolling_mu;
    int32_t        _pad_v2;
    const float*   body_aero_area;
    const float*   motor_omega_max;
    const float*   motor_thermal_scale;
    const float*   motor_coulomb_fric;
    const float*   motor_backlash;
};

// Must match `HsStateDev` in `gpu_physics.gpu` layout byte-for-byte!
struct HsStateDev {
    float* qpos;
    float* qvel;
    float* ctrl;
    float* act_force;
    float* qfrc_bias;

    float* xpos;
    float* xquat;
    float* vel;
    float* S_ax;
    float* S_tr;
    float* c_bias;
    float* IA;
    float* pA;
    float* U_aba;
    float* D_inv;
    float* u_aba;
    float* acc;
    float* L_root;

    float* com_pos;
    float* ee_pos;
    float* limb_total;
    float* limb_target;
    float* limb_ver_hold;
    float* limb_ver_tgt;
    float* limb_any_hold;
    float* limb_floor;
    float* limb_wall;
    float* limb_palmar;
    float* limb_pal_tip;
    float* limb_dorsal;
    float* finger_con;
    float* limb_toe;
    float* limb_midfoot;
    float* limb_heel;
    float* wrist_forearm;
    float* body_undes;
    float* body_floor;
    float* self_col;
    float* max_pen;
    int32_t* ncon;

    float* dr_friction_scale;
    float* dr_stiff_scale;
    float* dr_pd_scale;
    float* dr_hold_jitter;
    int32_t* clip_id;
    int32_t* con_i;
    float*   con_f;
    int32_t* ws_nc;
    int32_t* ws_key;
    float*   ws_lam;
    float*   dr_finger_scale;
    float*   spg_work;

    // Chrono v2.0 GPU-Native Domain Randomization per-env buffers (all nullable)
    float*   dr_mass_scale;
    float*   dr_motor_scale;
    float*   dr_wind_vel;
    float*   dr_air_density;
    float*   dr_gravity_z;
    float*   dr_joint_offset;
};

struct HyperSimCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    gpu_sim::GpuDeviceProfile dev_prof{};
    std::string backend_name;
    std::string device_name;
    void* stream = nullptr;
    void* mod = nullptr;

    void* k_aba = nullptr;
    void* k_narrow = nullptr;
    void* k_del_reg10 = nullptr;
    void* k_del_reg21 = nullptr;
    void* k_del_reg32 = nullptr;
    void* k_epilogue = nullptr;
    void* k_rec_con = nullptr;

    uint32_t B = 0;
    int32_t nb = HS_NB;
    int32_t nq = HS_NQ;
    int32_t nv = HS_NV;
    int32_t nu = HS_NU;
    HsModelDev M{};
    HsStateDev S{};
    HsModelDev* d_M = nullptr;
    HsStateDev* d_S = nullptr;

    // Device target buffers for standalone physics calls
    int32_t* d_tgt_slot = nullptr;
    int32_t* d_tgt_smear = nullptr;
    float*   d_tgt_pos = nullptr;

    // Reusable Chrono v2.0 motor parameter buffers (zero VRAM leak on repeated set_physics_config calls)
    float*   d_motor_omega_max = nullptr;
    float*   d_motor_thermal_scale = nullptr;
    float*   d_motor_coulomb_fric = nullptr;
    float*   d_motor_backlash = nullptr;

    // Track all device allocations for clean teardown
    std::vector<void*> dev_allocs;
};

template <typename T>
bool alloc_dev(HyperSimCtx* ctx, T*& ptr, size_t count, bool zero = true) {
    if (count == 0) { ptr = nullptr; return true; }
    void* p = nullptr;
    if (!ctx->gpu->malloc_dev(p, count * sizeof(T))) return false;
    if (zero) ctx->gpu->memset_async(p, 0, count * sizeof(T), ctx->stream);
    ptr = static_cast<T*>(p);
    ctx->dev_allocs.push_back(p);
    return true;
}

template <typename T>
bool upload_const(HyperSimCtx* ctx, const T*& dst, const T* src, size_t count) {
    if (count == 0 || !src) { dst = nullptr; return true; }
    void* p = nullptr;
    if (!ctx->gpu->malloc_dev(p, count * sizeof(T))) return false;
    if (!ctx->gpu->memcpy_h2d(p, src, count * sizeof(T))) {
        ctx->gpu->free_dev(p);
        return false;
    }
    dst = static_cast<const T*>(p);
    ctx->dev_allocs.push_back(p);
    return true;
}

void aos_to_soa(const float* aos, float* soa, uint32_t B, uint32_t F) {
    for (uint32_t e = 0; e < B; ++e) {
        const float* row = aos + static_cast<size_t>(e) * F;
        for (uint32_t f = 0; f < F; ++f) {
            soa[static_cast<size_t>(f) * B + e] = row[f];
        }
    }
}

void soa_to_aos(const float* soa, float* aos, uint32_t B, uint32_t F) {
    for (uint32_t e = 0; e < B; ++e) {
        float* row = aos + static_cast<size_t>(e) * F;
        for (uint32_t f = 0; f < F; ++f) {
            row[f] = soa[static_cast<size_t>(f) * B + e];
        }
    }
}

} // namespace

HS_EXPORT void* hsim_create_generic(
    const char* module_path,
    const char* backend_pref,
    int req_device_id,
    uint32_t B,
    int32_t nb,
    int32_t nq,
    int32_t nv,
    int32_t nu)
{
    if (!module_path || B == 0 || nb <= 0 || nq <= 0 || nv <= 0 || nu < 0) return nullptr;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_device_id, dev_name, err);
    if (!gpu) return nullptr;

    auto* ctx = new HyperSimCtx();
    ctx->dev_prof = gpu->device_profile();
    ctx->backend_name = gpu->backend_name();
    ctx->device_name = dev_name;
    ctx->gpu = std::move(gpu);
    ctx->B = B;
    ctx->nb = nb;
    ctx->nq = nq;
    ctx->nv = nv;
    ctx->nu = nu;

    if (!ctx->gpu->create_stream(ctx->stream) || !ctx->gpu->load_module(module_path, ctx->mod)) {
        if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    const char* reg10_name = (ctx->dev_prof.wave_size == 64u)
        ? "hypersim_delassus_reg10_w32_f32"
        : "hypersim_delassus_reg10_blk32_w32_f32";
    if (!ctx->gpu->get_function(ctx->mod, "hypersim_aba_substep_f32", ctx->k_aba) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_narrowphase_f32", ctx->k_narrow) ||
        !ctx->gpu->get_function(ctx->mod, reg10_name, ctx->k_del_reg10) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_delassus_reg21_w32_f32", ctx->k_del_reg21) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_delassus_reg32_w32_f32", ctx->k_del_reg32) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_epilogue_euler_f32", ctx->k_epilogue) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_record_contacts_f32", ctx->k_rec_con)) {
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }

    size_t Bs = static_cast<size_t>(B);
    size_t Bs_pad = ((Bs + 31u) / 32u) * 32u;
    size_t NB = static_cast<size_t>(nb);
    size_t NQ = static_cast<size_t>(nq);
    size_t NV = static_cast<size_t>(nv);
    size_t NU = static_cast<size_t>(nu > 0 ? nu : 1);
    auto& S = ctx->S;
    bool ok =
        alloc_dev(ctx, S.qpos, NQ * Bs) &&
        alloc_dev(ctx, S.qvel, NV * Bs) &&
        alloc_dev(ctx, S.ctrl, NU * Bs) &&
        alloc_dev(ctx, S.act_force, NU * Bs) &&
        alloc_dev(ctx, S.qfrc_bias, NV * Bs) &&
        alloc_dev(ctx, S.xpos, NB * 3 * Bs, false) &&
        alloc_dev(ctx, S.xquat, NB * 4 * Bs, false) &&
        alloc_dev(ctx, S.vel, NB * 6 * Bs_pad, false) &&
        alloc_dev(ctx, S.S_ax, 0, false) &&
        alloc_dev(ctx, S.S_tr, 0, false) &&
        alloc_dev(ctx, S.c_bias, 0, false) &&
        alloc_dev(ctx, S.IA, NB * 21 * Bs_pad, false) &&
        alloc_dev(ctx, S.pA, NB * 6 * Bs_pad, false) &&
        alloc_dev(ctx, S.U_aba, NB * 15 * Bs_pad, false) &&
        alloc_dev(ctx, S.D_inv, 0, false) &&
        alloc_dev(ctx, S.u_aba, 0, false) &&
        alloc_dev(ctx, S.acc, NB * 6 * Bs_pad, false) &&
        alloc_dev(ctx, S.L_root, 21 * Bs_pad, false) &&
        alloc_dev(ctx, S.com_pos, 3 * Bs) &&
        alloc_dev(ctx, S.ee_pos, 12 * Bs) &&
        alloc_dev(ctx, S.limb_total, 12 * Bs) &&
        alloc_dev(ctx, S.limb_target, 12 * Bs) &&
        alloc_dev(ctx, S.limb_ver_hold, 12 * Bs) &&
        alloc_dev(ctx, S.limb_ver_tgt, 12 * Bs) &&
        alloc_dev(ctx, S.limb_any_hold, 4 * Bs) &&
        alloc_dev(ctx, S.limb_floor, 4 * Bs) &&
        alloc_dev(ctx, S.limb_wall, 4 * Bs) &&
        alloc_dev(ctx, S.limb_palmar, 2 * Bs) &&
        alloc_dev(ctx, S.limb_pal_tip, 2 * Bs) &&
        alloc_dev(ctx, S.limb_dorsal, 2 * Bs) &&
        alloc_dev(ctx, S.finger_con, 10 * Bs) &&
        alloc_dev(ctx, S.limb_toe, 2 * Bs) &&
        alloc_dev(ctx, S.limb_midfoot, 2 * Bs) &&
        alloc_dev(ctx, S.limb_heel, 2 * Bs) &&
        alloc_dev(ctx, S.wrist_forearm, 2 * Bs) &&
        alloc_dev(ctx, S.body_undes, Bs) &&
        alloc_dev(ctx, S.body_floor, Bs) &&
        alloc_dev(ctx, S.self_col, Bs) &&
        alloc_dev(ctx, S.max_pen, Bs) &&
        alloc_dev(ctx, S.ncon, Bs) &&
        alloc_dev(ctx, S.con_i, 0, false) &&
        alloc_dev(ctx, S.con_f, static_cast<size_t>(12 * HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.ws_nc, Bs, true) &&
        alloc_dev(ctx, S.ws_key, static_cast<size_t>(HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.ws_lam, static_cast<size_t>(3 * HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.spg_work, static_cast<size_t>(12) * Bs_pad + 16u, true) &&
        alloc_dev(ctx, ctx->d_tgt_slot, 4 * Bs) &&
        alloc_dev(ctx, ctx->d_tgt_smear, 4 * Bs) &&
        alloc_dev(ctx, ctx->d_tgt_pos, 12 * Bs) &&
        alloc_dev(ctx, ctx->d_M, 1, false) &&
        alloc_dev(ctx, ctx->d_S, 1, false);

    if (!ok) {
        for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    ctx->gpu->memcpy_h2d(ctx->d_S, &ctx->S, sizeof(HsStateDev));
    ctx->gpu->sync_stream(ctx->stream);
    return ctx;
}

HS_EXPORT void* hsim_create(
    const char* module_path,
    const char* backend_pref,
    int req_device_id,
    uint32_t B)
{
    return hsim_create_generic(module_path, backend_pref, req_device_id, B, HS_NB, HS_NQ, HS_NV, HS_NU);
}

HS_EXPORT void hsim_destroy(void* handle) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return;
    ctx->gpu->sync_stream(ctx->stream);
    for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
    if (ctx->mod) ctx->gpu->unload_module(ctx->mod);
    if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
    delete ctx;
}

HS_EXPORT void hsim_get_info(void* handle, char* out_backend, int blen, char* out_dev, int dlen) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return;
    if (out_backend && blen > 0) {
        std::strncpy(out_backend, ctx->backend_name.c_str(), static_cast<size_t>(blen - 1));
        out_backend[blen - 1] = '\0';
    }
    if (out_dev && dlen > 0) {
        std::strncpy(out_dev, ctx->device_name.c_str(), static_cast<size_t>(dlen - 1));
        out_dev[dlen - 1] = '\0';
    }
}

HS_EXPORT int hsim_get_device_profile(void* handle, gpu_sim::GpuDeviceProfile* out_prof) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !out_prof) return -1;
    *out_prof = ctx->dev_prof;
    return 0;
}

HS_EXPORT int hsim_probe_device_profile(const char* backend_pref, int req_device_id, gpu_sim::GpuDeviceProfile* out_prof) {
    if (!out_prof) return -1;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_device_id, dev_name, err);
    if (!gpu) return -1;
    *out_prof = gpu->device_profile();
    return 0;
}

static void build_obb_aabb_f4(const float* q4, const float* s3, int32_t n, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n > 0 ? n : 0) * 4u);
    if (!q4 || !s3 || n <= 0) return;
    for (int32_t i = 0; i < n; ++i) {
        double w = q4[i*4+0], x = q4[i*4+1], y = q4[i*4+2], z = q4[i*4+3];
        double r00 = 1.0 - 2.0*(y*y + z*z), r01 = 2.0*(x*y - w*z),       r02 = 2.0*(x*z + w*y);
        double r10 = 2.0*(x*y + w*z),       r11 = 1.0 - 2.0*(x*x + z*z), r12 = 2.0*(y*z - w*x);
        double r20 = 2.0*(x*z - w*y),       r21 = 2.0*(y*z + w*x),       r22 = 1.0 - 2.0*(x*x + y*y);
        double sx = std::fabs(static_cast<double>(s3[i*3+0]));
        double sy = std::fabs(static_cast<double>(s3[i*3+1]));
        double sz = std::fabs(static_cast<double>(s3[i*3+2]));
        out[i*4+0] = static_cast<float>(std::fabs(r00)*sx + std::fabs(r01)*sy + std::fabs(r02)*sz + 1e-5);
        out[i*4+1] = static_cast<float>(std::fabs(r10)*sx + std::fabs(r11)*sy + std::fabs(r12)*sz + 1e-5);
        out[i*4+2] = static_cast<float>(std::fabs(r20)*sx + std::fabs(r21)*sy + std::fabs(r22)*sz + 1e-5);
        out[i*4+3] = static_cast<float>(sx*sx + sy*sy + sz*sz);
    }
}

HS_EXPORT int hsim_upload_model(
    void* handle,
    int32_t nb, int32_t n_rob_geom, int32_t n_hold_geom, int32_t n_wall_geom,
    int32_t has_floor, float floor_z, float floor_mu, float hold_mu, float wall_mu,
    float dt, float gravity_z, float total_mass,
    const float* grid_min_3, const float* grid_inv_cell_3,
    const int32_t* body_parent, const int32_t* body_jnt_type, const int32_t* body_act_idx,
    const float* body_pos, const float* body_quat, const float* body_ipos, const float* body_iquat,
    const float* body_mass, const float* body_inertia, const float* jnt_axis,
    const float* jnt_lo, const float* jnt_hi, const float* kp, const float* kd,
    const float* tau_lim, const float* armature, const float* damping,
    const int32_t* rg_body, const int32_t* rg_type, const float* rg_pos, const float* rg_quat, const float* rg_size,
    const int32_t* rg_limb, const int32_t* rg_part, const int32_t* rg_finger, const int32_t* rg_side, const float* rg_palmar_n,
    const float* hg_pos, const float* hg_quat, const float* hg_size, const int32_t* hg_slot,
    const float* wg_pos, const float* wg_quat, const float* wg_size,
    const int32_t* grid_counts, const int32_t* grid_items,
    const int32_t* tracked_bodies, const int32_t* ee_site_bodies, const float* ee_site_pos,
    const int32_t* ee_site_offsets, const int32_t* foot_ankle_b)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    auto& M = ctx->M;
    M.nb = nb;
    M.nq = ctx->nq;
    M.nv = ctx->nv;
    M.nu = ctx->nu;
    M.n_rob_geom = n_rob_geom;
    M.n_hold_geom = n_hold_geom;
    M.n_wall_geom = n_wall_geom;
    M.has_floor = has_floor;
    M.floor_z = floor_z;
    M.floor_mu = floor_mu;
    M.hold_mu = hold_mu;
    M.wall_mu = wall_mu;
    M.dt = dt;
    M.gravity_z = gravity_z;
    M.total_mass = total_mass;
    for (int i = 0; i < 3; ++i) { M.grid_min[i] = grid_min_3[i]; M.grid_inv_cell[i] = grid_inv_cell_3[i]; }

    size_t nu_sz = static_cast<size_t>(ctx->nu > 0 ? ctx->nu : 0);
    bool ok =
        upload_const(ctx, M.body_parent, body_parent, nb) &&
        upload_const(ctx, M.body_jnt_type, body_jnt_type, nb) &&
        upload_const(ctx, M.body_act_idx, body_act_idx, nb) &&
        upload_const(ctx, M.body_pos, body_pos, nb * 3) &&
        upload_const(ctx, M.body_quat, body_quat, nb * 4) &&
        upload_const(ctx, M.body_ipos, body_ipos, nb * 3) &&
        upload_const(ctx, M.body_iquat, body_iquat, nb * 4) &&
        upload_const(ctx, M.body_mass, body_mass, nb) &&
        upload_const(ctx, M.body_inertia, body_inertia, nb * 3) &&
        upload_const(ctx, M.jnt_axis, jnt_axis, nb * 3) &&
        upload_const(ctx, M.jnt_lo, jnt_lo, nu_sz) &&
        upload_const(ctx, M.jnt_hi, jnt_hi, nu_sz) &&
        upload_const(ctx, M.kp, kp, nu_sz) &&
        upload_const(ctx, M.kd, kd, nu_sz) &&
        upload_const(ctx, M.tau_lim, tau_lim, nu_sz) &&
        upload_const(ctx, M.armature, armature, nu_sz) &&
        upload_const(ctx, M.damping, damping, nu_sz) &&
        upload_const(ctx, M.rg_body, rg_body, n_rob_geom) &&
        upload_const(ctx, M.rg_type, rg_type, n_rob_geom) &&
        upload_const(ctx, M.rg_pos, rg_pos, n_rob_geom * 3) &&
        upload_const(ctx, M.rg_quat, rg_quat, n_rob_geom * 4) &&
        upload_const(ctx, M.rg_size, rg_size, n_rob_geom * 3) &&
        upload_const(ctx, M.rg_limb, rg_limb, n_rob_geom) &&
        upload_const(ctx, M.rg_part, rg_part, n_rob_geom) &&
        upload_const(ctx, M.rg_finger, rg_finger, n_rob_geom) &&
        upload_const(ctx, M.rg_side, rg_side, n_rob_geom) &&
        upload_const(ctx, M.rg_palmar_n, rg_palmar_n, n_rob_geom * 3) &&
        upload_const(ctx, M.hg_pos, hg_pos, n_hold_geom * 3) &&
        upload_const(ctx, M.hg_quat, hg_quat, n_hold_geom * 4) &&
        upload_const(ctx, M.hg_size, hg_size, n_hold_geom * 3) &&
        upload_const(ctx, M.hg_slot, hg_slot, n_hold_geom) &&
        upload_const(ctx, M.wg_pos, wg_pos, n_wall_geom * 3) &&
        upload_const(ctx, M.wg_quat, wg_quat, n_wall_geom * 4) &&
        upload_const(ctx, M.wg_size, wg_size, n_wall_geom * 3) &&
        upload_const(ctx, M.grid_counts, grid_counts, HS_GRID_CELLS) &&
        upload_const(ctx, M.grid_items, grid_items, HS_GRID_CELLS * HS_GRID_MAX_CELL) &&
        upload_const(ctx, M.tracked_bodies, tracked_bodies, 14) &&
        upload_const(ctx, M.ee_site_bodies, ee_site_bodies, 8) &&
        upload_const(ctx, M.ee_site_pos, ee_site_pos, 8 * 3) &&
        upload_const(ctx, M.ee_site_offsets, ee_site_offsets, 5) &&
        upload_const(ctx, M.foot_ankle_b, foot_ankle_b, 2);
    if (ok) {
        std::vector<float> hg_ab, wg_ab;
        build_obb_aabb_f4(hg_quat, hg_size, n_hold_geom, hg_ab);
        build_obb_aabb_f4(wg_quat, wg_size, n_wall_geom, wg_ab);
        ok = upload_const(ctx, M.hg_aabb, hg_ab.empty() ? nullptr : hg_ab.data(), hg_ab.size()) &&
             upload_const(ctx, M.wg_aabb, wg_ab.empty() ? nullptr : wg_ab.data(), wg_ab.size());
    }
    M.br_lo = 1ULL; M.br_hi = 0ULL;
    M.ch_lo = 0ULL; M.ch_hi = 0ULL;
    std::vector<int32_t> br_slots(static_cast<size_t>(nb), -1);
    int32_t n_br = 0;
    if (nb <= 128 && body_parent != nullptr) {
        for (int bb = 1; bb < nb; ++bb) {
            int pp = body_parent[bb];
            if (pp >= 0) {
                if (pp < 64) M.ch_lo |= (1ULL << pp); else M.ch_hi |= (1ULL << (pp - 64));
                if (pp != bb - 1) {
                    if (pp < 64) M.br_lo |= (1ULL << pp); else M.br_hi |= (1ULL << (pp - 64));
                }
            }
        }
        for (int bb = 0; bb < nb; ++bb) {
            bool is_br = (bb == 0) || ((bb < 64) ? (((M.br_lo >> bb) & 1ULL) != 0ULL) : (((M.br_hi >> (bb - 64)) & 1ULL) != 0ULL));
            if (is_br) br_slots[bb] = n_br++;
        }
    } else {
        for (int bb = 0; bb < nb; ++bb) br_slots[bb] = bb;
        n_br = nb;
    }
    M.n_br_slots = (n_br > 0) ? n_br : nb;
    M._pad_br = 0;
    // Default Chrono v2.0 parameters (--light mode, ISA sea-level ground default, zero wind)
    M.physics_mode = 0;
    M.air_density = 1.225f;
    M.elevation_m = 0.0f;
    M.wind_vel[0] = 0.0f; M.wind_vel[1] = 0.0f; M.wind_vel[2] = 0.0f;
    M.aero_drag_cd = 0.47f;
    M.stribeck_ratio = 1.0f;
    M.stribeck_vs = 0.08f;
    M.contact_restitution = 0.0f;
    M.contact_rolling_mu = 0.0f;
    M._pad_v2 = 0;
    M.body_aero_area = nullptr;
    M.motor_omega_max = nullptr;
    M.motor_thermal_scale = nullptr;
    M.motor_coulomb_fric = nullptr;
    M.motor_backlash = nullptr;
    // Precompute per-body aerodynamic cross-section areas from collision geoms
    std::vector<float> aero_area(static_cast<size_t>(nb), 0.008f);
    if (rg_body && rg_type && rg_size && n_rob_geom > 0) {
        std::fill(aero_area.begin(), aero_area.end(), 0.0f);
        for (int g = 0; g < n_rob_geom; ++g) {
            int b = rg_body[g];
            if (b < 0 || b >= nb) continue;
            int gt = rg_type[g];
            float sx = rg_size[g * 3 + 0], sy = rg_size[g * 3 + 1], sz = rg_size[g * 3 + 2];
            float a = 0.01f;
            if (gt == 2)      a = 3.1415926f * sx * sx;
            else if (gt == 3) a = 4.0f * sx * sy + 3.1415926f * sx * sx;
            else if (gt == 5) a = 4.0f * sx * sy;
            else              a = 2.0f * (sx * sy + sy * sz + sz * sx);
            aero_area[b] += a;
        }
        for (int b = 0; b < nb; ++b) {
            if (aero_area[b] < 1e-4f) aero_area[b] = 0.005f;
        }
    }
    if (ok) ok = upload_const(ctx, M.body_aero_area, aero_area.data(), static_cast<size_t>(nb));
    if (ok) ok = upload_const(ctx, M.body_br_slot, br_slots.data(), static_cast<size_t>(nb));
    if (!ok) return -1;
    return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
}

HS_EXPORT int hsim_set_physics_v2(
    void* handle,
    int32_t physics_mode,
    float air_density,
    float elevation_m,
    float wind_x,
    float wind_y,
    float wind_z,
    float aero_drag_cd,
    float stribeck_ratio,
    float stribeck_vs,
    float contact_restitution,
    float contact_rolling_mu,
    const float* motor_omega_max,
    const float* motor_thermal_scale,
    const float* motor_coulomb_fric,
    const float* motor_backlash)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    auto& M = ctx->M;
    M.physics_mode        = (physics_mode != 0) ? 1 : 0;
    M.air_density         = (air_density >= 0.0f) ? air_density : 1.225f;
    M.elevation_m         = elevation_m;
    M.wind_vel[0]         = wind_x;
    M.wind_vel[1]         = wind_y;
    M.wind_vel[2]         = wind_z;
    M.aero_drag_cd        = (aero_drag_cd >= 0.0f) ? aero_drag_cd : 0.47f;
    M.stribeck_ratio      = (stribeck_ratio >= 1.0f) ? stribeck_ratio : 1.0f;
    M.stribeck_vs         = (stribeck_vs > 1e-5f) ? stribeck_vs : 0.08f;
    M.contact_restitution = (contact_restitution >= 0.0f) ? contact_restitution : 0.0f;
    M.contact_rolling_mu  = (contact_rolling_mu >= 0.0f) ? contact_rolling_mu : 0.0f;
    size_t nu_sz = static_cast<size_t>(ctx->nu > 0 ? ctx->nu : 0);
    auto set_motor_buf = [&](float*& dev_buf, const float*& model_ptr, const float* src) -> bool {
        if (!src || nu_sz == 0) {
            model_ptr = nullptr;
            return true;
        }
        if (!dev_buf && !alloc_dev(ctx, dev_buf, nu_sz, false)) return false;
        if (!ctx->gpu->memcpy_h2d(dev_buf, src, nu_sz * sizeof(float))) return false;
        model_ptr = dev_buf;
        return true;
    };
    bool ok =
        set_motor_buf(ctx->d_motor_omega_max, M.motor_omega_max, motor_omega_max) &&
        set_motor_buf(ctx->d_motor_thermal_scale, M.motor_thermal_scale, motor_thermal_scale) &&
        set_motor_buf(ctx->d_motor_coulomb_fric, M.motor_coulomb_fric, motor_coulomb_fric) &&
        set_motor_buf(ctx->d_motor_backlash, M.motor_backlash, motor_backlash);
    if (!ok) return -1;
    return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
}

HS_EXPORT int hsim_set_domain_randomization(
    void* handle,
    const float* friction_scale_b,
    const float* stiffness_scale_b,
    const float* pd_scale_b,
    const float* mass_scale_b,
    const float* motor_scale_b,
    const float* gravity_z_b,
    const float* air_density_b,
    const float* wind_vel_b3,
    const float* joint_offset_bnu)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    uint32_t B = ctx->B;
    uint32_t NU = static_cast<uint32_t>(ctx->nu > 0 ? ctx->nu : 1);
    auto& S = ctx->S;

    auto upload_b = [&](float*& dev_ptr, const float* src) -> bool {
        if (!src) return true;
        if (!dev_ptr && !alloc_dev(ctx, dev_ptr, B, false)) return false;
        return ctx->gpu->memcpy_h2d(dev_ptr, src, static_cast<size_t>(B) * sizeof(float));
    };

    if (!upload_b(S.dr_friction_scale, friction_scale_b)) return -1;
    if (!upload_b(S.dr_stiff_scale, stiffness_scale_b)) return -1;
    if (!upload_b(S.dr_pd_scale, pd_scale_b)) return -1;
    if (!upload_b(S.dr_mass_scale, mass_scale_b)) return -1;
    if (!upload_b(S.dr_motor_scale, motor_scale_b)) return -1;
    if (!upload_b(S.dr_gravity_z, gravity_z_b)) return -1;
    if (!upload_b(S.dr_air_density, air_density_b)) return -1;

    if (wind_vel_b3) {
        if (!S.dr_wind_vel && !alloc_dev(ctx, S.dr_wind_vel, static_cast<size_t>(B) * 3u, false)) return -1;
        std::vector<float> tmp(static_cast<size_t>(B) * 3u);
        aos_to_soa(wind_vel_b3, tmp.data(), B, 3u);
        if (!ctx->gpu->memcpy_h2d(S.dr_wind_vel, tmp.data(), tmp.size() * sizeof(float))) return -1;
    }
    if (joint_offset_bnu && ctx->nu > 0) {
        if (!S.dr_joint_offset && !alloc_dev(ctx, S.dr_joint_offset, static_cast<size_t>(B) * NU, false)) return -1;
        std::vector<float> tmp(static_cast<size_t>(B) * NU);
        aos_to_soa(joint_offset_bnu, tmp.data(), B, NU);
        if (!ctx->gpu->memcpy_h2d(S.dr_joint_offset, tmp.data(), tmp.size() * sizeof(float))) return -1;
    }
    return ctx->gpu->memcpy_h2d(ctx->d_S, &ctx->S, sizeof(HsStateDev)) ? 0 : -1;
}

HS_EXPORT int hsim_upload_hold_grid(
    void* handle,
    const float* hgrid_min_3,
    const float* hgrid_inv_cell_3,
    const int32_t* hgrid_counts,
    const int32_t* hgrid_items)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    auto& M = ctx->M;
    if (!hgrid_min_3 || !hgrid_inv_cell_3 || !hgrid_counts || !hgrid_items) {
        M.hgrid_counts = nullptr;
        M.hgrid_items = nullptr;
        return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
    }
    for (int i = 0; i < 3; ++i) {
        M.hgrid_min[i] = hgrid_min_3[i];
        M.hgrid_inv_cell[i] = hgrid_inv_cell_3[i];
    }
    bool ok =
        upload_const(ctx, M.hgrid_counts, hgrid_counts, HS_GRID_CELLS) &&
        upload_const(ctx, M.hgrid_items, hgrid_items, HS_GRID_CELLS * HS_HGRID_MAX_CELL);
    if (!ok) return -1;
    return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
}

HS_EXPORT int hsim_upload_jnt_tau_lim(void* handle, const float* jnt_tau_lim) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    auto& M = ctx->M;
    if (!jnt_tau_lim) {
        M.jnt_tau_lim = nullptr;
        return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
    }
    size_t nu_sz = static_cast<size_t>(ctx->nu > 0 ? ctx->nu : 0);
    if (!upload_const(ctx, M.jnt_tau_lim, jnt_tau_lim, nu_sz)) return -1;
    return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
}

HS_EXPORT int hsim_set_state(
    void* handle,
    const float* qpos_aos,  // [B, nq]
    const float* qvel_aos,  // [B, nv]
    const float* ctrl_aos)  // [B, nu]
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    uint32_t B = ctx->B;
    uint32_t NQ = static_cast<uint32_t>(ctx->nq);
    uint32_t NV = static_cast<uint32_t>(ctx->nv);
    uint32_t NU = static_cast<uint32_t>(ctx->nu);
    uint32_t max_f = NQ;
    if (NV > max_f) max_f = NV;
    if (NU > max_f) max_f = NU;
    std::vector<float> tmp(static_cast<size_t>(max_f) * B);
    if (qpos_aos) {
        aos_to_soa(qpos_aos, tmp.data(), B, NQ);
        if (!ctx->gpu->memcpy_h2d(ctx->S.qpos, tmp.data(), static_cast<size_t>(NQ) * B * sizeof(float))) return -1;
        // Clear substep contact warm-start cache whenever robot state is teleported/reset
        ctx->gpu->memset_async(ctx->S.ws_nc, 0, static_cast<size_t>(B) * sizeof(int32_t), ctx->stream);
    }
    if (qvel_aos) {
        aos_to_soa(qvel_aos, tmp.data(), B, NV);
        if (!ctx->gpu->memcpy_h2d(ctx->S.qvel, tmp.data(), static_cast<size_t>(NV) * B * sizeof(float))) return -1;
    }
    if (ctrl_aos && NU > 0) {
        aos_to_soa(ctrl_aos, tmp.data(), B, NU);
        if (!ctx->gpu->memcpy_h2d(ctx->S.ctrl, tmp.data(), static_cast<size_t>(NU) * B * sizeof(float))) return -1;
    }
    return 0;
}

HS_EXPORT int hsim_step_physics(
    void* handle,
    int32_t num_steps,
    int32_t decimation,
    int32_t pg_iters,
    const int32_t* tgt_slot_b4,   // nullable [B, 4]
    const int32_t* tgt_smear_b4,  // nullable [B, 4]
    const float*   tgt_pos_b12,   // nullable [B, 12]
    int32_t sync_after)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || num_steps <= 0 || decimation <= 0) return -1;
    uint32_t B = ctx->B;
    uint32_t blk = (ctx->dev_prof.phys_block_size > 0u) ? ctx->dev_prof.phys_block_size : 64u;
    const size_t l2_b = ctx->gpu->l2_cache_bytes();
    const auto arch_tun = gpu_sim::query_arch_tuning(ctx->dev_prof, l2_b);
    uint32_t tile_envs = gpu_sim::recommended_phys_tile_envs(ctx->dev_prof, l2_b);

    if (tgt_slot_b4) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_slot, tgt_slot_b4, static_cast<size_t>(B) * 4 * sizeof(int32_t), ctx->stream);
    if (tgt_smear_b4) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_smear, tgt_smear_b4, static_cast<size_t>(B) * 4 * sizeof(int32_t), ctx->stream);
    if (tgt_pos_b12) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_pos, tgt_pos_b12, static_cast<size_t>(B) * 12 * sizeof(float), ctx->stream);

    const int32_t* ts_p = tgt_slot_b4 ? ctx->d_tgt_slot : nullptr;
    const int32_t* sm_p = tgt_smear_b4 ? ctx->d_tgt_smear : nullptr;
    const float*   tp_p = tgt_pos_b12 ? ctx->d_tgt_pos : nullptr;

    for (int32_t st = 0; st < num_steps; ++st) {
        for (uint32_t e_off = 0u; e_off < B; e_off += tile_envs) {
            uint32_t e_end = (e_off + tile_envs < B) ? (e_off + tile_envs) : B;
            uint32_t n_tile = e_end - e_off;
            uint32_t grd = (n_tile + blk - 1u) / blk;
            uint32_t r10_blk = (ctx->dev_prof.wave_size == 64u) ? 64u : 32u;
            uint32_t mp = (ctx->dev_prof.num_multiprocessors > 0) ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 16u;
            uint32_t mult = (arch_tun.delspg_grid_mult > 0u) ? arch_tun.delspg_grid_mult : 1u;
            uint32_t g10 = mp * 16u * mult, g21 = mp * 8u * mult, g32 = mp * 6u * mult;
            uint32_t r10_max = (ctx->dev_prof.wave_size == 64u) ? ((n_tile + 1u) / 2u) : n_tile;
            uint32_t r10_grd = (r10_max < g10) ? r10_max : g10;
            uint32_t r21_grd = (n_tile < g21) ? n_tile : g21;
            uint32_t r32_grd = (n_tile < g32) ? n_tile : g32;
            for (int32_t sub = 0; sub < decimation; ++sub) {
                uint32_t e_end_aba = (sub + 1 < decimation) ? (e_end | 0x80000000u) : e_end;
                void* aba_args[] = {&ctx->d_M, &ctx->d_S, &B, &e_off, &e_end_aba};
                void* a_args[] = {&ctx->d_M, &ctx->d_S, &B, &e_off, &e_end};
                if (!ctx->gpu->launch(ctx->k_aba, grd, 1, 1, blk, 1, 1, 0, ctx->stream, aba_args)) return -1;
                if (!ctx->gpu->launch(ctx->k_narrow, grd, 1, 1, blk, 1, 1, 0, ctx->stream, a_args)) return -1;

                int32_t pg_sub = (sub + 1 < decimation) ? (pg_iters | 0x40000000) : pg_iters;
                void* r10_args[] = {&ctx->d_M, &ctx->d_S, &pg_sub, &B, &e_off, &e_end};
                if (!ctx->gpu->launch(ctx->k_del_reg10, r10_grd, 1, 1, r10_blk, 1, 1, 0, ctx->stream, r10_args)) return -1;
                void* rt_args[] = {&ctx->d_M, &ctx->d_S, &pg_sub, &B};
                if (!ctx->gpu->launch(ctx->k_del_reg21, r21_grd, 1, 1, 64, 1, 1, 0, ctx->stream, rt_args)) return -1;
                if (!ctx->gpu->launch(ctx->k_del_reg32, r32_grd, 1, 1, 96, 1, 1, 0, ctx->stream, rt_args)) return -1;
                if (!ctx->gpu->launch(ctx->k_epilogue, grd, 1, 1, blk, 1, 1, 0, ctx->stream, a_args)) return -1;
            }
            void* r_args[] = {&ctx->d_M, &ctx->d_S, &ts_p, &sm_p, &tp_p, &B, &e_off, &e_end};
            if (!ctx->gpu->launch(ctx->k_rec_con, grd, 1, 1, blk, 1, 1, 0, ctx->stream, r_args)) return -1;
        }
    }
    if (sync_after) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int hsim_get_state(
    void* handle,
    float* qpos_aos,          // nullable [B, 80]
    float* qvel_aos,          // nullable [B, 79]
    float* com_aos,           // nullable [B, 3]
    float* ee_aos,            // nullable [B, 12]
    float* act_force_aos,     // nullable [B, 73]
    float* limb_total_aos,    // nullable [B, 12]
    float* limb_ver_hold_aos, // nullable [B, 12]
    float* limb_palmar_aos,   // nullable [B, 2]
    float* limb_dorsal_aos,   // nullable [B, 2]
    float* max_pen_out,       // nullable [B]
    int32_t* ncon_out)        // nullable [B]
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    uint32_t B = ctx->B;
    uint32_t NQ = static_cast<uint32_t>(ctx->nq);
    uint32_t NV = static_cast<uint32_t>(ctx->nv);
    uint32_t NU = static_cast<uint32_t>(ctx->nu);
    uint32_t max_f = 12u;
    if (NQ > max_f) max_f = NQ;
    if (NV > max_f) max_f = NV;
    if (NU > max_f) max_f = NU;
    std::vector<float> tmp(static_cast<size_t>(max_f) * B);

    auto fetch = [&](const float* dev_p, float* host_aos, uint32_t F) -> bool {
        if (!host_aos || F == 0u) return true;
        if (!ctx->gpu->memcpy_d2h(tmp.data(), dev_p, static_cast<size_t>(F) * B * sizeof(float))) return false;
        soa_to_aos(tmp.data(), host_aos, B, F);
        return true;
    };

    if (!fetch(ctx->S.qpos, qpos_aos, NQ)) return -1;
    if (!fetch(ctx->S.qvel, qvel_aos, NV)) return -1;
    if (!fetch(ctx->S.com_pos, com_aos, 3)) return -1;
    if (!fetch(ctx->S.ee_pos, ee_aos, 12)) return -1;
    if (!fetch(ctx->S.act_force, act_force_aos, NU)) return -1;
    if (!fetch(ctx->S.limb_total, limb_total_aos, 12)) return -1;
    if (!fetch(ctx->S.limb_ver_hold, limb_ver_hold_aos, 12)) return -1;
    if (!fetch(ctx->S.limb_palmar, limb_palmar_aos, 2)) return -1;
    if (!fetch(ctx->S.limb_dorsal, limb_dorsal_aos, 2)) return -1;
    if (max_pen_out && !ctx->gpu->memcpy_d2h(max_pen_out, ctx->S.max_pen, B * sizeof(float))) return -1;
    if (ncon_out && !ctx->gpu->memcpy_d2h(ncon_out, ctx->S.ncon, B * sizeof(int32_t))) return -1;
    return 0;
}
