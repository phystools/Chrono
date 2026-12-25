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

    // Chrono v4.2.4 Multi-Free-Body + Full MuJoCo Contact Parameters
    int32_t        n_free_roots;
    int32_t        n_dyn_pairs;
    int32_t        n_rw_pairs;
    int32_t        _pad_v424;
    const int32_t* body_qpos_adr;
    const int32_t* body_dof_adr;
    const int32_t* body_root_idx;
    const int32_t* free_root_body;

    const int32_t* rg_floor_active;
    const float*   rg_floor_mu;
    const float*   rg_floor_solref;
    const float*   rg_floor_solimp;
    const float*   rg_floor_margin;

    const int32_t* rg_contype;
    const int32_t* rg_conaffinity;
    const float*   rg_friction;
    const float*   rg_solref;
    const float*   rg_solimp;
    const float*   rg_margin;
    const int32_t* rg_priority;
    const float*   rg_solmix;

    const int32_t* wg_contype;
    const int32_t* wg_conaffinity;
    const float*   wg_mu_arr;
    const float*   wg_solref;
    const float*   wg_solimp;
    const float*   wg_margin;
    const int32_t* wg_priority;
    const float*   wg_solmix;

    const int32_t* dp_g1;
    const int32_t* dp_g2;
    const float*   dp_mu;
    const float*   dp_solref;
    const float*   dp_solimp;
    const float*   dp_margin;

    const int32_t* rw_rg;
    const int32_t* rw_wg;
    const float*   rw_mu;
    const float*   rw_solref;
    const float*   rw_solimp;
    const float*   rw_margin;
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
    void* stream_t1 = nullptr;
    void* stream_t2 = nullptr;
    void* ev_fork = nullptr;
    void* ev_j1 = nullptr;
    void* ev_j2 = nullptr;
    void* mod = nullptr;

    void* k_aba = nullptr;
    void* k_narrow = nullptr;
    void* k_del_reg5 = nullptr;
    void* k_del_reg10 = nullptr;
    void* k_del_reg21 = nullptr;
    void* k_del_reg32 = nullptr;
    void* k_epilogue = nullptr;
    void* k_rec_con = nullptr;
    void* k_reset_ws_mask = nullptr;
    void* k_pack_render_geoms = nullptr;

    uint32_t B = 0;
    int32_t nb = HS_NB;
    int32_t nq = HS_NQ;
    int32_t nv = HS_NV;
    int32_t nu = HS_NU;
    size_t  cap_br_slots = 0u;
    size_t  cap_free_roots = 1u;
    HsModelDev M{};
    HsStateDev S{};
    HsModelDev* d_M = nullptr;
    HsStateDev* d_S = nullptr;

    // Host-side copy of rg_body for deterministic dyn_pairs sorting + GPU render-template buffers
    std::vector<int32_t> h_rg_body;
    float*   d_render_vis_meta = nullptr;
    uint32_t render_G_total = 0u;
    uint32_t cap_render_G = 0u;
    float*   d_render_pack_buf = nullptr;
    size_t   cap_render_pack_elems = 0u;
    bool     fk_dirty = true;

    // Device target buffers for standalone physics calls
    int32_t* d_tgt_slot = nullptr;
    int32_t* d_tgt_smear = nullptr;
    float*   d_tgt_pos = nullptr;
    int32_t* d_reset_mask = nullptr;

    // Reusable Chrono v2.0 motor parameter buffers (zero VRAM leak on repeated set_physics_config calls)
    float*   d_motor_omega_max = nullptr;
    float*   d_motor_thermal_scale = nullptr;
    float*   d_motor_coulomb_fric = nullptr;
    float*   d_motor_backlash = nullptr;

    // Static 1-step CUDA/HIP Graph cache (zero host launch overhead per physics step)
    void*    step_graph_exec = nullptr;
    int32_t  g_decim = -1;
    int32_t  g_pg_iters = -1;
    uint32_t g_tgt_mask = 0xFFFFFFFFu;
    uint32_t g_tile_envs = 0u;
    bool     graph_failed = false;

    // Track all device allocations for clean teardown
    std::vector<void*> dev_allocs;
};

void invalidate_step_graph(HyperSimCtx* ctx) {
    if (ctx && ctx->step_graph_exec) {
        ctx->gpu->sync_stream(ctx->stream);
        ctx->gpu->graph_exec_destroy(ctx->step_graph_exec);
        ctx->step_graph_exec = nullptr;
    }
}

bool chrono_env_disabled(const char* name) {
#ifdef _WIN32
    char buf[16] = {};
    if (GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf))) > 0) {
        return buf[0] == '0' || buf[0] == 'f' || buf[0] == 'F' || buf[0] == 'n' || buf[0] == 'N';
    }
    return false;
#else
    const char* v = std::getenv(name);
    return (v != nullptr) && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
#endif
}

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
bool realloc_dev(HyperSimCtx* ctx, T*& ptr, size_t count, bool zero = false) {
    if (ptr) {
        ctx->gpu->sync_stream(ctx->stream);
        for (auto it = ctx->dev_allocs.begin(); it != ctx->dev_allocs.end(); ++it) {
            if (*it == static_cast<void*>(ptr)) {
                ctx->dev_allocs.erase(it);
                break;
            }
        }
        ctx->gpu->free_dev(ptr);
        ptr = nullptr;
    }
    return alloc_dev(ctx, ptr, count, zero);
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
        !ctx->gpu->get_function(ctx->mod, "hypersim_delassus_reg5_pack2_w32_f32", ctx->k_del_reg5) ||
        !ctx->gpu->get_function(ctx->mod, reg10_name, ctx->k_del_reg10) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_delassus_reg21_w32_f32", ctx->k_del_reg21) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_delassus_reg32_w32_f32", ctx->k_del_reg32) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_epilogue_euler_f32", ctx->k_epilogue) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_record_contacts_f32", ctx->k_rec_con) ||
        !ctx->gpu->get_function(ctx->mod, "hypersim_reset_ws_mask_f32", ctx->k_reset_ws_mask)) {
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    if (!ctx->gpu->get_function(ctx->mod, "hypersim_pack_render_geoms_f32", ctx->k_pack_render_geoms)) {
        ctx->k_pack_render_geoms = nullptr;
    }
    if (ctx->gpu->has_events() && ctx->gpu->has_graphs()) {
        if (ctx->gpu->create_stream(ctx->stream_t1) &&
            ctx->gpu->create_stream(ctx->stream_t2) &&
            ctx->gpu->event_create(ctx->ev_fork) &&
            ctx->gpu->event_create(ctx->ev_j1) &&
            ctx->gpu->event_create(ctx->ev_j2)) {
            // Multi-stream DAG fork-join enabled
        } else {
            if (ctx->ev_j2) { ctx->gpu->event_destroy(ctx->ev_j2); ctx->ev_j2 = nullptr; }
            if (ctx->ev_j1) { ctx->gpu->event_destroy(ctx->ev_j1); ctx->ev_j1 = nullptr; }
            if (ctx->ev_fork) { ctx->gpu->event_destroy(ctx->ev_fork); ctx->ev_fork = nullptr; }
            if (ctx->stream_t2) { ctx->gpu->destroy_stream(ctx->stream_t2); ctx->stream_t2 = nullptr; }
            if (ctx->stream_t1) { ctx->gpu->destroy_stream(ctx->stream_t1); ctx->stream_t1 = nullptr; }
        }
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
        alloc_dev(ctx, S.xpos, NB * 3 * Bs_pad, false) &&
        alloc_dev(ctx, S.xquat, NB * 4 * Bs_pad, false) &&
        alloc_dev(ctx, S.vel, NB * 6 * Bs_pad, false) &&
        alloc_dev(ctx, S.S_ax, 0, false) &&
        alloc_dev(ctx, S.S_tr, 0, false) &&
        alloc_dev(ctx, S.c_bias, 0, false) &&
        alloc_dev(ctx, S.IA, 0, false) &&
        alloc_dev(ctx, S.pA, NB * 6 * Bs_pad, false) &&
        alloc_dev(ctx, S.U_aba, NB * 15 * Bs_pad, false) &&
        alloc_dev(ctx, S.D_inv, 0, false) &&
        alloc_dev(ctx, S.u_aba, 0, false) &&
        alloc_dev(ctx, S.acc, 0, false) &&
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
        alloc_dev(ctx, S.con_f, static_cast<size_t>(16 * HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.ws_nc, Bs, true) &&
        alloc_dev(ctx, S.ws_key, static_cast<size_t>(HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.ws_lam, static_cast<size_t>(3 * HS_MAX_CON) * Bs_pad, false) &&
        alloc_dev(ctx, S.spg_work, static_cast<size_t>(13) * Bs_pad + 16u, true) &&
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
    if (ctx->gpu->l2_cache_bytes() >= (16u << 20) && S.qpos != nullptr) {
        (void)ctx->gpu->set_l2_persistence_window(ctx->stream, S.qpos, NQ * Bs * sizeof(float), 1.0f);
    }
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
    invalidate_step_graph(ctx);
    ctx->gpu->sync_stream(ctx->stream);
    if (ctx->stream_t1) ctx->gpu->sync_stream(ctx->stream_t1);
    if (ctx->stream_t2) ctx->gpu->sync_stream(ctx->stream_t2);
    for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
    if (ctx->ev_j2) ctx->gpu->event_destroy(ctx->ev_j2);
    if (ctx->ev_j1) ctx->gpu->event_destroy(ctx->ev_j1);
    if (ctx->ev_fork) ctx->gpu->event_destroy(ctx->ev_fork);
    if (ctx->stream_t2) ctx->gpu->destroy_stream(ctx->stream_t2);
    if (ctx->stream_t1) ctx->gpu->destroy_stream(ctx->stream_t1);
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
    if (rg_body && n_rob_geom > 0) {
        ctx->h_rg_body.assign(rg_body, rg_body + n_rob_geom);
    } else {
        ctx->h_rg_body.clear();
    }
    ctx->fk_dirty = true;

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
            bool is_br = (bb == 0) || (body_parent[bb] < 0) || ((bb < 64) ? (((M.br_lo >> bb) & 1ULL) != 0ULL) : (((M.br_hi >> (bb - 64)) & 1ULL) != 0ULL));
            if (is_br) {
                if (bb < 64) M.br_lo |= (1ULL << bb); else M.br_hi |= (1ULL << (bb - 64));
                br_slots[bb] = n_br++;
            }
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
    // Reset v4.2.4 multi-free-body & full MuJoCo contact fields cleanly on re-upload
    M.n_free_roots = 0;
    M.n_dyn_pairs = 0;
    M.n_rw_pairs = 0;
    M._pad_v424 = 0;
    M.body_qpos_adr = nullptr;
    M.body_dof_adr = nullptr;
    M.body_root_idx = nullptr;
    M.free_root_body = nullptr;
    M.rg_floor_active = nullptr;
    M.rg_floor_mu = nullptr;
    M.rg_floor_solref = nullptr;
    M.rg_floor_solimp = nullptr;
    M.rg_floor_margin = nullptr;
    M.rg_contype = nullptr;
    M.rg_conaffinity = nullptr;
    M.rg_friction = nullptr;
    M.rg_solref = nullptr;
    M.rg_solimp = nullptr;
    M.rg_margin = nullptr;
    M.rg_priority = nullptr;
    M.rg_solmix = nullptr;
    M.wg_contype = nullptr;
    M.wg_conaffinity = nullptr;
    M.wg_mu_arr = nullptr;
    M.wg_solref = nullptr;
    M.wg_solimp = nullptr;
    M.wg_margin = nullptr;
    M.wg_priority = nullptr;
    M.wg_solmix = nullptr;
    M.dp_g1 = nullptr;
    M.dp_g2 = nullptr;
    M.dp_mu = nullptr;
    M.dp_solref = nullptr;
    M.dp_solimp = nullptr;
    M.dp_margin = nullptr;
    M.rw_rg = nullptr;
    M.rw_wg = nullptr;
    M.rw_mu = nullptr;
    M.rw_solref = nullptr;
    M.rw_solimp = nullptr;
    M.rw_margin = nullptr;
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
    if (ok) {
        // Deferred V4.1 branch-slot VRAM allocation for S.IA & S.acc (saves 34.4% humanoid physics VRAM)
        const size_t need_br = static_cast<size_t>((M.n_br_slots > 0) ? M.n_br_slots : 1);
        if (ctx->S.IA == nullptr || ctx->S.acc == nullptr || need_br > ctx->cap_br_slots) {
            invalidate_step_graph(ctx);
            const size_t Bs_pad = ((static_cast<size_t>(ctx->B) + 31u) / 32u) * 32u;
            ok = realloc_dev(ctx, ctx->S.IA,  need_br * 21u * Bs_pad, false) &&
                 realloc_dev(ctx, ctx->S.acc, need_br * 6u  * Bs_pad, false);
            if (ok) {
                ctx->cap_br_slots = need_br;
                ok = ctx->gpu->memcpy_h2d(ctx->d_S, &ctx->S, sizeof(HsStateDev));
            }
        }
    }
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

HS_EXPORT int hsim_upload_v424_contacts(
    void* handle,
    int32_t n_free_roots,
    const int32_t* body_qpos_adr,
    const int32_t* body_dof_adr,
    const int32_t* body_root_idx,
    const int32_t* free_root_body,
    const int32_t* rg_floor_active,
    const float*   rg_floor_mu,
    const float*   rg_floor_solref,
    const float*   rg_floor_solimp,
    const float*   rg_floor_margin,
    const int32_t* rg_contype,
    const int32_t* rg_conaffinity,
    const float*   rg_friction,
    const float*   rg_solref,
    const float*   rg_solimp,
    const float*   rg_margin,
    const int32_t* rg_priority,
    const float*   rg_solmix,
    const int32_t* wg_contype,
    const int32_t* wg_conaffinity,
    const float*   wg_mu_arr,
    const float*   wg_solref,
    const float*   wg_solimp,
    const float*   wg_margin,
    const int32_t* wg_priority,
    const float*   wg_solmix,
    int32_t        n_dyn_pairs,
    const int32_t* dp_g1,
    const int32_t* dp_g2,
    const float*   dp_mu,
    const float*   dp_solref,
    const float*   dp_solimp,
    const float*   dp_margin,
    int32_t        n_rw_pairs,
    const int32_t* rw_rg,
    const int32_t* rw_wg,
    const float*   rw_mu,
    const float*   rw_solref,
    const float*   rw_solimp,
    const float*   rw_margin)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    invalidate_step_graph(ctx);
    auto& M = ctx->M;
    const size_t nb = static_cast<size_t>(M.nb > 0 ? M.nb : 0);
    const size_t nrg = static_cast<size_t>(M.n_rob_geom > 0 ? M.n_rob_geom : 0);
    const size_t nwg = static_cast<size_t>(M.n_wall_geom > 0 ? M.n_wall_geom : 0);
    const size_t nfr = static_cast<size_t>(n_free_roots > 0 ? n_free_roots : 0);
    const size_t ndp = static_cast<size_t>(n_dyn_pairs > 0 ? n_dyn_pairs : 0);
    const size_t nrw = static_cast<size_t>(n_rw_pairs > 0 ? n_rw_pairs : 0);

    M.n_free_roots = n_free_roots;
    M.n_dyn_pairs  = n_dyn_pairs;
    M.n_rw_pairs   = n_rw_pairs;
    M._pad_v424    = 0;

    // Sort dyn_pairs by (rg_body[g1], g1, rg_body[g2], g2) for register pose reuse in hs_narrow_dyn_pairs
    std::vector<int32_t> s_dp_g1, s_dp_g2;
    std::vector<float>   s_dp_mu, s_dp_solref, s_dp_solimp, s_dp_margin;
    const int32_t* up_dp_g1 = dp_g1;
    const int32_t* up_dp_g2 = dp_g2;
    const float*   up_dp_mu = dp_mu;
    const float*   up_dp_solref = dp_solref;
    const float*   up_dp_solimp = dp_solimp;
    const float*   up_dp_margin = dp_margin;
    if (ndp > 1u && dp_g1 && dp_g2) {
        std::vector<size_t> dp_ord(ndp);
        for (size_t i = 0u; i < ndp; ++i) dp_ord[i] = i;
        const auto& h_rgb = ctx->h_rg_body;
        auto body_of = [&](int32_t g) -> int32_t {
            if (g >= 0 && static_cast<size_t>(g) < h_rgb.size()) return h_rgb[static_cast<size_t>(g)];
            return g;
        };
        std::stable_sort(dp_ord.begin(), dp_ord.end(), [&](size_t a, size_t b) {
            int32_t g1a = dp_g1[a], g1b = dp_g1[b];
            int32_t b1a = body_of(g1a), b1b = body_of(g1b);
            if (b1a != b1b) return b1a < b1b;
            if (g1a != g1b) return g1a < g1b;
            int32_t g2a = dp_g2[a], g2b = dp_g2[b];
            int32_t b2a = body_of(g2a), b2b = body_of(g2b);
            if (b2a != b2b) return b2a < b2b;
            return g2a < g2b;
        });
        s_dp_g1.resize(ndp); s_dp_g2.resize(ndp);
        if (dp_mu)     s_dp_mu.resize(ndp);
        if (dp_solref) s_dp_solref.resize(ndp * 2u);
        if (dp_solimp) s_dp_solimp.resize(ndp * 5u);
        if (dp_margin) s_dp_margin.resize(ndp);
        for (size_t i = 0u; i < ndp; ++i) {
            const size_t src = dp_ord[i];
            s_dp_g1[i] = dp_g1[src];
            s_dp_g2[i] = dp_g2[src];
            if (dp_mu) s_dp_mu[i] = dp_mu[src];
            if (dp_solref) { s_dp_solref[i * 2u + 0u] = dp_solref[src * 2u + 0u]; s_dp_solref[i * 2u + 1u] = dp_solref[src * 2u + 1u]; }
            if (dp_solimp) { for (size_t k = 0u; k < 5u; ++k) s_dp_solimp[i * 5u + k] = dp_solimp[src * 5u + k]; }
            if (dp_margin) s_dp_margin[i] = dp_margin[src];
        }
        up_dp_g1 = s_dp_g1.data();
        up_dp_g2 = s_dp_g2.data();
        if (dp_mu)     up_dp_mu     = s_dp_mu.data();
        if (dp_solref) up_dp_solref = s_dp_solref.data();
        if (dp_solimp) up_dp_solimp = s_dp_solimp.data();
        if (dp_margin) up_dp_margin = s_dp_margin.data();
    }

    // Sort rw_pairs by key = (uint32_t(rw_rg) << 16) | (uint32_t(rw_wg) & 0xFFFFu) for O(log N_rw) binary search
    std::vector<int32_t> s_rw_rg, s_rw_wg;
    std::vector<float>   s_rw_mu, s_rw_solref, s_rw_solimp, s_rw_margin;
    const int32_t* up_rw_rg = rw_rg;
    const int32_t* up_rw_wg = rw_wg;
    const float*   up_rw_mu = rw_mu;
    const float*   up_rw_solref = rw_solref;
    const float*   up_rw_solimp = rw_solimp;
    const float*   up_rw_margin = rw_margin;
    if (nrw > 1u && rw_rg && rw_wg) {
        std::vector<size_t> rw_ord(nrw);
        for (size_t i = 0u; i < nrw; ++i) rw_ord[i] = i;
        std::stable_sort(rw_ord.begin(), rw_ord.end(), [&](size_t a, size_t b) {
            uint32_t ka = (static_cast<uint32_t>(rw_rg[a]) << 16) | (static_cast<uint32_t>(rw_wg[a]) & 0xFFFFu);
            uint32_t kb = (static_cast<uint32_t>(rw_rg[b]) << 16) | (static_cast<uint32_t>(rw_wg[b]) & 0xFFFFu);
            return ka < kb;
        });
        s_rw_rg.resize(nrw); s_rw_wg.resize(nrw);
        if (rw_mu)     s_rw_mu.resize(nrw);
        if (rw_solref) s_rw_solref.resize(nrw * 2u);
        if (rw_solimp) s_rw_solimp.resize(nrw * 5u);
        if (rw_margin) s_rw_margin.resize(nrw);
        for (size_t i = 0u; i < nrw; ++i) {
            const size_t src = rw_ord[i];
            s_rw_rg[i] = rw_rg[src];
            s_rw_wg[i] = rw_wg[src];
            if (rw_mu) s_rw_mu[i] = rw_mu[src];
            if (rw_solref) { s_rw_solref[i * 2u + 0u] = rw_solref[src * 2u + 0u]; s_rw_solref[i * 2u + 1u] = rw_solref[src * 2u + 1u]; }
            if (rw_solimp) { for (size_t k = 0u; k < 5u; ++k) s_rw_solimp[i * 5u + k] = rw_solimp[src * 5u + k]; }
            if (rw_margin) s_rw_margin[i] = rw_margin[src];
        }
        up_rw_rg = s_rw_rg.data();
        up_rw_wg = s_rw_wg.data();
        if (rw_mu)     up_rw_mu     = s_rw_mu.data();
        if (rw_solref) up_rw_solref = s_rw_solref.data();
        if (rw_solimp) up_rw_solimp = s_rw_solimp.data();
        if (rw_margin) up_rw_margin = s_rw_margin.data();
    }

    bool ok =
        upload_const(ctx, M.body_qpos_adr, body_qpos_adr, nb) &&
        upload_const(ctx, M.body_dof_adr, body_dof_adr, nb) &&
        upload_const(ctx, M.body_root_idx, body_root_idx, nb) &&
        upload_const(ctx, M.free_root_body, free_root_body, nfr) &&
        upload_const(ctx, M.rg_floor_active, rg_floor_active, nrg) &&
        upload_const(ctx, M.rg_floor_mu, rg_floor_mu, nrg) &&
        upload_const(ctx, M.rg_floor_solref, rg_floor_solref, nrg * 2u) &&
        upload_const(ctx, M.rg_floor_solimp, rg_floor_solimp, nrg * 5u) &&
        upload_const(ctx, M.rg_floor_margin, rg_floor_margin, nrg) &&
        upload_const(ctx, M.rg_contype, rg_contype, nrg) &&
        upload_const(ctx, M.rg_conaffinity, rg_conaffinity, nrg) &&
        upload_const(ctx, M.rg_friction, rg_friction, nrg * 3u) &&
        upload_const(ctx, M.rg_solref, rg_solref, nrg * 2u) &&
        upload_const(ctx, M.rg_solimp, rg_solimp, nrg * 5u) &&
        upload_const(ctx, M.rg_margin, rg_margin, nrg) &&
        upload_const(ctx, M.rg_priority, rg_priority, nrg) &&
        upload_const(ctx, M.rg_solmix, rg_solmix, nrg) &&
        upload_const(ctx, M.wg_contype, wg_contype, nwg) &&
        upload_const(ctx, M.wg_conaffinity, wg_conaffinity, nwg) &&
        upload_const(ctx, M.wg_mu_arr, wg_mu_arr, nwg) &&
        upload_const(ctx, M.wg_solref, wg_solref, nwg * 2u) &&
        upload_const(ctx, M.wg_solimp, wg_solimp, nwg * 5u) &&
        upload_const(ctx, M.wg_margin, wg_margin, nwg) &&
        upload_const(ctx, M.wg_priority, wg_priority, nwg) &&
        upload_const(ctx, M.wg_solmix, wg_solmix, nwg) &&
        upload_const(ctx, M.dp_g1, up_dp_g1, ndp) &&
        upload_const(ctx, M.dp_g2, up_dp_g2, ndp) &&
        upload_const(ctx, M.dp_mu, up_dp_mu, ndp) &&
        upload_const(ctx, M.dp_solref, up_dp_solref, ndp * 2u) &&
        upload_const(ctx, M.dp_solimp, up_dp_solimp, ndp * 5u) &&
        upload_const(ctx, M.dp_margin, up_dp_margin, ndp) &&
        upload_const(ctx, M.rw_rg, up_rw_rg, nrw) &&
        upload_const(ctx, M.rw_wg, up_rw_wg, nrw) &&
        upload_const(ctx, M.rw_mu, up_rw_mu, nrw) &&
        upload_const(ctx, M.rw_solref, up_rw_solref, nrw * 2u) &&
        upload_const(ctx, M.rw_solimp, up_rw_solimp, nrw * 5u) &&
        upload_const(ctx, M.rw_margin, up_rw_margin, nrw);
    if (!ok) return -1;

    const size_t need_roots = (nfr > 1u) ? nfr : 1u;
    if (need_roots > ctx->cap_free_roots) {
        const size_t Bs_pad = ((static_cast<size_t>(ctx->B) + 31u) / 32u) * 32u;
        if (!realloc_dev(ctx, ctx->S.L_root, need_roots * 21u * Bs_pad, false)) return -1;
        ctx->cap_free_roots = need_roots;
        if (!ctx->gpu->memcpy_h2d(ctx->d_S, &ctx->S, sizeof(HsStateDev))) return -1;
    }
    return ctx->gpu->memcpy_h2d(ctx->d_M, &ctx->M, sizeof(HsModelDev)) ? 0 : -1;
}

HS_EXPORT int hsim_set_state_ex(
    void* handle,
    const float* qpos_aos,  // [B, nq]
    const float* qvel_aos,  // [B, nv]
    const float* ctrl_aos,  // [B, nu]
    int32_t clear_ws)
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
        ctx->fk_dirty = true;
        if (clear_ws != 0) {
            // Clear substep contact warm-start cache & stale contact counts on full state reset
            ctx->gpu->memset_async(ctx->S.ws_nc, 0, static_cast<size_t>(B) * sizeof(int32_t), ctx->stream);
            ctx->gpu->memset_async(ctx->S.ncon,  0, static_cast<size_t>(B) * sizeof(int32_t), ctx->stream);
        }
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

HS_EXPORT int hsim_set_state(
    void* handle,
    const float* qpos_aos,  // [B, nq]
    const float* qvel_aos,  // [B, nv]
    const float* ctrl_aos)  // [B, nu]
{
    return hsim_set_state_ex(handle, qpos_aos, qvel_aos, ctrl_aos, 1);
}

HS_EXPORT int hsim_reset_ws_masked(void* handle, const int32_t* mask_b) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !mask_b || !ctx->k_reset_ws_mask) return -1;
    uint32_t B = ctx->B;
    if (!ctx->d_reset_mask && !alloc_dev(ctx, ctx->d_reset_mask, static_cast<size_t>(B), false)) {
        return -1;
    }
    if (!ctx->gpu->memcpy_h2d_async(ctx->d_reset_mask, mask_b, static_cast<size_t>(B) * sizeof(int32_t), ctx->stream)) {
        return -1;
    }
    const uint32_t bx = 128u;
    const uint32_t gx = (B + bx - 1u) / bx;
    void* args[] = {&ctx->S.ws_nc, &ctx->d_reset_mask, &B};
    if (!ctx->gpu->launch(ctx->k_reset_ws_mask, gx, 1u, 1u, bx, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    void* ncon_args[] = {&ctx->S.ncon, &ctx->d_reset_mask, &B};
    if (!ctx->gpu->launch(ctx->k_reset_ws_mask, gx, 1u, 1u, bx, 1u, 1u, 0u, ctx->stream, ncon_args)) {
        return -1;
    }
    // Masked resets mutate S.qpos directly in VRAM via device pointers before calling hsim_reset_ws_masked,
    // so cached AoSoA32 body poses (S.xpos/S.xquat) must be refreshed before render packing.
    ctx->fk_dirty = true;
    return 0;
}

HS_EXPORT int hsim_get_device_ptrs(void* handle, uint64_t* out_ptrs_6) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !out_ptrs_6) return -1;
    out_ptrs_6[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.qpos));
    out_ptrs_6[1] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.qvel));
    out_ptrs_6[2] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.xpos));
    out_ptrs_6[3] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.xquat));
    out_ptrs_6[4] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.ctrl));
    out_ptrs_6[5] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->S.act_force));
    return 0;
}

HS_EXPORT int hsim_get_state_layout(void* handle, int32_t* out_dims_6) {
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !out_dims_6) return -1;
    out_dims_6[0] = static_cast<int32_t>(ctx->B);
    out_dims_6[1] = ctx->nb;
    out_dims_6[2] = ctx->nq;
    out_dims_6[3] = ctx->nv;
    out_dims_6[4] = ctx->nu;
    out_dims_6[5] = static_cast<int32_t>(((ctx->B + 31u) / 32u) * 32u);
    return 0;
}

HS_EXPORT int hsim_upload_render_template(
    void* handle,
    uint32_t G_total,
    const float* host_meta_g20)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx) return -1;
    if (G_total == 0u) {
        ctx->render_G_total = 0u;
        return 0;
    }
    if (!host_meta_g20) return -1;
    if (G_total > ctx->cap_render_G) {
        if (!realloc_dev(ctx, ctx->d_render_vis_meta, static_cast<size_t>(G_total) * 20u, false)) {
            ctx->cap_render_G = 0u;
            ctx->render_G_total = 0u;
            return -1;
        }
        ctx->cap_render_G = G_total;
    }
    if (!ctx->gpu->memcpy_h2d(
            ctx->d_render_vis_meta,
            host_meta_g20,
            static_cast<size_t>(G_total) * 20u * sizeof(float))) {
        return -1;
    }
    ctx->render_G_total = G_total;
    return 0;
}

HS_EXPORT int hsim_pack_render_geoms_to_ptr(
    void* handle,
    uint64_t d_out_geom_ptr,
    uint32_t G_total,
    int32_t sync)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !ctx->k_pack_render_geoms || d_out_geom_ptr == 0ULL) return -1;
    uint32_t g_use = (G_total > 0u) ? G_total : ctx->render_G_total;
    if (g_use == 0u) return 0;
    if (!ctx->d_render_vis_meta || g_use > ctx->render_G_total) return -1;

    uint32_t B = ctx->B;
    if (ctx->fk_dirty && ctx->k_rec_con) {
        uint32_t e0 = 0u, e1 = B;
        uint32_t blk_fk = (ctx->dev_prof.phys_block_size > 0u && ctx->dev_prof.phys_block_size <= 64u)
                              ? ctx->dev_prof.phys_block_size
                              : 64u;
        uint32_t grd_fk = (B + blk_fk - 1u) / blk_fk;
        const int32_t* null_i = nullptr;
        const float* null_f = nullptr;
        void* fk_args[] = {&ctx->d_M, &ctx->d_S, &null_i, &null_i, &null_f, &B, &e0, &e1};
        if (!ctx->gpu->launch(ctx->k_rec_con, grd_fk, 1u, 1u, blk_fk, 1u, 1u, 0u, ctx->stream, fk_args)) {
            return -1;
        }
        ctx->fk_dirty = false;
    }

    void* out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(d_out_geom_ptr));
    const uint32_t total = B * g_use;
    const uint32_t blk = 128u;
    const uint32_t grd = (total + blk - 1u) / blk;
    void* args[] = {&ctx->d_M, &ctx->d_S, &ctx->d_render_vis_meta, &out_ptr, &B, &g_use};
    if (!ctx->gpu->launch(ctx->k_pack_render_geoms, grd, 1u, 1u, blk, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    if (sync != 0) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int hsim_pack_render_geoms_to_host(
    void* handle,
    float* host_out_bg20,
    uint32_t G_total)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !host_out_bg20) return -1;
    uint32_t g_use = (G_total > 0u) ? G_total : ctx->render_G_total;
    if (g_use == 0u) return 0;
    const size_t need_elems = static_cast<size_t>(ctx->B) * g_use * 20u;
    if (need_elems > ctx->cap_render_pack_elems) {
        if (!realloc_dev(ctx, ctx->d_render_pack_buf, need_elems, false)) {
            ctx->cap_render_pack_elems = 0u;
            return -1;
        }
        ctx->cap_render_pack_elems = need_elems;
    }
    const uint64_t dev_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_render_pack_buf));
    if (hsim_pack_render_geoms_to_ptr(handle, dev_ptr, g_use, 1) != 0) return -1;
    return ctx->gpu->memcpy_d2h(host_out_bg20, ctx->d_render_pack_buf, need_elems * sizeof(float)) ? 0 : -1;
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
    if (std::strcmp(ctx->dev_prof.backend, "cuda") == 0 && ctx->dev_prof.wave_size == 32 &&
        ctx->dev_prof.num_multiprocessors <= 80 && ctx->nb >= 48) {
        blk = 32u; // Finer wave-granularity scheduling cuts SM tail quantization on large-NB L2-tiled batches
    }
    if (const char* eb = std::getenv("CHRONO_PHYS_BLK")) {
        int bv = std::atoi(eb);
        if (bv == 32 && ctx->dev_prof.wave_size == 32) blk = 32u;
        else if (bv == 64 || bv == 128) blk = static_cast<uint32_t>(bv);
    }
    const size_t l2_b = ctx->gpu->l2_cache_bytes();
    const auto arch_tun = gpu_sim::query_arch_tuning(ctx->dev_prof, l2_b);
    uint32_t tile_envs = gpu_sim::recommended_phys_tile_envs(ctx->dev_prof, l2_b, ctx->nb, ctx->M.n_br_slots);

    if (tgt_slot_b4) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_slot, tgt_slot_b4, static_cast<size_t>(B) * 4 * sizeof(int32_t), ctx->stream);
    if (tgt_smear_b4) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_smear, tgt_smear_b4, static_cast<size_t>(B) * 4 * sizeof(int32_t), ctx->stream);
    if (tgt_pos_b12) ctx->gpu->memcpy_h2d_async(ctx->d_tgt_pos, tgt_pos_b12, static_cast<size_t>(B) * 12 * sizeof(float), ctx->stream);

    const int32_t* ts_p = tgt_slot_b4 ? ctx->d_tgt_slot : nullptr;
    const int32_t* sm_p = tgt_smear_b4 ? ctx->d_tgt_smear : nullptr;
    const float*   tp_p = tgt_pos_b12 ? ctx->d_tgt_pos : nullptr;
    const uint32_t tgt_mask = (ts_p ? 1u : 0u) | (sm_p ? 2u : 0u) | (tp_p ? 4u : 0u);
    const bool prof_on = gpu_sim::hs_env_flag_on("CHRONO_PROFILE");
    const bool use_graph = !prof_on && arch_tun.prefer_graph && ctx->gpu->has_graphs() && !ctx->graph_failed &&
                           !chrono_env_disabled("CHRONO_USE_GRAPH") && !chrono_env_disabled("HYPERSIM_USE_GRAPH");

    const bool can_dag = !prof_on && ctx->stream_t1 && ctx->stream_t2 && ctx->ev_fork && ctx->ev_j1 && ctx->ev_j2;
    struct ProfSpan { int cat; void* ev0; void* ev1; };
    auto emit_one_step = [&](bool record_prof, std::vector<ProfSpan>* spans) -> bool {
        auto launch_prof = [&](int cat, void* fn, uint32_t gx, uint32_t bx, void* strm, void** args) -> bool {
            void* ev0 = nullptr;
            void* ev1 = nullptr;
            if (record_prof && spans) {
                ctx->gpu->event_create(ev0);
                ctx->gpu->event_create(ev1);
                ctx->gpu->event_record(ev0, strm);
            }
            bool ok = ctx->gpu->launch(fn, gx, 1, 1, bx, 1, 1, 0, strm, args);
            if (record_prof && spans && ev0 && ev1) {
                ctx->gpu->event_record(ev1, strm);
                spans->push_back({cat, ev0, ev1});
            }
            return ok;
        };

        uint32_t r10_blk = (ctx->dev_prof.wave_size == 64u) ? 64u : 32u;
        uint32_t mp = (ctx->dev_prof.num_multiprocessors > 0) ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 16u;
        uint32_t mult = (arch_tun.delspg_grid_mult > 0u) ? arch_tun.delspg_grid_mult : 1u;
        uint32_t g5  = mp * 24u * mult;
        uint32_t g10 = mp * 16u * mult, g21 = mp * 8u * mult, g32 = mp * 6u * mult;
        for (uint32_t e_off = 0u; e_off < B; e_off += tile_envs) {
            uint32_t e_end = (e_off + tile_envs < B) ? (e_off + tile_envs) : B;
            uint32_t n_tile = e_end - e_off;
            uint32_t grd = (n_tile + blk - 1u) / blk;
            uint32_t r5_max  = (n_tile + 3u) / 4u;
            uint32_t r5_grd  = (r5_max < g5) ? r5_max : g5;
            uint32_t r10_max = (ctx->dev_prof.wave_size == 64u) ? ((n_tile + 1u) / 2u) : n_tile;
            uint32_t r10_grd = (r10_max < g10) ? r10_max : g10;
            uint32_t r21_grd = (n_tile < g21) ? n_tile : g21;
            uint32_t r32_grd = (n_tile < g32) ? n_tile : g32;
            for (int32_t sub = 0; sub < decimation; ++sub) {
                uint32_t e_end_aba = (sub + 1 < decimation) ? (e_end | 0x80000000u) : e_end;
                void* aba_args[] = {&ctx->d_M, &ctx->d_S, &B, &e_off, &e_end_aba};
                void* a_args[] = {&ctx->d_M, &ctx->d_S, &B, &e_off, &e_end};
                if (!launch_prof(0, ctx->k_aba, grd, blk, ctx->stream, aba_args)) return false;
                if (!launch_prof(1, ctx->k_narrow, grd, blk, ctx->stream, a_args)) return false;

                int32_t pg_sub = (sub + 1 < decimation) ? (pg_iters | 0x40000000) : pg_iters;
                void* r10_args[] = {&ctx->d_M, &ctx->d_S, &pg_sub, &B, &e_off, &e_end};
                void* rt_args[] = {&ctx->d_M, &ctx->d_S, &pg_sub, &B};
                if (can_dag) {
                    // Concurrent DAG fork-join across disjoint contact tiers (captured natively into cudaGraph/hipGraph!)
                    ctx->gpu->event_record(ctx->ev_fork, ctx->stream);
                    ctx->gpu->stream_wait_event(ctx->stream_t1, ctx->ev_fork);
                    ctx->gpu->stream_wait_event(ctx->stream_t2, ctx->ev_fork);
                    if (!launch_prof(2, ctx->k_del_reg5,  r5_grd,  64,      ctx->stream,    r10_args)) return false;
                    if (!launch_prof(3, ctx->k_del_reg10, r10_grd, r10_blk, ctx->stream_t1, r10_args)) return false;
                    if (!launch_prof(4, ctx->k_del_reg21, r21_grd, 64,      ctx->stream_t1, rt_args)) return false;
                    if (!launch_prof(5, ctx->k_del_reg32, r32_grd, 96,      ctx->stream_t2, rt_args)) return false;
                    ctx->gpu->event_record(ctx->ev_j1, ctx->stream_t1);
                    ctx->gpu->event_record(ctx->ev_j2, ctx->stream_t2);
                    ctx->gpu->stream_wait_event(ctx->stream, ctx->ev_j1);
                    ctx->gpu->stream_wait_event(ctx->stream, ctx->ev_j2);
                } else {
                    if (!launch_prof(2, ctx->k_del_reg5,  r5_grd,  64,      ctx->stream, r10_args)) return false;
                    if (!launch_prof(3, ctx->k_del_reg10, r10_grd, r10_blk, ctx->stream, r10_args)) return false;
                    if (!launch_prof(4, ctx->k_del_reg21, r21_grd, 64,      ctx->stream, rt_args)) return false;
                    if (!launch_prof(5, ctx->k_del_reg32, r32_grd, 96,      ctx->stream, rt_args)) return false;
                }
                if (!launch_prof(6, ctx->k_epilogue, grd, blk, ctx->stream, a_args)) return false;
            }
            void* r_args[] = {&ctx->d_M, &ctx->d_S, &ts_p, &sm_p, &tp_p, &B, &e_off, &e_end};
            if (!launch_prof(7, ctx->k_rec_con, grd, blk, ctx->stream, r_args)) return false;
        }
        return true;
    };

    if (use_graph) {
        const bool need_cap = (ctx->step_graph_exec == nullptr) ||
                              ctx->g_decim != decimation ||
                              ctx->g_pg_iters != pg_iters ||
                              ctx->g_tgt_mask != tgt_mask ||
                              ctx->g_tile_envs != tile_envs;
        if (need_cap) {
            invalidate_step_graph(ctx);
            if (ctx->gpu->stream_begin_capture(ctx->stream)) {
                bool body_ok = emit_one_step(false, nullptr);
                void* graph = nullptr;
                bool end_ok = ctx->gpu->stream_end_capture(ctx->stream, graph);
                if (body_ok && end_ok && graph) {
                    void* gexec = nullptr;
                    if (ctx->gpu->graph_instantiate(gexec, graph) && gexec) {
                        ctx->step_graph_exec = gexec;
                        ctx->g_decim = decimation;
                        ctx->g_pg_iters = pg_iters;
                        ctx->g_tgt_mask = tgt_mask;
                        ctx->g_tile_envs = tile_envs;
                    } else {
                        ctx->graph_failed = true;
                    }
                    ctx->gpu->graph_destroy(graph);
                } else {
                    if (graph) ctx->gpu->graph_destroy(graph);
                    ctx->graph_failed = true;
                }
            } else {
                ctx->graph_failed = true;
            }
        }
    }

    if (use_graph && ctx->step_graph_exec) {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!ctx->gpu->graph_launch(ctx->step_graph_exec, ctx->stream)) return -1;
        }
    } else if (prof_on) {
        std::vector<ProfSpan> spans;
        spans.reserve(static_cast<size_t>(num_steps) * static_cast<size_t>(decimation * 7 + 1));
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!emit_one_step(true, &spans)) return -1;
        }
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        ctx->fk_dirty = false;
        double acc_ms[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (const auto& sp : spans) {
            float ms = 0.0f;
            ctx->gpu->event_elapsed_ms(ms, sp.ev0, sp.ev1);
            acc_ms[sp.cat] += static_cast<double>(ms);
            ctx->gpu->event_destroy(sp.ev0);
            ctx->gpu->event_destroy(sp.ev1);
        }
        double tot = acc_ms[0] + acc_ms[1] + acc_ms[2] + acc_ms[3] + acc_ms[4] + acc_ms[5] + acc_ms[6] + acc_ms[7];
        std::fprintf(
            stderr,
            "[CHRONO_PROFILE] B=%u tile=%u steps=%d dec=%d | tot=%.3fms | aba=%.3f(%.1f%%) narrow=%.3f(%.1f%%) "
            "reg5=%.3f(%.1f%%) reg10=%.3f(%.1f%%) reg21=%.3f(%.1f%%) reg32=%.3f(%.1f%%) epi=%.3f(%.1f%%) rec=%.3f(%.1f%%)\n",
            B, tile_envs, num_steps, decimation, tot,
            acc_ms[0], 100.0 * acc_ms[0] / (tot + 1e-9),
            acc_ms[1], 100.0 * acc_ms[1] / (tot + 1e-9),
            acc_ms[2], 100.0 * acc_ms[2] / (tot + 1e-9),
            acc_ms[3], 100.0 * acc_ms[3] / (tot + 1e-9),
            acc_ms[4], 100.0 * acc_ms[4] / (tot + 1e-9),
            acc_ms[5], 100.0 * acc_ms[5] / (tot + 1e-9),
            acc_ms[6], 100.0 * acc_ms[6] / (tot + 1e-9),
            acc_ms[7], 100.0 * acc_ms[7] / (tot + 1e-9));
        return 0;
    } else {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!emit_one_step(false, nullptr)) return -1;
        }
    }
    ctx->fk_dirty = false;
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

HS_EXPORT int hsim_get_contacts(
    void* handle,
    int32_t* out_ncon_b,        // [B]
    float*   out_pos_bc3,       // nullable [B, 32, 3]
    float*   out_normal_bc3,    // nullable [B, 32, 3]
    float*   out_depth_bc,      // nullable [B, 32]
    float*   out_force_bc3,     // nullable [B, 32, 3] (world force = impulse / dt)
    int32_t* out_bodies_bc2)    // nullable [B, 32, 2] (b1, b2 or -1)
{
    auto* ctx = static_cast<HyperSimCtx*>(handle);
    if (!ctx || !out_ncon_b) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const uint32_t B = ctx->B;
    const size_t Bs_pad = ((static_cast<size_t>(B) + 31u) / 32u) * 32u;
    if (!ctx->gpu->memcpy_d2h(out_ncon_b, ctx->S.ncon, static_cast<size_t>(B) * sizeof(int32_t))) return -1;
    std::vector<float> raw(static_cast<size_t>(16 * HS_MAX_CON) * Bs_pad);
    if (!ctx->gpu->memcpy_d2h(raw.data(), ctx->S.con_f, raw.size() * sizeof(float))) return -1;

    const float inv_dt = (ctx->M.dt > 1e-9f) ? (1.0f / ctx->M.dt) : 1.0f;
    for (uint32_t e = 0; e < B; ++e) {
        const int nc = std::max(0, std::min(out_ncon_b[e], HS_MAX_CON));
        const size_t w32 = static_cast<size_t>(e >> 5);
        const size_t l32 = static_cast<size_t>(e & 31u);
        for (int c = 0; c < HS_MAX_CON; ++c) {
            const size_t idx_bc = static_cast<size_t>(e) * HS_MAX_CON + static_cast<size_t>(c);
            if (c >= nc) {
                if (out_pos_bc3)    { out_pos_bc3[idx_bc*3+0] = 0.0f; out_pos_bc3[idx_bc*3+1] = 0.0f; out_pos_bc3[idx_bc*3+2] = 0.0f; }
                if (out_normal_bc3) { out_normal_bc3[idx_bc*3+0] = 0.0f; out_normal_bc3[idx_bc*3+1] = 0.0f; out_normal_bc3[idx_bc*3+2] = 0.0f; }
                if (out_depth_bc)   { out_depth_bc[idx_bc] = 0.0f; }
                if (out_force_bc3)  { out_force_bc3[idx_bc*3+0] = 0.0f; out_force_bc3[idx_bc*3+1] = 0.0f; out_force_bc3[idx_bc*3+2] = 0.0f; }
                if (out_bodies_bc2) { out_bodies_bc2[idx_bc*2+0] = -1; out_bodies_bc2[idx_bc*2+1] = -1; }
                continue;
            }
            const float* cf = raw.data() + (((w32 * HS_MAX_CON + static_cast<size_t>(c)) << 5) + l32) * 16u;
            const float nx = cf[4], ny = cf[5], nz = cf[6];
            if (out_pos_bc3) {
                out_pos_bc3[idx_bc*3+0] = cf[0];
                out_pos_bc3[idx_bc*3+1] = cf[1];
                out_pos_bc3[idx_bc*3+2] = cf[2];
            }
            if (out_normal_bc3) {
                out_normal_bc3[idx_bc*3+0] = nx;
                out_normal_bc3[idx_bc*3+1] = ny;
                out_normal_bc3[idx_bc*3+2] = nz;
            }
            if (out_depth_bc) out_depth_bc[idx_bc] = cf[3];
            if (out_force_bc3) {
                const float rx = (std::fabs(nz) < 0.9f) ? 0.0f : 1.0f;
                const float rz = (std::fabs(nz) < 0.9f) ? 1.0f : 0.0f;
                float t1x = -rz * ny;
                float t1y = rz * nx - rx * nz;
                float t1z = rx * ny;
                float inv = 1.0f / std::sqrt(std::max(t1x*t1x + t1y*t1y + t1z*t1z, 1e-12f));
                t1x *= inv; t1y *= inv; t1z *= inv;
                float t2x = ny * t1z - nz * t1y;
                float t2y = nz * t1x - nx * t1z;
                float t2z = nx * t1y - ny * t1x;
                const float ln = cf[9], lt1 = cf[10], lt2 = cf[11];
                out_force_bc3[idx_bc*3+0] = (nx * ln + t1x * lt1 + t2x * lt2) * inv_dt;
                out_force_bc3[idx_bc*3+1] = (ny * ln + t1y * lt1 + t2y * lt2) * inv_dt;
                out_force_bc3[idx_bc*3+2] = (nz * ln + t1z * lt1 + t2z * lt2) * inv_dt;
            }
            if (out_bodies_bc2) {
                uint32_t pk = 0u;
                std::memcpy(&pk, &cf[8], sizeof(uint32_t));
                int32_t b2g2 = -1;
                std::memcpy(&b2g2, &cf[12], sizeof(int32_t));
                out_bodies_bc2[idx_bc*2+0] = static_cast<int32_t>((pk >> 22) & 0x3FFu);
                out_bodies_bc2[idx_bc*2+1] = (b2g2 >= 0) ? (b2g2 & 0xFFFF) : -1;
            }
        }
    }
    return 0;
}

// ============================================================================
// Chrono V3 Matrix-Free Batched GPU Soft-Body & Cloth C-ABI
// ============================================================================
namespace {

constexpr uint32_t CSOFT_RB_STRIDE_H = 24u;

struct ChronoSoftCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    std::string backend_name;
    std::string device_name;
    void* stream = nullptr;
    void* mod = nullptr;

    void* k_predict = nullptr;
    void* k_snh = nullptr;
    void* k_contact = nullptr;
    void* k_update_vel = nullptr;

    uint32_t B = 0, V = 0, T = 0, n_colors = 0;
    uint32_t R = 0, cap_R = 0;

    // Static model device buffers
    float*   d_rest_pos = nullptr;
    float*   d_inv_mass = nullptr;
    int32_t* d_tets = nullptr;
    float*   d_dm_inv = nullptr;
    float*   d_rest_vol = nullptr;
    int32_t* d_color_tet_ids = nullptr;
    std::vector<int32_t> h_color_offsets;

    // Dynamic per-env state buffers
    float* d_pos = nullptr;
    float* d_x_prev = nullptr;
    float* d_vel = nullptr;
    float* d_lam_d = nullptr;
    float* d_lam_h = nullptr;

    // Dynamic rigid primitive buffers (resized on demand)
    float* d_rb_data = nullptr;
    float* d_rb_pos_prev = nullptr;
    float* d_rb_pos_pred = nullptr;
    float* d_rb_imp_sub = nullptr;
    float* d_rb_imp_step = nullptr;

    // Static 1-step CUDA/HIP Graph cache
    void*    step_graph_exec = nullptr;
    uint32_t g_R = 0;
    int32_t  g_sub = -1, g_it = -1, g_hf = -1, g_upd = -1;
    float    g_dt = 0.0f, g_mu = 0.0f, g_lam = 0.0f, g_asnh = 0.0f, g_beta = 0.0f;
    float    g_gx = 0.0f, g_gy = 0.0f, g_gz = 0.0f, g_fz = 0.0f, g_ipck = 0.0f, g_ipcd = 0.0f;
    float    g_muk = 0.0f, g_mus = 0.0f, g_vs = 0.0f;
    bool     graph_failed = false;

    std::vector<void*> dev_allocs;
};

struct ChronoClothCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    std::string backend_name;
    std::string device_name;
    void* stream = nullptr;
    void* mod = nullptr;

    void* k_aero = nullptr;
    void* k_aero_gather = nullptr;
    void* k_predict = nullptr;
    void* k_stretch = nullptr;
    void* k_bend = nullptr;
    void* k_self = nullptr;
    void* k_shash_build = nullptr;
    void* k_shash_contact = nullptr;
    void* k_contact = nullptr;
    void* k_update_vel = nullptr;

    uint32_t B = 0, V = 0, Tr = 0, E = 0, Nb = 0, n_ec = 0, n_bc = 0, adj_nnz = 0;
    uint32_t sh_H = 0;
    uint32_t R = 0, cap_R = 0;

    // Static model buffers
    float*   d_rest_pos = nullptr;
    float*   d_inv_mass = nullptr;
    int32_t* d_tris = nullptr;
    int32_t* d_v2t_off = nullptr;
    int32_t* d_v2t_ids = nullptr;
    int32_t* d_edges = nullptr;
    float*   d_edge_rest_len = nullptr;
    int32_t* d_edge_color_ids = nullptr;
    int32_t* d_bends = nullptr;
    float*   d_bend_rest_angle = nullptr;
    int32_t* d_bend_color_ids = nullptr;
    int32_t* d_adj_off = nullptr;
    int32_t* d_adj_ids = nullptr;
    std::vector<int32_t> h_ec_offsets;
    std::vector<int32_t> h_bc_offsets;

    // Dynamic per-env state buffers
    float* d_pos = nullptr;
    float* d_x_prev = nullptr;
    float* d_vel = nullptr;
    float* d_f_ext = nullptr;
    float* d_lam_e = nullptr;
    float* d_lam_b = nullptr;
    int32_t* d_sh_head = nullptr;
    int32_t* d_sh_next = nullptr;

    // Rigid primitive buffers
    float* d_rb_data = nullptr;
    float* d_rb_pos_prev = nullptr;
    float* d_rb_pos_pred = nullptr;
    float* d_rb_imp_sub = nullptr;
    float* d_rb_imp_step = nullptr;

    // Static 1-step CUDA/HIP Graph cache
    void*    step_graph_exec = nullptr;
    uint32_t g_R = 0;
    int32_t  g_sub = -1, g_it = -1, g_hf = -1, g_sc = -1, g_upd = -1, g_aero_g = -1, g_shash = -1;
    float    g_dt = 0.0f, g_cs = 0.0f, g_cb = 0.0f, g_rd = 0.0f, g_th = 0.0f;
    float    g_rho = 0.0f, g_cd = 0.0f, g_cl = 0.0f, g_wx = 0.0f, g_wy = 0.0f, g_wz = 0.0f;
    float    g_gx = 0.0f, g_gy = 0.0f, g_gz = 0.0f, g_fz = 0.0f, g_muk = 0.0f, g_mus = 0.0f, g_vs = 0.0f;
    bool     graph_failed = false;

    std::vector<void*> dev_allocs;
};

template <typename Ctx, typename T>
bool v3_alloc_dev(Ctx* ctx, T*& ptr, size_t count, bool zero = true) {
    if (count == 0) { ptr = nullptr; return true; }
    void* p = nullptr;
    if (!ctx->gpu->malloc_dev(p, count * sizeof(T))) return false;
    if (zero) ctx->gpu->memset_async(p, 0, count * sizeof(T), ctx->stream);
    ptr = static_cast<T*>(p);
    ctx->dev_allocs.push_back(p);
    return true;
}

template <typename Ctx>
void v3_invalidate_graph(Ctx* ctx) {
    if (ctx && ctx->step_graph_exec) {
        ctx->gpu->sync_stream(ctx->stream);
        ctx->gpu->graph_exec_destroy(ctx->step_graph_exec);
        ctx->step_graph_exec = nullptr;
    }
}

template <typename Ctx>
bool v3_ensure_rigids(Ctx* ctx, uint32_t R) {
    if (R <= ctx->cap_R) {
        if (ctx->R != R) v3_invalidate_graph(ctx);
        ctx->R = R;
        return true;
    }
    v3_invalidate_graph(ctx);
    ctx->gpu->sync_stream(ctx->stream);
    auto free_old = [&](float*& ptr) {
        if (!ptr) return;
        for (auto it = ctx->dev_allocs.begin(); it != ctx->dev_allocs.end(); ++it) {
            if (*it == static_cast<void*>(ptr)) { ctx->dev_allocs.erase(it); break; }
        }
        ctx->gpu->free_dev(ptr);
        ptr = nullptr;
    };
    free_old(ctx->d_rb_data);
    free_old(ctx->d_rb_pos_prev);
    free_old(ctx->d_rb_pos_pred);
    free_old(ctx->d_rb_imp_sub);
    free_old(ctx->d_rb_imp_step);

    const size_t BR = static_cast<size_t>(ctx->B) * R;
    if (!v3_alloc_dev(ctx, ctx->d_rb_data, BR * CSOFT_RB_STRIDE_H) ||
        !v3_alloc_dev(ctx, ctx->d_rb_pos_prev, BR * 3u) ||
        !v3_alloc_dev(ctx, ctx->d_rb_pos_pred, BR * 3u) ||
        !v3_alloc_dev(ctx, ctx->d_rb_imp_sub, BR * 6u) ||
        !v3_alloc_dev(ctx, ctx->d_rb_imp_step, BR * 6u)) {
        ctx->cap_R = 0;
        ctx->R = 0;
        return false;
    }
    ctx->cap_R = R;
    ctx->R = R;
    return true;
}

} // namespace

// --- Soft-Body C-ABI ---
HS_EXPORT void* csoft_create(
    const char* module_path,
    const char* backend_pref,
    int req_device_id,
    uint32_t B,
    uint32_t V,
    uint32_t T,
    uint32_t n_colors,
    uint32_t max_rigids)
{
    if (!module_path || B == 0u || V == 0u || T == 0u || n_colors == 0u) return nullptr;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_device_id, dev_name, err);
    if (!gpu) return nullptr;

    auto* ctx = new ChronoSoftCtx();
    ctx->backend_name = gpu->backend_name();
    ctx->device_name = dev_name;
    ctx->gpu = std::move(gpu);
    ctx->B = B; ctx->V = V; ctx->T = T; ctx->n_colors = n_colors;

    if (!ctx->gpu->create_stream(ctx->stream) || !ctx->gpu->load_module(module_path, ctx->mod)) {
        if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    if (!ctx->gpu->get_function(ctx->mod, "chrono_soft_predict_f32", ctx->k_predict) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_soft_snh_color_f32", ctx->k_snh) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_soft_contact_f32", ctx->k_contact) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_soft_update_vel_f32", ctx->k_update_vel)) {
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }

    const size_t BV = static_cast<size_t>(B) * V;
    const size_t BT = static_cast<size_t>(B) * T;
    bool ok =
        v3_alloc_dev(ctx, ctx->d_rest_pos, static_cast<size_t>(V) * 3u) &&
        v3_alloc_dev(ctx, ctx->d_inv_mass, static_cast<size_t>(V)) &&
        v3_alloc_dev(ctx, ctx->d_tets, static_cast<size_t>(T) * 4u) &&
        v3_alloc_dev(ctx, ctx->d_dm_inv, static_cast<size_t>(T) * 9u) &&
        v3_alloc_dev(ctx, ctx->d_rest_vol, static_cast<size_t>(T)) &&
        v3_alloc_dev(ctx, ctx->d_color_tet_ids, static_cast<size_t>(T)) &&
        v3_alloc_dev(ctx, ctx->d_pos, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_x_prev, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_vel, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_lam_d, BT) &&
        v3_alloc_dev(ctx, ctx->d_lam_h, BT);
    if (ok && max_rigids > 0u) {
        ok = v3_ensure_rigids(ctx, max_rigids);
        ctx->R = 0u;
    }
    if (!ok) {
        for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    ctx->gpu->sync_stream(ctx->stream);
    return ctx;
}

HS_EXPORT void csoft_destroy(void* handle) {
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx) return;
    v3_invalidate_graph(ctx);
    ctx->gpu->sync_stream(ctx->stream);
    for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
    if (ctx->mod) ctx->gpu->unload_module(ctx->mod);
    if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
    delete ctx;
}

HS_EXPORT void csoft_get_info(void* handle, char* backend_buf, int b_cap, char* device_buf, int d_cap) {
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx) return;
    if (backend_buf && b_cap > 0) std::snprintf(backend_buf, static_cast<size_t>(b_cap), "%s", ctx->backend_name.c_str());
    if (device_buf && d_cap > 0) std::snprintf(device_buf, static_cast<size_t>(d_cap), "%s", ctx->device_name.c_str());
}

HS_EXPORT int csoft_upload_model(
    void* handle,
    const float* rest_pos,
    const float* inv_mass,
    const int32_t* tets,
    const float* dm_inv,
    const float* rest_vol,
    const int32_t* color_offsets,
    const int32_t* color_tet_ids)
{
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx || !rest_pos || !inv_mass || !tets || !dm_inv || !rest_vol || !color_offsets || !color_tet_ids) return -1;
    v3_invalidate_graph(ctx);

    ctx->h_color_offsets.assign(color_offsets, color_offsets + ctx->n_colors + 1u);
    if (!ctx->gpu->memcpy_h2d(ctx->d_rest_pos, rest_pos, static_cast<size_t>(ctx->V) * 3u * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_inv_mass, inv_mass, static_cast<size_t>(ctx->V) * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_tets, tets, static_cast<size_t>(ctx->T) * 4u * sizeof(int32_t)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_dm_inv, dm_inv, static_cast<size_t>(ctx->T) * 9u * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_rest_vol, rest_vol, static_cast<size_t>(ctx->T) * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_color_tet_ids, color_tet_ids, static_cast<size_t>(ctx->T) * sizeof(int32_t))) {
        return -1;
    }

    // Initialize pos for all B envs to rest_pos and zero vel
    const size_t v3 = static_cast<size_t>(ctx->V) * 3u;
    std::vector<float> init_pos(static_cast<size_t>(ctx->B) * v3);
    for (uint32_t b = 0u; b < ctx->B; ++b) {
        std::memcpy(init_pos.data() + static_cast<size_t>(b) * v3, rest_pos, v3 * sizeof(float));
    }
    if (!ctx->gpu->memcpy_h2d(ctx->d_pos, init_pos.data(), init_pos.size() * sizeof(float))) return -1;
    if (!ctx->gpu->memset_async(ctx->d_vel, 0, init_pos.size() * sizeof(float), ctx->stream)) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    return 0;
}

HS_EXPORT int csoft_set_state(void* handle, const float* pos_bv3, const float* vel_bv3) {
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx) return -1;
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->V * 3u * sizeof(float);
    if (pos_bv3 && !ctx->gpu->memcpy_h2d(ctx->d_pos, pos_bv3, bytes)) return -1;
    if (vel_bv3 && !ctx->gpu->memcpy_h2d(ctx->d_vel, vel_bv3, bytes)) return -1;
    return 0;
}

HS_EXPORT int csoft_set_rigids(void* handle, uint32_t R, const float* rb_data_br24) {
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx) return -1;
    if (!v3_ensure_rigids(ctx, R)) return -1;
    if (R > 0u && rb_data_br24) {
        const size_t bytes = static_cast<size_t>(ctx->B) * R * CSOFT_RB_STRIDE_H * sizeof(float);
        if (!ctx->gpu->memcpy_h2d(ctx->d_rb_data, rb_data_br24, bytes)) return -1;
    }
    return 0;
}

HS_EXPORT int csoft_step(
    void* handle,
    int32_t num_steps,
    float dt,
    int32_t substeps,
    int32_t iters,
    float mu,
    float lam,
    float alpha_snh,
    float beta,
    float gx,
    float gy,
    float gz,
    int32_t has_floor,
    float floor_z,
    float ipc_k,
    float ipc_d_hat,
    float mu_k,
    float mu_s,
    float stribeck_vs,
    int32_t update_dyn_rb,
    int32_t sync_after)
{
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx || num_steps <= 0 || substeps <= 0 || iters <= 0) return -1;

    const float dt_sub = dt / static_cast<float>(substeps);
    const uint32_t blk = 128u;
    const uint32_t grd_v = (ctx->B * ctx->V + blk - 1u) / blk;
    uint32_t flags = (has_floor ? 1u : 0u) | (update_dyn_rb ? 2u : 0u);
    uint32_t hf_u = has_floor ? 1u : 0u;
    uint32_t upd_u = update_dyn_rb ? 1u : 0u;
    float half_thick = 0.0f;
    float* null_dx = nullptr;

    auto emit_one_step = [&]() -> bool {
        if (ctx->R > 0u) {
            const size_t imp_bytes = static_cast<size_t>(ctx->B) * ctx->R * 6u * sizeof(float);
            if (!ctx->gpu->memset_async(ctx->d_rb_imp_step, 0, imp_bytes, ctx->stream)) return false;
        }
        for (int32_t sub = 0; sub < substeps; ++sub) {
            void* p_args[] = {
                &ctx->d_pos, &ctx->d_x_prev, &ctx->d_vel, &ctx->d_inv_mass,
                &ctx->d_lam_d, &ctx->d_lam_h, &ctx->d_rb_data, &ctx->d_rb_pos_prev,
                &ctx->d_rb_pos_pred, &ctx->d_rb_imp_sub,
                &ctx->B, &ctx->V, &ctx->T, &ctx->R,
                const_cast<float*>(&dt_sub), &gx, &gy, &gz, &floor_z, &ipc_k, &ipc_d_hat, &flags
            };
            if (!ctx->gpu->launch(ctx->k_predict, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, p_args)) return false;

            for (int32_t it = 0; it < iters; ++it) {
                for (uint32_t c = 0u; c < ctx->n_colors; ++c) {
                    uint32_t c_off = static_cast<uint32_t>(ctx->h_color_offsets[c]);
                    uint32_t c_cnt = static_cast<uint32_t>(ctx->h_color_offsets[c + 1u] - ctx->h_color_offsets[c]);
                    if (c_cnt == 0u) continue;
                    uint32_t grd_c = (ctx->B * c_cnt + blk - 1u) / blk;
                    void* s_args[] = {
                        &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &ctx->d_tets,
                        &ctx->d_dm_inv, &ctx->d_rest_vol, &ctx->d_color_tet_ids,
                        &ctx->d_lam_d, &ctx->d_lam_h,
                        &ctx->B, &ctx->V, &ctx->T, &c_off, &c_cnt,
                        const_cast<float*>(&dt_sub), &mu, &lam, &alpha_snh, &beta
                    };
                    if (!ctx->gpu->launch(ctx->k_snh, grd_c, 1, 1, blk, 1, 1, 0, ctx->stream, s_args)) return false;
                }
                // Interleaved XPBD contact projection (static/floor every iter, dynamic rigids on final iter)
                uint32_t c_flags = hf_u | ((it + 1 < iters) ? 2u : 0u);
                void* c_args[] = {
                    &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &null_dx,
                    &ctx->d_rb_data, &ctx->d_rb_pos_prev, &ctx->d_rb_pos_pred,
                    &ctx->d_rb_imp_sub, &ctx->d_rb_imp_step,
                    &ctx->B, &ctx->V, &ctx->R,
                    const_cast<float*>(&dt_sub), &floor_z, &half_thick, &mu_k, &mu_s, &stribeck_vs, &c_flags
                };
                if (!ctx->gpu->launch(ctx->k_contact, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, c_args)) return false;
            }

            void* u_args[] = {
                &ctx->d_pos, &ctx->d_x_prev, &ctx->d_vel, &ctx->d_inv_mass,
                &ctx->d_rb_data, &ctx->d_rb_pos_prev, &ctx->d_rb_imp_sub,
                &ctx->B, &ctx->V, &ctx->R, const_cast<float*>(&dt_sub), &upd_u
            };
            if (!ctx->gpu->launch(ctx->k_update_vel, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, u_args)) return false;
        }
        return true;
    };

    const bool use_graph = ctx->gpu->has_graphs() && !ctx->graph_failed && !chrono_env_disabled("CHRONO_USE_GRAPH") && (num_steps >= 2 || ctx->step_graph_exec != nullptr);
    if (use_graph) {
        const bool match = (ctx->step_graph_exec != nullptr) &&
            ctx->g_R == ctx->R && ctx->g_sub == substeps && ctx->g_it == iters &&
            ctx->g_hf == has_floor && ctx->g_upd == update_dyn_rb &&
            ctx->g_dt == dt && ctx->g_mu == mu && ctx->g_lam == lam &&
            ctx->g_asnh == alpha_snh && ctx->g_beta == beta &&
            ctx->g_gx == gx && ctx->g_gy == gy && ctx->g_gz == gz &&
            ctx->g_fz == floor_z && ctx->g_ipck == ipc_k && ctx->g_ipcd == ipc_d_hat &&
            ctx->g_muk == mu_k && ctx->g_mus == mu_s && ctx->g_vs == stribeck_vs;
        if (!match) {
            v3_invalidate_graph(ctx);
            if (ctx->gpu->stream_begin_capture(ctx->stream)) {
                bool body_ok = emit_one_step();
                void* graph = nullptr;
                bool end_ok = ctx->gpu->stream_end_capture(ctx->stream, graph);
                if (body_ok && end_ok && graph) {
                    void* gexec = nullptr;
                    if (ctx->gpu->graph_instantiate(gexec, graph) && gexec) {
                        ctx->step_graph_exec = gexec;
                        ctx->g_R = ctx->R; ctx->g_sub = substeps; ctx->g_it = iters;
                        ctx->g_hf = has_floor; ctx->g_upd = update_dyn_rb;
                        ctx->g_dt = dt; ctx->g_mu = mu; ctx->g_lam = lam;
                        ctx->g_asnh = alpha_snh; ctx->g_beta = beta;
                        ctx->g_gx = gx; ctx->g_gy = gy; ctx->g_gz = gz;
                        ctx->g_fz = floor_z; ctx->g_ipck = ipc_k; ctx->g_ipcd = ipc_d_hat;
                        ctx->g_muk = mu_k; ctx->g_mus = mu_s; ctx->g_vs = stribeck_vs;
                    } else {
                        ctx->graph_failed = true;
                    }
                    ctx->gpu->graph_destroy(graph);
                } else {
                    if (graph) ctx->gpu->graph_destroy(graph);
                    ctx->graph_failed = true;
                }
            } else {
                ctx->graph_failed = true;
            }
        }
    }

    if (use_graph && ctx->step_graph_exec) {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!ctx->gpu->graph_launch(ctx->step_graph_exec, ctx->stream)) return -1;
        }
    } else {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!emit_one_step()) return -1;
        }
    }
    if (sync_after) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int csoft_get_state(
    void* handle,
    float* pos_out,
    float* vel_out,
    float* rb_data_out,
    float* rb_imp_step_out)
{
    auto* ctx = static_cast<ChronoSoftCtx*>(handle);
    if (!ctx) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const size_t v_bytes = static_cast<size_t>(ctx->B) * ctx->V * 3u * sizeof(float);
    if (pos_out && !ctx->gpu->memcpy_d2h(pos_out, ctx->d_pos, v_bytes)) return -1;
    if (vel_out && !ctx->gpu->memcpy_d2h(vel_out, ctx->d_vel, v_bytes)) return -1;
    if (ctx->R > 0u) {
        const size_t rb_bytes = static_cast<size_t>(ctx->B) * ctx->R * CSOFT_RB_STRIDE_H * sizeof(float);
        const size_t imp_bytes = static_cast<size_t>(ctx->B) * ctx->R * 6u * sizeof(float);
        if (rb_data_out && !ctx->gpu->memcpy_d2h(rb_data_out, ctx->d_rb_data, rb_bytes)) return -1;
        if (rb_imp_step_out && !ctx->gpu->memcpy_d2h(rb_imp_step_out, ctx->d_rb_imp_step, imp_bytes)) return -1;
    }
    return 0;
}

// --- Cloth C-ABI ---
HS_EXPORT void* ccloth_create(
    const char* module_path,
    const char* backend_pref,
    int req_device_id,
    uint32_t B,
    uint32_t V,
    uint32_t Tr,
    uint32_t E,
    uint32_t Nb,
    uint32_t n_ec,
    uint32_t n_bc,
    uint32_t adj_nnz,
    uint32_t max_rigids)
{
    if (!module_path || B == 0u || V == 0u) return nullptr;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_device_id, dev_name, err);
    if (!gpu) return nullptr;

    auto* ctx = new ChronoClothCtx();
    ctx->backend_name = gpu->backend_name();
    ctx->device_name = dev_name;
    ctx->gpu = std::move(gpu);
    ctx->B = B; ctx->V = V; ctx->Tr = Tr; ctx->E = E; ctx->Nb = Nb;
    ctx->n_ec = n_ec; ctx->n_bc = n_bc; ctx->adj_nnz = adj_nnz;

    if (!ctx->gpu->create_stream(ctx->stream) || !ctx->gpu->load_module(module_path, ctx->mod)) {
        if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    if (!ctx->gpu->get_function(ctx->mod, "chrono_cloth_aero_f32", ctx->k_aero) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_cloth_predict_f32", ctx->k_predict) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_cloth_stretch_color_f32", ctx->k_stretch) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_cloth_bend_color_f32", ctx->k_bend) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_cloth_self_contact_f32", ctx->k_self) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_soft_contact_f32", ctx->k_contact) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_soft_update_vel_f32", ctx->k_update_vel)) {
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    // Optional atomic-free vertex-gather cloth aerodynamics (automatic upgrade when present)
    if (!ctx->gpu->get_function(ctx->mod, "chrono_cloth_aero_gather_f32", ctx->k_aero_gather)) {
        ctx->k_aero_gather = nullptr;
    }
    // Optional O(V) 27-neighbor spatial-hash self-collision kernels (automatic upgrade when present)
    if (!ctx->gpu->get_function(ctx->mod, "chrono_cloth_shash_build_f32", ctx->k_shash_build) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_cloth_shash_contact_f32", ctx->k_shash_contact)) {
        ctx->k_shash_build = nullptr;
        ctx->k_shash_contact = nullptr;
    }
    uint32_t sh_h = 256u;
    while (sh_h < V * 2u && sh_h < (1u << 20)) sh_h <<= 1u;
    ctx->sh_H = sh_h;

    const size_t BV = static_cast<size_t>(B) * V;
    bool ok =
        v3_alloc_dev(ctx, ctx->d_rest_pos, static_cast<size_t>(V) * 3u) &&
        v3_alloc_dev(ctx, ctx->d_inv_mass, static_cast<size_t>(V)) &&
        v3_alloc_dev(ctx, ctx->d_tris, static_cast<size_t>(Tr) * 3u) &&
        v3_alloc_dev(ctx, ctx->d_v2t_off, static_cast<size_t>(V) + 1u) &&
        v3_alloc_dev(ctx, ctx->d_v2t_ids, static_cast<size_t>(Tr) * 3u) &&
        v3_alloc_dev(ctx, ctx->d_edges, static_cast<size_t>(E) * 2u) &&
        v3_alloc_dev(ctx, ctx->d_edge_rest_len, static_cast<size_t>(E)) &&
        v3_alloc_dev(ctx, ctx->d_edge_color_ids, static_cast<size_t>(E)) &&
        v3_alloc_dev(ctx, ctx->d_bends, static_cast<size_t>(Nb) * 4u) &&
        v3_alloc_dev(ctx, ctx->d_bend_rest_angle, static_cast<size_t>(Nb)) &&
        v3_alloc_dev(ctx, ctx->d_bend_color_ids, static_cast<size_t>(Nb)) &&
        v3_alloc_dev(ctx, ctx->d_adj_off, static_cast<size_t>(V) + 1u) &&
        v3_alloc_dev(ctx, ctx->d_adj_ids, static_cast<size_t>(adj_nnz)) &&
        v3_alloc_dev(ctx, ctx->d_pos, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_x_prev, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_vel, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_f_ext, BV * 3u) &&
        v3_alloc_dev(ctx, ctx->d_lam_e, static_cast<size_t>(B) * E) &&
        v3_alloc_dev(ctx, ctx->d_lam_b, static_cast<size_t>(B) * Nb) &&
        v3_alloc_dev(ctx, ctx->d_sh_head, static_cast<size_t>(B) * ctx->sh_H) &&
        v3_alloc_dev(ctx, ctx->d_sh_next, BV);
    if (ok && max_rigids > 0u) {
        ok = v3_ensure_rigids(ctx, max_rigids);
        ctx->R = 0u;
    }
    if (!ok) {
        for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    ctx->gpu->sync_stream(ctx->stream);
    return ctx;
}

HS_EXPORT void ccloth_destroy(void* handle) {
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx) return;
    v3_invalidate_graph(ctx);
    ctx->gpu->sync_stream(ctx->stream);
    for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
    if (ctx->mod) ctx->gpu->unload_module(ctx->mod);
    if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
    delete ctx;
}

HS_EXPORT void ccloth_get_info(void* handle, char* backend_buf, int b_cap, char* device_buf, int d_cap) {
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx) return;
    if (backend_buf && b_cap > 0) std::snprintf(backend_buf, static_cast<size_t>(b_cap), "%s", ctx->backend_name.c_str());
    if (device_buf && d_cap > 0) std::snprintf(device_buf, static_cast<size_t>(d_cap), "%s", ctx->device_name.c_str());
}

HS_EXPORT int ccloth_upload_model(
    void* handle,
    const float* rest_pos,
    const float* inv_mass,
    const int32_t* tris,
    const int32_t* edges,
    const float* edge_rest_len,
    const int32_t* edge_color_offsets,
    const int32_t* edge_color_ids,
    const int32_t* bends,
    const float* bend_rest_angle,
    const int32_t* bend_color_offsets,
    const int32_t* bend_color_ids,
    const int32_t* adj_off,
    const int32_t* adj_ids)
{
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx || !rest_pos || !inv_mass || !adj_off) return -1;
    v3_invalidate_graph(ctx);

    ctx->h_ec_offsets.assign(edge_color_offsets, edge_color_offsets + ctx->n_ec + 1u);
    ctx->h_bc_offsets.assign(bend_color_offsets, bend_color_offsets + ctx->n_bc + 1u);

    if (!ctx->gpu->memcpy_h2d(ctx->d_rest_pos, rest_pos, static_cast<size_t>(ctx->V) * 3u * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_inv_mass, inv_mass, static_cast<size_t>(ctx->V) * sizeof(float)) ||
        !ctx->gpu->memcpy_h2d(ctx->d_adj_off, adj_off, (static_cast<size_t>(ctx->V) + 1u) * sizeof(int32_t))) {
        return -1;
    }
    if (ctx->Tr > 0u && tris) {
        if (!ctx->gpu->memcpy_h2d(ctx->d_tris, tris, static_cast<size_t>(ctx->Tr) * 3u * sizeof(int32_t))) return -1;
        // Build O(Tr) vertex-to-incident-triangle CSR (d_v2t_off[V+1], d_v2t_ids[3*Tr]) for atomic-free gather aero
        std::vector<int32_t> v2t_off(static_cast<size_t>(ctx->V) + 1u, 0);
        std::vector<int32_t> v2t_ids(static_cast<size_t>(ctx->Tr) * 3u, 0);
        for (uint32_t ti = 0u; ti < ctx->Tr; ++ti) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                int32_t vi = tris[ti * 3u + c];
                if (vi >= 0 && static_cast<uint32_t>(vi) < ctx->V) {
                    v2t_off[static_cast<size_t>(vi) + 1u]++;
                }
            }
        }
        for (uint32_t v = 0u; v < ctx->V; ++v) {
            v2t_off[static_cast<size_t>(v) + 1u] += v2t_off[static_cast<size_t>(v)];
        }
        std::vector<int32_t> cursor(v2t_off.begin(), v2t_off.begin() + static_cast<ptrdiff_t>(ctx->V));
        for (uint32_t ti = 0u; ti < ctx->Tr; ++ti) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                int32_t vi = tris[ti * 3u + c];
                if (vi >= 0 && static_cast<uint32_t>(vi) < ctx->V) {
                    v2t_ids[static_cast<size_t>(cursor[static_cast<size_t>(vi)]++)] = static_cast<int32_t>(ti);
                }
            }
        }
        if (!ctx->gpu->memcpy_h2d(ctx->d_v2t_off, v2t_off.data(), v2t_off.size() * sizeof(int32_t)) ||
            !ctx->gpu->memcpy_h2d(ctx->d_v2t_ids, v2t_ids.data(), v2t_ids.size() * sizeof(int32_t))) {
            return -1;
        }
    } else if (ctx->d_v2t_off) {
        std::vector<int32_t> z_off(static_cast<size_t>(ctx->V) + 1u, 0);
        if (!ctx->gpu->memcpy_h2d(ctx->d_v2t_off, z_off.data(), z_off.size() * sizeof(int32_t))) return -1;
    }
    if (ctx->E > 0u && edges && edge_rest_len && edge_color_ids) {
        if (!ctx->gpu->memcpy_h2d(ctx->d_edges, edges, static_cast<size_t>(ctx->E) * 2u * sizeof(int32_t)) ||
            !ctx->gpu->memcpy_h2d(ctx->d_edge_rest_len, edge_rest_len, static_cast<size_t>(ctx->E) * sizeof(float)) ||
            !ctx->gpu->memcpy_h2d(ctx->d_edge_color_ids, edge_color_ids, static_cast<size_t>(ctx->E) * sizeof(int32_t))) {
            return -1;
        }
    }
    if (ctx->Nb > 0u && bends && bend_rest_angle && bend_color_ids) {
        if (!ctx->gpu->memcpy_h2d(ctx->d_bends, bends, static_cast<size_t>(ctx->Nb) * 4u * sizeof(int32_t)) ||
            !ctx->gpu->memcpy_h2d(ctx->d_bend_rest_angle, bend_rest_angle, static_cast<size_t>(ctx->Nb) * sizeof(float)) ||
            !ctx->gpu->memcpy_h2d(ctx->d_bend_color_ids, bend_color_ids, static_cast<size_t>(ctx->Nb) * sizeof(int32_t))) {
            return -1;
        }
    }
    if (ctx->adj_nnz > 0u && adj_ids) {
        // Ensure every 1-ring CSR row is strictly sorted ascending for branchless O(log deg) binary search
        std::vector<int32_t> sorted_adj(adj_ids, adj_ids + ctx->adj_nnz);
        for (uint32_t v = 0u; v < ctx->V; ++v) {
            int32_t a0 = adj_off[v];
            int32_t a1 = adj_off[v + 1u];
            if (a0 >= 0 && a1 > a0 && static_cast<uint32_t>(a1) <= ctx->adj_nnz) {
                std::sort(sorted_adj.begin() + a0, sorted_adj.begin() + a1);
            }
        }
        if (!ctx->gpu->memcpy_h2d(ctx->d_adj_ids, sorted_adj.data(), static_cast<size_t>(ctx->adj_nnz) * sizeof(int32_t))) return -1;
    }

    const size_t v3 = static_cast<size_t>(ctx->V) * 3u;
    std::vector<float> init_pos(static_cast<size_t>(ctx->B) * v3);
    for (uint32_t b = 0u; b < ctx->B; ++b) {
        std::memcpy(init_pos.data() + static_cast<size_t>(b) * v3, rest_pos, v3 * sizeof(float));
    }
    if (!ctx->gpu->memcpy_h2d(ctx->d_pos, init_pos.data(), init_pos.size() * sizeof(float))) return -1;
    if (!ctx->gpu->memset_async(ctx->d_vel, 0, init_pos.size() * sizeof(float), ctx->stream)) return -1;
    if (!ctx->gpu->memset_async(ctx->d_f_ext, 0, init_pos.size() * sizeof(float), ctx->stream)) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    return 0;
}

HS_EXPORT int ccloth_set_state(void* handle, const float* pos_bv3, const float* vel_bv3) {
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx) return -1;
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->V * 3u * sizeof(float);
    if (pos_bv3 && !ctx->gpu->memcpy_h2d(ctx->d_pos, pos_bv3, bytes)) return -1;
    if (vel_bv3 && !ctx->gpu->memcpy_h2d(ctx->d_vel, vel_bv3, bytes)) return -1;
    return 0;
}

HS_EXPORT int ccloth_set_rigids(void* handle, uint32_t R, const float* rb_data_br24) {
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx) return -1;
    if (!v3_ensure_rigids(ctx, R)) return -1;
    if (R > 0u && rb_data_br24) {
        const size_t bytes = static_cast<size_t>(ctx->B) * R * CSOFT_RB_STRIDE_H * sizeof(float);
        if (!ctx->gpu->memcpy_h2d(ctx->d_rb_data, rb_data_br24, bytes)) return -1;
    }
    return 0;
}

HS_EXPORT int ccloth_step(
    void* handle,
    int32_t num_steps,
    float dt,
    int32_t substeps,
    int32_t iters,
    float comp_stretch,
    float comp_bend,
    float rayleigh_damp,
    float thickness,
    float rho_air,
    float cd,
    float cl,
    float wx,
    float wy,
    float wz,
    float gx,
    float gy,
    float gz,
    int32_t has_floor,
    float floor_z,
    float mu_k,
    float mu_s,
    float stribeck_vs,
    int32_t enable_self_col,
    int32_t update_dyn_rb,
    int32_t sync_after)
{
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx || num_steps <= 0 || substeps <= 0 || iters <= 0) return -1;

    const float dt_sub = dt / static_cast<float>(substeps);
    float alpha_e = comp_stretch / (dt_sub * dt_sub);
    float alpha_b = comp_bend / (dt_sub * dt_sub);
    float gamma = rayleigh_damp / dt_sub;
    float half_thick = 0.5f * thickness;
    const uint32_t blk = 128u;
    const uint32_t grd_v = (ctx->B * ctx->V + blk - 1u) / blk;
    const uint32_t grd_tr = (ctx->Tr > 0u) ? ((ctx->B * ctx->Tr + blk - 1u) / blk) : 0u;
    uint32_t hf_u = has_floor ? 1u : 0u;
    uint32_t upd_u = update_dyn_rb ? 1u : 0u;
    float* dx_ptr = (enable_self_col && thickness > 1e-9f) ? ctx->d_f_ext : nullptr;
    const bool use_aero_gather = (ctx->k_aero_gather != nullptr && ctx->d_v2t_off != nullptr &&
                                  ctx->d_v2t_ids != nullptr && !chrono_env_disabled("CHRONO_CLOTH_AERO_GATHER"));
    const bool use_shash = (ctx->k_shash_build != nullptr && ctx->k_shash_contact != nullptr &&
                            ctx->d_sh_head != nullptr && ctx->d_sh_next != nullptr &&
                            !chrono_env_disabled("CHRONO_CLOTH_USE_SHASH"));
    const int32_t aero_g_i = use_aero_gather ? 1 : 0;
    const int32_t shash_i  = use_shash ? 1 : 0;

    auto emit_one_step = [&]() -> bool {
        if (ctx->R > 0u) {
            const size_t imp_bytes = static_cast<size_t>(ctx->B) * ctx->R * 6u * sizeof(float);
            if (!ctx->gpu->memset_async(ctx->d_rb_imp_step, 0, imp_bytes, ctx->stream)) return false;
        }
        for (int32_t sub = 0; sub < substeps; ++sub) {
            if (rho_air > 0.0f && grd_tr > 0u) {
                if (use_aero_gather) {
                    void* ag_args[] = {
                        &ctx->d_pos, &ctx->d_vel, &ctx->d_tris, &ctx->d_v2t_off, &ctx->d_v2t_ids, &ctx->d_f_ext,
                        &ctx->B, &ctx->V, &ctx->Tr, &rho_air, &cd, &cl, &wx, &wy, &wz
                    };
                    if (!ctx->gpu->launch(ctx->k_aero_gather, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, ag_args)) return false;
                } else {
                    void* a_args[] = {
                        &ctx->d_pos, &ctx->d_vel, &ctx->d_tris, &ctx->d_f_ext,
                        &ctx->B, &ctx->V, &ctx->Tr, &rho_air, &cd, &cl, &wx, &wy, &wz
                    };
                    if (!ctx->gpu->launch(ctx->k_aero, grd_tr, 1, 1, blk, 1, 1, 0, ctx->stream, a_args)) return false;
                }
            }
            void* p_args[] = {
                &ctx->d_pos, &ctx->d_x_prev, &ctx->d_vel, &ctx->d_inv_mass, &ctx->d_f_ext,
                &ctx->d_lam_e, &ctx->d_lam_b,
                &ctx->d_rb_data, &ctx->d_rb_pos_prev, &ctx->d_rb_pos_pred, &ctx->d_rb_imp_sub,
                &ctx->B, &ctx->V, &ctx->E, &ctx->Nb, &ctx->R,
                const_cast<float*>(&dt_sub), &gx, &gy, &gz, &upd_u
            };
            if (!ctx->gpu->launch(ctx->k_predict, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, p_args)) return false;

            float* null_dx_cl = nullptr;
            for (int32_t it = 0; it < iters; ++it) {
                for (uint32_t c = 0u; c < ctx->n_ec; ++c) {
                    uint32_t c_off = static_cast<uint32_t>(ctx->h_ec_offsets[c]);
                    uint32_t c_cnt = static_cast<uint32_t>(ctx->h_ec_offsets[c + 1u] - ctx->h_ec_offsets[c]);
                    if (c_cnt == 0u) continue;
                    uint32_t grd_c = (ctx->B * c_cnt + blk - 1u) / blk;
                    void* e_args[] = {
                        &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &ctx->d_edges,
                        &ctx->d_edge_rest_len, &ctx->d_edge_color_ids, &ctx->d_lam_e,
                        &ctx->B, &ctx->V, &ctx->E, &c_off, &c_cnt, &alpha_e, &gamma
                    };
                    if (!ctx->gpu->launch(ctx->k_stretch, grd_c, 1, 1, blk, 1, 1, 0, ctx->stream, e_args)) return false;
                }
                for (uint32_t c = 0u; c < ctx->n_bc; ++c) {
                    uint32_t c_off = static_cast<uint32_t>(ctx->h_bc_offsets[c]);
                    uint32_t c_cnt = static_cast<uint32_t>(ctx->h_bc_offsets[c + 1u] - ctx->h_bc_offsets[c]);
                    if (c_cnt == 0u) continue;
                    uint32_t grd_c = (ctx->B * c_cnt + blk - 1u) / blk;
                    void* b_args[] = {
                        &ctx->d_pos, &ctx->d_inv_mass, &ctx->d_bends,
                        &ctx->d_bend_rest_angle, &ctx->d_bend_color_ids, &ctx->d_lam_b,
                        &ctx->B, &ctx->V, &ctx->Nb, &c_off, &c_cnt, &alpha_b
                    };
                    if (!ctx->gpu->launch(ctx->k_bend, grd_c, 1, 1, blk, 1, 1, 0, ctx->stream, b_args)) return false;
                }

                const bool is_last = (it + 1 == iters);
                if (is_last && dx_ptr != nullptr) {
                    if (use_shash) {
                        // Exact O(V) 27-neighbor spatial-hash self-collision with O(log deg) binary search
                        const size_t sh_bytes = static_cast<size_t>(ctx->B) * ctx->sh_H * sizeof(int32_t);
                        if (!ctx->gpu->memset_async(ctx->d_sh_head, 0xFF, sh_bytes, ctx->stream)) return false;
                        float inv_cell = 1.0f / thickness;
                        void* sb_args[] = {
                            &ctx->d_pos, &ctx->d_sh_head, &ctx->d_sh_next,
                            &ctx->B, &ctx->V, &ctx->sh_H, &inv_cell
                        };
                        if (!ctx->gpu->launch(ctx->k_shash_build, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, sb_args)) return false;
                        void* sc_args[] = {
                            &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &ctx->d_adj_off, &ctx->d_adj_ids,
                            &ctx->d_sh_head, &ctx->d_sh_next, &dx_ptr,
                            &ctx->B, &ctx->V, &ctx->sh_H, &thickness, &mu_k
                        };
                        if (!ctx->gpu->launch(ctx->k_shash_contact, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, sc_args)) return false;
                    } else {
                        void* sc_args[] = {
                            &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &ctx->d_adj_off, &ctx->d_adj_ids, &dx_ptr,
                            &ctx->B, &ctx->V, &thickness, &mu_k
                        };
                        if (!ctx->gpu->launch(ctx->k_self, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, sc_args)) return false;
                    }
                }
                float* iter_dx = is_last ? dx_ptr : null_dx_cl;
                uint32_t c_flags = hf_u | (is_last ? 0u : 2u);
                void* c_args[] = {
                    &ctx->d_pos, &ctx->d_x_prev, &ctx->d_inv_mass, &iter_dx,
                    &ctx->d_rb_data, &ctx->d_rb_pos_prev, &ctx->d_rb_pos_pred,
                    &ctx->d_rb_imp_sub, &ctx->d_rb_imp_step,
                    &ctx->B, &ctx->V, &ctx->R,
                    const_cast<float*>(&dt_sub), &floor_z, &half_thick, &mu_k, &mu_s, &stribeck_vs, &c_flags
                };
                if (!ctx->gpu->launch(ctx->k_contact, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, c_args)) return false;
            }

            void* u_args[] = {
                &ctx->d_pos, &ctx->d_x_prev, &ctx->d_vel, &ctx->d_inv_mass,
                &ctx->d_rb_data, &ctx->d_rb_pos_prev, &ctx->d_rb_imp_sub,
                &ctx->B, &ctx->V, &ctx->R, const_cast<float*>(&dt_sub), &upd_u
            };
            if (!ctx->gpu->launch(ctx->k_update_vel, grd_v, 1, 1, blk, 1, 1, 0, ctx->stream, u_args)) return false;
        }
        return true;
    };

    const bool use_graph = ctx->gpu->has_graphs() && !ctx->graph_failed && !chrono_env_disabled("CHRONO_USE_GRAPH") && (num_steps >= 2 || ctx->step_graph_exec != nullptr);
    if (use_graph) {
        const bool match = (ctx->step_graph_exec != nullptr) &&
            ctx->g_R == ctx->R && ctx->g_sub == substeps && ctx->g_it == iters &&
            ctx->g_hf == has_floor && ctx->g_sc == enable_self_col && ctx->g_upd == update_dyn_rb &&
            ctx->g_aero_g == aero_g_i && ctx->g_shash == shash_i &&
            ctx->g_dt == dt && ctx->g_cs == comp_stretch && ctx->g_cb == comp_bend &&
            ctx->g_rd == rayleigh_damp && ctx->g_th == thickness &&
            ctx->g_rho == rho_air && ctx->g_cd == cd && ctx->g_cl == cl &&
            ctx->g_wx == wx && ctx->g_wy == wy && ctx->g_wz == wz &&
            ctx->g_gx == gx && ctx->g_gy == gy && ctx->g_gz == gz &&
            ctx->g_fz == floor_z && ctx->g_muk == mu_k && ctx->g_mus == mu_s && ctx->g_vs == stribeck_vs;
        if (!match) {
            v3_invalidate_graph(ctx);
            if (ctx->gpu->stream_begin_capture(ctx->stream)) {
                bool body_ok = emit_one_step();
                void* graph = nullptr;
                bool end_ok = ctx->gpu->stream_end_capture(ctx->stream, graph);
                if (body_ok && end_ok && graph) {
                    void* gexec = nullptr;
                    if (ctx->gpu->graph_instantiate(gexec, graph) && gexec) {
                        ctx->step_graph_exec = gexec;
                        ctx->g_R = ctx->R; ctx->g_sub = substeps; ctx->g_it = iters;
                        ctx->g_hf = has_floor; ctx->g_sc = enable_self_col; ctx->g_upd = update_dyn_rb;
                        ctx->g_aero_g = aero_g_i; ctx->g_shash = shash_i;
                        ctx->g_dt = dt; ctx->g_cs = comp_stretch; ctx->g_cb = comp_bend;
                        ctx->g_rd = rayleigh_damp; ctx->g_th = thickness;
                        ctx->g_rho = rho_air; ctx->g_cd = cd; ctx->g_cl = cl;
                        ctx->g_wx = wx; ctx->g_wy = wy; ctx->g_wz = wz;
                        ctx->g_gx = gx; ctx->g_gy = gy; ctx->g_gz = gz;
                        ctx->g_fz = floor_z; ctx->g_muk = mu_k; ctx->g_mus = mu_s; ctx->g_vs = stribeck_vs;
                    } else {
                        ctx->graph_failed = true;
                    }
                    ctx->gpu->graph_destroy(graph);
                } else {
                    if (graph) ctx->gpu->graph_destroy(graph);
                    ctx->graph_failed = true;
                }
            } else {
                ctx->graph_failed = true;
            }
        }
    }

    if (use_graph && ctx->step_graph_exec) {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!ctx->gpu->graph_launch(ctx->step_graph_exec, ctx->stream)) return -1;
        }
    } else {
        for (int32_t st = 0; st < num_steps; ++st) {
            if (!emit_one_step()) return -1;
        }
    }
    if (sync_after) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int ccloth_get_state(
    void* handle,
    float* pos_out,
    float* vel_out,
    float* rb_data_out,
    float* rb_imp_step_out)
{
    auto* ctx = static_cast<ChronoClothCtx*>(handle);
    if (!ctx) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const size_t v_bytes = static_cast<size_t>(ctx->B) * ctx->V * 3u * sizeof(float);
    if (pos_out && !ctx->gpu->memcpy_d2h(pos_out, ctx->d_pos, v_bytes)) return -1;
    if (vel_out && !ctx->gpu->memcpy_d2h(vel_out, ctx->d_vel, v_bytes)) return -1;
    if (ctx->R > 0u) {
        const size_t rb_bytes = static_cast<size_t>(ctx->B) * ctx->R * CSOFT_RB_STRIDE_H * sizeof(float);
        const size_t imp_bytes = static_cast<size_t>(ctx->B) * ctx->R * 6u * sizeof(float);
        if (rb_data_out && !ctx->gpu->memcpy_d2h(rb_data_out, ctx->d_rb_data, rb_bytes)) return -1;
        if (rb_imp_step_out && !ctx->gpu->memcpy_d2h(rb_imp_step_out, ctx->d_rb_imp_step, imp_bytes)) return -1;
    }
    return 0;
}

// Chrono V4 Headless Batched GPU Render2Sim2Real C-ABI (`crender_*`)
#include "chrono_render_host.hpp"

// Chrono v4.2 General-Purpose Single-Pass Zero-Copy ML/AI Compute C-ABI (`cml_*`)
#include "chrono_ml_host.hpp"

// Chrono Tier 2 Single-Launch Persistent Bytecode VM C-ABI (`cvm_*`)
#include "chrono_vm_host.hpp"

// ChronoBLAS Standalone High-Throughput Zero-Spill GEMM & Fused-GEMM C-ABI (`cblas_*`)
#include "chrono_blas_host.hpp"
