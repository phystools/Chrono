// chrono_ppo_host.cpp — Chrono Standalone Task-Agnostic GPU PPO Host Runtime
//
// Works with ANY simulator (ChronoPhysics, MuJoCo, Isaac Lab, MJX, Genesis, Gymnasium) via
// NumPy CPU arrays OR zero-copy GPU device pointers (PyTorch CUDA/ROCm tensors via `.data_ptr()`).
// Supports NVIDIA CUDA (cuBLASLt FP16/BF16/FP8 + Static PPO Graphs), AMD ROCm (RDNA2/3/4/CDNA/iGPU),
// and Apple Silicon Metal 3/4 (MPS + simdgroup_half8x8). Zero task-specific code!

#define _CRT_SECURE_NO_WARNINGS
#include "gpu_runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#ifdef _WIN32
    #define HST_EXPORT extern "C" __declspec(dllexport)
#else
    #define HST_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static inline const char* hs_get_env_raw(const char* name, char* buf, size_t cap) {
#ifdef _WIN32
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(cap));
    return (n > 0 && n < cap) ? buf : nullptr;
#else
    (void)buf; (void)cap;
    return std::getenv(name);
#endif
}

static inline const char* hs_get_env(const char* name, char* buf, size_t cap) {
    if (name && std::strncmp(name, "HYPERSIM_", 9) == 0) {
        std::string cname = std::string("CHRONO_") + (name + 9);
        const char* cv = hs_get_env_raw(cname.c_str(), buf, cap);
        if (cv) return cv;
    }
    return hs_get_env_raw(name, buf, cap);
}

namespace {


inline uint32_t align16(uint32_t x) { return ((x + 15u) / 16u) * 16u; }

struct MlpLayerGPU {
    uint32_t in_dim = 0, out_dim = 0;
    uint32_t in_pad = 0, out_pad = 0;
    float *W = nullptr, *b = nullptr, *dW = nullptr, *db = nullptr;
    float *mW = nullptr, *vW = nullptr, *mb = nullptr, *vb = nullptr;
    uint16_t *W_tc = nullptr;
    uint16_t *b_tc = nullptr;
    uint8_t  *W_fp8 = nullptr, *W_T_fp8 = nullptr;
    float    *w_fp8_scale3 = nullptr;
};

struct HsParamBatch {
    float*       p[9];
    const float* g[9];
    float*       m[9];
    float*       v[9];
    uint32_t     off[10];
    uint32_t     count;
};

struct NormGPU {
    uint32_t dim = 0;
    uint64_t count = 0;
    float *mean = nullptr, *var = nullptr, *std_v = nullptr;
};



struct ChronoRngStateWrap {
    uint64_t* rng_state = nullptr;
};

struct HyperSimTrainerCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    gpu_sim::GpuDeviceProfile dev_prof{};
    gpu_sim::GpuArchTuning arch_tun{};
    std::string backend_name, device_name;
    void* stream = nullptr;
    void* mod = nullptr;

    // Generic RNG/perm & PPO kernels
    void *k_rng_norm = nullptr, *k_gen_perm = nullptr;
    void *k_sgemm_nt = nullptr, *k_sgemm_nn_dx = nullptr, *k_sgemm_tn_dw = nullptr;
    void *k_hgemm_nt = nullptr, *k_hgemm_nn_dx = nullptr, *k_hgemm_tn_dw = nullptr;
    void *k_col_sum_tc = nullptr;
    void *k_cast_tc_2d = nullptr, *k_reduce_splitk_unpad = nullptr, *k_add_bias_unpad = nullptr;
    void *k_reduce_splitk = nullptr, *k_add_bias_act = nullptr, *k_add_bias_act_tc = nullptr;
    void *k_elu_bwd_mul = nullptr, *k_elu_bwd_mul_tc = nullptr, *k_cast_f16 = nullptr, *k_cast_bf16 = nullptr;
    void *k_gemv_n1 = nullptr, *k_bwd_n1_dw = nullptr, *k_bwd_n1_dx_elu_tc = nullptr;
    void *k_bwd_n1_fused_tc = nullptr, *k_prenorm_cobs_tc = nullptr, *k_gather_u16_dual = nullptr;
    void *k_prenorm_cobs_tc_stats = nullptr, *k_obs_norm_fin_dev = nullptr;
    void *k_ppo_step_state = nullptr, *k_gen_perm_dev = nullptr, *k_fp8_gather_u8_dual_t = nullptr;
    void *k_fp8_reduce_amax = nullptr, *k_fp8_quant_w_both = nullptr, *k_fp8_update_scales = nullptr;
    void *k_fp8_prenorm_cobs = nullptr, *k_fp8_gather_u8_dual = nullptr;
    void *k_fp8_bias_act_e4m3 = nullptr, *k_fp8_elu_bwd_e5m2 = nullptr;
    void *k_fp8_transpose_u8 = nullptr, *k_fp8_gemv_n1 = nullptr, *k_fp8_bwd_n1_fused = nullptr;
    void *k_gather_norm_dual_tc = nullptr, *k_gather_ppo_batch = nullptr;
    void *k_obs_norm_part = nullptr, *k_obs_norm_fin = nullptr;
    void *k_norm_adv_part = nullptr, *k_norm_adv_fin = nullptr, *k_norm_adv_scale = nullptr;
    void *k_multi_gnorm = nullptr, *k_multi_adamw = nullptr, *k_adaptive_kl = nullptr;
    void *k_col_sum = nullptr, *k_obs_norm = nullptr, *k_obs_norm_upd = nullptr;
    void *k_obs_norm_strided = nullptr, *k_obs_norm_upd_strided = nullptr;
    void *k_actor_loss = nullptr, *k_critic_loss = nullptr, *k_red_mean4 = nullptr;
    void *k_gnorm_add = nullptr, *k_adamw = nullptr, *k_gae = nullptr;
    void *k_norm_adv = nullptr, *k_gather = nullptr, *k_sample_logp = nullptr;

    float*    d_dw_scratch = nullptr;
    size_t    dw_scratch_cap = 0;
    uint16_t* d_tc_a = nullptr;
    uint16_t* d_tc_b = nullptr;
    size_t    tc_a_cap = 0, tc_b_cap = 0;
    bool      use_blas = false;
    bool      use_tc = false;
    bool      use_bf16 = false;
    bool      has_fp8_tc = false;
    bool      w_tc_dirty = true;
    bool      w_fp8_dirty = true;
    bool      fp8_grad_e4m3_inited = false;
    bool      blas_warmed = false;
    bool      ppo_blas_warmed = false;
    int32_t   ppo_act_mode = 1;
    uint32_t  fp8_mb_cap = 0;
    float*    d_fp8_slots = nullptr;
    uint8_t*  r_cobs_fp8 = nullptr;
    uint8_t  *a_xnorm_fp8 = nullptr, *c_xnorm_fp8 = nullptr;
    uint8_t  *a_h0_fp8 = nullptr, *a_h1_fp8 = nullptr, *a_h2_fp8 = nullptr;
    uint8_t  *a_h0_fp8_t = nullptr, *a_h1_fp8_t = nullptr, *a_h2_fp8_t = nullptr, *d_fp8_obs_t = nullptr;
    uint8_t  *d_fp8_a = nullptr, *d_fp8_b = nullptr, *d_fp8_t_a = nullptr, *d_fp8_t_b = nullptr;

    uint32_t B = 0, T = 0, obs_dim = 0, critic_dim = 0, act_dim = 0;
    uint32_t h0 = 256, h1 = 256, h2 = 128, max_mb = 4096;
    uint32_t obs_pad = 0, critic_pad = 0, h0_pad = 0, h1_pad = 0, h2_pad = 0, act_pad = 0;
    bool use_obs_norm = true;
    bool obs_norms_equal = true;
    std::vector<float> h_a_mean, h_a_std, h_c_mean, h_c_std;
    bool h_a_norm_set = false, h_c_norm_set = false;
    uint64_t adam_step = 0;
    uint64_t perm_rng = 0x9E3779B97F4A7C15ULL;
    size_t total_alloc_bytes = 0;

    ChronoRngStateWrap E{};

    MlpLayerGPU actor[4], critic[4];
    HsParamBatch actor_pb{}, critic_pb{};
    float *d_std_param = nullptr, *d_dstd = nullptr, *d_mstd = nullptr, *d_vstd = nullptr;
    NormGPU actor_norm, critic_norm;

    float *a_xnorm = nullptr, *a_h0 = nullptr, *a_h1 = nullptr, *a_h2 = nullptr, *a_out = nullptr, *a_out_pad = nullptr;
    float *a_dout = nullptr, *a_dh2 = nullptr, *a_dh1 = nullptr, *a_dh0 = nullptr, *a_dstd_rows = nullptr;
    float *c_xnorm = nullptr, *c_h0 = nullptr, *c_h1 = nullptr, *c_h2 = nullptr, *c_out = nullptr;
    float *c_dout = nullptr, *c_dh2 = nullptr, *c_dh1 = nullptr, *c_dh0 = nullptr;
    uint16_t *a_xnorm_tc = nullptr, *a_h0_tc = nullptr, *a_h1_tc = nullptr, *a_h2_tc = nullptr;
    uint16_t *c_xnorm_tc = nullptr, *c_h0_tc = nullptr, *c_h1_tc = nullptr, *c_h2_tc = nullptr;
    float *d_surr_b = nullptr, *d_ent_b = nullptr, *d_kl_b = nullptr, *d_vloss_b = nullptr;
    float *d_mean4 = nullptr, *d_mean4_acc = nullptr, *d_lr = nullptr;
    uint64_t *d_ppo_state = nullptr;
    float *d_onorm_scratch = nullptr;
    uint32_t onorm_split_cap = 0u;
    float *d_actor_gnorm_sq = nullptr, *d_critic_gnorm_sq = nullptr;

    float *mb_act = nullptr, *mb_old_logp = nullptr;
    float *mb_old_mean = nullptr, *mb_old_std = nullptr, *mb_old_val = nullptr;
    float *mb_adv = nullptr, *mb_ret = nullptr;
    int32_t *d_perm = nullptr;

    float *r_cobs = nullptr, *r_act = nullptr, *r_logp = nullptr;
    uint16_t *r_cobs_tc = nullptr;
    float *r_mean = nullptr, *r_std = nullptr, *r_val = nullptr, *r_rew = nullptr;
    float *r_done = nullptr, *r_adv = nullptr, *r_ret = nullptr, *r_last_val = nullptr;
    float *cur_cobs = nullptr, *d_noise = nullptr;

    float *h_mean4 = nullptr, *h_lr = nullptr;

    bool use_graph = false;
    bool graph_failed = false;
    bool ppo_graph_failed = false;
    void* rollout_graph_exec = nullptr;
    void* ppo_graph_exec = nullptr;
    uint32_t pg_TN = 0u, pg_micro_mb = 0u;
    int32_t pg_epochs = -1, pg_num_mb = -1, pg_clip_val = -1, pg_adapt_kl = -1, pg_fp8_mode = -1, pg_act_mode = -1;
    bool pg_obs_eq = false, pg_use_onorm = false;
    float pg_clip = 0.0f, pg_vcoef = 0.0f, pg_ecoef = 0.0f, pg_mgn = 0.0f, pg_dkl = 0.0f;
    float pg_b1 = 0.0f, pg_b2 = 0.0f, pg_aeps = 0.0f, pg_wd = 0.0f;

    std::vector<void*> dev_allocs;
    std::vector<void*> pin_allocs;
};


template <typename T>
bool alloc_dev(HyperSimTrainerCtx* ctx, T*& ptr, size_t cnt, bool zero = true) {
    if (cnt == 0) { ptr = nullptr; return true; }
    void* p = nullptr;
    size_t nb = cnt * sizeof(T);
    if (!ctx->gpu->malloc_dev(p, nb)) return false;
    if (zero) ctx->gpu->memset_async(p, 0, nb, ctx->stream);
    ptr = static_cast<T*>(p);
    ctx->dev_allocs.push_back(p);
    ctx->total_alloc_bytes += nb;
    return true;
}

template <typename T>
bool alloc_pin(HyperSimTrainerCtx* ctx, T*& ptr, size_t cnt) {
    void* p = nullptr;
    if (!ctx->gpu->malloc_pinned(p, cnt * sizeof(T))) return false;
    std::memset(p, 0, cnt * sizeof(T));
    ptr = static_cast<T*>(p);
    ctx->pin_allocs.push_back(p);
    return true;
}

template <typename T>
bool upload_const(HyperSimTrainerCtx* ctx, const T*& dst, const T* src, size_t cnt) {
    if (cnt == 0 || !src) { dst = nullptr; return true; }
    void* p = nullptr;
    if (!ctx->gpu->malloc_dev(p, cnt * sizeof(T))) return false;
    if (!ctx->gpu->memcpy_h2d(p, src, cnt * sizeof(T))) { ctx->gpu->free_dev(p); return false; }
    dst = static_cast<const T*>(p);
    ctx->dev_allocs.push_back(p);
    ctx->total_alloc_bytes += cnt * sizeof(T);
    return true;
}

bool alloc_layer(HyperSimTrainerCtx* ctx, MlpLayerGPU& L, uint32_t in_d, uint32_t out_d) {
    L.in_dim = in_d; L.out_dim = out_d;
    L.in_pad = align16(in_d);
    L.out_pad = (out_d == 1u) ? 1u : align16(out_d);
    size_t nw = static_cast<size_t>(out_d) * in_d;
    size_t nw_alloc = (out_d == 1u) ? static_cast<size_t>(L.in_pad) : nw;
    size_t nb_alloc = static_cast<size_t>(L.out_pad);
    bool ok = alloc_dev(ctx, L.W, nw_alloc) && alloc_dev(ctx, L.b, nb_alloc) &&
              alloc_dev(ctx, L.dW, nw_alloc) && alloc_dev(ctx, L.db, nb_alloc) &&
              alloc_dev(ctx, L.mW, nw) && alloc_dev(ctx, L.vW, nw) &&
              alloc_dev(ctx, L.mb, out_d) && alloc_dev(ctx, L.vb, out_d);
    if (ok && ctx->use_tc) {
        ok = alloc_dev(ctx, L.W_tc, static_cast<size_t>(L.out_pad) * L.in_pad, false) &&
             alloc_dev(ctx, L.b_tc, static_cast<size_t>(L.out_pad), true);
    }
    return ok;
}

inline uint32_t ctx_wave_size(const HyperSimTrainerCtx* c) {
    return (c->dev_prof.wave_size == 64) ? 64u : 32u;
}

inline uint32_t ctx_phys_blk(const HyperSimTrainerCtx* c) {
    char pb_buf[16] = {};
    const char* pb_env = hs_get_env("HYPERSIM_PHYS_BLK", pb_buf, sizeof(pb_buf));
    if (pb_env) {
        int v = std::atoi(pb_env);
        if (v == 32 || v == 64 || v == 128) return static_cast<uint32_t>(v);
    }
    return (c->dev_prof.phys_block_size > 0u) ? c->dev_prof.phys_block_size : 64u;
}

inline uint32_t ctx_env_blk(const HyperSimTrainerCtx* c) {
    return (c->dev_prof.env_block_size > 0u) ? c->dev_prof.env_block_size : 64u;
}

inline uint32_t ctx_target_split_blks(const HyperSimTrainerCtx* c) {
    return (c->dev_prof.target_split_blocks > 0u) ? c->dev_prof.target_split_blocks : 256u;
}

inline int l1d(HyperSimTrainerCtx* ctx, void* fn, uint32_t gx, uint32_t bx, void** args) {
    if (!fn || gx == 0u || bx == 0u || !ctx->gpu->launch(fn, gx, 1, 1, bx, 1, 1, 0, ctx->stream, args)) {
        std::fprintf(stderr, "[Chrono ERROR] l1d launch failed (fn=%p, gx=%u, bx=%u)\n", fn, gx, bx);
        return -1;
    }
    return 0;
}
inline int l2d(HyperSimTrainerCtx* ctx, void* fn, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t by, void** args) {
    if (!fn || gx == 0u || gy == 0u || bx == 0u || by == 0u || !ctx->gpu->launch(fn, gx, gy, 1, bx, by, 1, 0, ctx->stream, args)) {
        std::fprintf(stderr, "[Chrono ERROR] l2d launch failed (fn=%p, gx=%u, gy=%u, bx=%u, by=%u)\n", fn, gx, gy, bx, by);
        return -1;
    }
    return 0;
}
inline int l3d(HyperSimTrainerCtx* ctx, void* fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, void** args) {
    if (!fn || gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || !ctx->gpu->launch(fn, gx, gy, gz, bx, by, 1, 0, ctx->stream, args)) {
        std::fprintf(stderr, "[Chrono ERROR] l3d launch failed (fn=%p, gx=%u, gy=%u, gz=%u, bx=%u, by=%u)\n", fn, gx, gy, gz, bx, by);
        return -1;
    }
    return 0;
}

inline int cast_to_tc(HyperSimTrainerCtx* c, const float* src, uint16_t* dst, uint32_t n, float scale) {
    if (c->use_bf16) {
        void* a[] = {&src, &dst, &n};
        return l1d(c, c->k_cast_bf16, (n + 255u) / 256u, 256u, a);
    }
    void* a[] = {&src, &dst, &n, &scale};
    return l1d(c, c->k_cast_f16, (n + 255u) / 256u, 256u, a);
}

inline int cast_to_tc_2d_pad(HyperSimTrainerCtx* c, const float* src, uint16_t* dst,
                             uint32_t src_r, uint32_t src_c, uint32_t dst_r, uint32_t dst_c, float scale) {
    if (src_r == dst_r && src_c == dst_c) {
        return cast_to_tc(c, src, dst, src_r * src_c, scale);
    }
    int32_t bf32 = c->use_bf16 ? 1 : 0;
    void* a[] = {&src, &dst, &src_r, &src_c, &dst_r, &dst_c, &bf32, &scale};
    return l2d(c, c->k_cast_tc_2d, (dst_c + 15u) / 16u, (dst_r + 15u) / 16u, 16u, 16u, a);
}

int ensure_weights_tc(HyperSimTrainerCtx* c) {
    if (!c->use_tc || !c->w_tc_dirty) return 0;
    for (int l = 0; l < 4; ++l) {
        const auto& la = c->actor[l];
        const auto& lc = c->critic[l];
        if (la.out_dim > 1u && la.W_tc != nullptr) {
            if (cast_to_tc_2d_pad(c, la.W, la.W_tc, la.out_dim, la.in_dim, la.out_pad, la.in_pad, 1.0f) != 0) return -1;
            if (c->ppo_act_mode == 2 && la.b_tc != nullptr) {
                if (cast_to_tc(c, la.b, la.b_tc, la.out_pad, 1.0f) != 0) return -1;
            }
        }
        if (lc.out_dim > 1u && lc.W_tc != nullptr) {
            if (cast_to_tc_2d_pad(c, lc.W, lc.W_tc, lc.out_dim, lc.in_dim, lc.out_pad, lc.in_pad, 1.0f) != 0) return -1;
            if (c->ppo_act_mode == 2 && lc.b_tc != nullptr) {
                if (cast_to_tc(c, lc.b, lc.b_tc, lc.out_pad, 1.0f) != 0) return -1;
            }
        }
    }
    c->w_tc_dirty = false;
    return 0;
}

int init_fp8_resources(HyperSimTrainerCtx* c, size_t TN, size_t max_dim_p) {
    c->has_fp8_tc = false;
    if (!c->gpu->has_fp8_tc() || !c->use_blas || !c->use_bf16) return 0;
    auto gopt = [&](void*& fn, const char* nm) { return c->gpu->get_function(c->mod, nm, fn); };
    bool okk =
        gopt(c->k_fp8_reduce_amax,   "fp8_reduce_amax_f32") &&
        gopt(c->k_fp8_quant_w_both,  "fp8_quant_w_both_f32") &&
        gopt(c->k_fp8_update_scales, "fp8_update_scales_f32") &&
        gopt(c->k_fp8_prenorm_cobs,  "fp8_prenorm_cobs_e4m3_f32") &&
        gopt(c->k_fp8_gather_u8_dual,"fp8_gather_u8_dual_f32") &&
        gopt(c->k_fp8_bias_act_e4m3, "fp8_bias_act_bf16_to_e4m3_f32") &&
        gopt(c->k_fp8_elu_bwd_e5m2,  "fp8_elu_bwd_bf16_to_e5m2_f32") &&
        gopt(c->k_fp8_transpose_u8,  "fp8_transpose_u8_smem_f32") &&
        gopt(c->k_fp8_gemv_n1,       "fp8_gemv_nt_bias_n1_f32") &&
        gopt(c->k_fp8_bwd_n1_fused,  "fp8_bwd_n1_fused_f32");
    if (!okk) return 0;
    if (c->act_dim <= 1u || ((c->obs_pad | c->critic_pad | c->h0_pad | c->h1_pad | c->h2_pad | c->act_pad) & 15u) != 0u) {
        return 0;
    }
    uint32_t fmb = c->max_mb;
    size_t vram_lim = (c->dev_prof.total_vram_bytes > 0) ? (c->dev_prof.total_vram_bytes * 78ULL / 100ULL) : 0ULL;
    size_t per_row_b = static_cast<size_t>(c->obs_pad + 2u * c->critic_pad + 2u * (c->h0_pad + c->h1_pad + c->h2_pad) + 4u * max_dim_p);
    size_t cobs_b = TN * static_cast<size_t>(c->critic_pad);
    while (vram_lim > 0ULL && fmb > 16384u && (c->total_alloc_bytes + static_cast<size_t>(fmb) * per_row_b + cobs_b) > vram_lim) {
        fmb = (fmb >> 1) & ~15u;
    }
    if (vram_lim > 0ULL && (c->total_alloc_bytes + static_cast<size_t>(fmb) * per_row_b + cobs_b) > vram_lim) return 0;

    bool ok = alloc_dev(c, c->d_fp8_slots, 14u * 16u, true) &&
              alloc_dev(c, c->r_cobs_fp8, TN * static_cast<size_t>(c->critic_pad), true) &&
              alloc_dev(c, c->a_xnorm_fp8, static_cast<size_t>(fmb) * c->obs_pad, true) &&
              alloc_dev(c, c->c_xnorm_fp8, static_cast<size_t>(fmb) * c->critic_pad, true) &&
              alloc_dev(c, c->a_h0_fp8, static_cast<size_t>(fmb) * c->h0_pad, true) &&
              alloc_dev(c, c->a_h1_fp8, static_cast<size_t>(fmb) * c->h1_pad, true) &&
              alloc_dev(c, c->a_h2_fp8, static_cast<size_t>(fmb) * c->h2_pad, true) &&
              alloc_dev(c, c->a_h0_fp8_t, static_cast<size_t>(fmb) * c->h0_pad, true) &&
              alloc_dev(c, c->a_h1_fp8_t, static_cast<size_t>(fmb) * c->h1_pad, true) &&
              alloc_dev(c, c->a_h2_fp8_t, static_cast<size_t>(fmb) * c->h2_pad, true) &&
              alloc_dev(c, c->d_fp8_obs_t, static_cast<size_t>(fmb) * c->critic_pad, true) &&
              alloc_dev(c, c->d_fp8_a, static_cast<size_t>(fmb) * max_dim_p, true) &&
              alloc_dev(c, c->d_fp8_b, static_cast<size_t>(fmb) * max_dim_p, true) &&
              alloc_dev(c, c->d_fp8_t_a, static_cast<size_t>(fmb) * max_dim_p, true) &&
              alloc_dev(c, c->d_fp8_t_b, static_cast<size_t>(fmb) * max_dim_p, true);
    for (int l = 0; ok && l < 4; ++l) {
        auto alloc_w = [&](MlpLayerGPU& L) {
            if (L.out_dim <= 1u) return true;
            size_t sz = static_cast<size_t>(L.out_pad) * L.in_pad;
            return alloc_dev(c, L.W_fp8, sz, false) &&
                   alloc_dev(c, L.W_T_fp8, sz, false) &&
                   alloc_dev(c, L.w_fp8_scale3, 4u, true);
        };
        ok = alloc_w(c->actor[l]) && alloc_w(c->critic[l]);
    }
    if (!ok) return 0;
    c->fp8_mb_cap = fmb;
    uint32_t init_n = 14u | 0x80000000u;
    void* ia[] = {&c->d_fp8_slots, &init_n};
    if (l1d(c, c->k_fp8_update_scales, 1u, 32u, ia) != 0) return 0;
    c->has_fp8_tc = true;
    c->w_fp8_dirty = true;
    return 0;
}

int ensure_weights_fp8(HyperSimTrainerCtx* c) {
    if (!c->has_fp8_tc || !c->w_fp8_dirty) return 0;
    const float target_e4m3 = 448.0f;
    // Phase 1: Zero scale3[0] + launch multi-block float4 amax across ALL SMs (eliminates 16ms 1-SM stall!)
    auto amax_one = [&](MlpLayerGPU& L) -> int {
        if (L.out_dim <= 1u || !L.W_fp8 || !L.W_T_fp8 || !L.w_fp8_scale3) return 0;
        uint32_t nw = L.out_dim * L.in_dim;
        uint32_t gx = (nw + 2047u) / 2048u;
        if (gx < 1u) gx = 1u;
        if (gx > 64u) gx = 64u;
        if (gx > 1u) {
            c->gpu->memset_async(L.w_fp8_scale3, 0, sizeof(float), c->stream);
        }
        float target_v = target_e4m3;
        void* aa[] = {&L.W, &L.w_fp8_scale3, &nw, &target_v};
        return l1d(c, c->k_fp8_reduce_amax, gx, 256u, aa);
    };
    // Phase 2: Coalesced 32x32 SMEM tile quantization + transpose + race-free scale3[1..2] finalize
    auto quant_one = [&](MlpLayerGPU& L) -> int {
        if (L.out_dim <= 1u || !L.W_fp8 || !L.W_T_fp8 || !L.w_fp8_scale3) return 0;
        void* qa[] = {&L.W, &L.W_fp8, &L.W_T_fp8, &L.w_fp8_scale3, &L.out_dim, &L.in_dim, &L.out_pad, &L.in_pad};
        return l2d(c, c->k_fp8_quant_w_both, (L.in_pad + 31u) / 32u, (L.out_pad + 31u) / 32u, 32u, 8u, qa);
    };
    for (int l = 0; l < 4; ++l) {
        if (amax_one(c->actor[l]) != 0) return -1;
        if (amax_one(c->critic[l]) != 0) return -1;
    }
    for (int l = 0; l < 4; ++l) {
        if (quant_one(c->actor[l]) != 0) return -1;
        if (quant_one(c->critic[l]) != 0) return -1;
    }
    c->w_fp8_dirty = false;
    return 0;
}

inline void pick_2d_block(uint32_t n_thr, uint32_t M, uint32_t max_gy_blks,
                          uint32_t& gx, uint32_t& gy, uint32_t& bx, uint32_t& by) {
    if (n_thr == 0u) n_thr = 1u;
    bx = (n_thr < 256u) ? (((n_thr + 31u) / 32u) * 32u) : 256u;
    if (bx < 32u) bx = 32u;
    if (bx > 256u) bx = 256u;
    by = 256u / bx;
    if (by < 1u) by = 1u;
    gx = (n_thr + bx - 1u) / bx;
    uint32_t rows_blks = (M + by - 1u) / by;
    gy = (rows_blks < max_gy_blks) ? rows_blks : max_gy_blks;
    if (gy == 0u) gy = 1u;
}

int run_sgemm_nt_layer(HyperSimTrainerCtx* c, const float* X_f32, const uint16_t* X_tc, const MlpLayerGPU& L,
                       float* Y_f32, uint16_t* Y_tc, uint32_t M, int act,
                       uint32_t ldX_override = 0u, bool allow_padded_out = false) {
    uint32_t N = L.out_dim, K = L.in_dim;
    uint32_t N_pad = L.out_pad, K_pad = L.in_pad;
    uint32_t ldX = (ldX_override >= K_pad) ? ldX_override : K_pad;
    float* Lb = L.b;
    float* LW = L.W;
    // Fast coalesced wave-per-row GEMV for N=1 Critic/1D-Actor output (Wave32 & Wave64 safe!)
    if (N == 1u && act == 0) {
        int32_t use_tc = (c->use_tc && X_tc != nullptr) ? 1 : 0;
        int32_t bf32   = c->use_bf16 ? 1 : 0;
        uint32_t K_eff = use_tc ? K_pad : K;
        uint32_t warps_per_blk = 256u / ctx_wave_size(c);
        uint32_t gx = (M + warps_per_blk - 1u) / warps_per_blk;
        if (gx > 32768u) gx = 32768u;
        void* ga[] = {&X_f32, &X_tc, &LW, &Lb, &Y_f32, &M, &K_eff, &use_tc, &bf32};
        return l1d(c, c->k_gemv_n1, gx, 256u, ga);
    }
    if (c->use_blas && X_tc != nullptr && L.W_tc != nullptr) {
        const int dt = c->use_bf16 ? 2 : 1;
        const bool need_unpad = (Y_tc == nullptr && N_pad != N);
        if (act == 0 && Y_tc == nullptr && c->gpu->has_blas_lt()) {
            float* lt_dst = (need_unpad && allow_padded_out) ? c->a_out_pad : ((!need_unpad) ? Y_f32 : nullptr);
            if (lt_dst != nullptr &&
                c->gpu->blas_gemm_lt(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                                     1.0f, L.W_tc, dt, static_cast<int>(K_pad),
                                     X_tc, dt, static_cast<int>(ldX),
                                     0.0f, lt_dst, 0, static_cast<int>(N_pad), Lb, 1 /*BIAS*/, 0)) {
                return 0;
            }
        }
        // Optional cuBLASLt fused RELU_BIAS epilogue (bias dtype MUST match Y_tc dtype: L.b_tc!)
        if (act == 2 && Y_tc != nullptr && L.b_tc != nullptr && !need_unpad && c->gpu->has_blas_lt()) {
            if (c->gpu->blas_gemm_lt(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                                     1.0f, L.W_tc, dt, static_cast<int>(K_pad),
                                     X_tc, dt, static_cast<int>(ldX),
                                     0.0f, Y_tc, dt, static_cast<int>(N_pad), L.b_tc, 4 /*RELU_BIAS*/, 0)) {
                return 0;
            }
        }
        // Direct 2-byte FP16/BF16 hidden output (2 B/elem instead of 4 B FP32 round-trip -> -40% forward DRAM traffic!)
        if (Y_tc != nullptr && !need_unpad &&
            c->gpu->blas_gemm_ex(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                                 1.0f, L.W_tc, dt, static_cast<int>(K_pad),
                                 X_tc, dt, static_cast<int>(ldX),
                                 0.0f, Y_tc, dt, static_cast<int>(N_pad), 0)) {
            int32_t act32 = static_cast<int32_t>(act);
            int32_t bf32  = c->use_bf16 ? 1 : 0;
            int32_t wf32  = 0;
            float* y_null = nullptr;
            uint32_t n_thr = (N_pad >= 256u && (N_pad & 7u) == 0u) ? (N_pad >> 3)
                           : ((N_pad >= 128u && (N_pad & 3u) == 0u) ? (N_pad >> 2)
                           : (((N_pad & 1u) == 0u) ? (N_pad >> 1) : N_pad));
            uint32_t gx, gy, bx, by;
            pick_2d_block(n_thr, M, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
            void* ba[] = {&y_null, &Y_tc, &Lb, &M, &N_pad, &act32, &bf32, &wf32};
            return l2d(c, c->k_add_bias_act_tc, gx, gy, bx, by, ba);
        }
        float* blas_dst = need_unpad ? c->a_out_pad : Y_f32;
        if (blas_dst != nullptr &&
            c->gpu->blas_gemm_ex(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                                 1.0f, L.W_tc, dt, static_cast<int>(K_pad),
                                 X_tc, dt, static_cast<int>(ldX),
                                 0.0f, blas_dst, 0, static_cast<int>(N_pad), 0)) {
            int32_t act32 = static_cast<int32_t>(act);
            uint32_t max_gy = ctx_target_split_blks(c) * 2u;
            uint32_t gy = (M < max_gy) ? M : max_gy;
            if (gy == 0u) gy = 1u;
            if (need_unpad) {
                if (allow_padded_out && act == 0) {
                    int32_t bf32 = 0, wf32 = 1;
                    uint16_t* ytc_null = nullptr;
                    uint32_t n_thr = ((N_pad & 1u) == 0u) ? (N_pad >> 1) : N_pad;
                    uint32_t gx, gy2, bx, by;
                    pick_2d_block(n_thr, M, max_gy, gx, gy2, bx, by);
                    void* ba[] = {&blas_dst, &ytc_null, &Lb, &M, &N_pad, &act32, &bf32, &wf32};
                    return l2d(c, c->k_add_bias_act_tc, gx, gy2, bx, by, ba);
                }
                uint32_t bx_u = (N < 256u) ? (((N + 31u) / 32u) * 32u) : 256u;
                if (bx_u < 32u) bx_u = 32u;
                void* ua[] = {&blas_dst, &Lb, &Y_f32, &M, &N, &N_pad, &act32};
                return l2d(c, c->k_add_bias_unpad, (N + bx_u - 1u) / bx_u, gy, bx_u, 1u, ua);
            }
            int32_t bf32  = c->use_bf16 ? 1 : 0;
            int32_t wf32  = (Y_tc == nullptr) ? 1 : 0;
            uint32_t n_thr = ((N_pad & 1u) == 0u) ? (N_pad >> 1) : N_pad;
            uint32_t gx, gy2, bx, by;
            pick_2d_block(n_thr, M, max_gy, gx, gy2, bx, by);
            void* ba[] = {&Y_f32, &Y_tc, &Lb, &M, &N_pad, &act32, &bf32, &wf32};
            return l2d(c, c->k_add_bias_act_tc, gx, gy2, bx, by, ba);
        }
    }
    // Native FP16/BF16 Double-Buffered GEMM with 16-aligned K_pad (100% uint4 loads on ALL layers!)
    if (c->use_tc && X_tc != nullptr && L.W_tc != nullptr && c->k_hgemm_nt != nullptr) {
        int32_t act32 = static_cast<int32_t>(act);
        int32_t bf32  = c->use_bf16 ? 1 : 0;
        const uint16_t* LW_tc = L.W_tc;
        uint32_t N_eff = (Y_tc != nullptr) ? N_pad : N;
        uint32_t K_eff = K_pad;
        void* ha[] = {&X_tc, &LW_tc, &Lb, &Y_f32, &Y_tc, &M, &N_eff, &K_eff, &act32, &bf32};
        return l2d(c, c->k_hgemm_nt, (N_eff + 63u) / 64u, (M + 127u) / 128u, 16u, 16u, ha);
    }
    void* a[] = {&X_f32, &LW, &Lb, &Y_f32, &M, &N, &K, &act};
    return l2d(c, c->k_sgemm_nt, (N + 63u) / 64u, (M + 127u) / 128u, 16u, 16u, a);
}

int run_sgemm_nn_dx(HyperSimTrainerCtx* c, const float* dY, const float* W, const float* Yp, float* dX, uint32_t M, uint32_t K, uint32_t N, int act) {
    void* a[] = {&dY, &W, &Yp, &dX, &M, &K, &N, &act};
    return l2d(c, c->k_sgemm_nn_dx, (K + 63u) / 64u, (M + 127u) / 128u, 16u, 16u, a);
}

int run_sgemm_tn_dw(HyperSimTrainerCtx* c, const float* dY, const float* X, float* dW, uint32_t N, uint32_t K, uint32_t M, bool accum_grad = false) {
    uint32_t gx = (K + 63u) / 64u, gy = (N + 63u) / 64u;
    uint32_t base_blks = gx * gy;
    // hgemm_tn_dw uses 128-thread blocks (2x blocks/CU vs 256-thread kernels) -> 2x split target saturates cleanly
    uint32_t target = ctx_target_split_blks(c) * 2u;
    if (target > 1024u) target = 1024u;
    uint32_t split_k = (base_blks < target) ? ((target + base_blks - 1u) / base_blks) : 1u;
    uint32_t max_sk = (M >= 64u) ? (M / 64u) : 1u;
    if (max_sk > 32u) max_sk = 32u;
    if (split_k > max_sk) split_k = max_sk;
    size_t nk = static_cast<size_t>(N) * K;
    uint32_t max_buf_sk = (nk > 0 && c->dw_scratch_cap >= nk) ? static_cast<uint32_t>(c->dw_scratch_cap / nk) : 1u;
    if (split_k > max_buf_sk) split_k = max_buf_sk;
    if (split_k < 1u) split_k = 1u;
    float* out_p = (split_k > 1u || accum_grad) ? c->d_dw_scratch : dW;
    void* a[] = {&dY, &X, &out_p, &N, &K, &M};
    if (l3d(c, c->k_sgemm_tn_dw, gx, gy, split_k, 16u, 16u, a) != 0) return -1;
    if (split_k > 1u || accum_grad) {
        uint32_t nku = static_cast<uint32_t>(nk);
        uint32_t sk_f = split_k | (accum_grad ? 0x80000000u : 0u);
        void* ra[] = {&c->d_dw_scratch, &dW, &sk_f, &nku};
        return l1d(c, c->k_reduce_splitk, (nku + 255u) / 256u, 256u, ra);
    }
    return 0;
}

int run_hgemm_tn_dw_pad(HyperSimTrainerCtx* c, const uint16_t* dY_tc, const uint16_t* X_tc, float* dW,
                        uint32_t N_real, uint32_t K_real, uint32_t N_pad, uint32_t K_pad, uint32_t M, bool accum_grad = false) {
    uint32_t gx = (K_pad + 63u) / 64u, gy = (N_pad + 63u) / 64u;
    uint32_t base_blks = gx * gy;
    // hgemm_tn_dw uses 128-thread blocks (2x blocks/CU vs 256-thread kernels) -> 2x split target saturates cleanly
    uint32_t target = ctx_target_split_blks(c) * 2u;
    if (target > 1024u) target = 1024u;
    uint32_t split_k = (base_blks < target) ? ((target + base_blks - 1u) / base_blks) : 1u;
    uint32_t max_sk = (M >= 64u) ? (M / 64u) : 1u;
    if (max_sk > 32u) max_sk = 32u;
    if (split_k > max_sk) split_k = max_sk;
    size_t nk_pad = static_cast<size_t>(N_pad) * K_pad;
    uint32_t max_buf_sk = (nk_pad > 0 && c->dw_scratch_cap >= nk_pad) ? static_cast<uint32_t>(c->dw_scratch_cap / nk_pad) : 1u;
    if (split_k > max_buf_sk) split_k = max_buf_sk;
    if (split_k < 1u) split_k = 1u;
    const bool padded = (N_pad != N_real || K_pad != K_real);
    float* out_p = (split_k > 1u || padded || accum_grad) ? c->d_dw_scratch : dW;
    int32_t bf32 = c->use_bf16 ? 1 : 0;
    void* a[] = {&dY_tc, &X_tc, &out_p, &N_pad, &K_pad, &M, &bf32};
    if (l3d(c, c->k_hgemm_tn_dw, gx, gy, split_k, 16u, 8u, a) != 0) return -1;
    uint32_t nk_pad_u = static_cast<uint32_t>(nk_pad);
    uint32_t sk_f = split_k | (accum_grad ? 0x80000000u : 0u);
    if (padded) {
        void* ra[] = {&c->d_dw_scratch, &dW, &sk_f, &N_real, &K_real, &K_pad, &nk_pad_u};
        return l2d(c, c->k_reduce_splitk_unpad, (K_real + 15u) / 16u, (N_real + 15u) / 16u, 16u, 16u, ra);
    }
    if (split_k > 1u || accum_grad) {
        void* ra[] = {&c->d_dw_scratch, &dW, &sk_f, &nk_pad_u};
        return l1d(c, c->k_reduce_splitk, (nk_pad_u + 255u) / 256u, 256u, ra);
    }
    return 0;
}

int run_col_sum(HyperSimTrainerCtx* c, const float* A, float* out, uint32_t M, uint32_t N, bool accum_grad = false) {
    uint32_t gx = (N + 31u) / 32u;
    uint32_t target = ctx_target_split_blks(c);
    uint32_t split_m = (gx < target) ? ((target + gx - 1u) / gx) : 1u;
    uint32_t max_sm = (M >= 128u) ? (M / 64u) : 1u;
    if (max_sm > 128u) max_sm = 128u;
    if (split_m > max_sm) split_m = max_sm;
    uint32_t max_buf = (N > 0u && c->dw_scratch_cap >= N) ? static_cast<uint32_t>(c->dw_scratch_cap / N) : 1u;
    if (split_m > max_buf) split_m = max_buf;
    if (split_m < 1u) split_m = 1u;
    float* dst = (split_m > 1u || accum_grad) ? c->d_dw_scratch : out;
    void* a[] = {&A, &dst, &M, &N};
    if (l2d(c, c->k_col_sum, gx, split_m, 32u, 8u, a) != 0) return -1;
    if (split_m > 1u || accum_grad) {
        uint32_t sm_f = split_m | (accum_grad ? 0x80000000u : 0u);
        void* ra[] = {&c->d_dw_scratch, &out, &sm_f, &N};
        return l1d(c, c->k_reduce_splitk, (N + 255u) / 256u, 256u, ra);
    }
    return 0;
}

int run_col_sum_tc(HyperSimTrainerCtx* c, const uint16_t* X_tc, float* out, uint32_t M, uint32_t N, int32_t use_bf16, float inv_scale, bool accum_grad = false) {
    uint32_t gx = (N + 31u) / 32u;
    uint32_t target = ctx_target_split_blks(c);
    uint32_t split_m = (gx < target) ? ((target + gx - 1u) / gx) : 1u;
    uint32_t max_sm = (M >= 128u) ? (M / 64u) : 1u;
    if (max_sm > 128u) max_sm = 128u;
    if (split_m > max_sm) split_m = max_sm;
    uint32_t max_buf = (N > 0u && c->dw_scratch_cap >= N) ? static_cast<uint32_t>(c->dw_scratch_cap / N) : 1u;
    if (split_m > max_buf) split_m = max_buf;
    if (split_m < 1u) split_m = 1u;
    float* dst = (split_m > 1u || accum_grad) ? c->d_dw_scratch : out;
    void* a[] = {&X_tc, &dst, &M, &N, &use_bf16, &inv_scale};
    if (l2d(c, c->k_col_sum_tc, gx, split_m, 32u, 8u, a) != 0) return -1;
    if (split_m > 1u || accum_grad) {
        uint32_t sm_f = split_m | (accum_grad ? 0x80000000u : 0u);
        void* ra[] = {&c->d_dw_scratch, &out, &sm_f, &N};
        return l1d(c, c->k_reduce_splitk, (N + 255u) / 256u, 256u, ra);
    }
    return 0;
}

// Zero-aliasing Ping-Pong 16-Aligned TC Backward Layer with Fused db Reduction & Micro-Batch Accumulation
int run_bwd_layer(HyperSimTrainerCtx* c, const float* dY_f32, const float* X_f32, const uint16_t* X_tc,
                  MlpLayerGPU& L, float* dX_f32, uint32_t M, bool compute_dx, int act_dx,
                  bool db_precomputed, float* prev_db_out, bool& next_db_precomputed,
                  bool& dy_is_tc, uint16_t*& cur_dy_tc, uint16_t*& alt_dy_tc,
                  uint32_t ldX_override = 0u, bool accum_grad = false) {
    uint32_t N = L.out_dim, K = L.in_dim;
    uint32_t N_pad = L.out_pad, K_pad = L.in_pad;
    uint32_t ldX = (ldX_override >= K_pad) ? ldX_override : K_pad;
    const float gsc = c->use_bf16 ? 1.0f : 1024.0f;
    const float inv = c->use_bf16 ? 1.0f : (1.0f / 1024.0f);
    int32_t bf32 = c->use_bf16 ? 1 : 0;
    next_db_precomputed = false;

    if (N == 1u) {
        int32_t use_tc = (c->use_tc && X_tc != nullptr) ? 1 : 0;
        uint32_t K_eff = use_tc ? K_pad : K;
        // Single-pass Fused Critic L3 dW + dX_tc (ELU'/ReLU') + prev_db_out (-2.0 GB/iter, -40 launches!)
        if (use_tc && compute_dx && (act_dx == 1 || act_dx == 2) && c->k_bwd_n1_fused_tc != nullptr &&
            cur_dy_tc != nullptr && static_cast<size_t>(M) * K_eff <= c->tc_b_cap &&
            K_eff >= 16u && (K_eff & 3u) == 0u) {
            if (!db_precomputed) {
                if (run_col_sum(c, dY_f32, L.db, M, 1u, accum_grad) != 0) return -1;
            }
            if (!accum_grad) {
                c->gpu->memset_async(L.dW, 0, static_cast<size_t>(K_eff) * sizeof(float), c->stream);
                if (prev_db_out != nullptr) {
                    c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_eff) * sizeof(float), c->stream);
                }
            }
            float gsc_v = (act_dx == 2) ? (-gsc) : gsc;
            int32_t bf_v = bf32;
            uint32_t gx, gy, bx, by;
            pick_2d_block(K_eff >> 2, M, ctx_target_split_blks(c), gx, gy, bx, by);
            void* fa[] = {&dY_f32, &L.W, &X_tc, &L.dW, &cur_dy_tc, &prev_db_out, &M, &K_eff, &bf_v, &gsc_v};
            if (l2d(c, c->k_bwd_n1_fused_tc, gx, gy, bx, by, fa) != 0) return -1;
            dy_is_tc = true;
            next_db_precomputed = (prev_db_out != nullptr);
            return 0;
        }
        uint32_t gx = (K_eff + 31u) / 32u;
        uint32_t target = ctx_target_split_blks(c);
        uint32_t split_m = (gx < target) ? ((target + gx - 1u) / gx) : 1u;
        uint32_t max_sm = (M >= 128u) ? (M / 64u) : 1u;
        if (max_sm > 128u) max_sm = 128u;
        if (split_m > max_sm) split_m = max_sm;
        uint32_t max_buf = (K_eff > 0u && c->dw_scratch_cap >= K_eff) ? static_cast<uint32_t>(c->dw_scratch_cap / K_eff) : 1u;
        if (split_m > max_buf) split_m = max_buf;
        if (split_m < 1u) split_m = 1u;
        float* dw_dst = (split_m > 1u || accum_grad) ? c->d_dw_scratch : L.dW;
        void* dwa[] = {&dY_f32, &X_f32, &X_tc, &dw_dst, &M, &K_eff, &use_tc, &bf32};
        if (l2d(c, c->k_bwd_n1_dw, gx, split_m, 32u, 8u, dwa) != 0) return -1;
        if (split_m > 1u || accum_grad) {
            uint32_t sm_f = split_m | (accum_grad ? 0x80000000u : 0u);
            void* ra[] = {&c->d_dw_scratch, &L.dW, &sm_f, &K_eff};
            if (l1d(c, c->k_reduce_splitk, (K_eff + 255u) / 256u, 256u, ra) != 0) return -1;
        }
        if (!db_precomputed) {
            if (run_col_sum(c, dY_f32, L.db, M, 1u, accum_grad) != 0) return -1;
        }
        dy_is_tc = false;
        if (compute_dx) {
            uint16_t* dx_tc_out = (c->use_tc && cur_dy_tc != nullptr && static_cast<size_t>(M) * K_eff <= c->tc_b_cap) ? cur_dy_tc : nullptr;
            float* dx_f32_dst = (dx_tc_out != nullptr) ? nullptr : dX_f32;
            if (prev_db_out != nullptr && !accum_grad) {
                c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_eff) * sizeof(float), c->stream);
            }
            float gsc_v = (act_dx == 2) ? (-gsc) : gsc;
            int32_t bf_v = bf32;
            uint32_t k_work = ((K_eff & 1u) == 0u) ? (K_eff >> 1) : K_eff;
            uint32_t bx = (k_work < 256u) ? (((k_work + 31u) / 32u) * 32u) : 256u;
            if (bx < 32u) bx = 32u;
            uint32_t max_gy = ctx_target_split_blks(c);
            uint32_t gy = (M < max_gy) ? M : max_gy;
            if (gy == 0u) gy = 1u;
            void* dxa[] = {&dY_f32, &L.W, &X_f32, &X_tc, &dx_f32_dst, &dx_tc_out, &prev_db_out, &M, &K_eff, &use_tc, &bf_v, &gsc_v};
            if (l2d(c, c->k_bwd_n1_dx_elu_tc, (k_work + bx - 1u) / bx, gy, bx, 1u, dxa) != 0) return -1;
            dy_is_tc = (dx_tc_out != nullptr);
            next_db_precomputed = (prev_db_out != nullptr);
        }
        return 0;
    }

    // 16-Aligned TC Backward (covers Vendor BLAS + Native FP16/BF16 RDNA2/3/4/Metal cleanly!)
    if (c->use_tc && X_tc != nullptr && L.W_tc != nullptr &&
        c->k_hgemm_tn_dw != nullptr && c->k_hgemm_nn_dx != nullptr && c->k_col_sum_tc != nullptr &&
        cur_dy_tc != nullptr && alt_dy_tc != nullptr && static_cast<size_t>(M) * N_pad <= c->tc_b_cap) {
        const bool incoming_dy_was_tc = dy_is_tc;
        if (!incoming_dy_was_tc) {
            if (cast_to_tc_2d_pad(c, dY_f32, cur_dy_tc, M, N, M, N_pad, gsc) != 0) return -1;
        }

        // Step A: dW & db (vendor BLAS with in-place beta=1.0f accumulation, else native HGEMM)
        bool dw_done = false;
        const int dt = c->use_bf16 ? 2 : 1;
        const bool padded = (N_pad != N || K_pad != K);
        if (c->use_blas) {
            float* dw_dst = padded ? c->d_dw_scratch : L.dW;
            const float beta_dw = (!padded && accum_grad) ? 1.0f : 0.0f;
            if (c->gpu->blas_gemm_ex(false, true, static_cast<int>(K_pad), static_cast<int>(N_pad), static_cast<int>(M),
                                     inv, X_tc, dt, static_cast<int>(ldX),
                                     cur_dy_tc, dt, static_cast<int>(N_pad),
                                     beta_dw, dw_dst, 0, static_cast<int>(K_pad), 0)) {
                if (padded) {
                    uint32_t sk1 = 1u | (accum_grad ? 0x80000000u : 0u), nk_pad_u = N_pad * K_pad;
                    void* ra[] = {&c->d_dw_scratch, &L.dW, &sk1, &N, &K, &K_pad, &nk_pad_u};
                    if (l2d(c, c->k_reduce_splitk_unpad, (K + 15u) / 16u, (N + 15u) / 16u, 16u, 16u, ra) != 0) return -1;
                }
                if (!db_precomputed) {
                    if (incoming_dy_was_tc) {
                        if (run_col_sum_tc(c, cur_dy_tc, L.db, M, N_pad, bf32, inv, accum_grad) != 0) return -1;
                    } else {
                        if (run_col_sum(c, dY_f32, L.db, M, N, accum_grad) != 0) return -1;
                    }
                }
                dw_done = true;
            }
        }
        if (!dw_done) {
            if (run_hgemm_tn_dw_pad(c, cur_dy_tc, X_tc, L.dW, N, K, N_pad, K_pad, M, accum_grad) != 0) return -1;
            if (!db_precomputed) {
                if (run_col_sum_tc(c, cur_dy_tc, L.db, M, N_pad, bf32, inv, accum_grad) != 0) return -1;
            }
        }

        // Step B: dX + fused prev_db_out (strictly decoupled from dW/db!)
        dy_is_tc = false;
        if (compute_dx) {
            bool dx_done = false;
            uint16_t* dx_tc_cand = (static_cast<size_t>(M) * K_pad <= c->tc_b_cap) ? alt_dy_tc : nullptr;
            // Direct 2-byte FP16/BF16 dX output -> full-occupancy 2D in-place ELU'/ReLU' + SMEM-reduced prev_db_out!
            // Keep FP16 dX 1024x-scaled (alpha_dx=1.0f) so gradients never underflow; elu_bwd_mul_tc divides prev_db by 1024.
            const float alpha_dx = (dt == 1) ? 1.0f : inv;
            if (c->use_blas && (act_dx == 1 || act_dx == 2) && dx_tc_cand != nullptr &&
                c->gpu->blas_gemm_ex(false, false, static_cast<int>(K_pad), static_cast<int>(M), static_cast<int>(N_pad),
                                     alpha_dx, L.W_tc, dt, static_cast<int>(K_pad),
                                     cur_dy_tc, dt, static_cast<int>(N_pad),
                                     0.0f, dx_tc_cand, dt, static_cast<int>(K_pad), 0)) {
                if (prev_db_out != nullptr && !accum_grad) {
                    c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_pad) * sizeof(float), c->stream);
                }
                int32_t bf_v = bf32;
                float gsc_next = (act_dx == 2) ? (-gsc) : gsc;
                float* dx_null = nullptr;
                uint32_t k_thr = (K_pad >= 256u && (K_pad & 7u) == 0u) ? (K_pad >> 3)
                               : ((K_pad >= 128u && (K_pad & 3u) == 0u) ? (K_pad >> 2)
                               : (((K_pad & 1u) == 0u) ? (K_pad >> 1) : K_pad));
                uint32_t gx, gy, bx, by;
                pick_2d_block(k_thr, M, ctx_target_split_blks(c), gx, gy, bx, by);
                void* ea[] = {&dx_null, &X_tc, &dx_tc_cand, &prev_db_out, &M, &K_pad, &bf_v, &gsc_next};
                if (l2d(c, c->k_elu_bwd_mul_tc, gx, gy, bx, by, ea) != 0) return -1;
                next_db_precomputed = (prev_db_out != nullptr);
                std::swap(cur_dy_tc, alt_dy_tc);
                dy_is_tc = true;
                dx_done = true;
            }
            if (!dx_done && c->use_blas && dX_f32 != nullptr &&
                c->gpu->blas_gemm_ex(false, false, static_cast<int>(K_pad), static_cast<int>(M), static_cast<int>(N_pad),
                                     inv, L.W_tc, dt, static_cast<int>(K_pad),
                                     cur_dy_tc, dt, static_cast<int>(N_pad),
                                     0.0f, dX_f32, 0, static_cast<int>(K_pad), 0)) {
                if (act_dx == 1 || act_dx == 2) {
                    uint16_t* dx_tc_out = dx_tc_cand;
                    if (prev_db_out != nullptr && !accum_grad) {
                        c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_pad) * sizeof(float), c->stream);
                    }
                    int32_t bf_v = bf32;
                    float gsc_next = (act_dx == 2) ? (-gsc) : gsc;
                    uint32_t k_thr = ((K_pad & 1u) == 0u) ? (K_pad >> 1) : K_pad;
                    uint32_t gx, gy, bx, by;
                    pick_2d_block(k_thr, M, ctx_target_split_blks(c), gx, gy, bx, by);
                    void* ea[] = {&dX_f32, &X_tc, &dx_tc_out, &prev_db_out, &M, &K_pad, &bf_v, &gsc_next};
                    if (l2d(c, c->k_elu_bwd_mul_tc, gx, gy, bx, by, ea) != 0) return -1;
                    next_db_precomputed = (prev_db_out != nullptr);
                    if (dx_tc_out != nullptr) {
                        std::swap(cur_dy_tc, alt_dy_tc);
                        dy_is_tc = true;
                    }
                }
                dx_done = true;
            }
            if (!dx_done) {
                uint16_t* dx_tc_out = (static_cast<size_t>(M) * K_pad <= c->tc_b_cap) ? alt_dy_tc : nullptr;
                float* dx_f32_dst = (dx_tc_out != nullptr) ? nullptr : dX_f32;
                if (prev_db_out != nullptr && !accum_grad) {
                    c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_pad) * sizeof(float), c->stream);
                }
                const uint16_t* LW_tc = L.W_tc;
                int32_t act32 = static_cast<int32_t>(act_dx);
                int32_t bf_v = bf32;
                void* dxa[] = {&cur_dy_tc, &LW_tc, &X_tc, &dx_f32_dst, &dx_tc_out, &prev_db_out, &M, &K_pad, &N_pad, &act32, &bf_v};
                if (l2d(c, c->k_hgemm_nn_dx, (K_pad + 63u) / 64u, (M + 127u) / 128u, 16u, 16u, dxa) != 0) return -1;
                next_db_precomputed = (prev_db_out != nullptr);
                if (dx_tc_out != nullptr) {
                    std::swap(cur_dy_tc, alt_dy_tc);
                    dy_is_tc = true;
                }
            }
        }
        return 0;
    }

    dy_is_tc = false;
    if (run_sgemm_tn_dw(c, dY_f32, X_f32, L.dW, N, K, M, accum_grad) != 0) return -1;
    if (!db_precomputed) {
        if (run_col_sum(c, dY_f32, L.db, M, N, accum_grad) != 0) return -1;
    }
    if (compute_dx) return run_sgemm_nn_dx(c, dY_f32, L.W, X_f32, dX_f32, M, K, N, act_dx);
    return 0;
}

inline bool can_strided_alias_ac(const HyperSimTrainerCtx* c) {
    if (!c->use_tc || !c->obs_norms_equal) return false;
    if (c->obs_dim == c->critic_dim) return true;
    return c->use_blas && c->obs_dim < c->critic_dim &&
           ((c->obs_pad & 15u) == 0u) && ((c->critic_pad & 15u) == 0u);
}

int run_obs_gather_or_norm(HyperSimTrainerCtx* c, const float* r_cobs_in, const int32_t* idx_or_null, uint32_t M,
                           bool run_actor, const uint16_t* prenorm_cobs_tc = nullptr) {
    uint32_t Da = c->obs_dim, Dc = c->critic_dim;
    uint32_t Da_pad = c->obs_pad, Dc_pad = c->critic_pad;
    float eps = 1e-2f;
    int32_t un = c->use_obs_norm ? 1 : 0;
    int32_t bf = c->use_bf16 ? 1 : 0;
    const bool alias_ac = can_strided_alias_ac(c);

    if (prenorm_cobs_tc != nullptr && c->use_tc && c->k_gather_u16_dual != nullptr && (Dc_pad & 7u) == 0u) {
        uint16_t* dst_a = (run_actor && !alias_ac) ? c->a_xnorm_tc : nullptr;
        uint32_t gx, gy, bx, by;
        pick_2d_block(Dc_pad >> 3, M, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
        void* ua[] = {&prenorm_cobs_tc, &idx_or_null, &c->c_xnorm_tc, &dst_a, &M, &Da, &Da_pad, &Dc_pad};
        return l2d(c, c->k_gather_u16_dual, gx, gy, bx, by, ua);
    }
    float*    a_f32 = (run_actor && !c->use_tc) ? c->a_xnorm : nullptr;
    uint16_t* a_tc  = (run_actor &&  c->use_tc && !alias_ac) ? c->a_xnorm_tc : nullptr;
    float*    c_f32 = !c->use_tc ? c->c_xnorm : nullptr;
    uint16_t* c_tc  =  c->use_tc ? c->c_xnorm_tc : nullptr;
    const float* a_mean_p = c->obs_norms_equal ? c->critic_norm.mean  : c->actor_norm.mean;
    const float* a_std_p  = c->obs_norms_equal ? c->critic_norm.std_v : c->actor_norm.std_v;
    uint32_t cols_work = (((Dc_pad & 1u) == 0u) && ((Da_pad & 1u) == 0u)) ? (Dc_pad >> 1) : Dc_pad;
    uint32_t max_gy_g = ctx_target_split_blks(c);
    uint32_t gy = (M < max_gy_g) ? M : max_gy_g;
    if (gy == 0u) gy = 1u;
    void* ga[] = {
        &r_cobs_in, &idx_or_null,
        &a_mean_p, &a_std_p,
        &c->critic_norm.mean, &c->critic_norm.std_v,
        &a_f32, &a_tc, &c_f32, &c_tc,
        &M, &Da, &Dc, &Da_pad, &Dc_pad, &eps, &un, &bf
    };
    return l2d(c, c->k_gather_norm_dual_tc, (cols_work + 255u) / 256u, gy, 256u, 1u, ga);
}

int run_actor_fwd_only(HyperSimTrainerCtx* c, uint32_t M, float* a_out_dst = nullptr, bool* out_a_padded = nullptr) {
    const bool alias_ac = can_strided_alias_ac(c);
    const uint32_t actor_ldx = alias_ac ? c->critic_pad : c->obs_pad;
    float* a_dst = a_out_dst ? a_out_dst : c->a_out;
    const bool allow_a_pad = (a_out_dst == nullptr && c->use_blas && c->a_out_pad != nullptr &&
                              c->act_dim > 1u && c->act_pad != c->act_dim);
    if (out_a_padded) *out_a_padded = allow_a_pad;
    const uint16_t* actor_x_tc = alias_ac ? c->c_xnorm_tc : c->a_xnorm_tc;
    const int act_m = c->ppo_act_mode;
    if (run_sgemm_nt_layer(c, c->a_xnorm, actor_x_tc, c->actor[0], c->a_h0,  c->a_h0_tc, M, act_m, actor_ldx) != 0) return -1;
    if (run_sgemm_nt_layer(c, c->a_h0,    c->a_h0_tc, c->actor[1], c->a_h1,  c->a_h1_tc, M, act_m) != 0) return -1;
    if (run_sgemm_nt_layer(c, c->a_h1,    c->a_h1_tc, c->actor[2], c->a_h2,  c->a_h2_tc, M, act_m) != 0) return -1;
    return run_sgemm_nt_layer(c, c->a_h2, c->a_h2_tc, c->actor[3], a_dst,    nullptr,    M, 0, 0u, allow_a_pad);
}

int run_critic_fwd_only(HyperSimTrainerCtx* c, uint32_t M, float* c_out_dst = nullptr) {
    float* c_dst = c_out_dst ? c_out_dst : c->c_out;
    const int act_m = c->ppo_act_mode;
    if (run_sgemm_nt_layer(c, c->c_xnorm, c->c_xnorm_tc, c->critic[0], c->c_h0,  c->c_h0_tc, M, act_m) != 0) return -1;
    if (run_sgemm_nt_layer(c, c->c_h0,    c->c_h0_tc,    c->critic[1], c->c_h1,  c->c_h1_tc, M, act_m) != 0) return -1;
    if (run_sgemm_nt_layer(c, c->c_h1,    c->c_h1_tc,    c->critic[2], c->c_h2,  c->c_h2_tc, M, act_m) != 0) return -1;
    return run_sgemm_nt_layer(c, c->c_h2, c->c_h2_tc,    c->critic[3], c_dst,    nullptr,    M, 0);
}

int run_dual_obs_norm_and_fwd(HyperSimTrainerCtx* c, const float* r_cobs_in, const int32_t* idx_or_null, uint32_t M,
                              bool run_actor, float* a_out_dst = nullptr, float* c_out_dst = nullptr,
                              const uint16_t* prenorm_cobs_tc = nullptr, bool* out_a_padded = nullptr) {
    if (ensure_weights_tc(c) != 0) return -1;
    if (run_obs_gather_or_norm(c, r_cobs_in, idx_or_null, M, run_actor, prenorm_cobs_tc) != 0) return -1;
    if (run_actor) {
        if (run_actor_fwd_only(c, M, a_out_dst, out_a_padded) != 0) return -1;
    } else if (out_a_padded) {
        *out_a_padded = false;
    }
    return run_critic_fwd_only(c, M, c_out_dst);
}

// ============================================================================
// Dynamic Scaled FP8 (E4M3 / E5M2) Hopper/Ada/Blackwell Forward & Backward
// ============================================================================
static inline float* fp8_slot(HyperSimTrainerCtx* c, uint32_t idx) {
    return c->d_fp8_slots + static_cast<size_t>(idx) * 16u;
}

int run_fp8_hidden_layer(HyperSimTrainerCtx* c, const uint8_t* X_fp8, const float* x_slot,
                         const MlpLayerGPU& L, uint8_t* Y_fp8, uint8_t* Y_fp8_T, uint16_t* Y_bf16_out,
                         float* y_slot, uint32_t M, uint32_t ldX_override = 0u) {
    uint32_t N_pad = L.out_pad, K_pad = L.in_pad;
    uint32_t ldX = (ldX_override >= K_pad) ? ldX_override : K_pad;
    if (!c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                                  1.0f, L.W_fp8, 3 /*E4M3*/, static_cast<int>(K_pad), L.w_fp8_scale3 + 2,
                                  X_fp8, 3 /*E4M3*/, static_cast<int>(ldX), x_slot + 1,
                                  0.0f, c->d_tc_a, 2 /*BF16*/, static_cast<int>(N_pad), nullptr, 0)) {
        return -1;
    }
    int32_t act32 = 1;
    float* Lb = L.b;
    const bool fused_t = (Y_fp8_T != nullptr && (M & 3u) == 0u && (N_pad & 3u) == 0u);
    uint8_t* yt_arg = fused_t ? Y_fp8_T : nullptr;
    void* ba[] = {&c->d_tc_a, &Lb, &Y_fp8, &yt_arg, &Y_bf16_out, &y_slot, &M, &N_pad, &act32};
    if (fused_t) {
        return l2d(c, c->k_fp8_bias_act_e4m3, (N_pad + 127u) / 128u, (M + 127u) / 128u, 32u, 8u, ba);
    }
    uint32_t gx, gy, bx, by;
    pick_2d_block(N_pad >> 3, M, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
    return l2d(c, c->k_fp8_bias_act_e4m3, gx, gy, bx, by, ba);
}

int run_bf16_l0_to_fp8_layer(HyperSimTrainerCtx* c, const uint16_t* X_tc, const MlpLayerGPU& L,
                             uint8_t* Y_fp8, uint8_t* Y_fp8_T, uint16_t* Y_bf16_out,
                             float* y_slot, uint32_t M, uint32_t ldX_override = 0u) {
    uint32_t N_pad = L.out_pad, K_pad = L.in_pad;
    uint32_t ldX = (ldX_override >= K_pad) ? ldX_override : K_pad;
    if (!c->gpu->blas_gemm_ex(true, false, static_cast<int>(N_pad), static_cast<int>(M), static_cast<int>(K_pad),
                              1.0f, L.W_tc, 2 /*BF16*/, static_cast<int>(K_pad),
                              X_tc, 2 /*BF16*/, static_cast<int>(ldX),
                              0.0f, c->d_tc_a, 2 /*BF16*/, static_cast<int>(N_pad), 0)) {
        return -1;
    }
    int32_t act32 = 1;
    float* Lb = L.b;
    const bool fused_t = (Y_fp8_T != nullptr && (M & 3u) == 0u && (N_pad & 3u) == 0u);
    uint8_t* yt_arg = fused_t ? Y_fp8_T : nullptr;
    void* ba[] = {&c->d_tc_a, &Lb, &Y_fp8, &yt_arg, &Y_bf16_out, &y_slot, &M, &N_pad, &act32};
    if (fused_t) {
        return l2d(c, c->k_fp8_bias_act_e4m3, (N_pad + 127u) / 128u, (M + 127u) / 128u, 32u, 8u, ba);
    }
    uint32_t gx, gy, bx, by;
    pick_2d_block(N_pad >> 3, M, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
    return l2d(c, c->k_fp8_bias_act_e4m3, gx, gy, bx, by, ba);
}

int run_actor_fwd_fp8(HyperSimTrainerCtx* c, uint32_t M, bool& out_a_padded, bool write_t, bool write_bf16, bool l0_bf16 = false) {
    const bool alias_ac = can_strided_alias_ac(c);
    const uint32_t actor_ldx = alias_ac ? c->critic_pad : c->obs_pad;
    if (l0_bf16) {
        const uint16_t* actor_x_tc = alias_ac ? c->c_xnorm_tc : c->a_xnorm_tc;
        if (run_bf16_l0_to_fp8_layer(c, actor_x_tc, c->actor[0], c->a_h0_fp8, write_t ? c->a_h0_fp8_t : nullptr, c->a_h0_tc, fp8_slot(c, 1), M, actor_ldx) != 0) return -1;
    } else {
        const uint8_t* actor_x = alias_ac ? c->c_xnorm_fp8 : c->a_xnorm_fp8;
        if (run_fp8_hidden_layer(c, actor_x,      fp8_slot(c, 0), c->actor[0], c->a_h0_fp8, write_t ? c->a_h0_fp8_t : nullptr, write_bf16 ? c->a_h0_tc : nullptr, fp8_slot(c, 1), M, actor_ldx) != 0) return -1;
    }
    if (run_fp8_hidden_layer(c, c->a_h0_fp8,  fp8_slot(c, 1), c->actor[1], c->a_h1_fp8, write_t ? c->a_h1_fp8_t : nullptr, write_bf16 ? c->a_h1_tc : nullptr, fp8_slot(c, 2), M) != 0) return -1;
    if (run_fp8_hidden_layer(c, c->a_h1_fp8,  fp8_slot(c, 2), c->actor[2], c->a_h2_fp8, write_t ? c->a_h2_fp8_t : nullptr, write_bf16 ? c->a_h2_tc : nullptr, fp8_slot(c, 3), M) != 0) return -1;

    const auto& L3 = c->actor[3];
    const bool allow_a_pad = (c->a_out_pad != nullptr && c->act_pad != c->act_dim);
    float* a_dst = allow_a_pad ? c->a_out_pad : c->a_out;
    out_a_padded = allow_a_pad;
    // Try fused cuBLASLt FP8 + FP32 BIAS epilogue first (saves 1 epilogue launch & 2x output DRAM pass!)
    if (c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(L3.out_pad), static_cast<int>(M), static_cast<int>(L3.in_pad),
                                 1.0f, L3.W_fp8, 3 /*E4M3*/, static_cast<int>(L3.in_pad), L3.w_fp8_scale3 + 2,
                                 c->a_h2_fp8, 3 /*E4M3*/, static_cast<int>(L3.in_pad), fp8_slot(c, 3) + 1,
                                 0.0f, a_dst, 0 /*FP32*/, static_cast<int>(L3.out_pad), L3.b, 1 /*BIAS*/)) {
        return 0;
    }
    if (!c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(L3.out_pad), static_cast<int>(M), static_cast<int>(L3.in_pad),
                                  1.0f, L3.W_fp8, 3 /*E4M3*/, static_cast<int>(L3.in_pad), L3.w_fp8_scale3 + 2,
                                  c->a_h2_fp8, 3 /*E4M3*/, static_cast<int>(L3.in_pad), fp8_slot(c, 3) + 1,
                                  0.0f, a_dst, 0 /*FP32*/, static_cast<int>(L3.out_pad), nullptr, 0)) {
        return -1;
    }
    int32_t act32 = 0, bf32 = 0, wf32 = 1;
    uint16_t* ytc_null = nullptr;
    float* L3b = L3.b;
    uint32_t N_pad = L3.out_pad;
    uint32_t gx, gy, bx, by;
    pick_2d_block(N_pad >> 1, M, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
    void* ba[] = {&a_dst, &ytc_null, &L3b, &M, &N_pad, &act32, &bf32, &wf32};
    return l2d(c, c->k_add_bias_act_tc, gx, gy, bx, by, ba);
}

int run_critic_fwd_fp8(HyperSimTrainerCtx* c, uint32_t M, bool write_t, bool write_bf16, bool l0_bf16 = false) {
    if (l0_bf16) {
        if (run_bf16_l0_to_fp8_layer(c, c->c_xnorm_tc, c->critic[0], c->a_h0_fp8, write_t ? c->a_h0_fp8_t : nullptr, c->c_h0_tc, fp8_slot(c, 4), M) != 0) return -1;
    } else {
        if (run_fp8_hidden_layer(c, c->c_xnorm_fp8, fp8_slot(c, 0), c->critic[0], c->a_h0_fp8, write_t ? c->a_h0_fp8_t : nullptr, write_bf16 ? c->c_h0_tc : nullptr, fp8_slot(c, 4), M) != 0) return -1;
    }
    if (run_fp8_hidden_layer(c, c->a_h0_fp8,    fp8_slot(c, 4), c->critic[1], c->a_h1_fp8, write_t ? c->a_h1_fp8_t : nullptr, write_bf16 ? c->c_h1_tc : nullptr, fp8_slot(c, 5), M) != 0) return -1;
    // Critic L3 N=1 uses row-major a_h2_fp8 directly -> NEVER needs a_h2_fp8_t!
    if (run_fp8_hidden_layer(c, c->a_h1_fp8,    fp8_slot(c, 5), c->critic[2], c->a_h2_fp8, nullptr,                            write_bf16 ? c->c_h2_tc : nullptr, fp8_slot(c, 6), M) != 0) return -1;
    const auto& L3 = c->critic[3];
    float* L3W = L3.W;
    float* L3b = L3.b;
    uint32_t K_eff = L3.in_pad;
    float* x_sl = fp8_slot(c, 6);
    uint32_t warps_per_blk = 256u / ctx_wave_size(c);
    uint32_t gx = (M + warps_per_blk - 1u) / warps_per_blk;
    if (gx > 32768u) gx = 32768u;
    void* ga[] = {&c->a_h2_fp8, &x_sl, &L3W, &L3b, &c->c_out, &M, &K_eff};
    return l1d(c, c->k_fp8_gemv_n1, gx, 256u, ga);
}

int run_bwd_layer_fp8(HyperSimTrainerCtx* c, const uint8_t* X_fp8, const uint8_t* X_fp8_T_pre, const float* x_slot,
                      MlpLayerGPU& L, uint32_t M, bool compute_dx, bool need_next_dy_row, float* prev_db_out,
                      uint8_t*& cur_dy_fp8, uint8_t*& alt_dy_fp8, bool& cur_dy_T_valid,
                      const float* dy_slot, float* next_dy_slot,
                      uint32_t ldX_override, bool accum_grad, int32_t dy_is_e4m3, bool allow_fused_t = true,
                      const uint16_t* X_bf16_for_dx = nullptr, uint16_t* dx_bf16_out = nullptr) {
    uint32_t N = L.out_dim, K = L.in_dim;
    uint32_t N_pad = L.out_pad, K_pad = L.in_pad;
    uint32_t ldX = (ldX_override >= K_pad) ? ldX_override : K_pad;
    const int dy_dt = (dy_is_e4m3 != 0) ? 3 : 4;

    // Step A: Zero-transpose path uses pre-transposed X_fp8_T_pre & cur_dy_T directly; falls back to 128x128 transpose only when needed!
    const uint8_t* x_t_ptr = X_fp8_T_pre;
    if (x_t_ptr == nullptr) {
        const bool vec_tx = ((M & 3u) == 0u && (K_pad & 3u) == 0u && (ldX & 3u) == 0u);
        void* tx[] = {&X_fp8, &c->d_fp8_t_a, &M, &K_pad, &ldX};
        if (l2d(c, c->k_fp8_transpose_u8, vec_tx ? ((K_pad + 127u) / 128u) : ((K_pad + 31u) / 32u),
                vec_tx ? ((M + 127u) / 128u) : ((M + 31u) / 32u), 32u, 8u, tx) != 0) return -1;
        x_t_ptr = c->d_fp8_t_a;
    }
    if (!cur_dy_T_valid) {
        const bool vec_td = ((M & 3u) == 0u && (N_pad & 3u) == 0u);
        void* td[] = {&cur_dy_fp8, &c->d_fp8_t_b, &M, &N_pad, &N_pad};
        if (l2d(c, c->k_fp8_transpose_u8, vec_td ? ((N_pad + 127u) / 128u) : ((N_pad + 31u) / 32u),
                vec_td ? ((M + 127u) / 128u) : ((M + 31u) / 32u), 32u, 8u, td) != 0) return -1;
    }

    const bool padded = (N_pad != N || K_pad != K);
    float* dw_dst = padded ? c->d_dw_scratch : L.dW;
    const float beta_dw = (!padded && accum_grad) ? 1.0f : 0.0f;
    if (!c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(K_pad), static_cast<int>(N_pad), static_cast<int>(M),
                                  1.0f, x_t_ptr, 3 /*E4M3*/, static_cast<int>(M), x_slot + 1,
                                  c->d_fp8_t_b, dy_dt, static_cast<int>(M), dy_slot + 1,
                                  beta_dw, dw_dst, 0 /*FP32*/, static_cast<int>(K_pad), nullptr, 0)) {
        return -1;
    }
    if (padded) {
        uint32_t sk1 = 1u | (accum_grad ? 0x80000000u : 0u), nk_pad_u = N_pad * K_pad;
        void* ra[] = {&c->d_dw_scratch, &L.dW, &sk1, &N, &K, &K_pad, &nk_pad_u};
        if (l2d(c, c->k_reduce_splitk_unpad, (K + 15u) / 16u, (N + 15u) / 16u, 16u, 16u, ra) != 0) return -1;
    }

    // Step B: Hopper TN FP8 dX GEMM + fused ELU' + prev_db (-> exact BF16 for fp8_l0bf16 OR E5M2/E4M3 + fused dY_next^T!)
    if (compute_dx) {
        if (dx_bf16_out != nullptr && X_bf16_for_dx != nullptr) {
            if (!c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(K_pad), static_cast<int>(M), static_cast<int>(N_pad),
                                          1.0f, L.W_T_fp8, 3 /*E4M3*/, static_cast<int>(N_pad), L.w_fp8_scale3 + 2,
                                          cur_dy_fp8, dy_dt, static_cast<int>(N_pad), dy_slot + 1,
                                          0.0f, dx_bf16_out, 2 /*BF16*/, static_cast<int>(K_pad), nullptr, 0)) {
                return -1;
            }
            if (prev_db_out != nullptr && !accum_grad) {
                c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_pad) * sizeof(float), c->stream);
            }
            int32_t bf_v = 1;
            float gsc_next = 1.0f;
            float* dx_null = nullptr;
            uint32_t k_thr = (K_pad >= 256u && (K_pad & 7u) == 0u) ? (K_pad >> 3)
                           : ((K_pad >= 128u && (K_pad & 3u) == 0u) ? (K_pad >> 2)
                           : (((K_pad & 1u) == 0u) ? (K_pad >> 1) : K_pad));
            uint32_t gx, gy, bx, by;
            pick_2d_block(k_thr, M, ctx_target_split_blks(c), gx, gy, bx, by);
            void* ea[] = {&dx_null, &X_bf16_for_dx, &dx_bf16_out, &prev_db_out, &M, &K_pad, &bf_v, &gsc_next};
            if (l2d(c, c->k_elu_bwd_mul_tc, gx, gy, bx, by, ea) != 0) return -1;
            return 0;
        }
        if (!c->gpu->blas_gemm_lt_fp8(true, false, static_cast<int>(K_pad), static_cast<int>(M), static_cast<int>(N_pad),
                                      1.0f, L.W_T_fp8, 3 /*E4M3*/, static_cast<int>(N_pad), L.w_fp8_scale3 + 2,
                                      cur_dy_fp8, dy_dt, static_cast<int>(N_pad), dy_slot + 1,
                                      0.0f, c->d_tc_a, 2 /*BF16*/, static_cast<int>(K_pad), nullptr, 0)) {
            return -1;
        }
        if (prev_db_out != nullptr && !accum_grad) {
            c->gpu->memset_async(prev_db_out, 0, static_cast<size_t>(K_pad) * sizeof(float), c->stream);
        }
        const bool fused_t = allow_fused_t && ((M & 3u) == 0u && (K_pad & 3u) == 0u);
        uint8_t* dx_row_out = (need_next_dy_row || !fused_t) ? alt_dy_fp8 : nullptr;
        uint8_t* dx_t_out   = fused_t ? c->d_fp8_t_b : nullptr;
        void* ea[] = {&c->d_tc_a, &X_fp8, &x_slot, &dx_row_out, &dx_t_out, &prev_db_out, &next_dy_slot, &M, &K_pad, &dy_is_e4m3};
        if (fused_t) {
            if (l2d(c, c->k_fp8_elu_bwd_e5m2, (K_pad + 127u) / 128u, (M + 127u) / 128u, 32u, 8u, ea) != 0) return -1;
        } else {
            uint32_t gx, gy, bx, by;
            pick_2d_block(K_pad >> 3, M, ctx_target_split_blks(c), gx, gy, bx, by);
            if (l2d(c, c->k_fp8_elu_bwd_e5m2, gx, gy, bx, by, ea) != 0) return -1;
        }
        std::swap(cur_dy_fp8, alt_dy_fp8);
        cur_dy_T_valid = fused_t;
    }
    return 0;
}

int run_normalize_adv_fast(HyperSimTrainerCtx* c, uint32_t TN) {
    if (TN <= 1u) return 0;
    uint32_t nb = (TN + 255u) / 256u;
    if (nb > 256u) nb = 256u;
    float* p_mean = c->d_dw_scratch;
    float* p_m2   = c->d_dw_scratch + 256u;
    float* p_cnt  = c->d_dw_scratch + 512u;
    float* mu_inv = c->d_dw_scratch + 768u;
    void* a1[] = {&c->r_adv, &p_mean, &p_m2, &p_cnt, &TN};
    if (l1d(c, c->k_norm_adv_part, nb, 256u, a1) != 0) return -1;
    void* a2[] = {&p_mean, &p_m2, &p_cnt, &mu_inv, &nb, &TN};
    if (l1d(c, c->k_norm_adv_fin, 1u, 256u, a2) != 0) return -1;
    uint32_t sblks = (TN + 255u) / 256u;
    if (sblks > 2048u) sblks = 2048u;
    void* a3[] = {&c->r_adv, &mu_inv, &TN};
    return l1d(c, c->k_norm_adv_scale, sblks, 256u, a3);
}

int run_obs_norm_update_fast(HyperSimTrainerCtx* c, uint32_t TN) {
    if (!c->use_obs_norm || TN == 0u) return 0;
    uint32_t Da = c->actor_norm.dim, Dc = c->critic_norm.dim;
    uint32_t gx = (Dc + 31u) / 32u;
    uint32_t split_m = (TN >= 2048u) ? 32u : ((TN >= 512u) ? 8u : 1u);
    size_t per_s = static_cast<size_t>(2u * Dc + 1u);
    uint32_t max_s = (per_s > 0 && c->dw_scratch_cap >= per_s) ? static_cast<uint32_t>(c->dw_scratch_cap / per_s) : 1u;
    if (split_m > max_s) split_m = max_s;
    if (split_m < 1u) split_m = 1u;
    float* p_mean = c->d_dw_scratch;
    float* p_m2   = c->d_dw_scratch + static_cast<size_t>(split_m) * Dc;
    float* p_cnt  = c->d_dw_scratch + static_cast<size_t>(2u * split_m) * Dc;
    void* a1[] = {&c->r_cobs, &p_mean, &p_m2, &p_cnt, &TN, &Dc};
    if (l2d(c, c->k_obs_norm_part, gx, split_m, 32u, 8u, a1) != 0) return -1;
    uint64_t pa = c->actor_norm.count, pc = c->critic_norm.count;
    void* a2[] = {
        &p_mean, &p_m2, &p_cnt,
        &c->actor_norm.mean, &c->actor_norm.var, &c->actor_norm.std_v,
        &c->critic_norm.mean, &c->critic_norm.var, &c->critic_norm.std_v,
        &split_m, &Da, &Dc, &pa, &pc
    };
    if (l1d(c, c->k_obs_norm_fin, (Dc + 255u) / 256u, 256u, a2) != 0) return -1;
    c->actor_norm.count += TN;
    c->critic_norm.count += TN;
    return 0;
}

int run_multi_adamw_update(HyperSimTrainerCtx* c, float max_grad_norm, float lr,
                           float beta1, float beta2, float adam_eps, float weight_decay,
                           float bc1, float bc2) {
    c->gpu->memset_async(c->d_actor_gnorm_sq, 0, sizeof(float), c->stream);
    c->gpu->memset_async(c->d_critic_gnorm_sq, 0, sizeof(float), c->stream);
    void* g1[] = {&c->actor_pb, &c->d_actor_gnorm_sq};
    void* g2[] = {&c->critic_pb, &c->d_critic_gnorm_sq};
    if (l1d(c, c->k_multi_gnorm, 64u, 256u, g1) != 0) return -1;
    if (l1d(c, c->k_multi_gnorm, 64u, 256u, g2) != 0) return -1;
    uint32_t ab = (c->actor_pb.off[c->actor_pb.count] + 255u) / 256u;
    uint32_t cb = (c->critic_pb.off[c->critic_pb.count] + 255u) / 256u;
    if (ab > 1024u) ab = 1024u;
    if (cb > 1024u) cb = 1024u;
    void* u1[] = {&c->actor_pb,  &c->d_actor_gnorm_sq,  &c->d_lr, &max_grad_norm, &lr, &beta1, &beta2, &adam_eps, &weight_decay, &bc1, &bc2};
    void* u2[] = {&c->critic_pb, &c->d_critic_gnorm_sq, &c->d_lr, &max_grad_norm, &lr, &beta1, &beta2, &adam_eps, &weight_decay, &bc1, &bc2};
    if (l1d(c, c->k_multi_adamw, ab, 256u, u1) != 0) return -1;
    if (l1d(c, c->k_multi_adamw, cb, 256u, u2) != 0) return -1;
    c->w_tc_dirty = true;
    c->w_fp8_dirty = true;
    return 0;
}

uint32_t pick_coprime_stride(uint32_t TN, uint64_t& rng) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    uint32_t s = static_cast<uint32_t>((rng * 2685821657736338717ULL) % (TN > 3 ? (TN - 2) : 1)) | 1u;
    if (s < 3) s = 3;
    while (std::gcd(s, TN) != 1u) s += 2u;
    return s;
}

int32_t detect_ppo_act_mode() {
    char buf[32] = {};
    const char* v = hs_get_env("HYPERSIM_PPO_ACTIVATION", buf, sizeof(buf));
    if (v && (std::strcmp(v, "relu") == 0 || std::strcmp(v, "RELU") == 0)) return 2;
    return 1;
}

bool detect_use_graph_env() {
    char buf[16] = {};
    const char* v = hs_get_env("HYPERSIM_USE_GRAPH", buf, sizeof(buf));
    if (v) return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
    return false;
}

void invalidate_ppo_graph(HyperSimTrainerCtx* c) {
    if (c && c->ppo_graph_exec) {
        c->gpu->sync_stream(c->stream);
        c->gpu->graph_exec_destroy(c->ppo_graph_exec);
        c->ppo_graph_exec = nullptr;
    }
}

bool sync_ppo_state_h2d(HyperSimTrainerCtx* c) {
    if (!c || !c->d_ppo_state) return true;
    uint64_t st[8] = {c->perm_rng, c->adam_step, c->actor_norm.count, c->critic_norm.count, 0ULL, 0ULL, 0ULL, 0ULL};
    return c->gpu->memcpy_h2d_async(c->d_ppo_state, st, sizeof(st), c->stream);
}

} // namespace


HST_EXPORT void hstr_destroy(void* h) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c) return;
    c->gpu->sync_stream(c->stream);
    if (c->rollout_graph_exec) {
        c->gpu->graph_exec_destroy(c->rollout_graph_exec);
        c->rollout_graph_exec = nullptr;
    }
    invalidate_ppo_graph(c);
    for (void* p : c->dev_allocs) c->gpu->free_dev(p);
    for (void* p : c->pin_allocs) c->gpu->free_pinned(p);
    if (c->mod) c->gpu->unload_module(c->mod);
    if (c->stream) c->gpu->destroy_stream(c->stream);
    delete c;
}

HST_EXPORT void hstr_set_use_graph(void* h, int32_t enable) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c) return;
    c->use_graph = (enable != 0);
}

HST_EXPORT void hstr_get_graph_status(void* h, int32_t* out_supported, int32_t* out_enabled, int32_t* out_active) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c) return;
    if (out_supported) *out_supported = (c->gpu->has_graphs() && !c->graph_failed) ? 1 : 0;
    if (out_enabled)   *out_enabled   = c->use_graph ? 1 : 0;
    if (out_active)    *out_active    = (c->use_graph && (c->rollout_graph_exec != nullptr || c->ppo_graph_exec != nullptr)) ? 1 : 0;
}

HST_EXPORT void hstr_get_info(void* h, char* ob, int bl, char* od, int dl) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c) return;
    if (ob && bl > 0) { std::strncpy(ob, c->backend_name.c_str(), bl - 1); ob[bl - 1] = '\0'; }
    if (od && dl > 0) { std::strncpy(od, c->device_name.c_str(), dl - 1); od[dl - 1] = '\0'; }
}

HST_EXPORT int hstr_get_device_profile(void* h, gpu_sim::GpuDeviceProfile* out_prof) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c || !out_prof) return -1;
    *out_prof = c->dev_prof;
    return 0;
}

HST_EXPORT int hstr_probe_device_profile(const char* backend_pref, int req_dev, gpu_sim::GpuDeviceProfile* out_prof) {
    if (!out_prof) return -1;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_dev, dev_name, err);
    if (!gpu) return -1;
    *out_prof = gpu->device_profile();
    return 0;
}

HST_EXPORT void hstr_get_vram_info(void* h, uint64_t* out_alloc_bytes, uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c) return;
    size_t fb = 0, tb = 0;
    c->gpu->get_mem_info(fb, tb);
    if (out_alloc_bytes) *out_alloc_bytes = static_cast<uint64_t>(c->total_alloc_bytes);
    if (out_free_bytes)  *out_free_bytes  = static_cast<uint64_t>(fb);
    if (out_total_bytes) *out_total_bytes = static_cast<uint64_t>(tb);
}


HST_EXPORT int hstr_set_layer(void* h, int is_c, int l, const float* W, const float* b) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h); if (!c || l < 0 || l > 3) return -1;
    MlpLayerGPU& L = is_c ? c->critic[l] : c->actor[l];
    if (W && !c->gpu->memcpy_h2d(L.W, W, static_cast<size_t>(L.out_dim)*L.in_dim*sizeof(float))) return -1;
    if (b && !c->gpu->memcpy_h2d(L.b, b, L.out_dim*sizeof(float))) return -1;
    c->w_tc_dirty = true;
    c->w_fp8_dirty = true;
    return 0;
}

HST_EXPORT int hstr_get_layer(void* h, int is_c, int l, float* W, float* b) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h); if (!c || l < 0 || l > 3) return -1;
    MlpLayerGPU& L = is_c ? c->critic[l] : c->actor[l];
    if (W && !c->gpu->memcpy_d2h(W, L.W, static_cast<size_t>(L.out_dim)*L.in_dim*sizeof(float))) return -1;
    if (b && !c->gpu->memcpy_d2h(b, L.b, L.out_dim*sizeof(float))) return -1;
    return 0;
}

HST_EXPORT int hstr_set_std(void* h, const float* s) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    return (c && s && c->gpu->memcpy_h2d(c->d_std_param, s, c->act_dim*sizeof(float))) ? 0 : -1;
}
HST_EXPORT int hstr_get_std(void* h, float* s) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    return (c && s && c->gpu->memcpy_d2h(s, c->d_std_param, c->act_dim*sizeof(float))) ? 0 : -1;
}
HST_EXPORT int hstr_set_norm(void* h, int is_c, const float* m, const float* v, const float* s, uint64_t cnt) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h); if (!c) return -1;
    NormGPU& nm = is_c ? c->critic_norm : c->actor_norm; nm.count = cnt;
    if (m && !c->gpu->memcpy_h2d(nm.mean, m, nm.dim*sizeof(float))) return -1;
    if (v && !c->gpu->memcpy_h2d(nm.var, v, nm.dim*sizeof(float))) return -1;
    if (s && !c->gpu->memcpy_h2d(nm.std_v, s, nm.dim*sizeof(float))) return -1;
    const uint32_t Da = c->obs_dim;
    if (m && s && Da > 0u && nm.dim >= Da) {
        if (is_c) {
            c->h_c_mean.assign(m, m + Da);
            c->h_c_std.assign(s, s + Da);
            c->h_c_norm_set = true;
        } else {
            c->h_a_mean.assign(m, m + Da);
            c->h_a_std.assign(s, s + Da);
            c->h_a_norm_set = true;
        }
        c->obs_norms_equal = (c->h_a_norm_set && c->h_c_norm_set &&
                              c->actor_norm.count == c->critic_norm.count &&
                              c->h_a_mean == c->h_c_mean && c->h_a_std == c->h_c_std);
    } else {
        c->obs_norms_equal = false;
    }
    sync_ppo_state_h2d(c);
    return 0;
}

HST_EXPORT int hstr_get_norm(void* h, int is_c, float* m, float* v, float* s, uint64_t* cnt) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h); if (!c) return -1;
    NormGPU& nm = is_c ? c->critic_norm : c->actor_norm;
    if (cnt) *cnt = nm.count;
    if (m && !c->gpu->memcpy_d2h(m, nm.mean, nm.dim*sizeof(float))) return -1;
    if (v && !c->gpu->memcpy_d2h(v, nm.var, nm.dim*sizeof(float))) return -1;
    if (s && !c->gpu->memcpy_d2h(s, nm.std_v, nm.dim*sizeof(float))) return -1;
    return 0;
}

HST_EXPORT void hstr_reset_optimizer(void* h) {
    auto* c = static_cast<HyperSimTrainerCtx*>(h); if (!c) return;
    c->adam_step = 0;
    for (int i = 0; i < 4; ++i) {
        size_t aw = static_cast<size_t>(c->actor[i].out_dim)*c->actor[i].in_dim*sizeof(float);
        size_t ab = c->actor[i].out_dim*sizeof(float);
        c->gpu->memset_async(c->actor[i].mW, 0, aw, c->stream); c->gpu->memset_async(c->actor[i].vW, 0, aw, c->stream);
        c->gpu->memset_async(c->actor[i].mb, 0, ab, c->stream); c->gpu->memset_async(c->actor[i].vb, 0, ab, c->stream);
        size_t cw = static_cast<size_t>(c->critic[i].out_dim)*c->critic[i].in_dim*sizeof(float);
        size_t cb = c->critic[i].out_dim*sizeof(float);
        c->gpu->memset_async(c->critic[i].mW, 0, cw, c->stream); c->gpu->memset_async(c->critic[i].vW, 0, cw, c->stream);
        c->gpu->memset_async(c->critic[i].mb, 0, cb, c->stream); c->gpu->memset_async(c->critic[i].vb, 0, cb, c->stream);
    }
    c->gpu->memset_async(c->d_mstd, 0, c->act_dim*sizeof(float), c->stream);
    c->gpu->memset_async(c->d_vstd, 0, c->act_dim*sizeof(float), c->stream);
    sync_ppo_state_h2d(c);
    c->gpu->sync_stream(c->stream);
}

// ============================================================================
// Internal helper: emit full T-step rollout + bootstrap Critic + GAE + AdvNorm
// 100% static VRAM pointers -> capturable into ONE hipGraph / cudaGraph!
// ============================================================================

struct PpoDetailProf {
    std::vector<void*> evs;
    struct Span { int cat; size_t a; size_t b; };
    std::vector<Span> spans;
    gpu_sim::GpuBackend* gpu = nullptr;
    void* stream = nullptr;
    size_t mark() {
        void* ev = nullptr;
        if (!gpu || !gpu->event_create(ev)) return static_cast<size_t>(-1);
        gpu->event_record(ev, stream);
        evs.push_back(ev);
        return evs.size() - 1;
    }
    void add(int cat, size_t a, size_t b) {
        if (a != static_cast<size_t>(-1) && b != static_cast<size_t>(-1)) spans.push_back({cat, a, b});
    }
    void cleanup() {
        if (gpu) { for (void* ev : evs) gpu->event_destroy(ev); }
        evs.clear(); spans.clear();
    }
};

// Shared v6.0 Turbo Multi-Epoch PPO Body (Fused PreNorm+ObsNorm + Fused FP8 Gather-T + Direct 2-Byte FP16/BF16 + Graph-Safe!)
static int emit_ppo_epochs_body(
    HyperSimTrainerCtx* c,
    uint32_t TN,
    uint32_t MB,
    uint32_t micro_mb,
    int32_t num_epochs, int32_t num_mb,
    float clip_param, float val_coef, float ent_coef,
    int32_t use_clipped_val, float max_grad_norm,
    float lr, int32_t adaptive_kl, float desired_kl,
    float beta1, float beta2, float adam_eps, float weight_decay,
    int fp8_mode, bool use_fp8_iter, bool l0_bf16, int32_t dy_is_e4m3,
    bool graph_mode,
    PpoDetailProf* dprof = nullptr)
{
    uint32_t A = c->act_dim;
    const int act_m = c->ppo_act_mode;

    if (graph_mode) {
        c->w_tc_dirty = true;
        c->w_fp8_dirty = true;
    }

    // 1x Pre-Normalize r_cobs -> r_cobs_fp8 (FP8) and/or r_cobs_tc (BF16/FP16) + FUSED Chan ObsNorm Stats (-664MB DRAM read/iter!)
    const uint16_t* prenorm_tc = nullptr;
    bool fused_onorm_ready = false;
    uint32_t onorm_split_m = 1u;
    if (use_fp8_iter && !l0_bf16) {
        size_t ppre0 = dprof ? dprof->mark() : 0;
        float eps = 1e-2f;
        int32_t un = c->use_obs_norm ? 1 : 0;
        uint32_t Dc = c->critic_dim, Dc_pad = c->critic_pad;
        float* sl0 = fp8_slot(c, 0);
        uint32_t gx, gy, bx, by;
        pick_2d_block(Dc_pad >> 1, TN, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
        void* pna[] = {&c->r_cobs, &c->critic_norm.mean, &c->critic_norm.std_v, &c->r_cobs_fp8, &sl0, &TN, &Dc, &Dc_pad, &eps, &un};
        if (l2d(c, c->k_fp8_prenorm_cobs, gx, gy, bx, by, pna) != 0) return -1;
        size_t ppre1 = dprof ? dprof->mark() : 0;
        if (dprof) dprof->add(0, ppre0, ppre1);
    }
    if ((!use_fp8_iter || fp8_mode == 3 || l0_bf16 || (MB & 15u) != 0u) && c->r_cobs_tc != nullptr && c->obs_norms_equal && c->obs_dim <= c->critic_dim &&
        c->k_prenorm_cobs_tc != nullptr && c->k_gather_u16_dual != nullptr && (c->critic_pad & 7u) == 0u) {
        size_t ppre0 = dprof ? dprof->mark() : 0;
        float eps = 1e-2f;
        int32_t un = c->use_obs_norm ? 1 : 0;
        int32_t bf = c->use_bf16 ? 1 : 0;
        uint32_t Dc = c->critic_dim, Dc_pad = c->critic_pad;
        if (c->use_obs_norm && TN > 0u && c->k_prenorm_cobs_tc_stats != nullptr && c->d_onorm_scratch != nullptr && c->onorm_split_cap > 0u) {
            onorm_split_m = (TN >= 2048u) ? 32u : ((TN >= 512u) ? 8u : 1u);
            if (onorm_split_m > c->onorm_split_cap) onorm_split_m = c->onorm_split_cap;
            if (onorm_split_m < 1u) onorm_split_m = 1u;
            float* p_mean = c->d_onorm_scratch;
            float* p_m2   = c->d_onorm_scratch + static_cast<size_t>(onorm_split_m) * Dc;
            float* p_cnt  = c->d_onorm_scratch + static_cast<size_t>(2u * onorm_split_m) * Dc;
            uint32_t gx = ((Dc_pad >> 1) + 31u) / 32u;
            void* pna[] = {
                &c->r_cobs, &c->critic_norm.mean, &c->critic_norm.std_v, &c->r_cobs_tc,
                &p_mean, &p_m2, &p_cnt, &TN, &Dc, &Dc_pad, &eps, &un, &bf
            };
            if (l2d(c, c->k_prenorm_cobs_tc_stats, gx, onorm_split_m, 32u, 8u, pna) != 0) return -1;
            fused_onorm_ready = true;
        } else {
            uint32_t gx, gy, bx, by;
            pick_2d_block(Dc_pad >> 1, TN, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
            void* pna[] = {&c->r_cobs, &c->critic_norm.mean, &c->critic_norm.std_v, &c->r_cobs_tc, &TN, &Dc, &Dc_pad, &eps, &un, &bf};
            if (l2d(c, c->k_prenorm_cobs_tc, gx, gy, bx, by, pna) != 0) return -1;
        }
        size_t ppre1 = dprof ? dprof->mark() : 0;
        if (dprof) dprof->add(0, ppre0, ppre1);
        prenorm_tc = c->r_cobs_tc;
    }

    const int32_t do_adapt_ep = (adaptive_kl && desired_kl > 0.0f) ? 1 : 0;
    for (int32_t ep = 0; ep < num_epochs; ++ep) {
        if (graph_mode) {
            uint32_t m0 = 0u;
            float z0 = 0.0f;
            void* sa[] = {&c->d_ppo_state, &c->d_lr, &m0, &TN, &z0, &z0};
            if (l1d(c, c->k_ppo_step_state, 1u, 32u, sa) != 0) return -1;
            void* pa[] = {&c->d_perm, &c->d_ppo_state, &TN};
            if (l1d(c, c->k_gen_perm_dev, (TN + 255u) / 256u, 256u, pa) != 0) return -1;
        } else {
            uint32_t stride = pick_coprime_stride(TN, c->perm_rng);
            uint32_t offset = static_cast<uint32_t>(c->perm_rng % TN);
            void* pa[] = {&c->d_perm, &TN, &offset, &stride};
            if (l1d(c, c->k_gen_perm, (TN + 255u) / 256u, 256u, pa) != 0) return -1;
        }

        for (int32_t mb_i = 0; mb_i < num_mb; ++mb_i) {
            int32_t* idx_p = c->d_perm + static_cast<size_t>(mb_i) * MB;
            if (use_fp8_iter) {
                if (ensure_weights_fp8(c) != 0) return -1;
            }
            if (!use_fp8_iter || fp8_mode == 3 || l0_bf16 || (MB & 15u) != 0u) {
                if (ensure_weights_tc(c) != 0) return -1;
            }

            // Zero per-minibatch bias/std accumulators ONCE across all L2-resident micro-batches
            c->gpu->memset_async(c->d_dstd, 0, static_cast<size_t>(A) * sizeof(float), c->stream);
            c->gpu->memset_async(c->actor[3].db, 0, static_cast<size_t>(c->actor[3].out_pad) * sizeof(float), c->stream);
            c->gpu->memset_async(c->critic[3].db, 0, sizeof(float), c->stream);

            const bool alias_ac_bwd = can_strided_alias_ac(c);
            const uint16_t* actor_x_tc = alias_ac_bwd ? c->c_xnorm_tc : c->a_xnorm_tc;
            const uint8_t*  actor_x_fp8 = alias_ac_bwd ? c->c_xnorm_fp8 : c->a_xnorm_fp8;
            const uint32_t actor_ldx_bwd = alias_ac_bwd ? c->critic_pad : c->obs_pad;
            const uint32_t loss_cap = ctx_target_split_blks(c);
            const uint32_t waves_per_blk = 256u / ctx_wave_size(c);

            for (uint32_t u_off = 0u; u_off < MB; u_off += micro_mb) {
                uint32_t M_u = (MB - u_off < micro_mb) ? (MB - u_off) : micro_mb;
                const bool accum = (u_off > 0u);
                const bool use_fp8_fwd_u = use_fp8_iter && (M_u >= 16u) && ((M_u & 15u) == 0u) && (M_u <= c->fp8_mb_cap);
                const bool use_fp8_bwd_u = use_fp8_fwd_u && (fp8_mode == 1 || fp8_mode == 2 || fp8_mode == 4);
                const bool fp8_write_t   = use_fp8_bwd_u && ((M_u & 3u) == 0u);
                const bool fp8_write_bf16 = use_fp8_fwd_u && !use_fp8_bwd_u;
                int32_t* idx_u = idx_p + u_off;

                // 1a. L2-Resident Gather/Norm + Actor Forward
                size_t pa0 = dprof ? dprof->mark() : 0;
                bool a_out_padded = false;
                bool obs_t_ready = false;
                if (use_fp8_fwd_u) {
                    if (l0_bf16) {
                        if (run_obs_gather_or_norm(c, c->r_cobs, idx_u, M_u, true, prenorm_tc) != 0) return -1;
                    } else {
                        uint8_t* dst_a = alias_ac_bwd ? nullptr : c->a_xnorm_fp8;
                        if (use_fp8_bwd_u && alias_ac_bwd && c->d_fp8_obs_t != nullptr &&
                            c->k_fp8_gather_u8_dual_t != nullptr && (M_u & 3u) == 0u && (c->critic_pad & 3u) == 0u) {
                            void* ga[] = {&c->r_cobs_fp8, &idx_u, &c->c_xnorm_fp8, &c->d_fp8_obs_t, &dst_a, &M_u, &c->obs_dim, &c->obs_pad, &c->critic_pad};
                            if (l2d(c, c->k_fp8_gather_u8_dual_t, (c->critic_pad + 127u) / 128u, (M_u + 127u) / 128u, 32u, 8u, ga) != 0) return -1;
                            obs_t_ready = true;
                        } else {
                            uint32_t gx, gy, bx, by;
                            pick_2d_block(c->critic_pad >> 4, M_u, ctx_target_split_blks(c) * 2u, gx, gy, bx, by);
                            void* ga[] = {&c->r_cobs_fp8, &idx_u, &c->c_xnorm_fp8, &dst_a, &M_u, &c->obs_dim, &c->obs_pad, &c->critic_pad};
                            if (l2d(c, c->k_fp8_gather_u8_dual, gx, gy, bx, by, ga) != 0) return -1;
                        }
                        if (fp8_write_bf16) {
                            if (run_obs_gather_or_norm(c, c->r_cobs, idx_u, M_u, true, prenorm_tc) != 0) return -1;
                        }
                    }
                    if (run_actor_fwd_fp8(c, M_u, a_out_padded, fp8_write_t, fp8_write_bf16, l0_bf16) != 0) return -1;
                } else {
                    if (run_obs_gather_or_norm(c, c->r_cobs, idx_u, M_u, true, prenorm_tc) != 0) return -1;
                    if (run_actor_fwd_only(c, M_u, nullptr, &a_out_padded) != 0) return -1;
                }
                size_t pa1 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(0, pa0, pa1);

                // 1b. Actor Loss (exact FP32 loss, scaled by 1/MB!)
                const bool actor_loss_tc = (c->use_tc && A > 1u && c->d_tc_b != nullptr &&
                                            static_cast<size_t>(M_u) * c->act_pad <= c->tc_b_cap);
                float*    a_mean_in  = a_out_padded ? c->a_out_pad : c->a_out;
                float*    d_mean_f32 = actor_loss_tc ? nullptr : c->a_dout;
                uint16_t* d_mean_tc  = actor_loss_tc ? c->d_tc_b : nullptr;
                float     gsc        = c->use_bf16 ? 1.0f : 1024.0f;
                int32_t   bf32_flags = (c->use_bf16 ? 1 : 0) | (a_out_padded ? 2 : 0);
                float*    surr_u     = c->d_surr_b + u_off;
                float*    ent_u      = c->d_ent_b  + u_off;
                float*    kl_u       = c->d_kl_b   + u_off;
                uint32_t  al_gx = (M_u + waves_per_blk - 1u) / waves_per_blk;
                if (al_gx > loss_cap) al_gx = loss_cap;
                if (al_gx == 0u) al_gx = 1u;
                void* ala[] = {
                    &a_mean_in, &c->d_std_param, &c->r_act, &c->r_logp, &c->r_mean, &c->r_std, &c->r_adv, &idx_u,
                    &d_mean_f32, &d_mean_tc, &c->actor[3].db, &c->d_dstd,
                    &surr_u, &ent_u, &kl_u,
                    &M_u, &A, &c->act_pad, &clip_param, &ent_coef, &gsc, &bf32_flags, &MB
                };
                if (l1d(c, c->k_actor_loss, al_gx, 256u, ala) != 0) return -1;
                size_t pa2 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(1, pa1, pa2);

                // 1c. Actor Backward IMMEDIATELY while a_h0/h1/h2 & c_xnorm are 100% HOT in L2 cache!
                if (use_fp8_bwd_u) {
                    const uint8_t* x_null = nullptr;
                    const float* xsl_null = nullptr;
                    float* db_null = nullptr;
                    float* sl7 = fp8_slot(c, 7);
                    const bool fused_a3 = ((M_u & 3u) == 0u && (c->act_pad & 3u) == 0u);
                    uint8_t* a3_t_out = fused_a3 ? c->d_fp8_t_b : nullptr;
                    int32_t dy_e4 = dy_is_e4m3;
                    void* ca[] = {&c->d_tc_b, &x_null, &xsl_null, &c->d_fp8_b, &a3_t_out, &db_null, &sl7, &M_u, &c->act_pad, &dy_e4};
                    if (fused_a3) {
                        if (l2d(c, c->k_fp8_elu_bwd_e5m2, (c->act_pad + 127u) / 128u, (M_u + 127u) / 128u, 32u, 8u, ca) != 0) return -1;
                    } else {
                        uint32_t gx, gy, bx, by;
                        pick_2d_block(c->act_pad >> 3, M_u, ctx_target_split_blks(c), gx, gy, bx, by);
                        if (l2d(c, c->k_fp8_elu_bwd_e5m2, gx, gy, bx, by, ca) != 0) return -1;
                    }
                    uint8_t* cur_dy_f8 = c->d_fp8_b;
                    uint8_t* alt_dy_f8 = c->d_fp8_a;
                    bool cur_dy_t = fused_a3;
                    if (run_bwd_layer_fp8(c, c->a_h2_fp8, fp8_write_t ? c->a_h2_fp8_t : nullptr, fp8_slot(c, 3), c->actor[3], M_u, true,  true,  c->actor[2].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 7),  fp8_slot(c, 8),  0u,            accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                    if (run_bwd_layer_fp8(c, c->a_h1_fp8, fp8_write_t ? c->a_h1_fp8_t : nullptr, fp8_slot(c, 2), c->actor[2], M_u, true,  true,  c->actor[1].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 8),  fp8_slot(c, 9),  0u,            accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                    if (l0_bf16) {
                        if (run_bwd_layer_fp8(c, c->a_h0_fp8, fp8_write_t ? c->a_h0_fp8_t : nullptr, fp8_slot(c, 1), c->actor[1], M_u, true, false, c->actor[0].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 9), nullptr, 0u, accum, dy_is_e4m3, fp8_write_t, c->a_h0_tc, c->d_tc_b) != 0) return -1;
                        bool dy_tc0 = true, next_db0 = false;
                        uint16_t* cur_tc0 = c->d_tc_b;
                        uint16_t* alt_tc0 = c->d_tc_a;
                        if (run_bwd_layer(c, nullptr, c->a_xnorm, actor_x_tc, c->actor[0], nullptr, M_u, false, 0, true, nullptr, next_db0, dy_tc0, cur_tc0, alt_tc0, actor_ldx_bwd, accum) != 0) return -1;
                    } else {
                        if (run_bwd_layer_fp8(c, c->a_h0_fp8, fp8_write_t ? c->a_h0_fp8_t : nullptr, fp8_slot(c, 1), c->actor[1], M_u, true,  false, c->actor[0].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 9),  fp8_slot(c, 10), 0u,            accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                        if (!obs_t_ready && alias_ac_bwd && c->d_fp8_obs_t != nullptr) {
                            const bool vec_obs = ((M_u & 3u) == 0u && (c->critic_pad & 3u) == 0u);
                            void* tobs[] = {&c->c_xnorm_fp8, &c->d_fp8_obs_t, &M_u, &c->critic_pad, &c->critic_pad};
                            if (l2d(c, c->k_fp8_transpose_u8, vec_obs ? ((c->critic_pad + 127u) / 128u) : ((c->critic_pad + 31u) / 32u),
                                    vec_obs ? ((M_u + 127u) / 128u) : ((M_u + 31u) / 32u), 32u, 8u, tobs) != 0) return -1;
                            obs_t_ready = true;
                        }
                        if (run_bwd_layer_fp8(c, actor_x_fp8, obs_t_ready ? c->d_fp8_obs_t : nullptr, fp8_slot(c, 0), c->actor[0], M_u, false, false, nullptr,        cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 10), nullptr,         actor_ldx_bwd, accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                    }
                } else {
                    bool dy_tc = actor_loss_tc;
                    bool db_pre = true, next_db_pre = false;
                    uint16_t* cur_dy_tc = c->d_tc_b;
                    uint16_t* alt_dy_tc = c->d_tc_a;
                    if (run_bwd_layer(c, c->a_dout, c->a_h2,    c->a_h2_tc,    c->actor[3], c->a_dh2, M_u, true,  act_m, db_pre, c->actor[2].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->a_dh2,  c->a_h1,    c->a_h1_tc,    c->actor[2], c->a_dh1, M_u, true,  act_m, db_pre, c->actor[1].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->a_dh1,  c->a_h0,    c->a_h0_tc,    c->actor[1], c->a_dh0, M_u, true,  act_m, db_pre, c->actor[0].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->a_dh0,  c->a_xnorm, actor_x_tc,    c->actor[0], nullptr,  M_u, false, 0,     db_pre, nullptr,        next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, actor_ldx_bwd, accum) != 0) return -1;
                }
                size_t pa3 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(2, pa2, pa3);

                // 2a. Critic Forward IMMEDIATELY reusing hot L2 hidden pyramid & c_xnorm!
                if (use_fp8_fwd_u) {
                    if (run_critic_fwd_fp8(c, M_u, fp8_write_t, fp8_write_bf16, l0_bf16) != 0) return -1;
                } else {
                    if (run_critic_fwd_only(c, M_u, nullptr) != 0) return -1;
                }
                size_t pc1 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(0, pa3, pc1);

                // 2b. Critic Loss (exact FP32 loss, val_coef scaled by M_u / MB!)
                float val_coef_u = val_coef * (static_cast<float>(M_u) / static_cast<float>(MB));
                float* vloss_u = c->d_vloss_b + u_off;
                uint32_t cl_gx = (M_u + 255u) / 256u;
                if (cl_gx > loss_cap) cl_gx = loss_cap;
                if (cl_gx == 0u) cl_gx = 1u;
                void* cla[] = {
                    &c->c_out, &c->r_val, &c->r_ret, &idx_u, &c->c_dout, &c->critic[3].db, &vloss_u,
                    &M_u, &clip_param, &val_coef_u, &use_clipped_val
                };
                if (l1d(c, c->k_critic_loss, cl_gx, 256u, cla) != 0) return -1;
                size_t pc2 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(1, pc1, pc2);

                // 2c. Critic Backward IMMEDIATELY while c_h0/h1/h2 & c_xnorm are 100% HOT in L2 cache!
                if (use_fp8_bwd_u) {
                    uint32_t K3 = c->critic[3].in_pad;
                    if (!accum) {
                        c->gpu->memset_async(c->critic[3].dW, 0, static_cast<size_t>(K3) * sizeof(float), c->stream);
                        c->gpu->memset_async(c->critic[2].db, 0, static_cast<size_t>(K3) * sizeof(float), c->stream);
                    }
                    float* xsl6 = fp8_slot(c, 6);
                    float* dsl11 = fp8_slot(c, 11);
                    int32_t dy_e4 = dy_is_e4m3;
                    uint32_t gx, gy, bx, by;
                    pick_2d_block(K3 >> 2, M_u, ctx_target_split_blks(c), gx, gy, bx, by);
                    void* fa[] = {&c->c_dout, &c->critic[3].W, &c->a_h2_fp8, &xsl6, &c->critic[3].dW, &c->d_fp8_b, &c->critic[2].db, &dsl11, &M_u, &K3, &dy_e4};
                    if (l2d(c, c->k_fp8_bwd_n1_fused, gx, gy, bx, by, fa) != 0) return -1;
                    uint8_t* cur_dy_f8 = c->d_fp8_b;
                    uint8_t* alt_dy_f8 = c->d_fp8_a;
                    bool cur_dy_t = false;
                    if (run_bwd_layer_fp8(c, c->a_h1_fp8,    fp8_write_t ? c->a_h1_fp8_t : nullptr, fp8_slot(c, 5), c->critic[2], M_u, true,  true,  c->critic[1].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 11), fp8_slot(c, 12), 0u, accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                    if (l0_bf16) {
                        if (run_bwd_layer_fp8(c, c->a_h0_fp8, fp8_write_t ? c->a_h0_fp8_t : nullptr, fp8_slot(c, 4), c->critic[1], M_u, true, false, c->critic[0].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 12), nullptr, 0u, accum, dy_is_e4m3, fp8_write_t, c->c_h0_tc, c->d_tc_b) != 0) return -1;
                        bool dy_tc0 = true, next_db0 = false;
                        uint16_t* cur_tc0 = c->d_tc_b;
                        uint16_t* alt_tc0 = c->d_tc_a;
                        if (run_bwd_layer(c, nullptr, c->c_xnorm, c->c_xnorm_tc, c->critic[0], nullptr, M_u, false, 0, true, nullptr, next_db0, dy_tc0, cur_tc0, alt_tc0, 0u, accum) != 0) return -1;
                    } else {
                        if (run_bwd_layer_fp8(c, c->a_h0_fp8,    fp8_write_t ? c->a_h0_fp8_t : nullptr, fp8_slot(c, 4), c->critic[1], M_u, true,  false, c->critic[0].db, cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 12), fp8_slot(c, 13), 0u, accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                        if (run_bwd_layer_fp8(c, c->c_xnorm_fp8, obs_t_ready ? c->d_fp8_obs_t : nullptr, fp8_slot(c, 0), c->critic[0], M_u, false, false, nullptr,         cur_dy_f8, alt_dy_f8, cur_dy_t, fp8_slot(c, 13), nullptr,         0u, accum, dy_is_e4m3, fp8_write_t) != 0) return -1;
                    }
                    // Update delayed scales for slots 1..13 AFTER micro-batch finishes (slot 0 kept constant across all epochs!)
                    float* sl1 = fp8_slot(c, 1);
                    uint32_t ns13 = 13u;
                    void* ua[] = {&sl1, &ns13};
                    if (l1d(c, c->k_fp8_update_scales, 1u, 32u, ua) != 0) return -1;
                } else {
                    bool dy_tc = false;
                    bool db_pre = true;
                    bool next_db_pre = false;
                    uint16_t* cur_dy_tc = c->d_tc_b;
                    uint16_t* alt_dy_tc = c->d_tc_a;
                    if (run_bwd_layer(c, c->c_dout, c->c_h2,    c->c_h2_tc,    c->critic[3], c->c_dh2, M_u, true,  act_m, db_pre, c->critic[2].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->c_dh2,  c->c_h1,    c->c_h1_tc,    c->critic[2], c->c_dh1, M_u, true,  act_m, db_pre, c->critic[1].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->c_dh1,  c->c_h0,    c->c_h0_tc,    c->critic[1], c->c_dh0, M_u, true,  act_m, db_pre, c->critic[0].db, next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    db_pre = next_db_pre;
                    if (run_bwd_layer(c, c->c_dh0,  c->c_xnorm, c->c_xnorm_tc, c->critic[0], nullptr,  M_u, false, 0,     db_pre, nullptr,         next_db_pre, dy_tc, cur_dy_tc, alt_dy_tc, 0u, accum) != 0) return -1;
                    if (use_fp8_fwd_u) {
                        float* sl1 = fp8_slot(c, 1);
                        uint32_t ns6 = 6u;
                        void* ua[] = {&sl1, &ns6};
                        if (l1d(c, c->k_fp8_update_scales, 1u, 32u, ua) != 0) return -1;
                    }
                }
                size_t pc3 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(3, pc2, pc3);
            }

            if (mb_i + 1 == num_mb) {
                size_t pl0 = dprof ? dprof->mark() : 0;
                void* rma[] = {&c->d_surr_b, &c->d_vloss_b, &c->d_ent_b, &c->d_kl_b, &c->d_mean4, &MB};
                if (l1d(c, c->k_red_mean4, 1, 256, rma) != 0) return -1;
                size_t pl1 = dprof ? dprof->mark() : 0;
                if (dprof) dprof->add(1, pl0, pl1);
            }

            // 4. Fused Multi-Tensor Grad-Norm + AdamW (4 launches instead of 34!)
            size_t p4 = dprof ? dprof->mark() : 0;
            if (graph_mode) {
                uint32_t m1 = 1u, arg0 = 0u;
                void* sa[] = {&c->d_ppo_state, &c->d_lr, &m1, &arg0, &beta1, &beta2};
                if (l1d(c, c->k_ppo_step_state, 1u, 32u, sa) != 0) return -1;
                if (run_multi_adamw_update(c, max_grad_norm, lr, beta1, beta2, adam_eps, weight_decay, -1.0f, -1.0f) != 0) return -1;
            } else {
                c->adam_step += 1;
                double s = static_cast<double>(c->adam_step);
                float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), s)));
                float bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), s)));
                if (run_multi_adamw_update(c, max_grad_norm, lr, beta1, beta2, adam_eps, weight_decay, bc1, bc2) != 0) return -1;
            }
            size_t p5 = dprof ? dprof->mark() : 0;
            if (dprof) dprof->add(4, p4, p5);
        }

        // Always accumulate per-epoch mean4 into d_mean4_acc (and adapt d_lr iff do_adapt_ep != 0)
        {
            int32_t da = do_adapt_ep;
            void* ka[] = {&c->d_mean4, &c->d_mean4_acc, &c->d_lr, &desired_kl, &da};
            if (l1d(c, c->k_adaptive_kl, 1u, 32u, ka) != 0) return -1;
        }
    }

    // Update FP8 slot 0 (r_cobs) delayed scale AFTER all epochs finish reading r_cobs_fp8!
    if (use_fp8_iter && !l0_bf16) {
        float* sl0 = fp8_slot(c, 0);
        uint32_t ns1 = 1u;
        void* u0[] = {&sl0, &ns1};
        if (l1d(c, c->k_fp8_update_scales, 1u, 32u, u0) != 0) return -1;
    }

    // 6. ObsNorm Update: reuse fused Chan partials from prenorm_cobs_tc_and_stats_f32 when ready (0 extra r_cobs read!)
    size_t po0 = dprof ? dprof->mark() : 0;
    int rc_obs = 0;
    if (c->use_obs_norm && TN > 0u) {
        uint32_t Da = c->actor_norm.dim, Dc = c->critic_norm.dim;
        if (fused_onorm_ready) {
            float* p_mean = c->d_onorm_scratch;
            float* p_m2   = c->d_onorm_scratch + static_cast<size_t>(onorm_split_m) * Dc;
            float* p_cnt  = c->d_onorm_scratch + static_cast<size_t>(2u * onorm_split_m) * Dc;
            if (graph_mode) {
                void* a2[] = {
                    &p_mean, &p_m2, &p_cnt,
                    &c->actor_norm.mean, &c->actor_norm.var, &c->actor_norm.std_v,
                    &c->critic_norm.mean, &c->critic_norm.var, &c->critic_norm.std_v,
                    &c->d_ppo_state, &onorm_split_m, &Da, &Dc
                };
                rc_obs = l1d(c, c->k_obs_norm_fin_dev, (Dc + 255u) / 256u, 256u, a2);
                if (rc_obs == 0) {
                    uint32_t m2 = 2u;
                    float z0 = 0.0f;
                    void* s2[] = {&c->d_ppo_state, &c->d_lr, &m2, &TN, &z0, &z0};
                    rc_obs = l1d(c, c->k_ppo_step_state, 1u, 32u, s2);
                }
            } else {
                uint64_t pa = c->actor_norm.count, pc = c->critic_norm.count;
                void* a2[] = {
                    &p_mean, &p_m2, &p_cnt,
                    &c->actor_norm.mean, &c->actor_norm.var, &c->actor_norm.std_v,
                    &c->critic_norm.mean, &c->critic_norm.var, &c->critic_norm.std_v,
                    &onorm_split_m, &Da, &Dc, &pa, &pc
                };
                rc_obs = l1d(c, c->k_obs_norm_fin, (Dc + 255u) / 256u, 256u, a2);
                if (rc_obs == 0) {
                    c->actor_norm.count += TN;
                    c->critic_norm.count += TN;
                }
            }
        } else if (graph_mode) {
            uint32_t gx = (Dc + 31u) / 32u;
            uint32_t split_m = (TN >= 2048u) ? 32u : ((TN >= 512u) ? 8u : 1u);
            size_t per_s = static_cast<size_t>(2u * Dc + 1u);
            uint32_t max_s = (per_s > 0 && c->dw_scratch_cap >= per_s) ? static_cast<uint32_t>(c->dw_scratch_cap / per_s) : 1u;
            if (split_m > max_s) split_m = max_s;
            if (split_m < 1u) split_m = 1u;
            float* p_mean = c->d_dw_scratch;
            float* p_m2   = c->d_dw_scratch + static_cast<size_t>(split_m) * Dc;
            float* p_cnt  = c->d_dw_scratch + static_cast<size_t>(2u * split_m) * Dc;
            void* a1[] = {&c->r_cobs, &p_mean, &p_m2, &p_cnt, &TN, &Dc};
            rc_obs = l2d(c, c->k_obs_norm_part, gx, split_m, 32u, 8u, a1);
            if (rc_obs == 0) {
                void* a2[] = {
                    &p_mean, &p_m2, &p_cnt,
                    &c->actor_norm.mean, &c->actor_norm.var, &c->actor_norm.std_v,
                    &c->critic_norm.mean, &c->critic_norm.var, &c->critic_norm.std_v,
                    &c->d_ppo_state, &split_m, &Da, &Dc
                };
                rc_obs = l1d(c, c->k_obs_norm_fin_dev, (Dc + 255u) / 256u, 256u, a2);
            }
            if (rc_obs == 0) {
                uint32_t m2 = 2u;
                float z0 = 0.0f;
                void* s2[] = {&c->d_ppo_state, &c->d_lr, &m2, &TN, &z0, &z0};
                rc_obs = l1d(c, c->k_ppo_step_state, 1u, 32u, s2);
            }
        } else {
            rc_obs = run_obs_norm_update_fast(c, TN);
        }
    }
    size_t po1 = dprof ? dprof->mark() : 0;
    if (dprof) dprof->add(5, po0, po1);
    return rc_obs;
}

// Shared v4.3/v6.0 Turbo Multi-Epoch PPO Update with optional Static Full-PPO GPU Graph Capture!
static int run_ppo_epochs_v43(
    HyperSimTrainerCtx* c,
    uint32_t TN,
    int32_t num_epochs, int32_t num_mb,
    float clip_param, float val_coef, float ent_coef,
    int32_t use_clipped_val, float max_grad_norm,
    float lr, int32_t adaptive_kl, float desired_kl,
    float beta1, float beta2, float adam_eps, float weight_decay,
    PpoDetailProf* dprof = nullptr)
{
    if (num_mb < 1) num_mb = 1;
    uint32_t MB = TN / static_cast<uint32_t>(num_mb);
    if (MB == 0u) { num_mb = 1; MB = TN; }
    if (MB > c->max_mb) {
        num_mb = static_cast<int32_t>((TN + c->max_mb - 1u) / c->max_mb);
        MB = TN / static_cast<uint32_t>(num_mb);
    }

    // 1-thread GPU init BEFORE graph capture/launch (do_adapt = -1): zeroes d_mean4_acc & sets *d_lr = lr!
    {
        int32_t init_mode = -1;
        void* ia[] = {&c->d_mean4, &c->d_mean4_acc, &c->d_lr, &lr, &init_mode};
        if (l1d(c, c->k_adaptive_kl, 1u, 32u, ia) != 0) return -1;
    }

    // Runtime FP8 selector (supports explicit HYPERSIM_PPO_PRECISION override)
    char prec_buf[32] = {};
    const char* prec_env = hs_get_env("HYPERSIM_PPO_PRECISION", prec_buf, sizeof(prec_buf));
    int fp8_mode = 0;
    if (prec_env) {
        if (std::strcmp(prec_env, "fp8") == 0 || std::strcmp(prec_env, "FP8") == 0) fp8_mode = 1;
        else if (std::strcmp(prec_env, "fp8_e4m3") == 0 || std::strcmp(prec_env, "FP8_E4M3") == 0) fp8_mode = 2;
        else if ((std::strcmp(prec_env, "fp8_bf16") == 0 || std::strcmp(prec_env, "FP8_BF16") == 0) && c->use_bf16) fp8_mode = 3;
        else if ((std::strcmp(prec_env, "fp8_l0bf16") == 0 || std::strcmp(prec_env, "FP8_L0BF16") == 0) && c->use_bf16) fp8_mode = 4;
    }
    const bool use_fp8_iter = (fp8_mode != 0) && c->has_fp8_tc && c->r_cobs_fp8 != nullptr &&
                              c->obs_norms_equal && c->obs_dim <= c->critic_dim &&
                              ((c->critic_pad & 15u) == 0u);
    const bool l0_bf16 = use_fp8_iter && (fp8_mode == 4);
    const int32_t dy_is_e4m3 = (fp8_mode == 2 || fp8_mode == 4) ? 1 : 0;
    if (use_fp8_iter && (fp8_mode == 1 || fp8_mode == 2 || fp8_mode == 4) && (dy_is_e4m3 != 0) != c->fp8_grad_e4m3_inited) {
        uint32_t init_n = 14u | 0x80000000u | (dy_is_e4m3 ? 0x40000000u : 0u);
        void* ia[] = {&c->d_fp8_slots, &init_n};
        if (l1d(c, c->k_fp8_update_scales, 1u, 32u, ia) != 0) return -1;
        c->fp8_grad_e4m3_inited = (dy_is_e4m3 != 0);
    }

    // Auto-tune L2/Infinity-Cache-resident micro-batch size using per-architecture tuning matrix (overridable via env)
    uint32_t micro_mb = MB;
    if (c->use_tc) {
        uint32_t def_micro = (c->arch_tun.ppo_micro_mb >= 256u) ? c->arch_tun.ppo_micro_mb : MB;
        char menv_buf[32] = {};
        const char* menv = hs_get_env("HYPERSIM_PPO_MICRO_MB", menv_buf, sizeof(menv_buf));
        if (menv) {
            int mv = std::atoi(menv);
            def_micro = (mv > 0) ? static_cast<uint32_t>(mv) : MB;
        }
        if (def_micro >= 256u && def_micro < MB) micro_mb = def_micro;
    }
    if (use_fp8_iter && c->fp8_mb_cap >= 16u && micro_mb > c->fp8_mb_cap) {
        micro_mb = c->fp8_mb_cap;
    }

    // Full-PPO Static CUDA/HIP Graph capture & 1-call replay (zero CPU launch overhead across all epochs!)
    const bool can_ppo_graph = (dprof == nullptr) && c->use_graph && !c->ppo_graph_failed && c->gpu->has_graphs() &&
                               ((!c->use_blas) || c->ppo_blas_warmed) &&
                               (c->k_ppo_step_state != nullptr) && (c->k_gen_perm_dev != nullptr) &&
                               (c->k_obs_norm_fin_dev != nullptr) && (c->d_ppo_state != nullptr);
    if (can_ppo_graph) {
        const bool need_cap = (c->ppo_graph_exec == nullptr) ||
                              (c->pg_TN != TN) || (c->pg_micro_mb != micro_mb) ||
                              (c->pg_epochs != num_epochs) || (c->pg_num_mb != num_mb) ||
                              (c->pg_clip_val != use_clipped_val) || (c->pg_adapt_kl != adaptive_kl) ||
                              (c->pg_fp8_mode != fp8_mode) || (c->pg_act_mode != c->ppo_act_mode) ||
                              (c->pg_obs_eq != c->obs_norms_equal) || (c->pg_use_onorm != c->use_obs_norm) ||
                              (c->pg_clip != clip_param) || (c->pg_vcoef != val_coef) || (c->pg_ecoef != ent_coef) ||
                              (c->pg_mgn != max_grad_norm) || (c->pg_dkl != desired_kl) ||
                              (c->pg_b1 != beta1) || (c->pg_b2 != beta2) || (c->pg_aeps != adam_eps) || (c->pg_wd != weight_decay);
        if (need_cap) {
            invalidate_ppo_graph(c);
            sync_ppo_state_h2d(c);
            if (c->gpu->stream_begin_capture(c->stream)) {
                int cap_rc = emit_ppo_epochs_body(c, TN, MB, micro_mb, num_epochs, num_mb,
                                                  clip_param, val_coef, ent_coef, use_clipped_val, max_grad_norm,
                                                  lr, adaptive_kl, desired_kl, beta1, beta2, adam_eps, weight_decay,
                                                  fp8_mode, use_fp8_iter, l0_bf16, dy_is_e4m3, true, nullptr);
                void* graph = nullptr;
                bool end_ok = c->gpu->stream_end_capture(c->stream, graph);
                if (cap_rc == 0 && end_ok && graph) {
                    void* exec = nullptr;
                    if (c->gpu->graph_instantiate(exec, graph) && exec) {
                        c->ppo_graph_exec = exec;
                        c->pg_TN = TN; c->pg_micro_mb = micro_mb;
                        c->pg_epochs = num_epochs; c->pg_num_mb = num_mb;
                        c->pg_clip_val = use_clipped_val; c->pg_adapt_kl = adaptive_kl;
                        c->pg_fp8_mode = fp8_mode; c->pg_act_mode = c->ppo_act_mode;
                        c->pg_obs_eq = c->obs_norms_equal; c->pg_use_onorm = c->use_obs_norm;
                        c->pg_clip = clip_param; c->pg_vcoef = val_coef; c->pg_ecoef = ent_coef;
                        c->pg_mgn = max_grad_norm; c->pg_dkl = desired_kl;
                        c->pg_b1 = beta1; c->pg_b2 = beta2; c->pg_aeps = adam_eps; c->pg_wd = weight_decay;
                    } else {
                        c->ppo_graph_failed = true;
                    }
                } else {
                    c->ppo_graph_failed = true;
                }
                if (graph) c->gpu->graph_destroy(graph);
            } else {
                c->ppo_graph_failed = true;
            }
        }
        if (c->ppo_graph_exec && !c->ppo_graph_failed) {
            if (c->gpu->graph_launch(c->ppo_graph_exec, c->stream)) {
                c->adam_step += static_cast<uint64_t>(num_epochs) * static_cast<uint64_t>(num_mb);
                if (c->use_obs_norm && TN > 0u) {
                    c->actor_norm.count += TN;
                    c->critic_norm.count += TN;
                }
                c->w_tc_dirty = true;
                c->w_fp8_dirty = true;
                return 0;
            }
            c->ppo_graph_failed = true;
        }
    }

    int rc = emit_ppo_epochs_body(c, TN, MB, micro_mb, num_epochs, num_mb,
                                  clip_param, val_coef, ent_coef, use_clipped_val, max_grad_norm,
                                  lr, adaptive_kl, desired_kl, beta1, beta2, adam_eps, weight_decay,
                                  fp8_mode, use_fp8_iter, l0_bf16, dy_is_e4m3, false, dprof);
    if (rc == 0) c->ppo_blas_warmed = true;
    return rc;
}


// ============================================================================
// 100% VRAM-RESIDENT, ZERO-MEMCPY FULL PPO ITERATION (with cuBLAS-safe GPU Graph!)
// ============================================================================

HST_EXPORT void* hstr_ppo_create(
    const char* module_path, const char* backend_pref, int req_dev,
    uint32_t B, uint32_t T,
    uint32_t obs_dim, uint32_t critic_dim, uint32_t act_dim,
    uint32_t h0, uint32_t h1, uint32_t h2,
    uint32_t max_mb, int32_t use_obs_norm, uint64_t seed)
{
    if (!module_path || B == 0 || T == 0 || obs_dim == 0 || critic_dim < obs_dim || act_dim == 0 || h0 == 0 || h1 == 0 || h2 == 0) return nullptr;
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_pref ? backend_pref : "auto", req_dev, dev_name, err);
    if (!gpu) { std::fprintf(stderr, "[hstr_ppo_create] create_gpu_backend failed: %s\n", err.c_str()); return nullptr; }

    auto* c = new HyperSimTrainerCtx();
    c->dev_prof = gpu->device_profile();
    c->arch_tun = gpu_sim::query_arch_tuning(c->dev_prof, gpu->l2_cache_bytes());
    c->backend_name = gpu->backend_name();
    c->use_blas = (c->dev_prof.has_vendor_blas != 0);
    c->use_tc   = c->use_blas || (c->dev_prof.has_fp16_tc != 0);
    c->use_bf16 = (c->dev_prof.has_bf16_tc != 0 && c->use_blas);
    c->device_name = dev_name + " [" + std::string(c->dev_prof.blas_name) + ", " + std::string(c->arch_tun.arch_tag) + "]";
    c->gpu = std::move(gpu);
    c->use_graph = detect_use_graph_env();
    c->ppo_act_mode = detect_ppo_act_mode();
    c->B = B; c->T = T; c->obs_dim = obs_dim; c->critic_dim = critic_dim; c->act_dim = act_dim;
    c->h0 = h0; c->h1 = h1; c->h2 = h2;
    c->obs_pad = align16(obs_dim); c->critic_pad = align16(critic_dim);
    c->h0_pad = align16(h0); c->h1_pad = align16(h1); c->h2_pad = align16(h2);
    c->act_pad = (act_dim == 1u) ? 1u : align16(act_dim);
    c->max_mb = (max_mb > 0u) ? max_mb : c->dev_prof.recommended_max_mb;
    if (c->max_mb == 0u) c->max_mb = 4096u;
    if (c->max_mb > 262144u) c->max_mb = 262144u;
    c->use_obs_norm = (use_obs_norm != 0);
    c->obs_norms_equal = true;
    c->perm_rng = seed ^ 0x9E3779B97F4A7C15ULL;

    if (!c->gpu->create_stream(c->stream) || !c->gpu->load_module(module_path, c->mod)) {
        if (c->stream) c->gpu->destroy_stream(c->stream);
        delete c; return nullptr;
    }
    if (c->use_blas && !c->gpu->blas_set_stream(c->stream)) {
        c->use_blas = false;
        c->use_bf16 = false;
    }

    auto gk = [&](void*& fn, const char* nm) { return c->gpu->get_function(c->mod, nm, fn); };
    bool okk =
        gk(c->k_rng_norm, "hypersim_rng_normal_f32") &&
        gk(c->k_gen_perm, "hypersim_gen_perm_f32") &&
        gk(c->k_sgemm_nt, "sgemm_nt_bias_act_f32") &&
        gk(c->k_sgemm_nn_dx, "sgemm_nn_bwd_dx_f32") &&
        gk(c->k_sgemm_tn_dw, "sgemm_tn_bwd_dw_f32") &&
        gk(c->k_hgemm_nt, "hgemm_nt_bias_act_tc_f16") &&
        gk(c->k_hgemm_nn_dx, "hgemm_nn_bwd_dx_tc_f16") &&
        gk(c->k_hgemm_tn_dw, "hgemm_tn_bwd_dw_tc_f16") &&
        gk(c->k_col_sum_tc, "reduce_col_sum_tc_f32") &&
        gk(c->k_cast_tc_2d, "cast_f32_to_tc_2d_pad_f32") &&
        gk(c->k_reduce_splitk_unpad, "reduce_splitk_unpad_f32") &&
        gk(c->k_add_bias_unpad, "add_bias_unpad_f32") &&
        gk(c->k_reduce_splitk, "reduce_splitk_f32") &&
        gk(c->k_add_bias_act, "add_bias_act_f32") &&
        gk(c->k_add_bias_act_tc, "add_bias_act_tc_f32") &&
        gk(c->k_elu_bwd_mul, "elu_bwd_mul_f32") &&
        gk(c->k_elu_bwd_mul_tc, "elu_bwd_mul_tc_f32") &&
        gk(c->k_gemv_n1, "gemv_nt_bias_n1_f32") &&
        gk(c->k_bwd_n1_dw, "bwd_n1_dw_f32") &&
        gk(c->k_bwd_n1_dx_elu_tc, "bwd_n1_dx_elu_tc_f32") &&
        gk(c->k_cast_f16, "cast_f32_to_f16_scaled_f32") &&
        gk(c->k_cast_bf16, "cast_f32_to_bf16_f32") &&
        gk(c->k_gather_norm_dual_tc, "gather_norm_dual_tc_f32") &&
        gk(c->k_gather_ppo_batch, "gather_ppo_batch_f32") &&
        gk(c->k_obs_norm_part, "obs_norm_partial_f32") &&
        gk(c->k_obs_norm_fin, "obs_norm_finalize_f32") &&
        gk(c->k_norm_adv_part, "normalize_adv_part_f32") &&
        gk(c->k_norm_adv_fin, "normalize_adv_finish_f32") &&
        gk(c->k_norm_adv_scale, "normalize_adv_scale_f32") &&
        gk(c->k_multi_gnorm, "multi_grad_sq_norm_f32") &&
        gk(c->k_multi_adamw, "multi_adamw_step_f32") &&
        gk(c->k_adaptive_kl, "ppo_adaptive_kl_update_f32") &&
        gk(c->k_col_sum, "reduce_col_sum_f32") &&
        gk(c->k_actor_loss, "ppo_actor_loss_grad_f32") &&
        gk(c->k_critic_loss, "ppo_critic_loss_grad_f32") &&
        gk(c->k_red_mean4, "reduce_mean_3_f32") &&
        gk(c->k_gae, "compute_gae_f32") &&
        gk(c->k_sample_logp, "actor_sample_and_logp_f32");
    if (!okk) { c->gpu->unload_module(c->mod); c->gpu->destroy_stream(c->stream); delete c; return nullptr; }
    c->gpu->get_function(c->mod, "bwd_n1_fused_tc_f32", c->k_bwd_n1_fused_tc);
    c->gpu->get_function(c->mod, "prenorm_cobs_to_tc_f32", c->k_prenorm_cobs_tc);
    c->gpu->get_function(c->mod, "gather_rows_u16_dual_f32", c->k_gather_u16_dual);
    c->gpu->get_function(c->mod, "prenorm_cobs_tc_and_stats_f32", c->k_prenorm_cobs_tc_stats);
    c->gpu->get_function(c->mod, "obs_norm_finalize_dev_f32", c->k_obs_norm_fin_dev);
    c->gpu->get_function(c->mod, "ppo_step_state_f32", c->k_ppo_step_state);
    c->gpu->get_function(c->mod, "hypersim_gen_perm_dev_f32", c->k_gen_perm_dev);
    c->gpu->get_function(c->mod, "fp8_gather_u8_dual_t_f32", c->k_fp8_gather_u8_dual_t);

    size_t Bs = B, TN = static_cast<size_t>(T) * B, MB = c->max_mb;
    c->actor_norm.dim = obs_dim; c->critic_norm.dim = critic_dim;
    size_t max_in_p = std::max<size_t>(std::max<size_t>(c->obs_pad, c->critic_pad), std::max<size_t>(c->h0_pad, c->h1_pad));
    size_t max_out_p = std::max<size_t>(std::max<size_t>(c->h0_pad, c->h1_pad), std::max<size_t>(c->h2_pad, c->act_pad));
    size_t max_dim_p = std::max<size_t>(max_in_p, max_out_p);
    size_t max_nk_p = std::max<size_t>(
        std::max<size_t>(static_cast<size_t>(c->h0_pad) * std::max(c->obs_pad, c->critic_pad), static_cast<size_t>(c->h1_pad) * c->h0_pad),
        std::max<size_t>(static_cast<size_t>(c->h2_pad) * c->h1_pad, static_cast<size_t>(c->act_pad) * c->h2_pad));
    c->dw_scratch_cap = std::max<size_t>(32u * max_nk_p, std::max<size_t>(1024u, 64u * (2u * critic_dim + 1u)));
    c->tc_a_cap = c->use_tc ? std::max<size_t>(MB * max_dim_p, max_nk_p) : 0;
    c->tc_b_cap = c->use_tc ? std::max<size_t>(MB * max_dim_p, max_nk_p) : 0;
    c->onorm_split_cap = 32u;
    const size_t onorm_scratch_sz = static_cast<size_t>(c->onorm_split_cap) * (2u * static_cast<size_t>(critic_dim) + 1u);
    const bool need_f32_hidden = (!c->use_tc);
    const size_t a_out_pad_sz = (c->use_blas && act_dim > 1u && c->act_pad != act_dim) ? (MB * c->act_pad) : 0;

    bool ok =
        alloc_dev(c, c->E.rng_state, Bs, false) &&
        alloc_dev(c, c->d_dw_scratch, c->dw_scratch_cap, true) &&
        alloc_dev(c, c->d_tc_a, c->tc_a_cap, true) && alloc_dev(c, c->d_tc_b, c->tc_b_cap, true) &&
        alloc_layer(c, c->actor[0], obs_dim, h0) && alloc_layer(c, c->actor[1], h0, h1) &&
        alloc_layer(c, c->actor[2], h1, h2) && alloc_layer(c, c->actor[3], h2, act_dim) &&
        alloc_layer(c, c->critic[0], critic_dim, h0) && alloc_layer(c, c->critic[1], h0, h1) &&
        alloc_layer(c, c->critic[2], h1, h2) && alloc_layer(c, c->critic[3], h2, 1u) &&
        alloc_dev(c, c->d_std_param, act_dim) && alloc_dev(c, c->d_dstd, act_dim) &&
        alloc_dev(c, c->d_mstd, act_dim) && alloc_dev(c, c->d_vstd, act_dim) &&
        alloc_dev(c, c->actor_norm.mean, obs_dim) && alloc_dev(c, c->actor_norm.var, obs_dim) && alloc_dev(c, c->actor_norm.std_v, obs_dim) &&
        alloc_dev(c, c->critic_norm.mean, critic_dim) && alloc_dev(c, c->critic_norm.var, critic_dim) && alloc_dev(c, c->critic_norm.std_v, critic_dim) &&
        alloc_dev(c, c->a_xnorm, c->use_tc ? 0 : MB*obs_dim, false) &&
        alloc_dev(c, c->a_h0, need_f32_hidden ? MB*c->h0_pad : 0, false) &&
        alloc_dev(c, c->a_h1, need_f32_hidden ? MB*c->h1_pad : 0, false) &&
        alloc_dev(c, c->a_h2, need_f32_hidden ? MB*c->h2_pad : 0, false) &&
        alloc_dev(c, c->a_out, MB*act_dim, true) && alloc_dev(c, c->a_out_pad, a_out_pad_sz, true) &&
        alloc_dev(c, c->a_dout, (!c->use_tc || act_dim == 1u) ? MB*act_dim : 0, false) &&
        alloc_dev(c, c->a_dh2, need_f32_hidden ? MB*c->h2_pad : 0, false) &&
        alloc_dev(c, c->a_dh1, need_f32_hidden ? MB*c->h1_pad : 0, false) &&
        alloc_dev(c, c->a_dh0, need_f32_hidden ? MB*c->h0_pad : 0, false) &&
        alloc_dev(c, c->a_dstd_rows, 0, false) &&
        alloc_dev(c, c->c_xnorm, c->use_tc ? 0 : MB*critic_dim, false) &&
        alloc_dev(c, c->c_out, MB, true) && alloc_dev(c, c->c_dout, MB, true) &&
        alloc_dev(c, c->a_xnorm_tc, c->use_tc ? MB*c->obs_pad : 0, false) &&
        alloc_dev(c, c->a_h0_tc,    c->use_tc ? MB*c->h0_pad : 0, false) &&
        alloc_dev(c, c->a_h1_tc,    c->use_tc ? MB*c->h1_pad : 0, false) &&
        alloc_dev(c, c->a_h2_tc,    c->use_tc ? MB*c->h2_pad : 0, false) &&
        alloc_dev(c, c->c_xnorm_tc, c->use_tc ? MB*c->critic_pad : 0, false) &&
        alloc_dev(c, c->d_surr_b, MB, false) && alloc_dev(c, c->d_ent_b, MB, false) &&
        alloc_dev(c, c->d_kl_b, MB, false) && alloc_dev(c, c->d_vloss_b, MB, false) &&
        alloc_dev(c, c->d_mean4, 4) && alloc_dev(c, c->d_mean4_acc, 4) && alloc_dev(c, c->d_lr, 4) &&
        alloc_dev(c, c->d_ppo_state, 8) && alloc_dev(c, c->d_onorm_scratch, onorm_scratch_sz, false) &&
        alloc_dev(c, c->d_actor_gnorm_sq, 1) && alloc_dev(c, c->d_critic_gnorm_sq, 1) &&
        alloc_dev(c, c->mb_act, 0, false) && alloc_dev(c, c->mb_old_logp, 0, false) &&
        alloc_dev(c, c->mb_old_mean, 0, false) && alloc_dev(c, c->mb_old_std, 0, false) &&
        alloc_dev(c, c->mb_old_val, 0, false) && alloc_dev(c, c->mb_adv, 0, false) && alloc_dev(c, c->mb_ret, 0, false) &&
        alloc_dev(c, c->d_perm, TN, false) &&
        alloc_dev(c, c->r_cobs, TN*critic_dim, false) &&
        alloc_dev(c, c->r_act, TN*act_dim, false) && alloc_dev(c, c->r_logp, TN, false) &&
        alloc_dev(c, c->r_mean, TN*act_dim, false) && alloc_dev(c, c->r_std, TN*act_dim, false) &&
        alloc_dev(c, c->r_val, TN, false) && alloc_dev(c, c->r_rew, TN, false) &&
        alloc_dev(c, c->r_done, TN, false) && alloc_dev(c, c->r_adv, TN, false) &&
        alloc_dev(c, c->r_ret, TN, false) && alloc_dev(c, c->r_last_val, Bs, false) &&
        alloc_dev(c, c->cur_cobs, Bs*critic_dim, false) &&
        alloc_dev(c, c->d_noise, Bs*act_dim, false) &&
        alloc_pin(c, c->h_mean4, 4) && alloc_pin(c, c->h_lr, 1);

    if (!ok) {
        for (void* p : c->dev_allocs) c->gpu->free_dev(p);
        for (void* p : c->pin_allocs) c->gpu->free_pinned(p);
        c->gpu->unload_module(c->mod); c->gpu->destroy_stream(c->stream); delete c; return nullptr;
    }
    // Share Actor/Critic hidden pyramid (Actor-Complete runs before Critic-Complete -> hot L2 reuse + VRAM savings!)
    c->c_h0 = c->a_h0; c->c_h1 = c->a_h1; c->c_h2 = c->a_h2;
    c->c_dh0 = c->a_dh0; c->c_dh1 = c->a_dh1; c->c_dh2 = c->a_dh2;
    c->c_h0_tc = c->a_h0_tc; c->c_h1_tc = c->a_h1_tc; c->c_h2_tc = c->a_h2_tc;
    if (c->use_tc && c->k_prenorm_cobs_tc && c->k_gather_u16_dual && (c->critic_pad & 7u) == 0u) {
        size_t need_bytes = TN * static_cast<size_t>(c->critic_pad) * sizeof(uint16_t);
        size_t vram_lim = (c->dev_prof.total_vram_bytes > 0) ? (c->dev_prof.total_vram_bytes * 70ULL / 100ULL) : 0ULL;
        if (vram_lim == 0ULL || (c->total_alloc_bytes + need_bytes) <= vram_lim) {
            alloc_dev(c, c->r_cobs_tc, TN * static_cast<size_t>(c->critic_pad), false);
        }
    }
    init_fp8_resources(c, TN, max_dim_p);

    std::vector<uint64_t> seeds(Bs);
    for (size_t i = 0; i < Bs; ++i) seeds[i] = (seed + 17ULL) ^ ((i + 1ULL) * 0x9E3779B97F4A7C15ULL);
    c->gpu->memcpy_h2d(c->E.rng_state, seeds.data(), Bs * sizeof(uint64_t));
    std::vector<float> ones(std::max(obs_dim, critic_dim), 1.0f);
    c->gpu->memcpy_h2d(c->actor_norm.var, ones.data(), obs_dim * sizeof(float));
    c->gpu->memcpy_h2d(c->actor_norm.std_v, ones.data(), obs_dim * sizeof(float));
    c->gpu->memcpy_h2d(c->critic_norm.var, ones.data(), critic_dim * sizeof(float));
    c->gpu->memcpy_h2d(c->critic_norm.std_v, ones.data(), critic_dim * sizeof(float));

    uint32_t acc = 0u, idx = 0u;
    for (int l = 0; l < 4; ++l) {
        uint32_t nw = c->actor[l].out_dim * c->actor[l].in_dim;
        c->actor_pb.p[idx] = c->actor[l].W; c->actor_pb.g[idx] = c->actor[l].dW;
        c->actor_pb.m[idx] = c->actor[l].mW; c->actor_pb.v[idx] = c->actor[l].vW;
        c->actor_pb.off[idx++] = acc; acc += nw;
        uint32_t nb = c->actor[l].out_dim;
        c->actor_pb.p[idx] = c->actor[l].b; c->actor_pb.g[idx] = c->actor[l].db;
        c->actor_pb.m[idx] = c->actor[l].mb; c->actor_pb.v[idx] = c->actor[l].vb;
        c->actor_pb.off[idx++] = acc; acc += nb;
    }
    c->actor_pb.p[idx] = c->d_std_param; c->actor_pb.g[idx] = c->d_dstd;
    c->actor_pb.m[idx] = c->d_mstd;      c->actor_pb.v[idx] = c->d_vstd;
    c->actor_pb.off[idx++] = acc; acc += act_dim;
    c->actor_pb.off[idx] = acc; c->actor_pb.count = idx;

    acc = 0u; idx = 0u;
    for (int l = 0; l < 4; ++l) {
        uint32_t nw = c->critic[l].out_dim * c->critic[l].in_dim;
        c->critic_pb.p[idx] = c->critic[l].W; c->critic_pb.g[idx] = c->critic[l].dW;
        c->critic_pb.m[idx] = c->critic[l].mW; c->critic_pb.v[idx] = c->critic[l].vW;
        c->critic_pb.off[idx++] = acc; acc += nw;
        uint32_t nb = c->critic[l].out_dim;
        c->critic_pb.p[idx] = c->critic[l].b; c->critic_pb.g[idx] = c->critic[l].db;
        c->critic_pb.m[idx] = c->critic[l].mb; c->critic_pb.v[idx] = c->critic[l].vb;
        c->critic_pb.off[idx++] = acc; acc += nb;
    }
    c->critic_pb.off[idx] = acc; c->critic_pb.count = idx;
    c->w_tc_dirty = true;
    c->w_fp8_dirty = true;
    sync_ppo_state_h2d(c);
    c->gpu->sync_stream(c->stream);
    return c;
}

HST_EXPORT int hstr_ppo_act(
    void* h, const float* cobs_in, int32_t is_dev_ptr, uint32_t B_in, int32_t deterministic,
    float* out_act, float* out_logp, float* out_mean, float* out_std, float* out_val)
{
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c || !cobs_in || B_in == 0u || B_in > c->B) return -1;
    uint32_t A = c->act_dim;
    const float* d_in = cobs_in;
    if (!is_dev_ptr) {
        if (!c->gpu->memcpy_h2d_async(c->cur_cobs, cobs_in, static_cast<size_t>(B_in) * c->critic_dim * sizeof(float), c->stream)) return -1;
        d_in = c->cur_cobs;
    }
    for (uint32_t off = 0u; off < B_in; off += c->max_mb) {
        uint32_t chunk = ((B_in - off) < c->max_mb) ? (B_in - off) : c->max_mb;
        if (run_dual_obs_norm_and_fwd(c, d_in + static_cast<size_t>(off) * c->critic_dim, nullptr, chunk, true,
                                      c->r_mean + static_cast<size_t>(off) * A, c->r_val + off) != 0) return -1;
    }
    if (deterministic) {
        c->gpu->memcpy_d2d_async(c->r_act, c->r_mean, static_cast<size_t>(B_in) * A * sizeof(float), c->stream);
    } else {
        uint32_t blk = ctx_env_blk(c);
        uint32_t waves_per_blk = 256u / ctx_wave_size(c);
        void* na[] = {&c->E.rng_state, &c->d_noise, &B_in, &A};
        if (l1d(c, c->k_rng_norm, (B_in + blk - 1u) / blk, blk, na) != 0) return -1;
        void* sa[] = {&c->r_mean, &c->d_std_param, &c->d_noise, &c->r_act, &c->r_logp, &c->r_std, &B_in, &A};
        if (l1d(c, c->k_sample_logp, (B_in + waves_per_blk - 1u) / waves_per_blk, 256u, sa) != 0) return -1;
    }
    auto copy_out = [&](float* dst, const float* src, size_t cnt) -> bool {
        if (!dst) return true;
        return is_dev_ptr ? c->gpu->memcpy_d2d_async(dst, src, cnt * sizeof(float), c->stream)
                          : c->gpu->memcpy_d2h_async(dst, src, cnt * sizeof(float), c->stream);
    };
    if (!copy_out(out_act,  c->r_act,  static_cast<size_t>(B_in) * A)) return -1;
    if (!copy_out(out_logp, c->r_logp, static_cast<size_t>(B_in)))     return -1;
    if (!copy_out(out_mean, c->r_mean, static_cast<size_t>(B_in) * A)) return -1;
    if (!copy_out(out_std,  c->r_std,  static_cast<size_t>(B_in) * A)) return -1;
    if (!copy_out(out_val,  c->r_val,  static_cast<size_t>(B_in)))     return -1;
    c->gpu->sync_stream(c->stream);
    return 0;
}

HST_EXPORT int hstr_ppo_update(
    void* h,
    const float* r_cobs_in, const float* r_act_in, const float* r_logp_in,
    const float* r_mean_in, const float* r_std_in, const float* r_val_in,
    const float* r_rew_in,  const float* r_done_in, const float* last_cobs_in,
    int32_t is_dev_ptr, uint32_t T_in, uint32_t B_in,
    int32_t num_epochs, int32_t num_mb,
    float gamma, float lam, float clip_param, float val_coef, float ent_coef,
    int32_t use_clipped_val, float max_grad_norm,
    float* io_lr, int32_t adaptive_kl, float desired_kl,
    float beta1, float beta2, float adam_eps, float weight_decay,
    float* out_mean4)
{
    auto* c = static_cast<HyperSimTrainerCtx*>(h);
    if (!c || !io_lr || T_in == 0u || B_in == 0u || T_in > c->T || B_in > c->B) return -1;
    uint32_t TN = T_in * B_in, A = c->act_dim;
    auto copy_in = [&](float* dst, const float* src, size_t cnt) -> bool {
        return is_dev_ptr ? c->gpu->memcpy_d2d_async(dst, src, cnt * sizeof(float), c->stream)
                          : c->gpu->memcpy_h2d_async(dst, src, cnt * sizeof(float), c->stream);
    };
    if (!copy_in(c->r_cobs,   r_cobs_in,    static_cast<size_t>(TN) * c->critic_dim)) return -1;
    if (!copy_in(c->r_act,    r_act_in,     static_cast<size_t>(TN) * A)) return -1;
    if (!copy_in(c->r_logp,   r_logp_in,    static_cast<size_t>(TN))) return -1;
    if (!copy_in(c->r_mean,   r_mean_in,    static_cast<size_t>(TN) * A)) return -1;
    if (!copy_in(c->r_std,    r_std_in,     static_cast<size_t>(TN) * A)) return -1;
    if (!copy_in(c->r_val,    r_val_in,     static_cast<size_t>(TN))) return -1;
    if (!copy_in(c->r_rew,    r_rew_in,     static_cast<size_t>(TN))) return -1;
    if (!copy_in(c->r_done,   r_done_in,    static_cast<size_t>(TN))) return -1;
    if (!copy_in(c->cur_cobs, last_cobs_in, static_cast<size_t>(B_in) * c->critic_dim)) return -1;

    for (uint32_t off = 0u; off < B_in; off += c->max_mb) {
        uint32_t chunk = ((B_in - off) < c->max_mb) ? (B_in - off) : c->max_mb;
        if (run_dual_obs_norm_and_fwd(c, c->cur_cobs + static_cast<size_t>(off) * c->critic_dim, nullptr, chunk, false,
                                      nullptr, c->r_last_val + off) != 0) return -1;
    }
    void* ga[] = {&c->r_rew, &c->r_val, &c->r_done, &c->r_last_val, &c->r_adv, &c->r_ret, &T_in, &B_in, &gamma, &lam};
    if (l1d(c, c->k_gae, (B_in + 255u) / 256u, 256u, ga) != 0) return -1;
    if (run_normalize_adv_fast(c, TN) != 0) return -1;

    float lr = *io_lr;
    if (run_ppo_epochs_v43(c, TN, num_epochs, num_mb, clip_param, val_coef, ent_coef,
                           use_clipped_val, max_grad_norm, lr, adaptive_kl, desired_kl,
                           beta1, beta2, adam_eps, weight_decay) != 0) return -1;

    const bool use_akl = (adaptive_kl && desired_kl > 0.0f);
    c->gpu->memcpy_d2h_async(c->h_mean4, c->d_mean4_acc, 4 * sizeof(float), c->stream);
    if (use_akl) {
        c->gpu->memcpy_d2h_async(c->h_lr, c->d_lr, sizeof(float), c->stream);
    }
    c->gpu->sync_stream(c->stream);
    *io_lr = use_akl ? *c->h_lr : lr;
    if (out_mean4) {
        float inv = (num_epochs > 0) ? (1.0f / static_cast<float>(num_epochs)) : 0.0f;
        for (int k = 0; k < 4; ++k) out_mean4[k] = c->h_mean4[k] * inv;
    }
    return 0;
}
