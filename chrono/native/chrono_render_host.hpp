#pragma once

// ============================================================================
// Chrono V4.3 Headless Batched GPU Render2Sim2Real C-ABI (crender_*)
// ============================================================================
namespace {

constexpr uint32_t CRENDER_CAM_STRIDE_H  = 16u;
constexpr uint32_t CRENDER_DR_STRIDE_H   = 24u;
constexpr uint32_t CRENDER_GEOM_STRIDE_H = 20u;
constexpr uint32_t CRENDER_MAT_STRIDE_H  = 8u;

inline uint32_t crender_next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    x -= 1u;
    x |= x >> 1u;
    x |= x >> 2u;
    x |= x >> 4u;
    x |= x >> 8u;
    x |= x >> 16u;
    return x + 1u;
}

inline uint32_t crender_bvh_num_leaves(uint32_t n_tris) {
    uint32_t raw = (n_tris + 3u) / 4u;
    if (raw < 1u) raw = 1u;
    return crender_next_pow2(raw);
}

inline uint32_t crender_expand_bits_10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

inline uint32_t crender_morton3d_30(float nx, float ny, float nz) {
    auto quant10 = [](float c) -> uint32_t {
        float cl = std::min(std::max(c, 0.0f), 1.0f);
        float sc = std::floor(cl * 1024.0f);
        if (sc > 1023.0f) sc = 1023.0f;
        if (sc < 0.0f) sc = 0.0f;
        return static_cast<uint32_t>(sc);
    };
    return (crender_expand_bits_10(quant10(nx)) << 2u) |
           (crender_expand_bits_10(quant10(ny)) << 1u) |
            crender_expand_bits_10(quant10(nz));
}

void crender_morton_sort_tris(
    const float* verts_env0,
    uint32_t n_verts,
    const int32_t* tris_in,
    uint32_t n_tris,
    std::vector<int32_t>& tris_out)
{
    tris_out.resize(static_cast<size_t>(n_tris) * 3u);
    if (n_tris == 0u || !tris_in) return;
    if (n_tris <= 1u || !verts_env0 || n_verts == 0u) {
        std::memcpy(tris_out.data(), tris_in, static_cast<size_t>(n_tris) * 3u * sizeof(int32_t));
        return;
    }

    std::vector<float> cx(n_tris), cy(n_tris), cz(n_tris);
    float mnx =  1e30f, mny =  1e30f, mnz =  1e30f;
    float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
    for (uint32_t t = 0u; t < n_tris; ++t) {
        int32_t a = tris_in[t * 3u + 0u];
        int32_t b = tris_in[t * 3u + 1u];
        int32_t c = tris_in[t * 3u + 2u];
        float tx = 0.0f, ty = 0.0f, tz = 0.0f;
        if (a >= 0 && b >= 0 && c >= 0 &&
            static_cast<uint32_t>(a) < n_verts &&
            static_cast<uint32_t>(b) < n_verts &&
            static_cast<uint32_t>(c) < n_verts) {
            const float* va = verts_env0 + static_cast<size_t>(a) * 3u;
            const float* vb = verts_env0 + static_cast<size_t>(b) * 3u;
            const float* vc = verts_env0 + static_cast<size_t>(c) * 3u;
            tx = (va[0] + vb[0] + vc[0]) * (1.0f / 3.0f);
            ty = (va[1] + vb[1] + vc[1]) * (1.0f / 3.0f);
            tz = (va[2] + vb[2] + vc[2]) * (1.0f / 3.0f);
        }
        cx[t] = tx; cy[t] = ty; cz[t] = tz;
        if (tx < mnx) mnx = tx;
        if (ty < mny) mny = ty;
        if (tz < mnz) mnz = tz;
        if (tx > mxx) mxx = tx;
        if (ty > mxy) mxy = ty;
        if (tz > mxz) mxz = tz;
    }

    const float inv_ex = ((mxx - mnx) > 1e-8f) ? (1.0f / (mxx - mnx)) : 0.0f;
    const float inv_ey = ((mxy - mny) > 1e-8f) ? (1.0f / (mxy - mny)) : 0.0f;
    const float inv_ez = ((mxz - mnz) > 1e-8f) ? (1.0f / (mxz - mnz)) : 0.0f;

    struct MortonRec {
        uint32_t code;
        uint32_t idx;
    };
    std::vector<MortonRec> keys(n_tris);
    for (uint32_t t = 0u; t < n_tris; ++t) {
        keys[t] = {
            crender_morton3d_30((cx[t] - mnx) * inv_ex, (cy[t] - mny) * inv_ey, (cz[t] - mnz) * inv_ez),
            t
        };
    }
    std::sort(keys.begin(), keys.end(), [](const MortonRec& x, const MortonRec& y) {
        if (x.code != y.code) return x.code < y.code;
        return x.idx < y.idx;
    });

    for (uint32_t i = 0u; i < n_tris; ++i) {
        const uint32_t src = keys[i].idx;
        tris_out[i * 3u + 0u] = tris_in[src * 3u + 0u];
        tris_out[i * 3u + 1u] = tris_in[src * 3u + 1u];
        tris_out[i * 3u + 2u] = tris_in[src * 3u + 2u];
    }
}

struct ChronoRenderCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    std::string backend_name;
    std::string device_name;
    void* stream = nullptr;
    void* mod = nullptr;
    void* ev_sync = nullptr;

    void* k_mesh_aabb     = nullptr;
    void* k_rigid         = nullptr;
    void* k_mesh          = nullptr;
    void* k_post          = nullptr;
    void* k_bvh_refit     = nullptr;
    void* k_mesh_bvh      = nullptr;
    void* k_rigid_post    = nullptr;
    void* k_seg_init      = nullptr;
    void* k_seg_bboxes_3d = nullptr;

    uint32_t B = 0, n_cams = 0, width = 0, height = 0;
    uint32_t n_geoms = 0, cap_geoms = 0;
    uint32_t n_verts = 0, cap_verts = 0;
    uint32_t n_tris  = 0, cap_tris  = 0;
    uint32_t bvh_n_leaves = 0, cap_bvh_leaves = 0;
    uint32_t cap_seg_slots = 0;

    float*    d_cam_params = nullptr;
    float*    d_dr_params  = nullptr;
    float*    d_geom_data  = nullptr;
    float*    d_verts      = nullptr;
    int32_t*  d_tris       = nullptr;
    float*    d_mesh_mat   = nullptr;
    float*    d_mesh_aabb  = nullptr;
    float*    d_bvh_nodes  = nullptr;
    uint32_t* d_frame_seed = nullptr;

    float*    d_rgb_f32          = nullptr;
    float*    d_depth_f32        = nullptr;
    int32_t*  d_seg_i32          = nullptr;
    uint8_t*  d_rgb_u8           = nullptr;
    uint32_t* d_seg_bbox_scratch = nullptr;
    float*    d_seg_mom_scratch  = nullptr;

    uint32_t* h_frame_seed_pinned = nullptr;
    uint32_t  h_frame_seed_val    = 0u;
    float     h_mesh_mat_buf[CRENDER_MAT_STRIDE_H] = {};

    // Cached GPU Graph for render pipeline
    void*    render_graph_exec = nullptr;
    uint32_t g_n_geoms    = 0xFFFFFFFFu;
    uint32_t g_n_verts    = 0xFFFFFFFFu;
    uint32_t g_n_tris     = 0xFFFFFFFFu;
    uint32_t g_bvh_leaves = 0xFFFFFFFFu;
    int      g_enable_mesh = -1;
    int      g_enable_post = -1;
    int      g_use_bvh     = -1;
    int      g_write_hdr   = -1;
    bool     graph_failed  = false;

    const void* last_soft_handle = nullptr;
    bool synced_soft_topo = false;

    std::vector<void*> dev_allocs;
};

void crender_invalidate_graph(ChronoRenderCtx* ctx) {
    if (ctx && ctx->render_graph_exec) {
        ctx->gpu->sync_stream(ctx->stream);
        ctx->gpu->graph_exec_destroy(ctx->render_graph_exec);
        ctx->render_graph_exec = nullptr;
    }
}

template <typename T>
bool crender_realloc_dev(ChronoRenderCtx* ctx, T*& ptr, size_t count, bool zero = true) {
    if (ptr) {
        crender_invalidate_graph(ctx);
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
    if (count == 0u) return true;
    return v3_alloc_dev(ctx, ptr, count, zero);
}

bool crender_ensure_geoms(ChronoRenderCtx* ctx, uint32_t n_geoms) {
    if (n_geoms <= ctx->cap_geoms) return true;
    const size_t elems = static_cast<size_t>(ctx->B) * n_geoms * CRENDER_GEOM_STRIDE_H;
    if (!crender_realloc_dev(ctx, ctx->d_geom_data, elems, true)) {
        ctx->cap_geoms = 0u;
        ctx->n_geoms = 0u;
        return false;
    }
    ctx->cap_geoms = n_geoms;
    return true;
}

bool crender_ensure_verts(ChronoRenderCtx* ctx, uint32_t n_verts) {
    if (n_verts <= ctx->cap_verts) return true;
    const size_t elems = static_cast<size_t>(ctx->B) * n_verts * 3u;
    if (!crender_realloc_dev(ctx, ctx->d_verts, elems, true)) {
        ctx->cap_verts = 0u;
        ctx->n_verts = 0u;
        return false;
    }
    ctx->cap_verts = n_verts;
    return true;
}

bool crender_ensure_bvh_nodes(ChronoRenderCtx* ctx, uint32_t n_leaves) {
    if (n_leaves <= ctx->cap_bvh_leaves) return true;
    const size_t elems = static_cast<size_t>(ctx->B) * (static_cast<size_t>(n_leaves) * 2u) * 6u;
    if (!crender_realloc_dev(ctx, ctx->d_bvh_nodes, elems, true)) {
        ctx->cap_bvh_leaves = 0u;
        ctx->bvh_n_leaves = 0u;
        return false;
    }
    ctx->cap_bvh_leaves = n_leaves;
    return true;
}

bool crender_ensure_tris(ChronoRenderCtx* ctx, uint32_t n_tris) {
    if (n_tris > ctx->cap_tris) {
        const size_t elems = static_cast<size_t>(n_tris) * 3u;
        if (!crender_realloc_dev(ctx, ctx->d_tris, elems, true)) {
            ctx->cap_tris = 0u;
            ctx->n_tris = 0u;
            return false;
        }
        ctx->cap_tris = n_tris;
    }
    if (n_tris > 0u) {
        const uint32_t nl = crender_bvh_num_leaves(n_tris);
        if (!crender_ensure_bvh_nodes(ctx, nl)) return false;
    }
    return true;
}

bool crender_ensure_seg_scratch(ChronoRenderCtx* ctx, uint32_t total_slots) {
    if (total_slots <= ctx->cap_seg_slots) return true;
    const size_t elems = static_cast<size_t>(total_slots) * 6u;
    if (!crender_realloc_dev(ctx, ctx->d_seg_bbox_scratch, elems, false) ||
        !crender_realloc_dev(ctx, ctx->d_seg_mom_scratch, elems, false)) {
        ctx->cap_seg_slots = 0u;
        return false;
    }
    ctx->cap_seg_slots = total_slots;
    return true;
}

struct TetFaceRec {
    int32_t k0, k1, k2;
    int32_t a, b, c;
};

void crender_extract_tet_surface_tris(const int32_t* tets, uint32_t n_tets, std::vector<int32_t>& out_tris) {
    out_tris.clear();
    if (!tets || n_tets == 0u) return;
    std::vector<TetFaceRec> faces;
    faces.reserve(static_cast<size_t>(n_tets) * 4u);
    auto push_face = [&](int32_t a, int32_t b, int32_t c) {
        int32_t k0 = a, k1 = b, k2 = c;
        if (k0 > k1) std::swap(k0, k1);
        if (k1 > k2) std::swap(k1, k2);
        if (k0 > k1) std::swap(k0, k1);
        faces.push_back({k0, k1, k2, a, b, c});
    };
    for (uint32_t t = 0u; t < n_tets; ++t) {
        int32_t a = tets[t * 4u + 0u];
        int32_t b = tets[t * 4u + 1u];
        int32_t c = tets[t * 4u + 2u];
        int32_t d = tets[t * 4u + 3u];
        push_face(a, c, b);
        push_face(a, b, d);
        push_face(b, c, d);
        push_face(c, a, d);
    }
    std::sort(faces.begin(), faces.end(), [](const TetFaceRec& x, const TetFaceRec& y) {
        if (x.k0 != y.k0) return x.k0 < y.k0;
        if (x.k1 != y.k1) return x.k1 < y.k1;
        return x.k2 < y.k2;
    });
    const size_t nf = faces.size();
    for (size_t i = 0u; i < nf; ) {
        size_t j = i + 1u;
        while (j < nf &&
               faces[j].k0 == faces[i].k0 &&
               faces[j].k1 == faces[i].k1 &&
               faces[j].k2 == faces[i].k2) {
            ++j;
        }
        if (j - i == 1u) {
            out_tris.push_back(faces[i].a);
            out_tris.push_back(faces[i].b);
            out_tris.push_back(faces[i].c);
        }
        i = j;
    }
}

} // namespace

HS_EXPORT void* crender_create(
    const char* backend_name,
    int device_id,
    const char* module_path,
    int B,
    int n_cams,
    int width,
    int height,
    int max_geoms,
    int max_verts,
    int max_tris)
{
    if (!module_path || B <= 0 || n_cams <= 0 || width <= 0 || height <= 0) return nullptr;
    if (max_geoms < 0 || max_verts < 0 || max_tris < 0) return nullptr;

    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(backend_name ? backend_name : "auto", device_id, dev_name, err);
    if (!gpu) return nullptr;

    auto* ctx = new ChronoRenderCtx();
    ctx->backend_name = gpu->backend_name();
    ctx->device_name = dev_name;
    ctx->gpu = std::move(gpu);
    ctx->B = static_cast<uint32_t>(B);
    ctx->n_cams = static_cast<uint32_t>(n_cams);
    ctx->width = static_cast<uint32_t>(width);
    ctx->height = static_cast<uint32_t>(height);

    if (!ctx->gpu->create_stream(ctx->stream) || !ctx->gpu->load_module(module_path, ctx->mod)) {
        if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    if (!ctx->gpu->get_function(ctx->mod, "chrono_render_mesh_aabb_f32", ctx->k_mesh_aabb) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_render_rigid_f32", ctx->k_rigid) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_render_mesh_f32", ctx->k_mesh) ||
        !ctx->gpu->get_function(ctx->mod, "chrono_render_post_f32", ctx->k_post)) {
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    // Optional V4.3 accelerated kernels (gracefully degrades if loading an older module)
    (void)ctx->gpu->get_function(ctx->mod, "chrono_render_bvh_refit_f32", ctx->k_bvh_refit);
    (void)ctx->gpu->get_function(ctx->mod, "chrono_render_mesh_bvh_f32", ctx->k_mesh_bvh);
    (void)ctx->gpu->get_function(ctx->mod, "chrono_render_rigid_post_f32", ctx->k_rigid_post);
    (void)ctx->gpu->get_function(ctx->mod, "chrono_render_seg_stats_init_u32", ctx->k_seg_init);
    (void)ctx->gpu->get_function(ctx->mod, "chrono_render_seg_bboxes_3d_f32", ctx->k_seg_bboxes_3d);

    if (ctx->gpu->has_events()) {
        (void)ctx->gpu->event_create(ctx->ev_sync);
    }
    {
        void* p_seed = nullptr;
        if (ctx->gpu->malloc_pinned(p_seed, sizeof(uint32_t)) && p_seed) {
            ctx->h_frame_seed_pinned = static_cast<uint32_t*>(p_seed);
            *ctx->h_frame_seed_pinned = 0u;
        }
    }

    const size_t total_px = static_cast<size_t>(ctx->B) * ctx->n_cams * ctx->width * ctx->height;
    bool ok =
        v3_alloc_dev(ctx, ctx->d_cam_params, static_cast<size_t>(ctx->B) * ctx->n_cams * CRENDER_CAM_STRIDE_H) &&
        v3_alloc_dev(ctx, ctx->d_dr_params,  static_cast<size_t>(ctx->B) * CRENDER_DR_STRIDE_H) &&
        v3_alloc_dev(ctx, ctx->d_mesh_mat,   static_cast<size_t>(CRENDER_MAT_STRIDE_H)) &&
        v3_alloc_dev(ctx, ctx->d_mesh_aabb,  static_cast<size_t>(ctx->B) * 6u) &&
        v3_alloc_dev(ctx, ctx->d_frame_seed, 1u) &&
        v3_alloc_dev(ctx, ctx->d_rgb_f32,    total_px * 3u) &&
        v3_alloc_dev(ctx, ctx->d_depth_f32,  total_px) &&
        v3_alloc_dev(ctx, ctx->d_seg_i32,    total_px) &&
        v3_alloc_dev(ctx, ctx->d_rgb_u8,     total_px * 3u);

    if (ok && max_geoms > 0) ok = crender_ensure_geoms(ctx, static_cast<uint32_t>(max_geoms));
    if (ok && max_verts > 0) ok = crender_ensure_verts(ctx, static_cast<uint32_t>(max_verts));
    if (ok && max_tris  > 0) ok = crender_ensure_tris(ctx, static_cast<uint32_t>(max_tris));

    if (ok) {
        const float dr_def[CRENDER_DR_STRIDE_H] = {
            0.45f, 0.35f, 0.82f,       // sun_dir
            2.20f, 2.10f, 1.95f,       // sun_rgb
            0.55f, 0.75f, 1.00f,       // sky_rgb
            0.25f, 0.22f, 0.20f,       // ground_rgb
            1.00f, 0.00f, 0.00f,       // exposure, rgb_noise_std, depth_noise_std
            0.05f, 20.0f, 0.00f,       // depth_min, depth_max, floor_z
            1.00f,                     // checker_scale
            0.75f, 0.75f, 0.75f,       // floor_rgb_a
            0.70f, 0.35f               // floor_brightness_b, ambient_scale
        };
        std::vector<float> dr_init(static_cast<size_t>(ctx->B) * CRENDER_DR_STRIDE_H);
        for (uint32_t b = 0u; b < ctx->B; ++b) {
            std::memcpy(dr_init.data() + static_cast<size_t>(b) * CRENDER_DR_STRIDE_H, dr_def, sizeof(dr_def));
        }
        const float mat_def[CRENDER_MAT_STRIDE_H] = {
            0.85f, 0.25f, 0.65f, 0.35f, 0.0f, 100.0f, 1.0f, 0.0f
        };
        ok = ctx->gpu->memcpy_h2d(ctx->d_dr_params, dr_init.data(), dr_init.size() * sizeof(float)) &&
             ctx->gpu->memcpy_h2d(ctx->d_mesh_mat, mat_def, sizeof(mat_def));
    }

    if (!ok) {
        if (ctx->h_frame_seed_pinned) ctx->gpu->free_pinned(ctx->h_frame_seed_pinned);
        if (ctx->ev_sync) ctx->gpu->event_destroy(ctx->ev_sync);
        for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
        ctx->gpu->unload_module(ctx->mod);
        ctx->gpu->destroy_stream(ctx->stream);
        delete ctx;
        return nullptr;
    }
    ctx->gpu->sync_stream(ctx->stream);
    return ctx;
}

HS_EXPORT void crender_destroy(void* handle) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx) return;
    crender_invalidate_graph(ctx);
    ctx->gpu->sync_stream(ctx->stream);
    for (void* p : ctx->dev_allocs) ctx->gpu->free_dev(p);
    if (ctx->h_frame_seed_pinned) ctx->gpu->free_pinned(ctx->h_frame_seed_pinned);
    if (ctx->ev_sync) ctx->gpu->event_destroy(ctx->ev_sync);
    if (ctx->mod) ctx->gpu->unload_module(ctx->mod);
    if (ctx->stream) ctx->gpu->destroy_stream(ctx->stream);
    delete ctx;
}

HS_EXPORT int crender_set_cameras(void* handle, const float* cam_params_b_c_16) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !cam_params_b_c_16) return -1;
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->n_cams * CRENDER_CAM_STRIDE_H * sizeof(float);
    return ctx->gpu->memcpy_h2d(ctx->d_cam_params, cam_params_b_c_16, bytes) ? 0 : -1;
}

HS_EXPORT int crender_set_visual_dr(void* handle, const float* dr_params_b_24) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !dr_params_b_24) return -1;
    const size_t bytes = static_cast<size_t>(ctx->B) * CRENDER_DR_STRIDE_H * sizeof(float);
    return ctx->gpu->memcpy_h2d(ctx->d_dr_params, dr_params_b_24, bytes) ? 0 : -1;
}

HS_EXPORT int crender_set_geoms(void* handle, int n_geoms, const float* geom_data_b_g_20) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || n_geoms < 0) return -1;
    const uint32_t ng = static_cast<uint32_t>(n_geoms);
    if (ng == 0u) {
        ctx->n_geoms = 0u;
        return 0;
    }
    if (!geom_data_b_g_20) return -1;
    if (!crender_ensure_geoms(ctx, ng)) return -1;
    const size_t bytes = static_cast<size_t>(ctx->B) * ng * CRENDER_GEOM_STRIDE_H * sizeof(float);
    if (!ctx->gpu->memcpy_h2d(ctx->d_geom_data, geom_data_b_g_20, bytes)) return -1;
    ctx->n_geoms = ng;
    if (ctx->gpu->l2_cache_bytes() >= (16u << 20)) {
        (void)ctx->gpu->set_l2_persistence_window(ctx->stream, ctx->d_geom_data, bytes, 1.0f);
    }
    return 0;
}

HS_EXPORT int crender_set_geom_count(void* handle, int n_geoms) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || n_geoms < 0) return -1;
    const uint32_t ng = static_cast<uint32_t>(n_geoms);
    if (ng > 0u && !crender_ensure_geoms(ctx, ng)) return -1;
    ctx->n_geoms = ng;
    return 0;
}

HS_EXPORT int crender_set_mesh(
    void* handle,
    int n_verts,
    int n_tris,
    const float* pos_b_v_3,
    const int32_t* tris_t_3,
    const float* mesh_mat_8)
{
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || n_verts < 0 || n_tris < 0) return -1;
    const uint32_t nv = static_cast<uint32_t>(n_verts);
    const uint32_t nt = static_cast<uint32_t>(n_tris);
    if (nv > 0u && !crender_ensure_verts(ctx, nv)) return -1;
    if (nt > 0u && !crender_ensure_tris(ctx, nt)) return -1;

    if (nv > 0u && pos_b_v_3) {
        const size_t v_bytes = static_cast<size_t>(ctx->B) * nv * 3u * sizeof(float);
        if (!ctx->gpu->memcpy_h2d(ctx->d_verts, pos_b_v_3, v_bytes)) return -1;
    }
    if (nt > 0u && tris_t_3) {
        std::vector<float> tmp_v0;
        const float* v0_ptr = nullptr;
        uint32_t v0_n = 0u;
        if (nv > 0u && pos_b_v_3) {
            v0_ptr = pos_b_v_3;
            v0_n = nv;
        } else if (ctx->d_verts != nullptr && (nv > 0u || ctx->n_verts > 0u)) {
            v0_n = (nv > 0u) ? nv : ctx->n_verts;
            tmp_v0.resize(static_cast<size_t>(v0_n) * 3u);
            ctx->gpu->sync_stream(ctx->stream);
            if (ctx->gpu->memcpy_d2h(tmp_v0.data(), ctx->d_verts, tmp_v0.size() * sizeof(float))) {
                v0_ptr = tmp_v0.data();
            }
        }
        std::vector<int32_t> sorted_tris;
        crender_morton_sort_tris(v0_ptr, v0_n, tris_t_3, nt, sorted_tris);
        const size_t t_bytes = static_cast<size_t>(nt) * 3u * sizeof(int32_t);
        if (!ctx->gpu->memcpy_h2d(ctx->d_tris, sorted_tris.data(), t_bytes)) return -1;
        ctx->bvh_n_leaves = crender_bvh_num_leaves(nt);
        ctx->synced_soft_topo = false;
    } else if (nt == 0u) {
        ctx->bvh_n_leaves = 0u;
    }
    if (mesh_mat_8) {
        if (!ctx->gpu->memcpy_h2d(ctx->d_mesh_mat, mesh_mat_8, CRENDER_MAT_STRIDE_H * sizeof(float))) return -1;
    }
    ctx->n_verts = nv;
    ctx->n_tris = nt;
    return 0;
}

HS_EXPORT int crender_sync_mesh_from_soft(
    void* render_handle,
    void* soft_handle,
    int is_cloth,
    const float* mesh_mat_8)
{
    auto* rctx = static_cast<ChronoRenderCtx*>(render_handle);
    if (!rctx || !soft_handle) return -1;

    if (mesh_mat_8) {
        std::memcpy(rctx->h_mesh_mat_buf, mesh_mat_8, CRENDER_MAT_STRIDE_H * sizeof(float));
        if (!rctx->gpu->memcpy_h2d_async(rctx->d_mesh_mat, rctx->h_mesh_mat_buf, CRENDER_MAT_STRIDE_H * sizeof(float), rctx->stream)) {
            return -1;
        }
    }

    if (is_cloth != 0) {
        auto* cctx = static_cast<ChronoClothCtx*>(soft_handle);
        if (cctx->B != rctx->B || cctx->V == 0u || cctx->Tr == 0u) return -1;
        if (!crender_ensure_verts(rctx, cctx->V) || !crender_ensure_tris(rctx, cctx->Tr)) return -1;

        const bool can_gpu_event = (rctx->backend_name == cctx->backend_name) &&
                                   (rctx->backend_name != "metal") &&
                                   (rctx->ev_sync != nullptr);
        bool gpu_ordered = false;
        if (can_gpu_event) {
            gpu_ordered = cctx->gpu->event_record(rctx->ev_sync, cctx->stream) &&
                          rctx->gpu->stream_wait_event(rctx->stream, rctx->ev_sync);
        }
        if (!gpu_ordered) {
            cctx->gpu->sync_stream(cctx->stream);
        }

        const size_t v_bytes = static_cast<size_t>(cctx->B) * cctx->V * 3u * sizeof(float);
        const size_t t_bytes = static_cast<size_t>(cctx->Tr) * 3u * sizeof(int32_t);

        bool copied_v = (rctx->backend_name == cctx->backend_name) &&
                        rctx->gpu->memcpy_d2d_async(rctx->d_verts, cctx->d_pos, v_bytes, rctx->stream);
        if (!copied_v) {
            cctx->gpu->sync_stream(cctx->stream);
            std::vector<float> tmp_v(static_cast<size_t>(cctx->B) * cctx->V * 3u);
            if (!cctx->gpu->memcpy_d2h(tmp_v.data(), cctx->d_pos, v_bytes) ||
                !rctx->gpu->memcpy_h2d(rctx->d_verts, tmp_v.data(), v_bytes)) {
                return -1;
            }
        }
        bool need_tris = (rctx->n_tris != cctx->Tr) || (rctx->last_soft_handle != soft_handle) || !rctx->synced_soft_topo;
        if (need_tris) {
            cctx->gpu->sync_stream(cctx->stream);
            std::vector<int32_t> tmp_t(static_cast<size_t>(cctx->Tr) * 3u);
            std::vector<float> tmp_v0(static_cast<size_t>(cctx->V) * 3u);
            if (!cctx->gpu->memcpy_d2h(tmp_t.data(), cctx->d_tris, t_bytes) ||
                !cctx->gpu->memcpy_d2h(tmp_v0.data(), cctx->d_pos, tmp_v0.size() * sizeof(float))) {
                return -1;
            }
            std::vector<int32_t> sorted_t;
            crender_morton_sort_tris(tmp_v0.data(), cctx->V, tmp_t.data(), cctx->Tr, sorted_t);
            if (!rctx->gpu->memcpy_h2d(rctx->d_tris, sorted_t.data(), t_bytes)) {
                return -1;
            }
            rctx->bvh_n_leaves = crender_bvh_num_leaves(cctx->Tr);
            rctx->synced_soft_topo = true;
            rctx->last_soft_handle = soft_handle;
        }
        rctx->n_verts = cctx->V;
        rctx->n_tris  = cctx->Tr;
        return 0;
    } else {
        auto* sctx = static_cast<ChronoSoftCtx*>(soft_handle);
        if (sctx->B != rctx->B || sctx->V == 0u) return -1;
        if (!crender_ensure_verts(rctx, sctx->V)) return -1;

        const bool can_gpu_event = (rctx->backend_name == sctx->backend_name) &&
                                   (rctx->backend_name != "metal") &&
                                   (rctx->ev_sync != nullptr);
        bool gpu_ordered = false;
        if (can_gpu_event) {
            gpu_ordered = sctx->gpu->event_record(rctx->ev_sync, sctx->stream) &&
                          rctx->gpu->stream_wait_event(rctx->stream, rctx->ev_sync);
        }
        if (!gpu_ordered) {
            sctx->gpu->sync_stream(sctx->stream);
        }

        const size_t v_bytes = static_cast<size_t>(sctx->B) * sctx->V * 3u * sizeof(float);
        bool copied_v = (rctx->backend_name == sctx->backend_name) &&
                        rctx->gpu->memcpy_d2d_async(rctx->d_verts, sctx->d_pos, v_bytes, rctx->stream);
        if (!copied_v) {
            sctx->gpu->sync_stream(sctx->stream);
            std::vector<float> tmp_v(static_cast<size_t>(sctx->B) * sctx->V * 3u);
            if (!sctx->gpu->memcpy_d2h(tmp_v.data(), sctx->d_pos, v_bytes) ||
                !rctx->gpu->memcpy_h2d(rctx->d_verts, tmp_v.data(), v_bytes)) {
                return -1;
            }
        }
        if (rctx->n_tris == 0u || (rctx->synced_soft_topo && rctx->last_soft_handle != soft_handle)) {
            if (sctx->T > 0u) {
                sctx->gpu->sync_stream(sctx->stream);
                std::vector<int32_t> h_tets(static_cast<size_t>(sctx->T) * 4u);
                std::vector<float> tmp_v0(static_cast<size_t>(sctx->V) * 3u);
                if (!sctx->gpu->memcpy_d2h(h_tets.data(), sctx->d_tets, h_tets.size() * sizeof(int32_t)) ||
                    !sctx->gpu->memcpy_d2h(tmp_v0.data(), sctx->d_pos, tmp_v0.size() * sizeof(float))) {
                    return -1;
                }
                std::vector<int32_t> surf_tris;
                crender_extract_tet_surface_tris(h_tets.data(), sctx->T, surf_tris);
                const uint32_t nt = static_cast<uint32_t>(surf_tris.size() / 3u);
                if (nt > 0u) {
                    if (!crender_ensure_tris(rctx, nt)) return -1;
                    std::vector<int32_t> sorted_tris;
                    crender_morton_sort_tris(tmp_v0.data(), sctx->V, surf_tris.data(), nt, sorted_tris);
                    if (!rctx->gpu->memcpy_h2d(rctx->d_tris, sorted_tris.data(), sorted_tris.size() * sizeof(int32_t))) {
                        return -1;
                    }
                    rctx->n_tris = nt;
                    rctx->bvh_n_leaves = crender_bvh_num_leaves(nt);
                    rctx->synced_soft_topo = true;
                    rctx->last_soft_handle = soft_handle;
                }
            }
        }
        rctx->n_verts = sctx->V;
        return 0;
    }
}

HS_EXPORT int crender_render_ex(
    void* handle,
    uint32_t frame_seed,
    int enable_mesh,
    int enable_post,
    int write_hdr,
    int sync_after)
{
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx) return -1;

    const uint64_t total_px64 =
        static_cast<uint64_t>(ctx->B) * ctx->n_cams * ctx->width * ctx->height;
    if (total_px64 == 0u || total_px64 > 0xFFFFFFFFull) return -1;

    uint32_t B = ctx->B;
    uint32_t C = ctx->n_cams;
    uint32_t W = ctx->width;
    uint32_t H = ctx->height;
    uint32_t G = ctx->n_geoms;
    const bool do_mesh = (enable_mesh != 0 && ctx->n_verts > 0u && ctx->n_tris > 0u &&
                          ctx->d_verts != nullptr && ctx->d_tris != nullptr);
    uint32_t V  = do_mesh ? ctx->n_verts : 0u;
    uint32_t Tr = do_mesh ? ctx->n_tris  : 0u;
    uint32_t n_leaves = do_mesh ? ctx->bvh_n_leaves : 0u;
    if (do_mesh && n_leaves == 0u) {
        n_leaves = crender_bvh_num_leaves(Tr);
        if (!crender_ensure_bvh_nodes(ctx, n_leaves)) return -1;
        ctx->bvh_n_leaves = n_leaves;
    }

    const bool bvh_ready = do_mesh && (ctx->k_bvh_refit != nullptr) && (ctx->k_mesh_bvh != nullptr) &&
                           (ctx->d_bvh_nodes != nullptr) && (n_leaves > 0u);
    bool use_bvh = false;
    if (bvh_ready) {
        if (enable_mesh == 2) {
            use_bvh = true; // explicit force-BVH mode
        } else if (enable_mesh == 3 || enable_mesh < 0) {
            use_bvh = false; // explicit legacy parity mode
        } else {
            use_bvh = (Tr > 16u) && !chrono_env_disabled("CHRONO_RENDER_USE_BVH");
        }
    }

    uint32_t post_mode = (enable_post <= 0) ? 0u : ((enable_post >= 2) ? 2u : 1u);
    uint32_t pbr_mode  = (post_mode >= 2u) ? 1u : 0u;
    const bool use_fused = !do_mesh && (post_mode > 0u) && (ctx->k_rigid_post != nullptr) &&
                           !chrono_env_disabled("CHRONO_RENDER_FUSED_POST");
    float* hdr_out_ptr = (write_hdr != 0) ? ctx->d_rgb_f32 : nullptr;

    const uint32_t bx = 16u;
    const uint32_t by = 8u;
    const uint32_t gx = (W + bx - 1u) / bx;
    const uint32_t gy = (H + by - 1u) / by;
    const uint32_t gz = B * C;

    uint32_t* seed_src = ctx->h_frame_seed_pinned ? ctx->h_frame_seed_pinned : &ctx->h_frame_seed_val;
    *seed_src = frame_seed;
    if (!ctx->gpu->memcpy_h2d_async(ctx->d_frame_seed, seed_src, sizeof(uint32_t), ctx->stream)) {
        return -1;
    }

    auto emit_render = [&]() -> bool {
        if (use_fused) {
            void* fused_args[] = {
                &ctx->d_cam_params, &ctx->d_dr_params, &ctx->d_geom_data, &ctx->d_frame_seed,
                &hdr_out_ptr, &ctx->d_rgb_u8, &ctx->d_depth_f32, &ctx->d_seg_i32,
                &B, &C, &W, &H, &G, &pbr_mode, &post_mode
            };
            return ctx->gpu->launch(ctx->k_rigid_post, gx, gy, gz, bx, by, 1u, 0u, ctx->stream, fused_args);
        }

        if (do_mesh) {
            if (use_bvh) {
                void* refit_args[] = {
                    &ctx->d_verts, &ctx->d_tris, &ctx->d_bvh_nodes, &ctx->d_mesh_aabb,
                    &B, &V, &Tr, &n_leaves
                };
                if (!ctx->gpu->launch(ctx->k_bvh_refit, B, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, refit_args)) {
                    return false;
                }
            } else {
                void* aabb_args[] = {&ctx->d_verts, &ctx->d_mesh_aabb, &B, &V};
                if (!ctx->gpu->launch(ctx->k_mesh_aabb, B, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, aabb_args)) {
                    return false;
                }
            }
        }
        {
            void* rigid_args[] = {
                &ctx->d_cam_params, &ctx->d_dr_params, &ctx->d_geom_data,
                &ctx->d_rgb_f32, &ctx->d_depth_f32, &ctx->d_seg_i32,
                &B, &C, &W, &H, &G, &pbr_mode
            };
            if (!ctx->gpu->launch(ctx->k_rigid, gx, gy, gz, bx, by, 1u, 0u, ctx->stream, rigid_args)) {
                return false;
            }
        }
        if (do_mesh) {
            if (use_bvh) {
                void* bvh_mesh_args[] = {
                    &ctx->d_cam_params, &ctx->d_dr_params,
                    &ctx->d_verts, &ctx->d_tris, &ctx->d_mesh_mat, &ctx->d_bvh_nodes,
                    &ctx->d_rgb_f32, &ctx->d_depth_f32, &ctx->d_seg_i32,
                    &B, &C, &W, &H, &V, &Tr, &n_leaves
                };
                if (!ctx->gpu->launch(ctx->k_mesh_bvh, gx, gy, gz, bx, by, 1u, 0u, ctx->stream, bvh_mesh_args)) {
                    return false;
                }
            } else {
                void* mesh_args[] = {
                    &ctx->d_cam_params, &ctx->d_dr_params,
                    &ctx->d_verts, &ctx->d_tris, &ctx->d_mesh_mat, &ctx->d_mesh_aabb,
                    &ctx->d_rgb_f32, &ctx->d_depth_f32, &ctx->d_seg_i32,
                    &B, &C, &W, &H, &V, &Tr
                };
                if (!ctx->gpu->launch(ctx->k_mesh, gx, gy, gz, bx, by, 1u, 0u, ctx->stream, mesh_args)) {
                    return false;
                }
            }
        }
        if (post_mode > 0u) {
            void* post_args[] = {
                &ctx->d_dr_params, &ctx->d_rgb_f32, &ctx->d_frame_seed,
                &ctx->d_rgb_u8, &ctx->d_depth_f32,
                &B, &C, &W, &H, &post_mode
            };
            if (!ctx->gpu->launch(ctx->k_post, gx, gy, gz, bx, by, 1u, 0u, ctx->stream, post_args)) {
                return false;
            }
        }
        return true;
    };

    const bool use_graph = ctx->gpu->has_graphs() && !ctx->graph_failed &&
                           !chrono_env_disabled("CHRONO_USE_GRAPH") &&
                           !chrono_env_disabled("HYPERSIM_USE_GRAPH");
    if (use_graph) {
        const int key_mesh = do_mesh ? 1 : 0;
        const int key_post = static_cast<int>(post_mode);
        const int key_bvh  = use_bvh ? 1 : 0;
        const int key_hdr  = (use_fused ? (write_hdr != 0 ? 1 : 0) : 2);
        const bool need_cap = (ctx->render_graph_exec == nullptr) ||
                              ctx->g_n_geoms != G ||
                              ctx->g_n_verts != V ||
                              ctx->g_n_tris  != Tr ||
                              ctx->g_bvh_leaves != n_leaves ||
                              ctx->g_enable_mesh != key_mesh ||
                              ctx->g_enable_post != key_post ||
                              ctx->g_use_bvh != key_bvh ||
                              ctx->g_write_hdr != key_hdr;
        if (need_cap) {
            crender_invalidate_graph(ctx);
            if (ctx->gpu->stream_begin_capture(ctx->stream)) {
                bool body_ok = emit_render();
                void* graph = nullptr;
                bool end_ok = ctx->gpu->stream_end_capture(ctx->stream, graph);
                if (body_ok && end_ok && graph) {
                    void* gexec = nullptr;
                    if (ctx->gpu->graph_instantiate(gexec, graph) && gexec) {
                        ctx->render_graph_exec = gexec;
                        ctx->g_n_geoms     = G;
                        ctx->g_n_verts     = V;
                        ctx->g_n_tris      = Tr;
                        ctx->g_bvh_leaves  = n_leaves;
                        ctx->g_enable_mesh = key_mesh;
                        ctx->g_enable_post = key_post;
                        ctx->g_use_bvh     = key_bvh;
                        ctx->g_write_hdr   = key_hdr;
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

    if (use_graph && ctx->render_graph_exec) {
        if (!ctx->gpu->graph_launch(ctx->render_graph_exec, ctx->stream)) return -1;
    } else {
        if (!emit_render()) return -1;
    }

    if (sync_after != 0) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int crender_render(void* handle, uint32_t frame_seed, int enable_mesh, int enable_post) {
    return crender_render_ex(handle, frame_seed, enable_mesh, enable_post, 1, 1);
}

HS_EXPORT int crender_extract_seg_stats_3d(
    void* handle,
    int max_seg_ids,
    uint32_t* out_bbox_u32,
    float* out_moments_f32,
    int is_device_ptr,
    int sync)
{
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || max_seg_ids <= 0 || !out_bbox_u32 || !out_moments_f32) return -1;
    if (!ctx->k_seg_init || !ctx->k_seg_bboxes_3d) return -1;

    uint32_t B_cams = ctx->B * ctx->n_cams;
    uint32_t max_ids = static_cast<uint32_t>(max_seg_ids);
    uint64_t total_slots64 = static_cast<uint64_t>(B_cams) * max_ids;
    if (total_slots64 == 0u || total_slots64 > 0xFFFFFFFFull) return -1;
    uint32_t total_slots = static_cast<uint32_t>(total_slots64);

    uint32_t* d_bbox = nullptr;
    float*    d_mom  = nullptr;
    if (is_device_ptr != 0) {
        d_bbox = out_bbox_u32;
        d_mom  = out_moments_f32;
    } else {
        if (!crender_ensure_seg_scratch(ctx, total_slots)) return -1;
        d_bbox = ctx->d_seg_bbox_scratch;
        d_mom  = ctx->d_seg_mom_scratch;
    }

    {
        uint32_t init_gx = (total_slots + 255u) / 256u;
        void* init_args[] = {&d_bbox, &d_mom, &total_slots};
        if (!ctx->gpu->launch(ctx->k_seg_init, init_gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, init_args)) {
            return -1;
        }
    }
    {
        uint32_t W = ctx->width;
        uint32_t H = ctx->height;
        uint32_t gx = (W + 15u) / 16u;
        uint32_t gy = (H + 15u) / 16u;
        void* seg_args[] = {
            &ctx->d_seg_i32, &ctx->d_depth_f32, &ctx->d_cam_params,
            &d_bbox, &d_mom,
            &B_cams, &W, &H, &max_ids
        };
        if (!ctx->gpu->launch(ctx->k_seg_bboxes_3d, gx, gy, B_cams, 16u, 16u, 1u, 0u, ctx->stream, seg_args)) {
            return -1;
        }
    }

    if (is_device_ptr == 0) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        const size_t elems = static_cast<size_t>(total_slots) * 6u;
        if (!ctx->gpu->memcpy_d2h(out_bbox_u32, d_bbox, elems * sizeof(uint32_t)) ||
            !ctx->gpu->memcpy_d2h(out_moments_f32, d_mom, elems * sizeof(float))) {
            return -1;
        }
    } else if (sync != 0) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    }
    return 0;
}

HS_EXPORT int crender_get_rgb_u8(void* handle, uint8_t* out_b_c_h_w_3) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !out_b_c_h_w_3) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->n_cams * ctx->width * ctx->height * 3u * sizeof(uint8_t);
    return ctx->gpu->memcpy_d2h(out_b_c_h_w_3, ctx->d_rgb_u8, bytes) ? 0 : -1;
}

HS_EXPORT int crender_get_depth_f32(void* handle, float* out_b_c_h_w) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !out_b_c_h_w) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->n_cams * ctx->width * ctx->height * sizeof(float);
    return ctx->gpu->memcpy_d2h(out_b_c_h_w, ctx->d_depth_f32, bytes) ? 0 : -1;
}

HS_EXPORT int crender_get_seg_i32(void* handle, int32_t* out_b_c_h_w) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !out_b_c_h_w) return -1;
    ctx->gpu->sync_stream(ctx->stream);
    const size_t bytes = static_cast<size_t>(ctx->B) * ctx->n_cams * ctx->width * ctx->height * sizeof(int32_t);
    return ctx->gpu->memcpy_d2h(out_b_c_h_w, ctx->d_seg_i32, bytes) ? 0 : -1;
}

HS_EXPORT int crender_get_device_ptrs(void* handle, uint64_t* out_ptrs_4) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !out_ptrs_4) return -1;
    out_ptrs_4[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_rgb_u8));
    out_ptrs_4[1] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_depth_f32));
    out_ptrs_4[2] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_seg_i32));
    out_ptrs_4[3] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_rgb_f32));
    return 0;
}

HS_EXPORT int crender_get_device_ptrs_v2(void* handle, uint64_t* out_ptrs_5) {
    auto* ctx = static_cast<ChronoRenderCtx*>(handle);
    if (!ctx || !out_ptrs_5) return -1;
    out_ptrs_5[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_rgb_u8));
    out_ptrs_5[1] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_depth_f32));
    out_ptrs_5[2] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_seg_i32));
    out_ptrs_5[3] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_rgb_f32));
    out_ptrs_5[4] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->d_geom_data));
    return 0;
}
