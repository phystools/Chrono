"""Chrono V4.3 Track A Verification Suite: Stackless Heap-BVH, Tile-Cone Rigid+Post & 2D/3D BBox Lifting.

CPU-only tests (always run, zero GPU/DLL required):
  1. 30-bit Morton sort, heap-BVH bottom-up refit (`n_leaves = 1..512`), and 1-register
     stackless heap-Euler traversal exact parity (`0.0f` depth diff, `0` tri mismatch)
     vs brute-force Moller-Trumbore + empirical `O(log T)` scaling check.
  2. Tile-cone primary broadphase & tile-shadow-beam broadphase soundness (`0` false culls
     across all 4 primitive kinds + `G = 256` culling efficiency).
  3. Vectorized single-pass `extract_semantic_bboxes_2d` & `build_scene_graph_json`
     exact parity (including edge cases: background, floor, NaN depth, sparse IDs, min_pixels)
     and measured speedup vs legacy `O(K*H*W)` scans.
  4. `extract_semantic_bboxes_3d_cpu` exact pinhole 3D lifting & 2D parity.
  5. Zero eager `torch` import invariant.

GPU parity tests (run automatically once unified V4.3 DLL + HSACO are built):
  6. Stackless BVH mesh render (`enable_mesh=2`) vs legacy O(T) (`enable_mesh=3`):
     `0.0f` max depth diff, `0` seg mismatches, `0` rgb_u8 mismatches.
  7. Fused 1-pass `chrono_render_rigid_post_f32` (`G = 4` & `G = 128`) vs 2-pass & `geom_device_ptr()`:
     `<= 1` LSB `rgb_u8`, `0.0f` depth/seg diff.
  8. GPU `ChronoRendererGPU.extract_bboxes_3d` vs CPU reference:
     `0` pixel-count/bbox-px diff, `< 1e-5 m` 3D centroid diff.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono.autotune import shared_lib_path  # noqa: E402
from chrono.render import (  # noqa: E402
    CameraSpec,
    ChronoRendererGPU,
    GeomVisualSpec,
    MeshMaterialSpec,
    VisualDRConfig,
    _intersect_geom_rays,
    build_scene_graph_json,
    extract_semantic_bboxes_2d,
    extract_semantic_bboxes_3d_cpu,
    is_gpu_render_available,
    pack_cameras,
    pack_geoms_for_render,
    render_cpu_reference,
)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Mirrors of Track A GPU Algorithms (for CPU CI verification)
# ---------------------------------------------------------------------------

def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _expand_bits_10(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint32) & np.uint32(0x3FF)
    v = (v | (v << np.uint32(16))) & np.uint32(0x030000FF)
    v = (v | (v << np.uint32(8))) & np.uint32(0x0300F00F)
    v = (v | (v << np.uint32(4))) & np.uint32(0x030C30C3)
    v = (v | (v << np.uint32(2))) & np.uint32(0x09249249)
    return v


def _morton_sort_tris_cpu(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if tris.shape[0] <= 1:
        return tris.copy()
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    c = (v0 + v1 + v2) * np.float32(1.0 / 3.0)
    mn = c.min(axis=0)
    mx = c.max(axis=0)
    ext = mx - mn
    inv = np.where(ext > 1e-8, 1.0 / np.where(ext > 1e-8, ext, 1.0), 0.0)
    n = np.clip((c - mn[None, :]) * inv[None, :], 0.0, 1.0)
    q = np.minimum(1023.0, np.floor(n * 1024.0)).astype(np.uint32)
    codes = (_expand_bits_10(q[:, 0]) << np.uint32(2)) | (_expand_bits_10(q[:, 1]) << np.uint32(1)) | _expand_bits_10(q[:, 2])
    order = np.argsort(codes, kind="mergesort")
    return np.ascontiguousarray(tris[order], dtype=np.int32)


def _bvh_refit_cpu(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, int]:
    n_tris = int(tris.shape[0])
    n_leaves = _next_pow2(max(1, (n_tris + 3) // 4))
    nodes = np.empty((2 * n_leaves, 6), dtype=np.float32)
    nodes[:, 0:3] = 1e30
    nodes[:, 3:6] = -1e30
    for l in range(n_leaves):
        t0 = l * 4
        t1 = min(t0 + 4, n_tris)
        if t0 < t1:
            tv = verts[tris[t0:t1].ravel()]
            nodes[n_leaves + l, 0:3] = tv.min(axis=0)
            nodes[n_leaves + l, 3:6] = tv.max(axis=0)
    for idx in range(n_leaves - 1, 0, -1):
        lc = nodes[idx * 2]
        rc = nodes[idx * 2 + 1]
        nodes[idx, 0:3] = np.minimum(lc[0:3], rc[0:3])
        nodes[idx, 3:6] = np.maximum(lc[3:6], rc[3:6])
    return nodes, n_leaves


def _ctz32(x: int) -> int:
    x &= 0xFFFFFFFF
    if x == 0:
        return 32
    return (x & -x).bit_length() - 1


def _aabb_hit_scalar(ab: np.ndarray, o: np.ndarray, inv_d: np.ndarray, t_min: float, t_max: float) -> bool:
    if ab[0] > ab[3]:
        return False
    pad = 1e-4
    tx0 = ((float(ab[0]) - pad) - float(o[0])) * float(inv_d[0])
    tx1 = ((float(ab[3]) + pad) - float(o[0])) * float(inv_d[0])
    tlo = max(t_min, min(tx0, tx1))
    thi = min(t_max, max(tx0, tx1))
    ty0 = ((float(ab[1]) - pad) - float(o[1])) * float(inv_d[1])
    ty1 = ((float(ab[4]) + pad) - float(o[1])) * float(inv_d[1])
    tlo = max(tlo, min(ty0, ty1))
    thi = min(thi, max(ty0, ty1))
    tz0 = ((float(ab[2]) - pad) - float(o[2])) * float(inv_d[2])
    tz1 = ((float(ab[5]) + pad) - float(o[2])) * float(inv_d[2])
    tlo = max(tlo, min(tz0, tz1))
    thi = min(thi, max(tz0, tz1))
    return thi >= tlo


def _moller_trumbore_scalar(
    o: np.ndarray, d: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, double_sided: bool, best_t: float
) -> float | None:
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(d, e2)
    det = float(np.dot(e1, pvec))
    if double_sided:
        if abs(det) < 1e-8:
            return None
    elif det < 1e-8:
        return None
    inv_det = 1.0 / det
    tvec = o - v0
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < -1e-6 or u > 1.0 + 1e-6:
        return None
    qvec = np.cross(tvec, e1)
    v = float(np.dot(d, qvec)) * inv_det
    if v < -1e-6 or (u + v) > 1.0 + 1e-6:
        return None
    t = float(np.dot(e2, qvec)) * inv_det
    if 1e-4 < t < best_t:
        return t
    return None


def _trace_mesh_bvh_scalar(
    o: np.ndarray,
    d: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
    nodes: np.ndarray,
    n_leaves: int,
    t_max: float = 20.0,
    double_sided: bool = True,
) -> tuple[float, int, int]:
    inv_d = np.array(
        [
            (1.0 / float(d[k])) if abs(float(d[k])) > 1e-20 else (-1e20 if float(d[k]) < 0.0 else 1e20)
            for k in range(3)
        ],
        dtype=np.float32,
    )
    n_tris = int(tris.shape[0])
    best_t = float(t_max)
    best_tri = -1
    node = 1
    tri_tests = 0
    while True:
        if _aabb_hit_scalar(nodes[node], o, inv_d, 1e-4, best_t):
            if node < n_leaves:
                node <<= 1
                continue
            t_base = (node - n_leaves) << 2
            t_end = min(t_base + 4, n_tris)
            for ti in range(t_base, t_end):
                tri_tests += 1
                i0, i1, i2 = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
                th = _moller_trumbore_scalar(o, d, verts[i0], verts[i1], verts[i2], double_sided, best_t)
                if th is not None:
                    best_t = th
                    best_tri = ti
        tz = _ctz32(~node)
        node >>= tz
        if node == 0:
            break
        node += 1
    return best_t, best_tri, tri_tests


def _make_grid_mesh(nx: int, ny: int, *, flat: bool = False) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.6, 0.6, nx + 1, dtype=np.float32)
    ys = np.linspace(-0.6, 0.6, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    if flat:
        gz = np.zeros_like(gx)
    else:
        gz = 0.25 + 0.08 * np.sin(gx * 5.0) * np.cos(gy * 4.0)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    tris: list[tuple[int, int, int]] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v00 = j * stride + i
            v10 = v00 + 1
            v01 = v00 + stride
            v11 = v01 + 1
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))
    return verts, np.asarray(tris, dtype=np.int32)


def _legacy_extract_bboxes_single(
    seg_hw: np.ndarray,
    id_to_label: dict[int, str] | None,
    *,
    include_background: bool,
    include_floor: bool,
    min_pixels: int,
) -> list[dict[str, Any]]:
    H, W = int(seg_hw.shape[0]), int(seg_hw.shape[1])
    total_px = float(max(1, H * W))
    boxes: list[dict[str, Any]] = []
    for raw_sid in np.unique(seg_hw):
        sid = int(raw_sid)
        if sid < 0 and not include_background:
            continue
        if sid == 0 and not include_floor:
            continue
        ys, xs = np.nonzero(seg_hw == sid)
        area = int(xs.size)
        if area < min_pixels:
            continue
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        cx = (float(np.mean(xs)) + 0.5) / float(W)
        cy = (float(np.mean(ys)) + 0.5) / float(H)
        label = id_to_label.get(sid, f"object_{sid}") if id_to_label is not None else f"object_{sid}"
        boxes.append(
            {
                "seg_id": sid,
                "label": label,
                "bbox_xyxy": [x0 / float(W), y0 / float(H), (x1 + 1) / float(W), (y1 + 1) / float(H)],
                "bbox_px": [x0, y0, x1, y1],
                "centroid_xy": [cx, cy],
                "pixel_area": area,
                "visible_fraction": area / total_px,
            }
        )
    boxes.sort(key=lambda d: (-d["pixel_area"], d["seg_id"]))
    return boxes


def _legacy_scene_graph_single(
    seg_hw: np.ndarray,
    depth_hw: np.ndarray,
    id_to_label: dict[int, str] | None,
    *,
    include_floor: bool,
    min_pixels: int,
) -> dict[str, Any]:
    boxes = _legacy_extract_bboxes_single(
        seg_hw, id_to_label, include_background=False, include_floor=include_floor, min_pixels=min_pixels
    )
    objects: list[dict[str, Any]] = []
    for box in boxes:
        d_vals = depth_hw[seg_hw == box["seg_id"]]
        finite_d = d_vals[np.isfinite(d_vals)]
        obj = dict(box)
        obj["median_depth_m"] = float(np.median(finite_d)) if finite_d.size > 0 else float("nan")
        obj["min_depth_m"] = float(np.min(finite_d)) if finite_d.size > 0 else float("nan")
        objects.append(obj)
    return {"image_size": [int(seg_hw.shape[1]), int(seg_hw.shape[0])], "objects": objects}


# ---------------------------------------------------------------------------
# 1. Stackless Heap-BVH Parity & O(log T) Scaling (CPU Reference)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,mesh_cfg",
    [
        ("single_tri_1leaf", (1, 1, False, 1)),
        ("four_tris_1leaf", (2, 1, False, 4)),
        ("five_tris_padding_leaf", (2, 2, False, 5)),
        ("flat_planar_z0", (6, 6, True, None)),
        ("deformed_128_tris", (8, 8, False, None)),
        ("large_1200_tris_512leaves", (25, 24, False, None)),
    ],
)
def test_stackless_bvh_cpu_exact_parity(case_name: str, mesh_cfg: tuple[int, int, bool, int | None]) -> None:
    nx, ny, flat, max_t = mesh_cfg
    verts, tris = _make_grid_mesh(nx, ny, flat=flat)
    if max_t is not None:
        tris = tris[:max_t]
    sorted_tris = _morton_sort_tris_cpu(verts, tris)
    nodes, n_leaves = _bvh_refit_cpu(verts, sorted_tris)

    # Verify root AABB bounds all referenced vertices exactly
    used_v = verts[sorted_tris.ravel()]
    np.testing.assert_allclose(nodes[1, 0:3], used_v.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(nodes[1, 3:6], used_v.max(axis=0), atol=1e-6)

    # Verify parent-contains-child soundness for every internal node
    for i in range(1, n_leaves):
        for ch in (2 * i, 2 * i + 1):
            if nodes[ch, 0] <= nodes[ch, 3]:
                assert np.all(nodes[i, 0:3] <= nodes[ch, 0:3] + 1e-7)
                assert np.all(nodes[i, 3:6] >= nodes[ch, 3:6] - 1e-7)

    # Trace 64 diverse rays (including straight-down d.x=d.y=0 axis-aligned rays!)
    rng = np.random.default_rng(1234 + len(sorted_tris))
    origins = np.vstack([
        np.array([[0.0, 0.0, 1.5], [0.25, -0.25, 1.5], [0.0, 0.0, -1.5]], dtype=np.float32),
        rng.uniform([-1.0, -1.0, 0.8], [1.0, 1.0, 2.0], size=(61, 3)).astype(np.float32),
    ])
    targets = np.vstack([
        np.array([[0.0, 0.0, 0.0], [0.25, -0.25, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        rng.uniform([-0.7, -0.7, -0.1], [0.7, 0.7, 0.4], size=(61, 3)).astype(np.float32),
    ])
    dirs = targets - origins
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)

    for r_idx in range(origins.shape[0]):
        o = origins[r_idx]
        d = dirs[r_idx]
        bvh_t, bvh_tri, _ = _trace_mesh_bvh_scalar(o, d, verts, sorted_tris, nodes, n_leaves)

        # Brute-force reference over same Morton-sorted triangle array
        bf_t = 20.0
        bf_tri = -1
        for ti in range(sorted_tris.shape[0]):
            i0, i1, i2 = int(sorted_tris[ti, 0]), int(sorted_tris[ti, 1]), int(sorted_tris[ti, 2])
            th = _moller_trumbore_scalar(o, d, verts[i0], verts[i1], verts[i2], True, bf_t)
            if th is not None:
                bf_t = th
                bf_tri = ti

        assert bvh_tri == bf_tri, f"{case_name} ray {r_idx}: bvh_tri={bvh_tri} != bf_tri={bf_tri}"
        assert bvh_t == bf_t, f"{case_name} ray {r_idx}: bvh_t={bvh_t} != bf_t={bf_t}"


def test_stackless_bvh_logarithmic_scaling() -> None:
    """Empirical proof that stackless BVH triangle tests scale as O(log T), not O(T)."""
    cam = CameraSpec.look_at((0.0, -1.5, 1.2), (0.0, 0.0, 0.25), width=16, height=16)
    cam_a = cam.to_array()
    rays_o = np.broadcast_to(cam_a[0:3][None, :], (64, 3)).copy()
    us = np.linspace(1.5, 14.5, 8, dtype=np.float32)
    vs = np.linspace(1.5, 14.5, 8, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs, indexing="xy")
    dx = (uu.ravel() - cam_a[14]) / cam_a[12]
    dy = (vv.ravel() - cam_a[15]) / cam_a[13]
    rays_d = cam_a[9:12][None, :] + dx[:, None] * cam_a[3:6][None, :] - dy[:, None] * cam_a[6:9][None, :]
    rays_d /= np.linalg.norm(rays_d, axis=-1, keepdims=True)

    avg_tests: dict[int, float] = {}
    for grid_n in (4, 8, 16, 32):
        verts, tris = _make_grid_mesh(grid_n, grid_n, flat=False)
        st = _morton_sort_tris_cpu(verts, tris)
        nodes, n_leaves = _bvh_refit_cpu(verts, st)
        tot = 0
        for r in range(rays_d.shape[0]):
            _, _, cnt = _trace_mesh_bvh_scalar(rays_o[r], rays_d[r], verts, st, nodes, n_leaves)
            tot += cnt
        avg_tests[int(st.shape[0])] = tot / float(rays_d.shape[0])

    # Going from 32 tris -> 2048 tris (64x more triangles!): BVH work grows < 6x (log scaling!)
    ratio_64x = avg_tests[2048] / max(avg_tests[32], 1.0)
    assert avg_tests[2048] < 40.0, f"Expected O(log T) < 40 tri tests at T=2048, got {avg_tests}"
    assert ratio_64x < 6.0, f"Expected sub-linear O(log T) growth across 64x T, got {ratio_64x:.2f}x ({avg_tests})"


# ---------------------------------------------------------------------------
# 2. Tile-Cone Primary & Shadow-Beam Broadphase Soundness
# ---------------------------------------------------------------------------

def _geom_bound_radius_cpu(gd: np.ndarray) -> float:
    kind = int(round(float(gd[0])))
    s0 = abs(float(gd[8]))
    if kind == 0:
        return s0 + 1e-3
    s1 = abs(float(gd[9]))
    if kind == 2:
        return s0 + s1 + 1e-3
    if kind == 3:
        return math.hypot(s0, s1) + 1e-3
    s2 = abs(float(gd[10]))
    return math.sqrt(s0 * s0 + s1 * s1 + s2 * s2) + 1e-3


def _sphere_hits_cone_cpu(
    c: np.ndarray, r: float, o: np.ndarray, axis: np.ndarray, cos_h: float, sin_h: float, depth_max: float
) -> bool:
    if cos_h <= 0.0:
        return True
    v = c - o
    d2 = float(np.dot(v, v))
    if d2 <= r * r:
        return True
    if d2 > (depth_max + r) ** 2:
        return False
    z = float(np.dot(v, axis))
    r_perp = math.sqrt(max(0.0, d2 - z * z))
    s_in = z * cos_h + r_perp * sin_h
    if s_in <= 0.0:
        return False
    return (r_perp * cos_h - z * sin_h) <= r


def _sphere_hits_shadow_beam_cpu(
    c: np.ndarray, r: float, tile_c: np.ndarray, tile_r: float, sun_dir: np.ndarray
) -> bool:
    v = c - tile_c
    r_sum = r + tile_r
    proj = float(np.dot(v, sun_dir))
    if proj < -r_sum:
        return False
    d2 = float(np.dot(v, v))
    d2_perp = (d2 - proj * proj) if proj >= 0.0 else d2
    return d2_perp <= r_sum * r_sum


def test_tile_cone_and_shadow_beam_broadphase_soundness() -> None:
    rng = np.random.default_rng(2026)
    W, H = 64, 64
    cam = CameraSpec.look_at((0.0, -3.0, 1.2), (0.0, 0.0, 0.4), fov_y_deg=60.0, width=W, height=H)
    cam_a = cam.to_array()

    # Build 256 primitives of all 4 kinds scattered across a wide field (including behind camera & near apex)
    G = 256
    specs: list[GeomVisualSpec] = []
    for g in range(G):
        kind = g % 4
        pos = rng.uniform([-6.0, -5.0, 0.05], [6.0, 6.0, 3.0]).astype(np.float32)
        if g == 0:
            pos = cam_a[0:3] + np.array([0.05, 0.05, 0.0], dtype=np.float32)  # encloses camera origin
        q = rng.normal(size=(4,)).astype(np.float32)
        q /= np.linalg.norm(q)
        sz = rng.uniform([0.08, 0.08, 0.08], [0.28, 0.28, 0.28]).astype(np.float32)
        specs.append(GeomVisualSpec(kind, pos, q, sz, seg_id=g + 1))
    geoms = pack_geoms_for_render(specs, B=1)[0]  # [G, 20]
    depth_max = 15.0
    sun_dir = np.array([0.45, 0.35, 0.82], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)

    def _ray(px: int, py: int) -> np.ndarray:
        u = (px + 0.5 - cam_a[14]) / cam_a[12]
        v = (py + 0.5 - cam_a[15]) / cam_a[13]
        rd = cam_a[9:12] + u * cam_a[3:6] - v * cam_a[6:9]
        return (rd / np.linalg.norm(rd)).astype(np.float32)

    kept_total = 0
    tested_total = 0
    for ty in range(0, H, 8):
        for tx in range(0, W, 16):
            x1, y1 = min(tx + 15, W - 1), min(ty + 7, H - 1)
            corners = [_ray(tx, ty), _ray(x1, ty), _ray(tx, y1), _ray(x1, y1)]
            ax = sum(corners)
            ax /= np.linalg.norm(ax)
            mc = min(float(np.dot(ax, c)) for c in corners)
            cos_h = max(-1.0, min(1.0, mc - 2e-3))
            sin_h = math.sqrt(max(0.0, 1.0 - cos_h * cos_h))

            # Build all rays in tile (sample 4x4 grid inside tile for fast CPU test)
            xs = np.linspace(tx, x1, 4, dtype=np.int32)
            ys = np.linspace(ty, y1, 4, dtype=np.int32)
            tile_rd = np.stack([_ray(int(ix), int(iy)) for iy in ys for ix in xs], axis=0)
            tile_ro = np.broadcast_to(cam_a[0:3][None, :], tile_rd.shape)

            hit_pts = []
            for g in range(G):
                gd = geoms[g]
                cull_keep = _sphere_hits_cone_cpu(gd[1:4], _geom_bound_radius_cpu(gd), cam_a[0:3], ax, cos_h, sin_h, depth_max)
                tested_total += 1
                if cull_keep:
                    kept_total += 1
                tg, _ = _intersect_geom_rays(tile_ro, tile_rd, int(round(float(gd[0]))), gd[1:4], gd[4:8], gd[8:11])
                hit_mask = (tg > 1e-4) & (tg < depth_max)
                if np.any(hit_mask):
                    assert cull_keep, f"False primary cone cull on tile ({tx},{ty}) geom {g} kind={gd[0]}!"
                    hit_pts.append(tile_ro[hit_mask] + tg[hit_mask, None] * tile_rd[hit_mask])

            if hit_pts:
                pts = np.concatenate(hit_pts, axis=0)
                tmn, tmx = pts.min(axis=0), pts.max(axis=0)
                tc = 0.5 * (tmn + tmx)
                tr = 0.5 * float(np.linalg.norm(tmx - tmn)) + 2e-3
                sh_rd = np.broadcast_to(sun_dir[None, :], pts.shape)
                for g in range(G):
                    gd = geoms[g]
                    sh_keep = _sphere_hits_shadow_beam_cpu(gd[1:4], _geom_bound_radius_cpu(gd), tc, tr, sun_dir)
                    ts, _ = _intersect_geom_rays(pts, sh_rd, int(round(float(gd[0]))), gd[1:4], gd[4:8], gd[8:11])
                    if np.any((ts > 1e-3) & (ts < 1e18)):
                        assert sh_keep, f"False shadow-beam cull on tile ({tx},{ty}) geom {g}!"

    cull_rate = 1.0 - (kept_total / float(tested_total))
    assert cull_rate > 0.70, f"Expected >70% tile-cone cull efficiency on G=256 scene, got {cull_rate * 100:.1f}%"


# ---------------------------------------------------------------------------
# 3. Single-Pass Vectorized CPU BBox / Scene Graph Parity & Speedup
# ---------------------------------------------------------------------------

def test_vectorized_bboxes_and_scene_graph_exact_parity_and_speedup() -> None:
    rng = np.random.default_rng(77)
    H, W = 128, 128
    # Synthetic multi-object segmentation with background (-1), floor (0), and 80 object IDs
    seg = np.full((H, W), -1, dtype=np.int32)
    seg[80:, :] = 0
    for k in range(1, 81):
        y0 = int(rng.integers(0, H - 8))
        x0 = int(rng.integers(0, W - 8))
        seg[y0 : y0 + 7, x0 : x0 + 7] = k
    dep = rng.uniform(0.5, 8.0, size=(H, W)).astype(np.float32)
    dep[0:5, 0:5] = np.nan
    dep[10, 10] = np.inf
    id_map = {k: f"item_{k}" for k in range(1, 81)}

    for inc_bg in (False, True):
        for inc_fl in (False, True):
            for min_px in (1, 10, 100000):
                got = extract_semantic_bboxes_2d(
                    seg, id_map, include_background=inc_bg, include_floor=inc_fl, min_pixels=min_px
                )
                ref = _legacy_extract_bboxes_single(
                    seg, id_map, include_background=inc_bg, include_floor=inc_fl, min_pixels=min_px
                )
                assert len(got) == len(ref)
                for g, r in zip(got, ref):
                    assert g["seg_id"] == r["seg_id"]
                    assert g["label"] == r["label"]
                    assert g["bbox_px"] == r["bbox_px"]
                    assert g["pixel_area"] == r["pixel_area"]
                    np.testing.assert_allclose(g["bbox_xyxy"], r["bbox_xyxy"], atol=1e-12)
                    np.testing.assert_allclose(g["centroid_xy"], r["centroid_xy"], atol=1e-12)
                    assert abs(g["visible_fraction"] - r["visible_fraction"]) < 1e-12

    # Scene graph parity (including NaN-only object!)
    seg_nan = seg.copy()
    seg_nan[0:4, 0:4] = 999
    sg_got = build_scene_graph_json(seg_nan, dep, id_map, include_floor=True, min_pixels=4)
    sg_ref = _legacy_scene_graph_single(seg_nan, dep, id_map, include_floor=True, min_pixels=4)
    assert len(sg_got["objects"]) == len(sg_ref["objects"])
    for g, r in zip(sg_got["objects"], sg_ref["objects"]):
        assert g["seg_id"] == r["seg_id"]
        assert g["bbox_px"] == r["bbox_px"]
        if math.isnan(r["median_depth_m"]):
            assert math.isnan(g["median_depth_m"]) and math.isnan(g["min_depth_m"])
        else:
            assert abs(g["median_depth_m"] - r["median_depth_m"]) < 1e-6
            assert abs(g["min_depth_m"] - r["min_depth_m"]) < 1e-6

    # Sparse huge IDs fallback (span > 65536)
    seg_sparse = np.full((32, 32), -1, dtype=np.int32)
    seg_sparse[2:6, 3:9] = 100005
    seg_sparse[10:14, 12:18] = 999999
    got_sp = extract_semantic_bboxes_2d(seg_sparse)
    ref_sp = _legacy_extract_bboxes_single(seg_sparse, None, include_background=False, include_floor=False, min_pixels=1)
    assert got_sp == ref_sp

    # Wall-clock speedup verification on 256x256 with K=128 objects
    H2, W2 = 256, 256
    seg_big = np.zeros((H2, W2), dtype=np.int32)
    for k in range(1, 129):
        r0 = ((k - 1) // 16) * 16
        c0 = ((k - 1) % 16) * 16
        seg_big[r0 : r0 + 14, c0 : c0 + 14] = k
    dep_big = rng.uniform(0.5, 5.0, size=(H2, W2)).astype(np.float32)

    # Warmup
    _ = extract_semantic_bboxes_2d(seg_big)
    _ = _legacy_extract_bboxes_single(seg_big, None, include_background=False, include_floor=False, min_pixels=1)

    t0 = time.perf_counter()
    for _ in range(10):
        _ = extract_semantic_bboxes_2d(seg_big)
    dt_fast = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter()
    for _ in range(10):
        _ = _legacy_extract_bboxes_single(seg_big, None, include_background=False, include_floor=False, min_pixels=1)
    dt_old = (time.perf_counter() - t0) / 10.0

    speedup = dt_old / max(dt_fast, 1e-9)
    assert speedup >= 3.0, f"Expected >= 3x speedup on 256x256 K=128 bboxes, got {speedup:.2f}x (old={dt_old*1e3:.2f}ms, fast={dt_fast*1e3:.2f}ms)"

    # Scene graph speedup (symmetric warmup + interleaved best-of-3 to avoid unrelated GC jitter)
    _ = build_scene_graph_json(seg_big, dep_big)
    _ = _legacy_scene_graph_single(seg_big, dep_big, None, include_floor=False, min_pixels=1)

    dt_sg_fast = float("inf")
    dt_sg_old = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(5):
            _ = build_scene_graph_json(seg_big, dep_big)
        dt_sg_fast = min(dt_sg_fast, (time.perf_counter() - t0) / 5.0)

        t0 = time.perf_counter()
        for _ in range(5):
            _ = _legacy_scene_graph_single(seg_big, dep_big, None, include_floor=False, min_pixels=1)
        dt_sg_old = min(dt_sg_old, (time.perf_counter() - t0) / 5.0)

    sg_speedup = dt_sg_old / max(dt_sg_fast, 1e-9)
    assert sg_speedup >= 1.5, f"Expected >= 1.5x speedup on 256x256 K=128 scene graph, got {sg_speedup:.2f}x"


# ---------------------------------------------------------------------------
# 4. 3D Metric-Depth Unprojection Reference & Lazy Torch Check
# ---------------------------------------------------------------------------

def test_extract_bboxes_3d_cpu_reference() -> None:
    W, H = 64, 64
    cam = CameraSpec.look_at((1.4, -1.2, 0.9), (0.0, 0.0, 0.25), fov_y_deg=55.0, width=W, height=H)
    dr = VisualDRConfig.clean_nominal().nominal_batch(1)
    specs = [
        GeomVisualSpec("sphere", (-0.30, 0.05, 0.22), size=(0.16, 0.0, 0.0), seg_id=1),
        GeomVisualSpec("box", (0.30, 0.00, 0.18), size=(0.14, 0.14, 0.16), seg_id=2),
    ]
    geoms = pack_geoms_for_render(specs, B=1)
    out = render_cpu_reference(cam, dr, W, H, geom_data=geoms, enable_post=True)

    b2d = extract_semantic_bboxes_2d(out["seg_i32"][0, 0])
    b3d = extract_semantic_bboxes_3d_cpu(out["seg_i32"], out["depth_f32"], cam)[0][0]
    assert len(b3d) == len(b2d) == 2

    centers = {1: np.array([-0.30, 0.05, 0.22]), 2: np.array([0.30, 0.00, 0.18])}
    for o2, o3 in zip(b2d, b3d):
        assert o3["seg_id"] == o2["seg_id"]
        assert o3["pixel_area"] == o2["pixel_area"]
        assert o3["bbox_px"] == o2["bbox_px"]
        np.testing.assert_allclose(o3["centroid_xy"], o2["centroid_xy"], atol=1e-6)
        c3 = np.asarray(o3["centroid_3d"], dtype=np.float64)
        # Visible surface centroid must lie inside object's bounding sphere (radius ~0.26 m)
        dist = float(np.linalg.norm(c3 - centers[o3["seg_id"]]))
        assert dist < 0.28, f"3D centroid {c3} too far from center {centers[o3['seg_id']]} (dist={dist})"
        assert 0.5 < o3["min_depth_m"] <= o3["mean_depth_m"] < 5.0


def test_zero_eager_torch_import() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, chrono, chrono.render; assert 'torch' not in sys.modules"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"torch imported eagerly! stderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Live GPU Parity Tests (auto-skip until unified post-join DLL/HSACO build)
# ---------------------------------------------------------------------------

def _has_v43_render_gpu() -> bool:
    if not is_gpu_render_available():
        return False
    try:
        dll = ctypes.CDLL(str(shared_lib_path("chrono_physics_host")))
        return all(
            hasattr(dll, sym)
            for sym in ("crender_render_ex", "crender_get_device_ptrs_v2", "crender_extract_seg_stats_3d")
        )
    except Exception:
        return False


@pytest.mark.skipif(not _has_v43_render_gpu(), reason="Requires rebuilt V4.3 chrono_physics_host DLL + HSACO")
def test_gpu_bvh_vs_legacy_mesh_parity() -> None:
    W, H = 64, 64
    B = 2
    cam = CameraSpec.look_at((0.0, -1.6, 1.1), (0.0, 0.0, 0.25), fov_y_deg=55.0, width=W, height=H)
    dr = VisualDRConfig.clean_nominal().nominal_batch(B)
    verts, tris = _make_grid_mesh(12, 12, flat=False)  # 288 triangles
    mat = MeshMaterialSpec(albedo=(0.85, 0.25, 0.65), roughness=0.35, metallic=0.05, seg_id=100, double_sided=True)

    with ChronoRendererGPU(B=B, n_cams=1, width=W, height=H, max_geoms=4, max_verts=verts.shape[0], max_tris=tris.shape[0]) as r:
        r.set_cameras(cam)
        r.set_visual_dr(dr)
        r.set_mesh(verts, tris, mat)

        r.render_ex(frame_seed=7, enable_mesh=2, enable_post=True, write_hdr=True)
        rgb_bvh = r.read_rgb_u8()
        dep_bvh = r.read_depth_f32()
        seg_bvh = r.read_seg_i32()

        r.render_ex(frame_seed=7, enable_mesh=3, enable_post=True, write_hdr=True)
        rgb_leg = r.read_rgb_u8()
        dep_leg = r.read_depth_f32()
        seg_leg = r.read_seg_i32()

    assert float(np.max(np.abs(dep_bvh - dep_leg))) == 0.0
    assert int(np.sum(seg_bvh != seg_leg)) == 0
    assert int(np.sum(rgb_bvh != rgb_leg)) == 0
    assert int(np.sum(seg_bvh == 100)) > 100


@pytest.mark.skipif(not _has_v43_render_gpu(), reason="Requires rebuilt V4.3 chrono_physics_host DLL + HSACO")
def test_gpu_fused_rigid_post_large_g_and_bboxes_3d_parity() -> None:
    W, H = 64, 64
    B = 2
    cam = CameraSpec.look_at((1.6, -1.6, 1.2), (0.0, 0.0, 0.25), fov_y_deg=55.0, width=W, height=H)
    dr = VisualDRConfig.clean_nominal().nominal_batch(B)

    rng = np.random.default_rng(42)
    specs = [
        GeomVisualSpec("sphere", (-0.30, 0.05, 0.22), size=(0.16, 0.0, 0.0), seg_id=1),
        GeomVisualSpec("box", (0.30, 0.00, 0.18), size=(0.14, 0.14, 0.16), seg_id=2),
        GeomVisualSpec("capsule", (0.00, 0.35, 0.24), size=(0.08, 0.12, 0.0), seg_id=3),
        GeomVisualSpec("cylinder", (0.02, -0.32, 0.16), size=(0.10, 0.14, 0.0), seg_id=4),
    ]
    # Add 124 extra background geoms -> G = 128 (> 64 SMEM chunk streaming!)
    for g in range(4, 128):
        pos = rng.uniform([-3.5, 1.2, 0.15], [3.5, 5.0, 1.5]).astype(np.float32)
        specs.append(GeomVisualSpec(g % 4, pos, size=(0.09, 0.09, 0.09), seg_id=(g % 60) + 5))
    geoms = pack_geoms_for_render(specs, B=B)

    with ChronoRendererGPU(B=B, n_cams=1, width=W, height=H, max_geoms=128) as r:
        assert r.geom_device_ptr() != 0
        r.set_cameras(cam)
        r.set_visual_dr(dr)
        r.set_geoms(geoms)

        # Fused 1-pass (write_hdr=False)
        r.render_ex(frame_seed=11, enable_mesh=False, enable_post=True, write_hdr=False)
        rgb_fused = r.read_rgb_u8()
        dep_fused = r.read_depth_f32()
        seg_fused = r.read_seg_i32()

        # GPU 2D/3D bbox extraction vs CPU reference
        gpu_b3d = r.extract_bboxes_3d(max_seg_ids=128)
        cpu_b3d = extract_semantic_bboxes_3d_cpu(seg_fused, dep_fused, cam, max_seg_ids=128)
        for b in range(B):
            assert len(gpu_b3d[b][0]) == len(cpu_b3d[b][0])
            for go, co in zip(gpu_b3d[b][0], cpu_b3d[b][0]):
                assert go["seg_id"] == co["seg_id"]
                assert go["pixel_area"] == co["pixel_area"]
                assert go["bbox_px"] == co["bbox_px"]
                np.testing.assert_allclose(go["centroid_3d"], co["centroid_3d"], atol=1e-5)

        # Force 2-pass unfused via env var to verify <= 1 LSB RGB and 0.0f depth/seg diff
        prev = os.environ.get("CHRONO_RENDER_FUSED_POST")
        os.environ["CHRONO_RENDER_FUSED_POST"] = "0"
        try:
            r.render_ex(frame_seed=11, enable_mesh=False, enable_post=True, write_hdr=True)
            rgb_2p = r.read_rgb_u8()
            dep_2p = r.read_depth_f32()
            seg_2p = r.read_seg_i32()
        finally:
            if prev is None:
                os.environ.pop("CHRONO_RENDER_FUSED_POST", None)
            else:
                os.environ["CHRONO_RENDER_FUSED_POST"] = prev

    assert int(np.max(np.abs(rgb_fused.astype(np.int32) - rgb_2p.astype(np.int32)))) <= 1
    assert float(np.max(np.abs(dep_fused - dep_2p))) == 0.0
    assert int(np.sum(seg_fused != seg_2p)) == 0


def test_bvh_negative_near_axis_grazing_ray_cpu() -> None:
    """Regression test (#446): negative near-axis grazing ray (-1e-8) must NOT be falsely culled."""
    verts = np.array(
        [
            [-5.0, 20000.0, 0.99975],
            [5.0, 20000.0, 0.99975],
            [0.0, 20000.0, 0.99985],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    nodes, n_leaves = _bvh_refit_cpu(verts, tris)
    o = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    d = np.array([0.0, 1.0, -1e-8], dtype=np.float32)
    d = d / np.linalg.norm(d)
    bvh_t, bvh_tri, _ = _trace_mesh_bvh_scalar(o, d, verts, tris, nodes, n_leaves, t_max=50000.0, double_sided=True)
    assert bvh_tri == 0, f"False cull on negative near-axis grazing ray! bvh_tri={bvh_tri}, bvh_t={bvh_t}"
    assert abs(bvh_t - 20000.0) < 1e-2


@pytest.mark.skipif(not _has_v43_render_gpu(), reason="Requires rebuilt V4.3 chrono_physics_host DLL + HSACO")
def test_gpu_bvh_negative_near_axis_grazing_ray_and_inside_sphere_parity() -> None:
    """Live GPU regression (#446): negative near-axis grazing ray BVH==legacy & inside-sphere GPU==CPU parity."""
    W, H = 33, 33
    cam_g = CameraSpec(
        pos=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        right=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        up=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        fwd=np.array([0.0, 1.0, -1e-8], dtype=np.float32),
        fx=32.0,
        fy=32.0,
        cx=16.5,
        cy=16.5,
        width=W,
        height=H,
    )
    dr_g = VisualDRConfig.clean_nominal(floor_z=-1e6, depth_max=50000.0).nominal_batch(1)
    verts = np.array(
        [
            [-5.0, 20000.0, 0.99975],
            [5.0, 20000.0, 0.99975],
            [0.0, 20000.0, 0.99985],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mat = MeshMaterialSpec(albedo=(0.8, 0.3, 0.5), roughness=0.4, metallic=0.0, seg_id=88, double_sided=True)

    with ChronoRendererGPU(B=1, n_cams=1, width=W, height=H, max_geoms=2, max_verts=3, max_tris=1) as r:
        r.set_cameras(cam_g)
        r.set_visual_dr(dr_g)
        r.set_mesh(verts, tris, mat)

        r.render_ex(frame_seed=0, enable_mesh=2, enable_post=True, write_hdr=True)
        seg_bvh = r.read_seg_i32()
        dep_bvh = r.read_depth_f32()
        rgb_bvh = r.read_rgb_u8()

        r.render_ex(frame_seed=0, enable_mesh=3, enable_post=True, write_hdr=True)
        seg_leg = r.read_seg_i32()
        dep_leg = r.read_depth_f32()
        rgb_leg = r.read_rgb_u8()

    assert int(seg_leg[0, 0, 16, 16]) == 88
    assert int(np.sum(seg_bvh != seg_leg)) == 0, f"BVH grazing-ray mismatch: center seg={seg_bvh[0,0,16,16]}"
    assert float(np.max(np.abs(dep_bvh - dep_leg))) == 0.0
    assert int(np.sum(rgb_bvh != rgb_leg)) == 0

    # Inside-sphere camera GPU vs render_cpu_reference parity (flipped normal + skip_g shadow)
    cam_in = CameraSpec.look_at((0.0, 0.0, 0.5), (0.0, 1.0, 0.5), width=32, height=32)
    dr_in = VisualDRConfig.clean_nominal().nominal_batch(1)
    geoms_in = pack_geoms_for_render([GeomVisualSpec("sphere", (0.0, 0.0, 0.5), size=(1.0, 0.0, 0.0), seg_id=7)], B=1)
    cpu_in = render_cpu_reference(cam_in, dr_in, 32, 32, geom_data=geoms_in, enable_post=True)
    with ChronoRendererGPU(B=1, n_cams=1, width=32, height=32, max_geoms=2) as r2:
        r2.set_cameras(cam_in)
        r2.set_visual_dr(dr_in)
        r2.set_geoms(geoms_in)
        r2.render_ex(frame_seed=0, enable_mesh=False, enable_post=True, write_hdr=False)
        gpu_rgb = r2.read_rgb_u8()
        gpu_dep = r2.read_depth_f32()
        gpu_seg = r2.read_seg_i32()

    assert int(np.sum(gpu_seg != cpu_in["seg_i32"])) == 0
    assert float(np.max(np.abs(gpu_dep - cpu_in["depth_f32"]))) < 1e-3
    assert int(np.max(np.abs(gpu_rgb.astype(np.int32) - cpu_in["rgb_u8"].astype(np.int32)))) <= 1
