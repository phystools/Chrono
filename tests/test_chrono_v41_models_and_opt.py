"""Chrono V4.1 Verification Suite: 6-Family Non-PPO Model Zoo, GPU Bridge, D4/D5 & PBR/ACES.

CPU / PyTorch-CPU tests (run everywhere):
  1. Lazy zero-hard-torch import check & package version `4.1.0-alpha.1`
  2. Model Family 1: `ACTPolicyNet` + `ACTPolicyAdapter` (CVAE loss, chunking, bounds, NumPy fallback)
  3. Model Family 2: `ShortcutConsistencyFlowNet` + `ConsistencyFlowPolicyAdapter` (1-step/2-step + shortcut loss)
  4. Model Family 3: `LatentRSSMWorldModel` + `WorldModelMPPIAdapter` (GPU/CPU batched MPPI convergence + NumPy fallback)
  5. Model Family 4: `FastTD3SACAgent` + `OffPolicySACAdapter` (SAC & TD3 + direct `ChronoGPUReplayBuffer` updates)
  6. Model Family 5: `DecisionTransformerNet` + `DecisionTransformerAdapter` (causal invariance, RTG decrement, partial resets)
  7. Model Family 6: `PhotorealisticVLMEvaluator` + `OpenWeightsVLMClient` (0..1000 & 0..1 IoU vs `extract_semantic_bboxes_2d`, QA, planning)
  8. `ChronoGPUReplayBuffer`, `gpu_preprocess_rgbd`, `CompiledPolicyAccelerator`, `_CudaArrayView`
  9. D4 fix (`chrono/autotune.py`): Apple7/8 vs Apple9/10 `.metallib` selection
 10. D5 fix (`chrono/gym_env.py` & `chrono/physics.py`): selective partial-reset warm-start wiring & graceful fallback
 11. V4.1 PBR material modes (`0..4`) & ACES Filmic tone-mapping (`enable_post=2`) CPU reference parity

Live GPU tests (auto-run when native GPU libs available; STRICTLY `B <= 4`, `64x64`):
 12. V4.1 GPU PBR material modes (`0..4`) & ACES (`enable_post=2`) vs Reinhard (`enable_post=1`) + V4.0 smooth parity
 13. Live `ChronoPhysics` `get_state_layout()` + `reset_ws_masked()` + `get_device_ptrs()` (`B <= 4`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chrono  # noqa: E402
from chrono import (  # noqa: E402
    MATERIAL_MODE_TO_ID,
    ACTPolicyAdapter,
    CameraSpec,
    ChronoGPUReplayBuffer,
    ChronoPhysics,
    ChronoRendererGPU,
    ChronoVecEnv,
    CompiledPolicyAccelerator,
    ConsistencyFlowPolicyAdapter,
    DecisionTransformerAdapter,
    GeomVisualSpec,
    GpuProfile,
    OffPolicySACAdapter,
    OpenWeightsVLMClient,
    PhotorealisticVLMEvaluator,
    VisualDRConfig,
    WorldModelMPPIAdapter,
    compute_bbox_iou,
    detect_apple_gpu_family,
    extract_semantic_bboxes_2d,
    gpu_preprocess_rgbd,
    is_gpu_render_available,
    pack_cameras,
    pack_geoms_for_render,
    parse_grounding_json,
    parse_physics_qa_json,
    parse_subgoal_plan_json,
    render_cpu_reference,
)
from chrono.autotune import _pick_metal_module  # noqa: E402
from chrono.torch_bridge import _CudaArrayView, cuda_ptr_to_torch  # noqa: E402


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 1. Version & Zero-Hard-Torch Lazy Import Check
# ---------------------------------------------------------------------------

def test_v41_version_and_lazy_torch_import() -> None:
    assert chrono.__version__ == "4.1.0-alpha.1"
    # Importing chrono in a fresh subprocess must NOT eagerly import torch
    code = (
        "import sys; sys.path.insert(0, %r); import chrono; "
        "assert chrono.__version__ == '4.1.0-alpha.1'; "
        "assert 'torch' not in sys.modules, 'chrono eagerly imported torch!'; "
        "print('OK')"
    ) % str(ROOT)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Model Family 1: ACT (Action Chunking with Transformers)
# ---------------------------------------------------------------------------

def test_act_policy_adapter_numpy_fallback() -> None:
    B, H, A, D = 3, 6, 4, 8
    rng = np.random.default_rng(0)
    w = rng.standard_normal((D, H * A)).astype(np.float32) * 0.2

    def _np_chunk(obs: dict[str, Any]) -> np.ndarray:
        return (obs["proprio"] @ w).reshape((B, H, A)) * 3.0  # intentionally exceeds [-1, 1]

    adapter = ACTPolicyAdapter(
        _np_chunk,
        chunk_horizon=H,
        action_dim=A,
        exec_steps=1,
        temporal_ensemble=True,
        exp_weight_k=0.05,
        action_low=-0.75,
        action_high=0.75,
    )
    adapter.reset(B)
    for _ in range(5):
        act = adapter.act({"proprio": rng.standard_normal((B, D)).astype(np.float32)})
        assert act.shape == (B, A) and act.dtype == np.float32
        # Lean-4 convex temporal ensemble strictly preserves [-0.75, 0.75]
        assert float(np.min(act)) >= -0.75 - 1e-6
        assert float(np.max(act)) <= 0.75 + 1e-6


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_act_policy_net_cvae_loss_and_adapter() -> None:
    import torch
    from chrono import ACTPolicyNet

    torch.manual_seed(0)
    B, H, A, D = 4, 8, 5, 12
    net = ACTPolicyNet(obs_dim=D, action_dim=A, chunk_horizon=H, d_model=64, n_heads=4, num_enc_layers=1, num_dec_layers=1, img_channels=4)
    prop = torch.randn(B, D)
    img = torch.randn(B, 4, 32, 32)
    tgt_act = torch.tanh(torch.randn(B, H, A))

    loss, info = net.compute_loss(prop, tgt_act, image=img, kl_weight=2.0)
    assert torch.isfinite(loss)
    assert info["l1_loss"] >= 0.0 and info["kl_loss"] >= 0.0
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

    net.eval()
    acc = CompiledPolicyAccelerator(lambda p, im: net.predict_chunk(p, image=im), amp=False)
    adapter = ACTPolicyAdapter(net, exec_steps=2, temporal_ensemble=True, accelerator=acc)
    adapter.reset(B)
    a1 = adapter.act({"proprio": prop.numpy(), "rgbd": img.numpy()})
    assert a1.shape == (B, A) and np.all(np.isfinite(a1))
    assert float(np.min(a1)) >= -1.0 - 1e-6 and float(np.max(a1)) <= 1.0 + 1e-6
    adapter.reset(B, env_mask=np.array([True, False, True, False]))
    a2 = adapter.act({"proprio": prop.numpy(), "rgbd": img.numpy()})
    assert a2.shape == (B, A) and np.all(np.isfinite(a2))


# ---------------------------------------------------------------------------
# 3. Model Family 2: Shortcut / Consistency Rectified-Flow (1-step & 2-step)
# ---------------------------------------------------------------------------

def test_consistency_flow_exact_recovery_numpy() -> None:
    B, H, A = 3, 4, 3
    target = np.linspace(-0.6, 0.6, B * H * A, dtype=np.float32).reshape((B, H, A))

    # Perfect straight-line shortcut velocity: v(x, tau, dt, cond) = (target - x) / (1 - tau)
    def _perfect_vel(x: np.ndarray, tau: np.ndarray, dt_step: np.ndarray, cond: np.ndarray) -> np.ndarray:
        rem = np.maximum(1.0 - tau[:, None, None], 1e-6)
        return (target - x) / rem

    for n_steps in (1, 2):
        pol = ConsistencyFlowPolicyAdapter(_perfect_vel, chunk_horizon=H, action_dim=A, n_steps=n_steps, seed=11)
        obs = {"proprio": np.zeros((B, 6), dtype=np.float32)}
        chunk = pol.sample_chunk(obs)
        np.testing.assert_allclose(chunk, target, atol=1e-5)
        pol.reset(B)
        a = pol.act(obs)
        np.testing.assert_allclose(a, target[:, 0, :], atol=1e-5)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_shortcut_consistency_flow_net_and_loss() -> None:
    import torch
    from chrono import ShortcutConsistencyFlowNet

    torch.manual_seed(1)
    B, H, A, D = 6, 8, 4, 10
    net = ShortcutConsistencyFlowNet(cond_dim=D, action_dim=A, chunk_horizon=H, hidden_dim=64, num_blocks=2)
    cond = torch.randn(B, D)
    clean_act = torch.tanh(torch.randn(B, H, A))

    loss, stats = net.compute_shortcut_loss(clean_act, cond, bootstrap_frac=0.34)
    assert torch.isfinite(loss)
    assert stats["fm_loss"] >= 0.0 and stats["bootstrap_loss"] >= 0.0
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

    net.eval()
    for steps in (1, 2):
        adapter = ConsistencyFlowPolicyAdapter(net, n_steps=steps, exec_steps=1, temporal_ensemble=True)
        adapter.reset(B)
        act = adapter.act({"proprio": cond.numpy()})
        assert act.shape == (B, A) and np.all(np.isfinite(act))
        assert float(np.min(act)) >= -1.0 - 1e-6 and float(np.max(act)) <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 4. Model Family 3: Latent RSSM World Model + GPU-Batched MPPI / CEM
# ---------------------------------------------------------------------------

def test_world_model_mppi_convergence_numpy() -> None:
    """Verify MPPI planner steers directly toward a known optimal target action."""
    B, A = 4, 3
    target_a = np.array([[0.6, -0.5, 0.4]] * B, dtype=np.float32)

    class _QuadraticWM:
        action_dim = A

        def encode(self, obs: np.ndarray) -> np.ndarray:
            return obs

        def imagine_rollout(self, z0: np.ndarray, action_seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Reward = -||a - target_a||^2 summed over horizon
            diff = action_seqs - target_a[:, None, None, :]
            r_traj = -np.sum(diff * diff, axis=-1)
            ret = np.sum(r_traj, axis=-1)
            return z0, r_traj, ret

    planner = WorldModelMPPIAdapter(
        _QuadraticWM(),
        horizon=4,
        num_samples=128,
        num_iters=5,
        num_elites=24,
        temperature=4.0,
        momentum=0.0,
        seed=0,
    )
    planner.reset(B)
    act = planner.act({"proprio": np.zeros((B, 4), dtype=np.float32)})
    assert act.shape == (B, A)
    err = float(np.mean(np.abs(act - target_a)))
    assert err < 0.12, f"MPPI planner failed to converge to quadratic optimum (MAE={err:.4f})"


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_latent_rssm_world_model_and_batched_mppi_torch() -> None:
    import torch
    from chrono import LatentRSSMWorldModel

    torch.manual_seed(2)
    B, L, D, A = 4, 5, 10, 4
    wm = LatentRSSMWorldModel(obs_dim=D, action_dim=A, latent_dim=32, hidden_dim=64)
    obs_seq = torch.randn(B, L, D)
    act_seq = torch.tanh(torch.randn(B, L, A))
    rew_seq = torch.randn(B, L)

    loss, stats = wm.compute_world_model_loss(obs_seq, act_seq, rew_seq)
    assert torch.isfinite(loss) and stats["dyn_loss"] >= 0.0
    loss.backward()

    wm.eval()
    planner = WorldModelMPPIAdapter(wm, horizon=6, num_samples=32, num_iters=2, num_elites=8, warm_start=True)
    planner.reset(B)
    a1 = planner.act({"proprio": obs_seq[:, 0].numpy()})
    assert a1.shape == (B, A) and np.all(np.isfinite(a1))
    planner.reset(B, env_mask=np.array([True, False, False, True]))
    a2 = planner.act({"proprio": obs_seq[:, 1].numpy()})
    assert a2.shape == (B, A) and np.all(np.isfinite(a2))


# ---------------------------------------------------------------------------
# 5. Model Family 4: FastTD3 / SAC + Direct ChronoGPUReplayBuffer Update
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_fast_td3_sac_agent_and_gpu_replay_update(algo: str) -> None:
    import torch
    from chrono import FastTD3SACAgent

    torch.manual_seed(3)
    B, D, A = 4, 10, 4
    buf = ChronoGPUReplayBuffer(capacity=B * 16, proprio_dim=D, action_dim=A, num_envs=B, device="cpu")
    for t in range(10):
        buf.add_batch(
            torch.randn(B, D),
            torch.tanh(torch.randn(B, A)),
            torch.randn(B),
            torch.zeros(B, dtype=torch.uint8),
        )

    agent = FastTD3SACAgent(obs_dim=D, action_dim=A, hidden_dim=64, algo=algo)
    w_before = agent.q1.net[0].weight.detach().clone()
    metrics = agent.update_from_replay_buffer(buf, batch_size=16, gradient_steps=2, policy_delay=1)
    assert np.isfinite(metrics["critic_loss"]) and np.isfinite(metrics["actor_loss"])
    assert not torch.allclose(w_before, agent.q1.net[0].weight), "Critic weights did not update!"

    adapter = OffPolicySACAdapter(agent, deterministic=True)
    a_det = adapter.act({"proprio": np.zeros((B, D), dtype=np.float32)})
    assert a_det.shape == (B, A) and np.all(np.isfinite(a_det))
    assert float(np.min(a_det)) >= -1.0 - 1e-6 and float(np.max(a_det)) <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 6. Model Family 5: Decision Transformer (Causal Invariance + Rolling Buffer)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_decision_transformer_causality_and_adapter() -> None:
    import torch
    from chrono import DecisionTransformerNet

    torch.manual_seed(4)
    B, K, D, A = 3, 6, 8, 4
    dt = DecisionTransformerNet(obs_dim=D, action_dim=A, d_model=64, n_heads=4, num_layers=2, context_len=K)
    dt.eval()

    rtg = torch.ones(B, K, 1) * 10.0
    states = torch.randn(B, K, D)
    actions = torch.tanh(torch.randn(B, K, A))
    ts = torch.arange(K).unsqueeze(0).expand(B, K)

    out1 = dt(rtg, states, actions, ts)
    # Perturb future tokens (t >= 3) -> predictions at t < 3 MUST be bit-identical (strict causality!)
    states_mod = states.clone()
    states_mod[:, 3:, :] += 5.0
    actions_mod = actions.clone()
    actions_mod[:, 3:, :] *= -1.0
    out2 = dt(rtg, states_mod, actions_mod, ts)
    assert torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-5), "Causal mask violation in DecisionTransformerNet!"

    loss = dt.compute_loss(rtg, states, actions, ts)
    assert torch.isfinite(loss)

    adapter = DecisionTransformerAdapter(dt, target_return=25.0, return_scale=5.0)
    adapter.reset(B)
    a0 = adapter.act({"proprio": np.zeros((B, D), dtype=np.float32)})
    assert a0.shape == (B, A) and np.all(np.isfinite(a0))
    adapter.observe_reward(np.array([2.5, 5.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(adapter._cur_rtg, [4.5, 4.0, 5.0], atol=1e-5)
    adapter.reset(B, env_mask=np.array([True, False, False]))
    np.testing.assert_allclose(adapter._cur_rtg, [5.0, 4.0, 5.0], atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Model Family 6: PhotorealisticVLMEvaluator & OpenWeightsVLMClient
# ---------------------------------------------------------------------------

def test_photorealistic_vlm_evaluator_grounding_qa_and_planning() -> None:
    # Render a small 2-object scene to get exact ground-truth seg_i32 + boxes
    cam = CameraSpec.look_at((1.2, -1.0, 0.85), (0.0, 0.0, 0.2), fov_y_deg=55.0, width=64, height=64)
    dr = VisualDRConfig.clean_nominal().nominal_batch(1)
    geoms = pack_geoms_for_render(
        [
            GeomVisualSpec("sphere", (-0.25, 0.0, 0.20), size=(0.16, 0, 0), albedo=(0.88, 0.2, 0.2), seg_id=1),
            GeomVisualSpec("box", (0.28, 0.0, 0.16), size=(0.14, 0.14, 0.16), albedo=(0.2, 0.6, 0.9), seg_id=2),
        ],
        B=1,
    )
    ref = render_cpu_reference(pack_cameras(cam, 1), dr, 64, 64, geom_data=geoms, enable_post=True)
    seg = ref["seg_i32"][0, 0]
    rgb = ref["rgb_u8"][0, 0]
    id_map = {1: "red_apple", 2: "blue_mug"}
    gt_boxes = extract_semantic_bboxes_2d(seg, id_map)
    assert len(gt_boxes) == 2

    # Build a Qwen2.5-VL 0..1000 scale JSON response matching ground truth exactly
    qwen_objs = [
        {"label": b["label"], "bbox": [round(v * 1000) for v in b["bbox_xyxy"]]}
        for b in gt_boxes
    ]
    g_json = f"```json\n{json.dumps({'objects': qwen_objs})}\n```"
    g_res = PhotorealisticVLMEvaluator.evaluate_grounding(g_json, seg, id_map)
    assert g_res["parsed_ok"] is True
    assert g_res["mean_iou"] > 0.95
    assert g_res["acc_at_50"] == 1.0

    # Also test 0..1 normalized boxes & IoU helper
    norm_objs = [{"label": b["label"], "bbox": b["bbox_xyxy"]} for b in gt_boxes]
    g_res_norm = PhotorealisticVLMEvaluator.evaluate_grounding(json.dumps({"objects": norm_objs}), gt_boxes)
    assert g_res_norm["mean_iou"] > 0.999
    assert abs(compute_bbox_iou([0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]) - (0.0625 / 0.4375)) < 1e-6

    # Physics & deformable-state QA scoring (boolean, categorical, numeric)
    qa_items = [
        {"question": "Is the gel cube compressed?", "expected": "yes", "type": "boolean"},
        {"question": "Which side is the apple?", "expected": "left", "type": "exact"},
        {"question": "Estimate object count.", "expected": 2.0, "type": "numeric", "tolerance": 0.1},
    ]
    qa_resps = [
        '{"answer": "Yes", "confidence": 0.94, "reasoning": "Volume visibly compressed."}',
        '{"answer": "left", "confidence": 0.91, "reasoning": "Apple is to the left of the mug."}',
        '{"answer": "2 objects", "confidence": 0.99, "reasoning": "Two objects on table."}',
    ]
    qa_eval = PhotorealisticVLMEvaluator.evaluate_physics_qa(qa_resps, qa_items)
    assert qa_eval["accuracy"] == 1.0 and qa_eval["parse_rate"] == 1.0

    # Closed-loop subgoal plan parsing + malformed fallback
    plan_ok = PhotorealisticVLMEvaluator.evaluate_subgoal_plan(
        '{"stage": "push", "target": "blue_mug", "action": "push", "waypoint_xy": [0.25, -0.10], "done": false, "reasoning": "Push mug to coaster"}',
        expected_target="blue_mug",
        expected_actions=["push", "approach"],
    )
    assert plan_ok["valid"] is True and plan_ok["plan"]["waypoint_xy"] == [0.25, -0.10]

    plan_bad = parse_subgoal_plan_json("not json at all")
    assert plan_bad["_parsed_ok"] is False and plan_bad["action"] == "hold"

    # End-to-end mock OpenWeightsVLMClient suite
    def _mock_vlm(img_arr: np.ndarray, prompt: str) -> str:
        if "Locate the following" in prompt:
            return g_json
        if "Plan the next" in prompt:
            return '{"stage": "approach", "target": "blue_mug", "action": "approach", "waypoint_xy": [0.2, 0.0], "done": false, "reasoning": "Approach mug"}'
        return qa_resps[0]

    client = OpenWeightsVLMClient("Qwen/Qwen2.5-VL-3B-Instruct", backend="callable", infer_fn=_mock_vlm)
    ev = PhotorealisticVLMEvaluator(client)
    suite = ev.run_eval_suite(
        rgb,
        gt_boxes_or_seg=seg,
        id_to_label=id_map,
        qa_items=[qa_items[0]],
        plan_instruction="Push blue mug onto coaster",
    )
    assert suite["grounding"]["mean_iou"] > 0.95
    assert suite["physics_qa"]["accuracy"] == 1.0
    assert suite["subgoal_plan"]["parsed_ok"] is True


# ---------------------------------------------------------------------------
# 8. GPU Bridge: ReplayBuffer, gpu_preprocess_rgbd, Accelerator, CAI View
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_torch_bridge_replay_preprocess_and_accelerator() -> None:
    import torch

    # 1. gpu_preprocess_rgbd (resize + ImageNet norm + depth concat + DR jitter)
    B, C, H, W = 3, 2, 48, 48
    rgb = torch.randint(0, 256, (B, C, H, W, 3), dtype=torch.uint8)
    dep = torch.rand((B, C, H, W), dtype=torch.float32) * 5.0
    out = gpu_preprocess_rgbd(rgb, dep, out_hw=(32, 32), depth_max=4.0, dr_jitter=True)
    assert tuple(out.shape) == (B, C, 4, 32, 32)
    assert torch.isfinite(out).all()
    assert float(out[:, :, 3].min()) >= 0.0 and float(out[:, :, 3].max()) <= 1.0 + 1e-5

    # 2. ChronoGPUReplayBuffer circular overwrite + episode-clean sequence sampling
    buf = ChronoGPUReplayBuffer(
        capacity=2 * 10,
        proprio_dim=4,
        action_dim=2,
        num_envs=2,
        rgb_shape=(1, 8, 8, 3),
        depth_shape=(1, 8, 8),
        device="cpu",
    )
    for t in range(14):  # wraps circular buffer of time_capacity=10
        done = torch.tensor([1 if t == 7 else 0, 0], dtype=torch.uint8)
        buf.add_batch(
            torch.full((2, 4), float(t)),
            torch.full((2, 2), float(t)),
            torch.full((2,), float(t)),
            done,
            rgb_u8=torch.full((2, 1, 8, 8, 3), t % 255, dtype=torch.uint8),
            depth_f32=torch.full((2, 1, 8, 8), float(t)),
        )
    assert len(buf) == 20 and buf.memory_bytes > 0
    seq = buf.sample_sequences(batch_size=32, seq_len=4, respect_done=True)
    assert tuple(seq["proprio"].shape) == (32, 4, 4)
    assert tuple(seq["rgb_u8"].shape) == (32, 4, 1, 8, 8, 3)
    # No sampled sequence may have done==1 in its prefix [:, :-1]
    assert int(seq["done"][:, :-1].sum()) == 0

    # 3. CompiledPolicyAccelerator eager / AMP / CUDA Graph + failed-capture sig caching
    mod = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.SiLU(), torch.nn.Linear(16, 3)).eval()
    acc = CompiledPolicyAccelerator(mod, amp=False, compile_model=False, use_cuda_graph=torch.cuda.is_available())
    x = torch.randn(4, 6)
    y = acc(x)
    assert tuple(y.shape) == (4, 3) and torch.isfinite(y).all()

    # Verify failed CUDA Graph capture is cached per input signature (never retried every call!)
    import chrono.torch_bridge as tb

    acc_fail = CompiledPolicyAccelerator(mod, amp=False, compile_model=False, use_cuda_graph=True)
    capture_attempts = {"n": 0}

    def _failing_capture(args: Any, kwargs: Any, sig: Any) -> bool:
        capture_attempts["n"] += 1
        return False

    acc_fail._capture_graph = _failing_capture  # type: ignore[method-assign]
    orig_avail = torch.cuda.is_available
    orig_has_cuda = tb._tree_has_cuda_tensor
    try:
        torch.cuda.is_available = lambda: True  # type: ignore[assignment]
        tb._tree_has_cuda_tensor = lambda obj: True  # type: ignore[assignment]
        for _ in range(5):
            _ = acc_fail(x)
        assert capture_attempts["n"] == 1, f"Expected 1 capture attempt, got {capture_attempts['n']}"
        assert acc_fail.eager_calls == 5
    finally:
        torch.cuda.is_available = orig_avail  # type: ignore[assignment]
        tb._tree_has_cuda_tensor = orig_has_cuda  # type: ignore[assignment]

    # 4. _CudaArrayView descriptor + zero-copy pointer check
    view = _CudaArrayView(ptr=0x1000, shape=(2, 3, 4), typestr="<f4")
    cai = view.__cuda_array_interface__
    assert cai["shape"] == (2, 3, 4) and cai["data"] == (0x1000, False) and cai["version"] == 3
    with pytest.raises(ValueError):
        cuda_ptr_to_torch(0, (2, 2), "float32")
    if torch.cuda.is_available():
        src = torch.arange(24, device="cuda", dtype=torch.float32).reshape(2, 3, 4)
        wrapped = cuda_ptr_to_torch(src.data_ptr(), (2, 3, 4), torch.float32)
        assert wrapped.data_ptr() == src.data_ptr()
        assert torch.equal(wrapped, src)


# ---------------------------------------------------------------------------
# 9. D4 Fix: Apple9+ Metal Module Selection (`chrono/autotune.py`)
# ---------------------------------------------------------------------------

def test_d4_apple9_metallib_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import chrono.autotune as at

    metal_dir = tmp_path / "metal"
    metal_dir.mkdir(parents=True)
    src_all = metal_dir / "chrono_all.metal"
    src_all.write_text("// metal src\n", encoding="utf-8")
    generic_lib = tmp_path / "chrono_all_metal.metallib"
    generic_lib.write_bytes(b"MTLB_APPLE7")
    # Make metallib strictly newer than .metal source
    future_t = src_all.stat().st_mtime + 100.0
    os.utime(generic_lib, (future_t, future_t))
    monkeypatch.setattr(at, "NATIVE_DIR", tmp_path)

    def _mk_prof(cc_major: int, arch: str, name: str, bf16: bool) -> GpuProfile:
        return GpuProfile(
            backend="metal", device_name=name, arch_name=arch, blas_name="MPS",
            cc_major=cc_major, cc_minor=0, num_multiprocessors=16, wave_size=32,
            shared_mem_per_blk=32768, clock_khz=1000000, total_vram_bytes=16 * 1024**3,
            has_fp16_tc=True, has_bf16_tc=bf16, has_vendor_blas=True, unified_memory=True,
            phys_block_size=64, env_block_size=64, target_split_blocks=64,
            recommended_max_mb=4096, recommended_num_envs=1024,
        )

    p_m1 = _mk_prof(7, "apple7_metal3", "Apple M1 Pro", False)
    p_m3 = _mk_prof(9, "apple9_metal3", "Apple M3 Max", True)
    p_m5 = _mk_prof(10, "apple10_metal4", "Apple M5 Pro", True)

    assert detect_apple_gpu_family(p_m1) == 7
    assert detect_apple_gpu_family(p_m3) == 9
    assert detect_apple_gpu_family(p_m5) == 10

    # Apple7 (M1) CAN use generic precompiled .metallib
    assert _pick_metal_module("all", profile=p_m1, arch_name=p_m1.arch_name) == generic_lib
    # Apple9+ (M3/M4/M5) MUST skip Apple7-only generic .metallib and pick .metal JIT source!
    assert _pick_metal_module("all", profile=p_m3, arch_name=p_m3.arch_name) == src_all
    assert _pick_metal_module("all", profile=p_m5, arch_name=p_m5.arch_name) == src_all

    # If a matching family-tagged apple9 metallib exists and is fresh, Apple9 uses it!
    a9_lib = tmp_path / "chrono_all_apple9.metallib"
    a9_lib.write_bytes(b"MTLB_APPLE9")
    os.utime(a9_lib, (future_t, future_t))
    assert _pick_metal_module("all", profile=p_m3, arch_name=p_m3.arch_name) == a9_lib
    # Apple10 still skips apple9 and generic libs -> picks .metal source
    assert _pick_metal_module("all", profile=p_m5, arch_name=p_m5.arch_name) == src_all


# ---------------------------------------------------------------------------
# 10. D5 Fix: Selective Partial-Reset Warm-Start Wiring (`gym_env.py` & `physics.py`)
# ---------------------------------------------------------------------------

def test_d5_gym_env_partial_reset_uses_masked_ws() -> None:
    from chrono.model_extractor import ChronoModelData

    z1 = np.zeros((1,), dtype=np.int32)
    z13 = np.zeros((1, 3), dtype=np.float32)
    q1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    z73 = np.zeros((73,), dtype=np.float32)
    md = ChronoModelData(
        nb=1, nq=7, nv=6, nu=1,
        body_parent=np.array([-1], dtype=np.int32),
        body_jnt_type=np.array([0], dtype=np.int32),
        body_qpos_adr=np.array([0], dtype=np.int32),
        body_dof_adr=np.array([0], dtype=np.int32),
        body_act_idx=np.array([0], dtype=np.int32),
        body_pos=np.array([[0.0, 0.0, 0.42]], dtype=np.float32),
        body_quat=q1.copy(), body_ipos=z13.copy(), body_iquat=q1.copy(),
        body_mass=np.array([1.0], dtype=np.float32),
        body_inertia=np.array([[0.01, 0.01, 0.01]], dtype=np.float32),
        jnt_axis=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        jnt_lo=z73.copy(), jnt_hi=z73.copy(), kp=z73.copy(), kd=z73.copy(),
        tau_lim=z73.copy(), armature=z73.copy(), damping=z73.copy(),
        n_rob_geom=0, rg_body=z1.copy(), rg_type=z1.copy(), rg_pos=z13.copy(),
        rg_quat=q1.copy(), rg_size=z13.copy(), rg_limb=z1.copy(), rg_part=z1.copy(),
        rg_finger=z1.copy(), rg_side=z1.copy(), rg_palmar_n=z13.copy(),
        rg_contype=z1.copy(), rg_conaffinity=z1.copy(),
        n_hold_geom=0, hg_pos=np.zeros((0, 3), np.float32), hg_quat=np.zeros((0, 4), np.float32),
        hg_size=np.zeros((0, 3), np.float32), hg_slot=np.zeros((0,), np.int32), hg_mu=1.0,
        n_wall_geom=0, wg_pos=np.zeros((0, 3), np.float32), wg_quat=np.zeros((0, 4), np.float32),
        wg_size=np.zeros((0, 3), np.float32), wg_mu=1.0,
        grid_min=np.zeros((3,), np.float32), grid_inv_cell=np.ones((3,), np.float32),
        grid_counts=z1.copy(), grid_items=np.zeros((1, 1), np.int32),
        has_floor=1, floor_z=0.0, floor_mu=1.0,
        tracked_bodies=np.zeros((14,), np.int32),
        ee_site_bodies=np.zeros((8,), np.int32), ee_site_pos=np.zeros((8, 3), np.float32),
        ee_site_offsets=np.zeros((5,), np.int32), foot_ankle_bodies=np.zeros((2,), np.int32),
        total_mass=1.0, dt=0.004, gravity_z=-9.81,
    )

    class _SpySim:
        backend_name = "mock"
        device_name = "mock"

        def __init__(self, B: int) -> None:
            self.B = B
            self.set_calls: list[bool] = []
            self.masked_calls: list[np.ndarray] = []
            self.qpos = np.tile(np.array([0.0, 0.0, 0.40, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (B, 1))
            self.qvel = np.zeros((B, 6), dtype=np.float32)

        def set_state(self, q, v, c, *, clear_ws: bool = True) -> None:
            if q is not None:
                self.qpos = q.copy()
                self.set_calls.append(bool(clear_ws))
            if v is not None:
                self.qvel = v.copy()

        def reset_ws_masked(self, mask: np.ndarray) -> bool:
            self.masked_calls.append(np.asarray(mask, dtype=bool).copy())
            return True

        def step(self, *args: Any, **kwargs: Any) -> None:
            # Make env 1 fall below z=0.18 while envs 0, 2, 3 remain healthy!
            self.qpos[1, 2] = 0.05

        def get_state(self) -> dict[str, np.ndarray]:
            return {
                "qpos": self.qpos.copy(),
                "qvel": self.qvel.copy(),
                "ncon": np.zeros((self.B,), dtype=np.int32),
                "max_pen": np.zeros((self.B,), dtype=np.float32),
                "com": np.zeros((self.B, 3), dtype=np.float32),
            }

        def close(self) -> None:
            pass

    # Instantiate ChronoVecEnv bypassing native GPU construction via __new__
    env = ChronoVecEnv.__new__(ChronoVecEnv)
    env.md = md
    env.num_envs = 4
    env.decimation = 1
    env.pg_iters = 4
    env.max_episode_steps = 100
    env.action_scale = 0.5
    env.task_name = "quadruped"
    env._rng = np.random.default_rng(0)
    env.sim = _SpySim(4)  # type: ignore[assignment]
    env.dr = None
    env.dr_strength = 0.0
    env.qpos0 = np.array([0.0, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    env.act_dim = 1
    env._step_count = np.zeros((4,), dtype=np.int32)
    env._qpos = np.tile(env.qpos0, (4, 1))
    env._qvel = np.zeros((4, 6), dtype=np.float32)
    env._ctrl = np.zeros((4, 1), dtype=np.float32)

    _, _, term, trunc, _ = env.step(np.zeros((4, 1), dtype=np.float32))
    assert list(term) == [False, True, False, False]
    assert env.sim.set_calls == [False], "Partial reset must call set_state(..., clear_ws=False)!"
    assert len(env.sim.masked_calls) == 1
    np.testing.assert_array_equal(env.sim.masked_calls[0], np.array([False, True, False, False]))


# ---------------------------------------------------------------------------
# 11. V4.1 PBR Material Modes (0..4) & ACES Filmic Tone-Mapping (CPU Reference)
# ---------------------------------------------------------------------------

def test_v41_material_modes_and_aces_cpu_reference() -> None:
    assert MATERIAL_MODE_TO_ID == {"smooth": 0, "wood": 1, "marble": 2, "brushed_metal": 3, "fabric": 4}
    specs = [
        GeomVisualSpec("sphere", (-0.45, 0.0, 0.22), size=(0.15, 0, 0), albedo=(0.82, 0.30, 0.24), seg_id=1, material_mode="smooth"),
        GeomVisualSpec("box", (-0.15, 0.0, 0.16), size=(0.12, 0.12, 0.16), albedo=(0.62, 0.42, 0.24), seg_id=2, material_mode="wood"),
        GeomVisualSpec("sphere", (0.15, 0.0, 0.22), size=(0.15, 0, 0), albedo=(0.85, 0.84, 0.80), seg_id=3, material_mode="marble"),
        GeomVisualSpec("cylinder", (0.45, 0.0, 0.18), size=(0.10, 0.18, 0), albedo=(0.75, 0.78, 0.82), metallic=0.85, roughness=0.25, seg_id=4, material_mode="brushed_metal"),
        GeomVisualSpec("box", (0.0, 0.35, 0.14), size=(0.18, 0.12, 0.14), albedo=(0.28, 0.56, 0.78), seg_id=5, material_mode="fabric"),
    ]
    geoms = pack_geoms_for_render(specs, B=1)
    assert list(geoms[0, :, 17]) == [0.0, 1.0, 2.0, 3.0, 4.0]

    cam = CameraSpec.look_at((0.0, -1.5, 0.85), (0.0, 0.05, 0.18), fov_y_deg=55.0, width=48, height=48)
    dr = VisualDRConfig.clean_nominal().nominal_batch(1)
    r_reinhard = render_cpu_reference(pack_cameras(cam, 1), dr, 48, 48, geom_data=geoms, enable_post=1)
    r_aces = render_cpu_reference(pack_cameras(cam, 1), dr, 48, 48, geom_data=geoms, enable_post=True, aces_tonemap=True)
    r_aces2 = render_cpu_reference(pack_cameras(cam, 1), dr, 48, 48, geom_data=geoms, enable_post=2)

    np.testing.assert_array_equal(r_aces["rgb_u8"], r_aces2["rgb_u8"])
    assert not np.array_equal(r_reinhard["rgb_u8"], r_aces["rgb_u8"]), "ACES Filmic should differ from Reinhard tone map"
    assert np.all(np.isfinite(r_aces["depth_f32"]))


# ---------------------------------------------------------------------------
# 12–13. Live GPU Tests (STRICTLY B <= 4, 64x64 for RX 6800S TDR Safety)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not is_gpu_render_available(), reason="Native GPU renderer (crender_*) not built/available")
def test_v41_gpu_pbr_materials_and_aces_parity() -> None:
    B, C, W, H = 2, 1, 64, 64
    cam = CameraSpec.look_at((0.0, -1.45, 0.80), (0.0, 0.0, 0.18), fov_y_deg=55.0, width=W, height=H)
    cams = pack_cameras(cam, B=B)
    dr = VisualDRConfig.clean_nominal().nominal_batch(B)

    # Smooth V4.0 parity check (material_mode=0, enable_post=1)
    smooth_specs = [
        GeomVisualSpec("sphere", (-0.25, 0.0, 0.20), size=(0.16, 0, 0), albedo=(0.15, 0.78, 0.88), seg_id=1, material_mode="smooth"),
        GeomVisualSpec("box", (0.25, 0.0, 0.16), size=(0.14, 0.14, 0.16), albedo=(0.90, 0.62, 0.20), seg_id=2, material_mode="smooth"),
    ]
    geoms_smooth = pack_geoms_for_render(smooth_specs, B=B)
    ref_v40 = render_cpu_reference(cams, dr, W, H, geom_data=geoms_smooth, enable_post=1)

    pbr_specs = [
        GeomVisualSpec("sphere", (-0.30, 0.0, 0.20), size=(0.15, 0, 0), albedo=(0.65, 0.42, 0.22), seg_id=1, material_mode="wood"),
        GeomVisualSpec("box", (0.0, 0.0, 0.16), size=(0.12, 0.12, 0.16), albedo=(0.86, 0.85, 0.82), seg_id=2, material_mode="marble"),
        GeomVisualSpec("cylinder", (0.30, 0.0, 0.18), size=(0.10, 0.18, 0), albedo=(0.78, 0.80, 0.85), metallic=0.85, roughness=0.2, seg_id=3, material_mode="brushed_metal"),
        GeomVisualSpec("box", (0.0, 0.30, 0.15), size=(0.20, 0.10, 0.15), albedo=(0.30, 0.55, 0.80), seg_id=4, material_mode="fabric"),
    ]
    geoms_pbr = pack_geoms_for_render(pbr_specs, B=B)

    with ChronoRendererGPU(B=B, n_cams=C, width=W, height=H, max_geoms=8) as ren:
        ren.set_cameras(cams)
        ren.set_visual_dr(dr)

        # 1. Exact V4.0 backward-compatible parity with material_mode=0 & enable_post=1
        ren.set_geoms(geoms_smooth)
        ren.render(frame_seed=0, enable_mesh=False, enable_post=1)
        gpu_rgb = ren.read_rgb_u8()
        gpu_dep = ren.read_depth_f32()
        gpu_seg = ren.read_seg_i32()
        assert float(np.mean(np.abs(gpu_dep - ref_v40["depth_f32"]))) < 2e-3
        assert float(np.mean(gpu_seg == ref_v40["seg_i32"])) > 0.99
        assert float(np.mean(np.abs(gpu_rgb.astype(np.float32) - ref_v40["rgb_u8"].astype(np.float32)) / 255.0)) < 5.0 / 255.0

        # 2. Procedural PBR material modes (wood, marble, brushed_metal, fabric) + ACES Filmic (enable_post=2)
        ren.set_geoms(geoms_pbr)
        ren.render(frame_seed=0, enable_mesh=False, enable_post=1)
        pbr_reinhard = ren.read_rgb_u8()
        ren.render(frame_seed=0, enable_mesh=False, enable_post=True, aces_tonemap=True)
        pbr_aces = ren.read_rgb_u8()
        pbr_dep = ren.read_depth_f32()
        pbr_seg = ren.read_seg_i32()

        assert np.all(np.isfinite(pbr_dep))
        assert int(np.max(pbr_aces)) > 0
        seen = set(int(x) for x in np.unique(pbr_seg[0, 0]))
        for sid in (0, 1, 2, 3, 4):
            assert sid in seen
        assert pbr_aces.shape == pbr_reinhard.shape == (B, C, H, W, 3)
        # V4.1 ACES Filmic + GGX (enable_post=2) must visibly differ from V4.0 Reinhard (enable_post=1)
        assert not np.array_equal(pbr_aces, pbr_reinhard), "ACES Filmic (enable_post=2) matched Reinhard identically!"


def test_v41_live_physics_masked_ws_and_device_ptrs() -> None:
    mujoco = pytest.importorskip("mujoco")
    from chrono.gym_env import QUADRUPED_STARTER_XML
    from chrono.model_extractor import extract_mujoco_model

    mj = mujoco.MjModel.from_xml_string(QUADRUPED_STARTER_XML)
    md = extract_mujoco_model(mj)
    try:
        sim = ChronoPhysics(md, B=4)
    except Exception as exc:
        pytest.skip(f"Live GPU physics unavailable: {exc}")

    try:
        layout = sim.get_state_layout()
        assert layout["B"] == 4
        assert layout["NB"] == md.nb
        assert layout["nq"] == md.nq
        assert layout["nv"] == md.nv
        assert layout["w32_stride"] >= 32 and layout["w32_stride"] % 32 == 0

        q0 = np.tile(mj.qpos0.astype(np.float32), (4, 1))
        v0 = np.zeros((4, md.nv), dtype=np.float32)
        c0 = np.zeros((4, md.nu), dtype=np.float32)
        sim.set_state(q0, v0, c0)
        sim.step(1, decimation=2, pg_iters=4, sync=True)

        # Masked WS reset & zero-copy device pointers on V4.1 native DLL
        used_native = sim.reset_ws_masked(np.array([True, False, True, False]))
        assert used_native == sim.has_masked_ws_reset
        # Verify set_state(..., clear_ws=False) path executes cleanly
        sim.set_state(q0, v0, None, clear_ws=False)
        sim.step(1, decimation=2, pg_iters=4, sync=True)
        if sim.has_zero_copy_ptrs:
            ptrs = sim.get_device_ptrs()
            for key in ("qpos", "qvel", "xpos", "xquat", "ctrl", "qfrc_act"):
                assert ptrs[key] != 0, f"Null physics device pointer for {key}"
    finally:
        sim.close()
