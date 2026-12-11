"""Tests for 100% offline MOPO distillation (offline_distill.py), hardware-ready
SafetyShield / LatencyActionBuffer / TCP RobotBridge (robot_bridge.py), 18th
domain 7-DOF Franka Emika Panda (franka_panda), and multi-view 3D visual
keypoints (visual_keypoints.distill_multiview_keypoints)."""

import ast
from pathlib import Path

import numpy as np

from retroagi.framework import registry
from retroagi.framework.fast_skill import ActionChunkExecutor
from retroagi.framework.interfaces import Step
from retroagi.framework.offline_distill import (
    distill_offline_iql_chunked_skill,
    distill_offline_mopo_skill,
    load_offline_dataset,
    save_offline_dataset,
)
from retroagi.framework.robot_bridge import (
    LatencyActionBuffer,
    RealTimeWatchdog,
    RobotBridgeClient,
    RobotBridgeServer,
    SafetyLimits,
    SafetyShield,
)
from retroagi.framework.visual_keypoints import (
    distill_multiview_keypoints,
    probe_multiview_kinematics_r2,
)


def test_offline_distill_and_robot_bridge_have_zero_domain_imports():
    for rel in ("retroagi/framework/offline_distill.py", "retroagi/framework/robot_bridge.py"):
        tree = ast.parse(Path(rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "domains" not in alias.name, f"{rel} imported {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "domains" not in node.module, f"{rel} from-imported {node.module}"


def test_safety_shield_enforces_torque_slew_boundary_and_estop():
    limits = SafetyLimits(
        q_min=[-2.0, -2.0],
        q_max=[2.0, 2.0],
        qd_max=[1.5, 1.5],
        u_max=[1.0, 1.0],
        du_max=[0.25, 0.25],
        q_margin=0.1,
        boundary_kd=1.0,
        z_min=0.02,
    )
    shield = SafetyShield(limits)

    # 1. Torque clamp + slew-rate limit from prev_u = 0 -> max 0.25 on first step
    u1 = shield.filter(np.array([5.0, -5.0]), q=np.array([0.0, 0.0]), qd=np.array([0.0, 0.0]))
    assert np.allclose(u1, [0.25, -0.25], atol=1e-5)
    assert shield.stats.torque_clips == 1
    assert shield.stats.slew_clips == 1

    # 2. Joint boundary intervention when pushing into upper stop
    shield.reset()
    u_b = shield.filter(np.array([1.0, 0.0]), q=np.array([1.99, 0.0]), qd=np.array([0.5, 0.0]))
    assert u_b[0] <= 0.1
    assert shield.stats.boundary_interventions == 1

    # 3. NaN command latches E-stop immediately
    u_nan = shield.filter(np.array([np.nan, 0.0]), q=np.array([0.0, 0.0]), qd=np.array([1.0, -1.0]))
    assert shield.stats.estop_latched is True
    assert np.all(np.isfinite(u_nan))
    assert u_nan[0] < 0.0 and u_nan[1] > 0.0


def test_latency_buffer_watchdog_and_tcp_robot_bridge():
    buf = LatencyActionBuffer(act_dim=2, delay_steps=2)
    a0 = buf.push_and_pop(np.array([1.0, 2.0]))
    a1 = buf.push_and_pop(np.array([3.0, 4.0]))
    a2 = buf.push_and_pop(np.array([5.0, 6.0]))
    assert np.allclose(a0, [0.0, 0.0])
    assert np.allclose(a1, [0.0, 0.0])
    assert np.allclose(a2, [1.0, 2.0])

    wd = RealTimeWatchdog(budget_ms=50.0)
    wd.tick_start()
    dt_ms, tripped = wd.tick_end()
    assert dt_ms >= 0.0 and not tripped
    assert wd.summary()["steps"] == 1

    class _DummyRobot:
        def __init__(self):
            self.obs = np.zeros(4, dtype=np.float32)
            self.qpos_arm = np.zeros(2, dtype=np.float64)
            self.qvel_arm = np.zeros(2, dtype=np.float64)
            self.score = 0.0
            self.t = 0

        def reset(self):
            self.obs[:] = 0.0
            self.qpos_arm[:] = 0.0
            self.qvel_arm[:] = 0.0
            self.score = 0.0
            self.t = 0

        def step(self, u):
            self.qvel_arm = 0.9 * self.qvel_arm + 0.1 * np.asarray(u, dtype=np.float64)
            self.qpos_arm = self.qpos_arm + 0.02 * self.qvel_arm
            self.obs = np.concatenate([self.qpos_arm, self.qvel_arm]).astype(np.float32)
            self.score += 1.0
            self.t += 1
            return Step(over=self.t >= 5, died=False, finished=self.t >= 5)

        def close(self):
            pass

    limits = SafetyLimits([-2, -2], [2, 2], [5, 5], [1, 1], [0.5, 0.5])
    server = RobotBridgeServer(_DummyRobot, shield=SafetyShield(limits), port=0)
    server.start()
    try:
        client = RobotBridgeClient(server.host, server.port)
        obs0 = client.reset()
        assert obs0.shape == (4,)
        for _ in range(5):
            resp = client.step(np.array([2.0, -2.0], dtype=np.float32))
        assert resp["finished"] is True
        assert resp["safety"]["torque_clips"] >= 1
        assert resp["safety"]["estop_latched"] is False
        client.close()
    finally:
        server.stop()


def test_offline_mopo_distillation_zero_online_queries(tmp_path):
    # Purely synthetic linear integrator offline dataset -> zero env calls!
    rng = np.random.default_rng(7)
    n = 400
    S = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    A = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    NS = np.clip(S + 0.1 * np.hstack([A, np.zeros((n, 1), dtype=np.float32)]), -2.0, 2.0).astype(
        np.float32
    )
    R = -np.linalg.norm(NS[:, :2], axis=1).astype(np.float32)
    D = np.zeros(n, dtype=np.float32)

    npz_path = save_offline_dataset(tmp_path / "offline.npz", S, A, R, NS, D)
    ds = load_offline_dataset(npz_path)
    assert len(ds["obs"]) == n

    pol, stats = distill_offline_mopo_skill(
        ds["obs"],
        ds["act"],
        ds["rew"],
        ds["next_obs"],
        ds["done"],
        act_scale=1.0,
        world_hidden=32,
        n_models=3,
        n_elites=2,
        world_epochs=6,
        actor_hidden=16,
        critic_hidden=32,
        rollout_horizon=2,
        rollout_batch=64,
        rounds=2,
        sac_updates=20,
        seed=0,
        verbose=False,
    )
    assert stats["online_env_queries"] == 0
    assert stats["offline_transitions"] == n
    u = pol.act(S[0])
    assert u.shape == (2,)
    assert np.all(np.abs(u) <= 1.0 + 1e-5)


def test_franka_panda_domain_pure_numpy_world_and_controllers():
    dom = registry.load("franka_panda")
    assert dom.name == "franka_panda"
    assert dom.modes == ("push",)
    assert "pixels" in dom.sources
    assert "distilled" in dom.parts["controller"]

    w = dom.practice(0, "level")
    w.reset()
    src = dom.truth_source()
    st = src.read(w)
    assert st.obs.shape == (23,)

    for ctrl_name in ("analytic", "distilled"):
        d2 = dom.using(controller=ctrl_name)
        ctrl = d2.controller()
        cands = d2.space.candidates(st)
        ctrl.start(cands[0].choice, st)
        u = ctrl.press(st)
        assert u.shape == (8,)
        assert np.all(np.abs(u) <= 1.0 + 1e-5)


def test_multiview_3d_visual_keypoints_on_synthetic_dual_camera():
    # Two orthogonal synthetic 64x64 cameras observing a 3D moving sphere (x, y, z):
    # View 0 sees (x, z); View 1 sees (y, z) -> concatenated unsupervised keypoints recover 3D (x, y, z)!
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:64, :64]
    ep_v0, ep_v1, true_xyz = [], [], []
    for _ in range(5):
        p = rng.uniform(16.0, 48.0, size=3)
        v = rng.uniform(-2.0, 2.0, size=3)
        v = np.where(np.abs(v) < 0.8, 1.2, v)
        f0, f1 = [], []
        for _ in range(14):
            img0 = np.full((64, 64, 3), 24, dtype=np.uint8)
            img1 = np.full((64, 64, 3), 24, dtype=np.uint8)
            img0[(xx - p[0]) ** 2 + (yy - p[2]) ** 2 <= 36] = (230, 120, 60)
            img1[(xx - p[1]) ** 2 + (yy - p[2]) ** 2 <= 36] = (230, 120, 60)
            f0.append(img0)
            f1.append(img1)
            true_xyz.append(p / 64.0)
            p = p + v
            for k in range(3):
                if p[k] < 12.0 or p[k] > 52.0:
                    v[k] = -v[k]
                    p[k] = float(np.clip(p[k], 12.0, 52.0))
        ep_v0.append(f0)
        ep_v1.append(f1)

    nets, stats = distill_multiview_keypoints(
        [ep_v0, ep_v1], n_keypoints=4, steps=100, batch_size=32, seed=0
    )
    assert stats["n_views"] == 2
    all_v0 = [f for ep in ep_v0 for f in ep]
    all_v1 = [f for ep in ep_v1 for f in ep]
    probe = probe_multiview_kinematics_r2(
        nets, [all_v0, all_v1], np.asarray(true_xyz, dtype=np.float64), device="cpu"
    )
    assert (
        probe["mean_r2"] > 0.50
    ), f"Expected 2-view unsupervised keypoints to track 3D pose, got {probe}"


def test_offline_iql_chunked_skill_and_action_chunk_executor():
    rng = np.random.default_rng(11)
    n = 360
    S = rng.uniform(-1.0, 1.0, size=(n, 4)).astype(np.float32)
    A = np.clip(-0.5 * S[:, :2], -1.0, 1.0).astype(np.float32)
    NS = (S + 0.05 * np.hstack([A, np.zeros((n, 2), dtype=np.float32)])).astype(np.float32)
    R = -np.linalg.norm(NS[:, :2], axis=1).astype(np.float32)
    D = np.zeros(n, dtype=np.float32)

    pol, st = distill_offline_iql_chunked_skill(
        S,
        A,
        R,
        NS,
        D,
        chunk_len=4,
        actor_hidden=32,
        critic_hidden=32,
        iql_steps=60,
        actor_steps=120,
        seed=0,
        verbose=False,
    )
    assert st["online_env_queries"] == 0
    assert st["chunk_len"] == 4
    assert pol.chunk_len == 4

    exe = ActionChunkExecutor(pol, decay=0.5)
    exe.reset()
    for i in range(6):
        u = exe.act(S[i])
        assert u.shape == (2,)
        assert np.all(np.abs(u) <= 1.0 + 1e-5)


def test_unitree_go2_domain_pure_numpy_world_and_controllers():
    dom = registry.load("unitree_go2")
    assert dom.name == "unitree_go2"
    assert dom.modes == ("trot",)
    assert "distilled" in dom.parts["controller"]

    w = dom.practice(0, "level")
    w.reset()
    src = dom.truth_source()
    st = src.read(w)
    assert st.obs.shape == (37,)

    for ctrl_name in ("analytic", "distilled"):
        d2 = dom.using(controller=ctrl_name)
        ctrl = d2.controller()
        cands = d2.space.candidates(st)
        ctrl.start(cands[0].choice, st)
        u = ctrl.press(st)
        assert u.shape == (12,)
        assert np.all(np.abs(u) <= 1.0 + 1e-5)
