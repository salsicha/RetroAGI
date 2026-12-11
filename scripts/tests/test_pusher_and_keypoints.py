"""Tests for Track 1 (17th domain: 7-DOF 3D MuJoCo Pusher-v5 manipulation)
and Track 2 (self-supervised Spatial-Softmax visual keypoint distiller)."""

import ast
from pathlib import Path

import numpy as np

from retroagi.framework import registry
from retroagi.framework.visual_keypoints import (
    SpatialKeypointNet,
    distill_keypoint_world,
    distill_visual_keypoints,
    probe_keypoint_kinematics_r2,
)


def test_visual_keypoints_module_has_zero_domain_imports():
    src = Path("retroagi/framework/visual_keypoints.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "domains" not in alias.name, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "domains" not in node.module, f"Forbidden from-import {node.module}"


def test_pusher_domain_distilled_world_and_fast_skill():
    dom = registry.load("pusher")
    assert dom.name == "pusher"
    assert dom.modes == ("push",)
    assert "distilled" in dom.parts["controller"]

    w = dom.practice(0, "level")
    w.reset()
    src = dom.truth_source()
    st = src.read(w)
    assert st.obs.shape == (23,)

    # Verify both analytic and compiled pure-NumPy 7-DOF fast skill controllers produce valid torques.
    for ctrl_name in ("analytic", "distilled"):
        d2 = dom.using(controller=ctrl_name)
        ctrl = d2.controller()
        cands = d2.space.candidates(st)
        ctrl.start(cands[0].choice, st)
        u = ctrl.press(st)
        assert u.shape == (7,)
        assert np.all(np.abs(u) <= 2.0 + 1e-5)


def test_self_supervised_visual_keypoints_on_synthetic_moving_blob(tmp_path):
    # Synthetic 64x64 video of a moving colored circle: zero state labels -> high R^2 on (x, y) + fast keypoint ODE!
    rng = np.random.default_rng(0)
    ep_frames, ep_acts, true_xy = [], [], []
    yy, xx = np.mgrid[:64, :64]
    for _ in range(6):
        x, y = float(rng.uniform(18, 46)), float(rng.uniform(18, 46))
        vx, vy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0))
        if abs(vx) < 0.7:
            vx = 1.2
        if abs(vy) < 0.7:
            vy = -1.2
        frames, acts = [], []
        for _ in range(16):
            img = np.full((64, 64, 3), 24, dtype=np.uint8)
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= 36
            img[mask] = (230, 140, 60)
            frames.append(img)
            true_xy.append([x / 64.0, y / 64.0])
            ax, ay = float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4))
            acts.append(np.array([ax, ay], dtype=np.float32))
            vx = float(np.clip(vx + 0.2 * ax, -2.5, 2.5))
            vy = float(np.clip(vy + 0.2 * ay, -2.5, 2.5))
            x, y = x + vx, y + vy
            if x < 12.0 or x > 52.0:
                vx = -vx
                x = float(np.clip(x, 12.0, 52.0))
            if y < 12.0 or y > 52.0:
                vy = -vy
                y = float(np.clip(y, 12.0, 52.0))
        ep_frames.append(frames)
        ep_acts.append(acts)

    ckpt = tmp_path / "kp.pt"
    net, stats = distill_visual_keypoints(
        ep_frames, n_keypoints=4, img_size=64, steps=120, batch_size=32, seed=0, save_path=ckpt
    )
    assert isinstance(net, SpatialKeypointNet)
    assert ckpt.exists()
    assert stats["final_recon_l1"] < 0.25

    all_f = [f for ep in ep_frames for f in ep]
    probe = probe_keypoint_kinematics_r2(
        net, all_f, np.asarray(true_xy, dtype=np.float64), device="cpu"
    )
    assert probe["mean_r2"] > 0.50, f"Expected unsupervised keypoints to track blob, got {probe}"

    hyb, wstats = distill_keypoint_world(net, ep_frames, ep_acts, dt=0.05, device="cpu")
    assert wstats["compiled_fps"] > 20_000.0
    assert len(hyb._W) >= 1
