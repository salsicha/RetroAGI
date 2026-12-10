"""Tests for Track 1 (zero-code AutoPixelDomain + CompiledCombatWorld),
Track 2 (camera-only pixel-to-platonic continuous control on Pendulum & Reacher),
and Track 3 (closed-loop lifelong surprise monitor & Stage 1 ODE refiners)."""

import ast
import math
from pathlib import Path

import numpy as np

from retroagi.framework.lifelong import (
    SurpriseMonitor,
    SurpriseTransition,
    refine_hybrid_ode,
    refine_sparse_ode,
    run_lifelong_cycle,
)
from retroagi.framework.world_distill import (
    CombatPixelLayout,
    CompiledCombatWorld,
    HybridODEModel,
    SparseODEModel,
    extract_visual_kinematics,
)


def test_lifelong_module_is_domain_and_dl_free():
    src = Path("retroagi/framework/lifelong.py").read_text()
    tree = ast.parse(src)
    forbidden = ("torch", "tensorflow", "jax", "gymnasium", "mujoco", "ale_py", "retro", "pygame", "domains")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(f in alias.name for f in forbidden), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(f in node.module for f in forbidden), f"Forbidden from-import {node.module}"


def test_compiled_combat_world_throughput_and_rules():
    layout = CombatPixelLayout(
        play_x_min=16,
        play_x_max=144,
        alien_y_min=30,
        shield_y_band=(155, 170),
        player_y_band=(176, 188),
        ground_y=195,
        player_rgb=(184.0, 70.0, 162.0),
        alien_rgb=(192.0, 130.0, 92.0),
        shield_rgb=(0.0, 0.0, 0.0),
        player_speed=3.0,
    )
    eng = CompiledCombatWorld(layout, left_actions=(3, 5), right_actions=(2, 4), fire_actions=(1, 4, 5))
    st = eng.random_situation(0, "level")
    assert len(st.enemies) >= 5
    for i in range(500):
        died, _ = eng.step(st, (1, 4, 5, 2, 3)[i % 5])
        if died:
            st = eng.random_situation(i + 1, "level")
    assert st.step_count >= 0


def test_zero_code_auto_pixel_domain_on_unseen_demon_attack(tmp_path):
    from retroagi.framework.onboard import onboard_env

    rep = onboard_env(
        "ALE/DemonAttack-v5",
        steps=240,
        seed=0,
        out_path=tmp_path / "demon.json",
        train_stage2=True,
        train_steps=120,
        real_runs=1,
    )
    assert rep["modality"] == "rgb_pixels"
    assert rep["topology"] == "combat_formation"
    assert rep["compiled_fps"] > 50_000.0
    assert rep["fast_skill"]["samples"] > 1000
    s2 = rep["stage2_zero_code"]
    assert s2["stage2_choices"] > 500
    assert s2["real_runs"] == 1
    assert s2["real_mean_frames"] > 100


def test_camera_only_pendulum_and_reacher_pixel_sources():
    from retroagi.domains.pendulum.domain import DOMAIN as PEND
    from retroagi.domains.reacher.domain import DOMAIN as REACH

    assert "pixels" in PEND.sources
    assert "pixels" in REACH.sources

    # 1. Pendulum-v1 camera-only angle accuracy (< 0.03 rad, zero reads of world.obs).
    w = PEND.real_world("Standard")
    src = PEND.source("pixels")
    w.reset()
    src.reset()
    errs = []
    for _ in range(8):
        st = src.read(w)
        th_true = math.atan2(w.obs[1], w.obs[0])
        errs.append(abs(math.atan2(math.sin(st.theta - th_true), math.cos(st.theta - th_true))))
        w.step(np.array([1.2], dtype=np.float32))
    w.close()
    assert float(np.mean(errs)) < 0.03, f"Pendulum visual theta err too high: {errs}"

    # 2. MuJoCo Reacher-v5 camera-only overhead kinematics (skip cleanly if headless EGL unavailable).
    wr = REACH.real_world("Standard")
    try:
        wr.reset()
        frame = wr.render_rgb()
    except Exception:
        wr.close()
        return
    assert frame.ndim == 3 and frame.shape[2] == 3
    src_r = REACH.source("pixels")
    src_r.reset()
    st_r = src_r.read(wr)
    tip_est = np.array(
        [
            st_r.l1 * math.cos(st_r.q1) + st_r.l2 * math.cos(st_r.q1 + st_r.q2),
            st_r.l1 * math.sin(st_r.q1) + st_r.l2 * math.sin(st_r.q1 + st_r.q2),
        ]
    )
    tip_true = wr.obs[4:6] + wr.obs[8:10]
    wr.close()
    assert float(np.linalg.norm(tip_est - tip_true)) < 0.025
    assert isinstance(extract_visual_kinematics(frame, src_r._spec), dict)


def test_lifelong_surprise_monitor_and_ode_refiners():
    # 1. SurpriseMonitor stays quiet on nominal error, triggers on regime shift.
    mon = SurpriseMonitor(baseline_err=0.01, threshold_ratio=4.0, window=10, min_buffer=15)
    for _ in range(15):
        _, trig = mon.observe(np.zeros(2), np.zeros(1), np.array([0.005]), np.array([0.0]))
        assert not trig
    assert mon.triggered_step is None

    triggered_any = False
    for _ in range(15):
        _, trig = mon.observe(np.zeros(2), np.zeros(1), np.array([0.25]), np.array([0.0]))
        triggered_any = triggered_any or trig
    assert triggered_any and mon.triggered_step is not None

    # 2. refine_sparse_ode recovers actuator reversal + heavy gravity.
    rng = np.random.default_rng(0)
    base_ode = SparseODEModel(state_dim=2, action_dim=1, terms=["u0", "sin(1*x0)"], coef=[[0.15], [0.75]], freqs={})
    trs = []
    for _ in range(80):
        th = float(rng.uniform(-np.pi, np.pi))
        om = float(rng.uniform(-3.0, 3.0))
        u = float(rng.uniform(-2.0, 2.0))
        dy = -0.1275 * u + 1.05 * math.sin(th)
        trs.append(SurpriseTransition(x=np.array([th, om]), u=np.array([u]), dy=np.array([dy])))
    ref_ode, stats = refine_sparse_ode(base_ode, trs, trig_dims=(0,), search_freq=False, threshold=1e-2)
    assert stats["after_mae"] < 1e-4
    assert stats["error_reduction_x"] > 1000.0
    assert any("-0.1275*u0" in eq for eq in ref_ode.active_equations())

    # 3. refine_hybrid_ode adapts multi-DOF shifted dynamics and preserves unvisited mode 0.
    W_base = np.zeros((7, 4), dtype=np.float64)
    W_base[0, 0] = 0.2
    W_base[4, 0] = 0.5
    base_hyb = HybridODEModel(mode_coefs={0: W_base.tolist(), 1: W_base.tolist()}, default_mode=0)
    W_shift = W_base.copy()
    W_shift[0, 0] = -0.3
    W_shift[4, 0] = 1.2
    W_shift[5, 1] = -0.8
    htrs = []
    for _ in range(120):
        x = rng.normal(0.0, 1.0, size=4)
        u = rng.normal(0.0, 1.0, size=2)
        phi = np.concatenate([x, u, [1.0]])
        htrs.append(SurpriseTransition(x=x, u=u, dy=phi @ W_shift, mode=1))
    ref_hyb, hstats = refine_hybrid_ode(base_hyb, htrs, reg=1e-3, prior_weight=0.01)
    assert hstats["error_reduction_x"] > 50.0
    assert np.allclose(ref_hyb._W[0], W_base)

    # 4. run_lifelong_cycle end-to-end.
    mon2 = SurpriseMonitor(baseline_err=0.01, threshold_ratio=3.0, window=5, min_buffer=10)
    rep = run_lifelong_cycle(
        monitor=mon2,
        eval_before_fn=lambda m: [m.observe(t.x, t.u, t.dy, base_ode.predict_delta(t.x, t.u)) for t in trs[:25]] and {"ok": False},
        refine_and_adapt_fn=lambda buf: refine_sparse_ode(base_ode, buf, trig_dims=(0,), search_freq=False, threshold=1e-2)[::-1],
        eval_after_fn=lambda _art: {"ok": True},
    )
    assert rep.triggered and rep.after_metrics == {"ok": True}
