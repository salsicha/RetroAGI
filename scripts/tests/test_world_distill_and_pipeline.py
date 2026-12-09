"""Unit tests for Item 1 (unified framework.pipeline + continuous actions),
Item 2 / Track A (generic framework.world_distill SINDy ODE + unsupervised
PixelLayout + Pong PixelSource), and Track C (continuous-torque Pendulum-v1)."""

import math
from pathlib import Path

import numpy as np

from retroagi.domains.pendulum.distill import distill_pendulum_world
from retroagi.domains.pendulum.distilled_world import (
    DistilledPendulumModel,
    DistilledPendulumWorld,
    OnlinePendulumDynamics,
    PendulumState,
)
from retroagi.domains.pendulum.domain import DOMAIN as PENDULUM
from retroagi.framework import pipeline, registry
from retroagi.framework.world_distill import (
    PixelLayout,
    SparseODEModel,
    discover_pixel_layout,
    distill_sparse_ode,
    extract_pixel_entities,
)


def test_generic_sindy_discovers_both_mountain_car_and_pendulum_odes(tmp_path: Path):
    rng = np.random.default_rng(0)

    # 1. MountainCar ODE: dv = 0.001*(u - 1) - 0.0025*cos(3*x)
    x_mc = rng.uniform(-1.2, 0.6, size=(1500, 1))
    u_mc = rng.integers(-1, 2, size=(1500, 1)).astype(np.float64)
    dv_mc = 0.001 * u_mc - 0.0025 * np.cos(3.0 * x_mc)
    ode_mc = distill_sparse_ode(
        x_mc, u_mc, dv_mc, trig_dims=(0,), search_freq=True, freq_range=(1.0, 5.0), threshold=1e-4
    )
    assert abs(ode_mc.freqs[0] - 3.0) < 0.05
    preds_mc = np.array([ode_mc.predict_delta(x, u) for x, u in zip(x_mc[:50], u_mc[:50])])
    assert np.max(np.abs(preds_mc - dv_mc[:50])) < 1e-6

    # 2. Pendulum ODE: domega = 0.75*sin(theta) + 0.15*u
    th = rng.uniform(-np.pi, np.pi, size=(1500, 1))
    om = rng.uniform(-8.0, 8.0, size=(1500, 1))
    X_p = np.hstack([th, om])
    U_p = rng.uniform(-2.0, 2.0, size=(1500, 1))
    dw_p = 0.75 * np.sin(th) + 0.15 * U_p
    ode_p = distill_sparse_ode(X_p, U_p, dw_p, trig_dims=(0,), search_freq=False, threshold=1e-3)
    preds_p = np.array([ode_p.predict_delta(x, u) for x, u in zip(X_p[:50], U_p[:50])])
    assert np.max(np.abs(preds_p - dw_p[:50])) < 1e-6
    eqs = ode_p.active_equations()
    assert len(eqs) == 1 and "sin(1*x0)" in eqs[0] and "u0" in eqs[0]

    # JSON round-trip.
    p = tmp_path / "ode.json"
    ode_p.save(p)
    reloaded = SparseODEModel.load(p)
    reloaded_preds = np.array([reloaded.predict_delta(x, u) for x, u in zip(X_p[:10], U_p[:10])])
    np.testing.assert_allclose(reloaded_preds, dw_p[:10], atol=1e-6)


def test_unsupervised_pixel_layout_discovers_walls_and_entities_without_ram():
    """Verify discover_pixel_layout recovers court walls, player paddle,
    opponent paddle, and ball purely from raw RGB frames + agent actions."""
    H, W = 80, 80
    bg = np.array([100, 40, 20], dtype=np.uint8)
    wall = np.array([220, 220, 220], dtype=np.uint8)
    player_c = np.array([80, 200, 80], dtype=np.uint8)
    opp_c = np.array([200, 120, 40], dtype=np.uint8)
    ball_c = np.array([240, 240, 240], dtype=np.uint8)

    frames = []
    actions = []
    py, oy = 35, 35
    bx, by, bvx, bvy = 40, 30, 2, 1
    for t in range(40):
        # Agent moves up (action=1) for 10 frames, down (action=2) for 10 frames, etc.
        act = 1 if (t // 10) % 2 == 0 else 2
        py = int(np.clip(py + (-2 if act == 1 else 2), 14, 56))
        oy = 16 + int((t * 3) % 40)
        bx += bvx
        by += bvy
        if bx <= 20 or bx >= 60:
            bvx = -bvx
        if by <= 14 or by >= 64:
            bvy = -bvy

        img = np.broadcast_to(bg, (H, W, 3)).copy()
        img[8:12, :] = wall
        img[68:72, :] = wall
        img[py : py + 8, 66:69] = player_c
        img[oy : oy + 8, 11:14] = opp_c
        img[by : by + 2, bx : bx + 2] = ball_c
        frames.append(img)
        actions.append(act)

    layout = discover_pixel_layout(frames, actions, up_action=1, down_action=2, lag_frames=0)
    assert isinstance(layout, PixelLayout)
    assert abs(layout.play_y_min - 12) <= 2
    assert abs(layout.play_y_max - 68) <= 2
    assert layout.agent_x_band[0] <= 67 <= layout.agent_x_band[1]
    assert layout.other_x_bands and layout.other_x_bands[0][0] <= 12 <= layout.other_x_bands[0][1]

    mx, my, agent_y, other_ys = extract_pixel_entities(frames[-1], layout)
    assert agent_y is not None and abs(agent_y - py) <= 1
    assert other_ys and other_ys[0] is not None and abs(other_ys[0] - oy) <= 1
    assert abs(mx - bx) <= 1 and abs(my - by) <= 1


def test_pendulum_online_rls_adapts_to_perturbed_gravity_and_mass():
    base = DistilledPendulumModel(a_grav=0.75, b_ctrl=0.15, dt=0.05)
    # Perturbed real world: +30% gravity, +18% mass -> b_ctrl / 1.18
    true_m = DistilledPendulumModel(a_grav=0.75 * 1.30, b_ctrl=0.15 / 1.18, dt=0.05)
    rls = OnlinePendulumDynamics(base)
    rng = np.random.default_rng(1)

    st = PendulumState(theta=1.2, omega=-0.5)
    for _ in range(40):
        u = float(rng.uniform(-2.0, 2.0))
        rls.observe(st)
        rls.record_action(st, np.array([u], dtype=np.float32))
        true_m.step(st, u)
    rls.observe(st)

    assert rls.updates >= 20
    assert abs(rls.model.a_grav - true_m.a_grav) < 0.03
    assert abs(rls.model.b_ctrl - true_m.b_ctrl) < 0.01


def test_unified_framework_pipeline_runs_end_to_end_on_pendulum(tmp_path: Path):
    """Smoke test: unified framework.pipeline runs sampling -> training ->
    practice cleanly without importing any domain module."""
    data_root = tmp_path / "data"
    out_root = tmp_path / "out"
    rc = pipeline.main(
        [
            "--domain", "pendulum",
            "--name", "smoke",
            "--rounds", "1",
            "--levels", "12",
            "--scenes", "10",
            "--exam-levels", "6",
            "--exam-scenes", "5",
            "--steps", "40",
            "--width", "64",
            "--layers", "2",
            "--heads", "2",
            "--workers", "2",
            "--data-root", str(data_root),
            "--out-root", str(out_root),
        ]
    )
    assert rc == 0
    assert (out_root / "outcome_smoke_1" / "outcome.pt").exists()
