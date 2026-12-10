"""Tests for shared framework/online_id.py, hybrid ODE & grid pixel distillers,
MuJoCo Hopper-v5 domain, and zero-RAM Atari Breakout domain."""

import time

import numpy as np

from retroagi.domains.breakout.controller import Choice as BreakoutChoice
from retroagi.domains.breakout.distill import distill_breakout_world
from retroagi.domains.breakout.distilled_world import DistilledBreakoutModel
from retroagi.domains.breakout.domain import DOMAIN as BREAKOUT_DOMAIN
from retroagi.domains.breakout.real import PixelSource, RealBreakoutWorld
from retroagi.domains.hopper.controller import Choice as HopperChoice
from retroagi.domains.hopper.distill import distill_hopper_world, verify_against_real_hopper
from retroagi.domains.hopper.distilled_world import DistilledHopperModel, OnlineHopperDynamics
from retroagi.domains.hopper.domain import DOMAIN as HOPPER_DOMAIN
from retroagi.domains.hopper.real import RealHopperWorld, SensorSource
from retroagi.framework.online_id import MultiChannelRLS, RecursiveLeastSquares
from retroagi.framework.world_distill import HybridODEModel, distill_hybrid_ode


def test_recursive_least_squares_and_multichannel_converge():
    rls = RecursiveLeastSquares.create(prior=[1.0, 0.0], init_cov=1.0, lam=0.98, bounds=([0.1, -2.0], [3.0, 2.0]))
    rng = np.random.default_rng(0)
    true_theta = np.array([1.75, -0.45])
    for _ in range(80):
        phi = rng.uniform(-1.0, 1.0, size=(2,))
        rls.update(phi, float(phi @ true_theta))
    assert np.allclose(rls.theta, true_theta, atol=0.02)

    mc = MultiChannelRLS.create(priors=([1.0], [1.0], [1.0]), init_cov=0.5, lam=0.97)
    gains = [0.75, 1.25, 0.90]
    for _ in range(60):
        u = rng.uniform(0.3, 1.0, size=(3,))
        mc.update_all([[u[0]], [u[1]], [u[2]]], [gains[i] * u[i] for i in range(3)])
    assert np.allclose(mc.params()[:, 0], gains, atol=0.03)
    assert mc.copy().updates == mc.updates


def test_hybrid_ode_distiller_separates_regimes():
    rng = np.random.default_rng(1)
    W0 = np.array([[0.2, -0.1], [0.5, 0.3], [0.0, 0.1]])
    W1 = np.array([[-0.3, 0.4], [0.1, -0.6], [0.2, 0.0]])
    Phi = rng.uniform(-1.0, 1.0, size=(200, 3))
    modes = np.array([0] * 100 + [1] * 100)
    dY = np.vstack([Phi[:100] @ W0, Phi[100:] @ W1])
    model = distill_hybrid_ode(Phi, dY, modes, reg=1e-6, threshold=1e-4)
    reloaded = HybridODEModel.from_dict(model.to_dict())
    assert np.allclose(reloaded.predict_delta(Phi[0], 0), dY[0], atol=1e-3)
    assert np.allclose(reloaded.predict_delta(Phi[150], 1), dY[150], atol=1e-3)


def test_hopper_hybrid_distillation_rls_and_compiled_fast_skill(tmp_path):
    model = distill_hopper_world(episodes=40, seed=7)
    out = tmp_path / "hopper_world.json"
    model.save(out)
    loaded = DistilledHopperModel.load(out)
    stats = verify_against_real_hopper(loaded, episodes=5, seed=11)
    assert stats["err1_pos"] < 0.005
    assert stats["err10_pos"] < 0.08
    assert stats["fps"] > 10_000.0

    # 3-channel online RLS runs cleanly and updates on stance frames.
    online = OnlineHopperDynamics(loaded)
    st = loaded.random_situation(0, "level")
    st.obs[0] = loaded.contact_z - 0.05
    online.observe(st)
    for _ in range(10):
        u = np.array([0.4, -0.3, 0.5], dtype=np.float32)
        online.record_action(st, u)
        loaded.step(st, u, mass_scale=1.25)
        st.obs[0] = loaded.contact_z - 0.05
        online.observe(st)
    assert online.updates > 0

    # Both analytic and compiled 3-DOF fast skill run cleanly on real MuJoCo Hopper-v5.
    for ctrl_opt in ("analytic", "distilled"):
        dom = HOPPER_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Standard")
        src = dom.source("memory")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        ctrl.start(HopperChoice("recover", 16), st)
        for _ in range(30):
            st = src.read(w)
            ctrl.observe(st)
            u = ctrl.press(st)
            assert u.shape == (3,)
            if w.step(u).over:
                break
            if ctrl.event is not None:
                ctrl.start(HopperChoice("recover", 16), st)
        w.close()


def test_breakout_zero_ram_distillation_and_real_pixel_play(tmp_path):
    model, layout = distill_breakout_world(frames=180, seed=0)
    assert 4.0 <= model.x_min <= 12.0
    assert 148.0 <= model.x_max <= 156.0
    assert 24.0 <= model.y_min <= 40.0
    assert 50.0 <= model.grid_y_min <= 64.0
    assert 88.0 <= model.grid_y_max <= 98.0
    assert 184.0 <= model.paddle_y <= 194.0

    out = tmp_path / "breakout_world.json"
    model.save(out)
    loaded = DistilledBreakoutModel.load(out)
    st = loaded.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        died, cleared, _ = loaded.step(st, 2 if (i % 2 == 0) else 3)
        if died or cleared:
            st = loaded.random_situation(i + 1, "level")
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 50_000.0

    # Zero-RAM raw-RGB PixelSource + compiled fast skill run cleanly on real ALE/Breakout-v5.
    dom = BREAKOUT_DOMAIN.using(controller="distilled")
    w = dom.real_world("Start")
    src = dom.source("pixels")
    ctrl = dom.controller()
    w.reset()
    src.reset()
    st = src.read(w)
    assert int(st.bricks.sum()) == 108
    ctrl.start(BreakoutChoice("return", 2), st)
    saw_ball = False
    for _ in range(60):
        st = src.read(w)
        if st.ball_active:
            saw_ball = True
        act = ctrl.press(st)
        w.step(act)
        if ctrl.event is not None:
            ctrl.start(BreakoutChoice("return", 2), st)
    w.close()
    assert saw_ball
