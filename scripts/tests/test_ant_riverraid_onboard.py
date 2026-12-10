"""Tests for 3D 8-DOF MuJoCo Ant-v5, zero-code-physics scrolling ALE/Riverraid-v5
(discover_scrolling_world + CompiledScrollingWorld), turnkey onboard.py CLI, and
15-domain scorecard."""

import time

import numpy as np

from retroagi.domains.ant.controller import Choice as AntChoice
from retroagi.domains.ant.distill import distill_ant_world
from retroagi.domains.ant.distilled_world import DistilledAntModel, OnlineAntDynamics
from retroagi.domains.ant.domain import DOMAIN as ANT_DOMAIN
from retroagi.domains.riverraid.controller import Choice as RRChoice
from retroagi.domains.riverraid.distill import distill_riverraid_world
from retroagi.domains.riverraid.domain import DOMAIN as RR_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.onboard import onboard_env
from retroagi.framework.scorecard import DOMAIN_DEFAULTS, run_scorecard
from retroagi.framework.world_distill import CompiledScrollingWorld


def test_ant_3d_8dof_distillation_rls_and_real_play(tmp_path):
    model = distill_ant_world(episodes=10, steps_per_ep=30, seed=3)
    out = tmp_path / "ant_world.json"
    model.save(out)
    loaded = DistilledAntModel.load(out)
    assert len(loaded.hybrid._W) >= 1

    # Passive 8-channel MultiChannelRLS updates on 3D Ant transitions.
    online = OnlineAntDynamics(loaded)
    st = loaded.random_situation(0, "level")
    online.observe(st)
    for _ in range(10):
        u = np.array([0.4, -0.3, 0.3, -0.4, 0.3, -0.3, 0.4, -0.4], dtype=np.float32)
        online.record_action(st, u)
        loaded.step(st, u, mass_scale=1.25)
        online.observe(st)
    assert len(st.b_scales) == 8

    # Pure-NumPy 8-DOF stride_skill + both analytic & distilled controllers on real 3D Ant-v5.
    stride = CompiledSkillPolicy.load("artifacts/ant/stride_skill.json")
    assert stride.act(np.zeros(27, dtype=np.float32)).shape == (8,)

    for ctrl_opt in ("analytic", "distilled"):
        dom = ANT_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Standard")
        src = dom.source("memory")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        ctrl.start(AntChoice("sprint", 16), st)
        for _ in range(25):
            st = src.read(w)
            ctrl.observe(st)
            u = ctrl.press(st)
            assert u.shape == (8,)
            step = w.step(u)
            if step.over:
                break
            if ctrl.event is not None:
                ctrl.start(AntChoice("sprint", 16), st)
        w.close()


def test_scrolling_pixel_distiller_and_riverraid_real_play():
    spec = distill_riverraid_world(frames=240, seed=0)
    assert spec.play_y_max > spec.play_y_min + 100
    assert spec.scroll_vy >= 1.0

    # Generic framework CompiledScrollingWorld runs >25k fps with zero domain physics.
    eng = CompiledScrollingWorld(spec)
    st = eng.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        died, _ = eng.step(st, (1, 11, 12, 3, 4)[i % 5])
        if died:
            st = eng.random_situation(i + 1, "level")
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 25_000.0

    # Zero-RAM PixelSource + both analytic & distilled controllers on real ALE/Riverraid-v5.
    for ctrl_opt in ("analytic", "distilled"):
        dom = RR_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Start")
        src = dom.source("pixels")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        assert len(st.corridor) == 4
        ctrl.start(RRChoice("hunt_enemy", 6), st)
        for _ in range(30):
            st = src.read(w)
            act = ctrl.press(st)
            w.step(act)
            if ctrl.event is not None:
                ctrl.start(RRChoice("hunt_enemy", 6), st)
        w.close()


def test_turnkey_onboard_all_three_modalities(tmp_path):
    r_ode = onboard_env("MountainCar-v0", steps=200, seed=0, out_path=tmp_path / "mc.json")
    assert r_ode["modality"] == "vector_ode" and r_ode["distiller"] == "distill_sparse_ode"

    r_rob = onboard_env("Ant-v5", steps=200, seed=0, out_path=tmp_path / "ant.json")
    assert r_rob["modality"] == "high_dof_robotics" and r_rob["distiller"] == "distill_hybrid_ode"

    r_pix = onboard_env("ALE/Riverraid-v5", steps=200, seed=0, out_path=tmp_path / "rr.json")
    assert r_pix["modality"] == "rgb_pixels" and r_pix["distiller"] == "discover_scrolling_world"


def test_15_domain_scorecard_includes_ant_and_riverraid():
    assert len(DOMAIN_DEFAULTS) == 15
    assert "ant" in DOMAIN_DEFAULTS and "riverraid" in DOMAIN_DEFAULTS
    rows = run_scorecard(["ant", "riverraid"], block_steps=1000, eval_real_envs=False)
    assert len(rows) == 2
    assert all(r["block_fps"] > 10_000.0 for r in rows)
