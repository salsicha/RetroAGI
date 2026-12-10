"""Tests for 6-DOF MuJoCo HalfCheetah-v5, zero-RAM Atari Space Invaders, and
the visual demo reel platonic renderer."""

import time

import numpy as np

from retroagi.domains.half_cheetah.controller import Choice as CheetahChoice
from retroagi.domains.half_cheetah.distill import distill_cheetah_world
from retroagi.domains.half_cheetah.distilled_world import DistilledCheetahModel, OnlineCheetahDynamics
from retroagi.domains.half_cheetah.domain import DOMAIN as CHEETAH_DOMAIN
from retroagi.domains.space_invaders.controller import Choice as SIChoice
from retroagi.domains.space_invaders.distill import distill_space_invaders_world
from retroagi.domains.space_invaders.distilled_world import DistilledSpaceInvadersModel
from retroagi.domains.space_invaders.domain import DOMAIN as SI_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.scorecard import run_scorecard


def test_half_cheetah_6dof_distillation_rls_and_real_play(tmp_path):
    model = distill_cheetah_world(episodes=15, steps_per_ep=40, seed=3)
    out = tmp_path / "cheetah_world.json"
    model.save(out)
    loaded = DistilledCheetahModel.load(out)
    assert len(loaded.hybrid._W) >= 1

    # Passive 6-channel MultiChannelRLS updates on HalfCheetah transitions.
    online = OnlineCheetahDynamics(loaded)
    st = loaded.random_situation(0, "level")
    online.observe(st)
    for _ in range(10):
        u = np.array([0.6, -0.5, 0.4, -0.6, 0.5, -0.4], dtype=np.float32)
        online.record_action(st, u)
        loaded.step(st, u, mass_scale=1.25)
        online.observe(st)
    assert len(st.b_scales) == 6
    assert online.updates > 0

    # Pure-NumPy 6-DOF sprint_skill + both analytic & distilled controllers run on real MuJoCo HalfCheetah-v5.
    sprint = CompiledSkillPolicy.load("artifacts/half_cheetah/sprint_skill.json")
    assert sprint.act(np.zeros(17, dtype=np.float32)).shape == (6,)

    for ctrl_opt in ("analytic", "distilled"):
        dom = CHEETAH_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Standard")
        src = dom.source("memory")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        ctrl.start(CheetahChoice("sprint", 16), st)
        for _ in range(25):
            st = src.read(w)
            ctrl.observe(st)
            u = ctrl.press(st)
            assert u.shape == (6,)
            w.step(u)
            if ctrl.event is not None:
                ctrl.start(CheetahChoice("sprint", 16), st)
        w.close()


def test_space_invaders_zero_ram_discovery_and_real_pixel_play(tmp_path):
    model, layout = distill_space_invaders_world(frames=200, seed=0)
    assert model.x_max > model.x_min + 40.0
    assert 180.0 <= model.player_y <= 195.0
    assert 150.0 <= model.shield_y <= 178.0

    out = tmp_path / "si_world.json"
    model.save(out)
    loaded = DistilledSpaceInvadersModel.load(out)
    st = loaded.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        died, cleared = loaded.step(st, 4 if (i % 2 == 0) else 5)
        if died or cleared:
            st = loaded.random_situation(i + 1, "level")
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 30_000.0

    # Zero-RAM PixelSource + compiled fast skill run cleanly on real ALE/SpaceInvaders-v5.
    dom = SI_DOMAIN.using(controller="distilled")
    w = dom.real_world("Start")
    src = dom.source("pixels")
    ctrl = dom.controller()
    w.reset()
    src.reset()
    st = src.read(w)
    assert len(st.aliens) >= 12
    ctrl.start(SIChoice("attack_nearest", 8), st)
    for _ in range(30):
        st = src.read(w)
        act = ctrl.press(st)
        w.step(act)
        if ctrl.event is not None:
            ctrl.start(SIChoice("attack_nearest", 8), st)
    w.close()


def test_10_domain_scorecard_fast_smoke():
    rows = run_scorecard(["half_cheetah", "space_invaders"], block_steps=1000, eval_real_envs=False)
    assert len(rows) == 2
    assert all(r["block_fps"] > 10_000.0 for r in rows)
