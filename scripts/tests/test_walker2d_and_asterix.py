"""Tests for 6-DOF unstable MuJoCo Walker2d-v5, learned pixel interaction-rule
discovery (discover_pixel_interactions + CompiledInteractionWorld), zero-RAM
ALE/Asterix-v5, and 13-domain scorecard mean ± std reporting."""

import time

import numpy as np

from retroagi.domains.asterix.controller import Choice as AstChoice
from retroagi.domains.asterix.distill import distill_asterix_world
from retroagi.domains.asterix.domain import DOMAIN as AST_DOMAIN
from retroagi.domains.walker2d.controller import Choice as WalkChoice
from retroagi.domains.walker2d.distill import distill_walker_world
from retroagi.domains.walker2d.distilled_world import DistilledWalkerModel, OnlineWalkerDynamics
from retroagi.domains.walker2d.domain import DOMAIN as WALK_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.scorecard import DOMAIN_DEFAULTS, format_markdown, run_scorecard
from retroagi.framework.world_distill import CompiledInteractionWorld


def test_walker2d_6dof_unstable_distillation_rls_and_real_play(tmp_path):
    model = distill_walker_world(episodes=12, steps_per_ep=40, seed=3)
    out = tmp_path / "walker_world.json"
    model.save(out)
    loaded = DistilledWalkerModel.load(out)
    assert len(loaded.hybrid._W) >= 1
    assert 0.70 <= loaded.z_min <= 0.90

    # Passive 6-channel MultiChannelRLS updates on Walker2d transitions.
    online = OnlineWalkerDynamics(loaded)
    st = loaded.random_situation(0, "level")
    online.observe(st)
    for _ in range(12):
        u = np.array([0.4, -0.3, 0.3, -0.4, 0.3, -0.3], dtype=np.float32)
        online.record_action(st, u)
        loaded.step(st, u, mass_scale=1.25)
        online.observe(st)
    assert len(st.b_scales) == 6

    # Pure-NumPy SAC-MBPO stride_skill + both analytic & distilled controllers on real MuJoCo Walker2d-v5.
    stride = CompiledSkillPolicy.load("artifacts/walker2d/stride_skill.json")
    assert stride.act(np.zeros(17, dtype=np.float32)).shape == (6,)

    for ctrl_opt in ("analytic", "distilled"):
        dom = WALK_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Standard")
        src = dom.source("memory")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        ctrl.start(WalkChoice("stride", 16), st)
        for _ in range(25):
            st = src.read(w)
            ctrl.observe(st)
            u = ctrl.press(st)
            assert u.shape == (6,)
            step = w.step(u)
            if step.over:
                break
            if ctrl.event is not None:
                ctrl.start(WalkChoice("stride", 16), st)
        w.close()


def test_learned_pixel_interactions_and_asterix_real_play():
    spec = distill_asterix_world(frames=450, seed=0)
    assert len(spec.lane_bands) >= 6
    assert len(spec.hazard_rgbs) >= 1
    assert len(spec.collectible_rgbs) >= 1

    # Generic framework CompiledInteractionWorld runs >30k fps with zero domain physics.
    eng = CompiledInteractionWorld(spec)
    st = eng.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        died, _ = eng.step(st, i % 5)
        if died:
            st = eng.random_situation(i + 1, "level")
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 30_000.0

    # Zero-RAM PixelSource + both analytic & distilled controllers on real ALE/Asterix-v5.
    for ctrl_opt in ("analytic", "distilled"):
        dom = AST_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Start")
        src = dom.source("pixels")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        assert len(st.lane_objs) >= 6
        ctrl.start(AstChoice("seek", 5), st)
        for _ in range(30):
            st = src.read(w)
            act = ctrl.press(st)
            w.step(act)
            if ctrl.event is not None:
                ctrl.start(AstChoice("seek", 5), st)
        w.close()


def test_13_domain_scorecard_and_std_formatting():
    assert len(DOMAIN_DEFAULTS) == 13
    assert "walker2d" in DOMAIN_DEFAULTS and "asterix" in DOMAIN_DEFAULTS
    rows = run_scorecard(["walker2d", "asterix"], block_steps=1000, eval_real_envs=False)
    assert len(rows) == 2
    assert all(r["block_fps"] > 10_000.0 for r in rows)
    # Verify mean ± std formatting when multi-run stats are present.
    rows[0]["real_default"] = {"runs": 4, "finished": 3, "mean_score": 371.5, "std_score": 24.2, "mean_frames": 255.0}
    md = format_markdown(rows)
    assert "371.5±24.2" in md
