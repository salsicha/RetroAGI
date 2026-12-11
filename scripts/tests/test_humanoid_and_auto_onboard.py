"""Tests for 17-DOF 3D MuJoCo Humanoid-v5, zero-code end-to-end AutoContinuousDomain
(onboard.py --train), and 16-domain scorecard."""

import numpy as np

from retroagi.domains.humanoid.controller import Choice as HumChoice
from retroagi.domains.humanoid.distill import distill_humanoid_world
from retroagi.domains.humanoid.distilled_world import DistilledHumanoidModel, OnlineHumanoidDynamics
from retroagi.domains.humanoid.domain import DOMAIN as HUM_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.onboard import onboard_env
from retroagi.framework.scorecard import DOMAIN_DEFAULTS, run_scorecard


def test_humanoid_17dof_distillation_rls_and_real_play(tmp_path):
    model = distill_humanoid_world(episodes=8, steps_per_ep=25, seed=3)
    out = tmp_path / "humanoid_world.json"
    model.save(out)
    loaded = DistilledHumanoidModel.load(out)
    assert len(loaded.hybrid._W) >= 1

    # Passive 17-channel MultiChannelRLS updates on 3D Humanoid transitions.
    online = OnlineHumanoidDynamics(loaded)
    st = loaded.random_situation(0, "level")
    online.observe(st)
    for _ in range(10):
        u = np.full(17, 0.15, dtype=np.float32)
        online.record_action(st, u)
        loaded.step(st, u, mass_scale=1.20)
        online.observe(st)
    assert len(st.b_scales) == 17

    # Pure-NumPy 17-DOF stride_skill + both analytic & distilled controllers on real 3D Humanoid-v5.
    stride = CompiledSkillPolicy.load("artifacts/humanoid/stride_skill.json")
    assert stride.act(np.zeros(45, dtype=np.float32)).shape == (17,)

    for ctrl_opt in ("analytic", "distilled"):
        dom = HUM_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Standard")
        src = dom.source("memory")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        ctrl.start(HumChoice("stride", 14), st)
        for _ in range(25):
            st = src.read(w)
            ctrl.observe(st)
            u = ctrl.press(st)
            assert u.shape == (17,)
            step = w.step(u)
            if step.over:
                break
            if ctrl.event is not None:
                ctrl.start(HumChoice("stride", 14), st)
        w.close()


def test_zero_code_end_to_end_auto_domain_on_unseen_swimmer(tmp_path):
    rep = onboard_env(
        "Swimmer-v5",
        steps=200,
        seed=0,
        out_path=tmp_path / "swimmer.json",
        train_stage2=True,
        skill_rounds=2,
        train_steps=120,
        real_runs=2,
    )
    assert rep["modality"] == "high_dof_robotics"
    assert rep["compiled_fps"] > 50_000.0
    s2 = rep["stage2_zero_code"]
    assert s2["stage2_choices"] > 50
    assert s2["real_runs"] == 2
    assert s2["real_finished"] == 2


def test_18_domain_scorecard_includes_humanoid_pusher_and_franka():
    assert len(DOMAIN_DEFAULTS) == 18
    assert "humanoid" in DOMAIN_DEFAULTS
    assert "pusher" in DOMAIN_DEFAULTS
    assert "franka_panda" in DOMAIN_DEFAULTS
    rows = run_scorecard(
        ["humanoid", "pusher", "franka_panda"], block_steps=1000, eval_real_envs=False
    )
    assert len(rows) == 3
    assert rows[0]["block_fps"] > 5_000.0
    assert rows[1]["block_fps"] > 5_000.0
    assert rows[2]["block_fps"] > 5_000.0
