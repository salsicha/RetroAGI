"""Tests for MuJoCo Reacher-v5 (2-DOF articulated robot arm, 2D continuous
joint torques): Stage 1 distillation, per-joint 2x2 RLS online adaptation,
and pure-NumPy 2-DOF distilled fast skill execution."""

import math
from pathlib import Path

import numpy as np

from retroagi.domains.reacher.controller import Choice
from retroagi.domains.reacher.distill import (
    distill_reacher_fast_skill,
    distill_reacher_world,
    verify_against_real_reacher,
)
from retroagi.domains.reacher.distilled_world import (
    DistilledReacherModel,
    OnlineReacherDynamics,
    ReacherState,
)
from retroagi.domains.reacher.domain import DOMAIN as REACHER
from retroagi.framework.agent import Agent, play


def test_distills_mujoco_reacher_kinematics_and_dynamics(tmp_path: Path):
    model = distill_reacher_world(episodes=20, seed=42)
    assert abs(model.l1 - 0.10) < 1e-3
    assert abs(model.l2 - 0.11) < 1e-3
    assert abs(model.dt - 0.02) < 1e-4

    stats = verify_against_real_reacher(model, episodes=8, seed=999)
    assert stats["err1_tip_m"] < 0.002
    assert stats["err10_tip_m"] < 0.02
    assert stats["fps"] > 30_000

    out = tmp_path / "reacher_world.json"
    model.save(out)
    reloaded = DistilledReacherModel.load(out)
    assert abs(reloaded.l1 - model.l1) < 1e-9 and abs(reloaded.l2 - model.l2) < 1e-9


def test_reacher_online_rls_adapts_to_heavier_damped_links():
    model = DistilledReacherModel.load("artifacts/reacher/distilled_world.json")
    rls = OnlineReacherDynamics(model)
    rng = np.random.default_rng(3)

    st = model.random_situation(0, "level")
    # Perturbed arm: +50% link mass (gain scale 1/1.5 = 0.667), +40% damping (damp/mass = 1.4/1.5 = 0.933)
    for _ in range(35):
        u = rng.uniform(-0.8, 0.8, size=(2,)).astype(np.float32)
        rls.observe(st)
        rls.record_action(st, u)
        model.step(st, u, mass_scale=1.50, damp_scale=1.40)
    rls.observe(st)

    assert rls.updates >= 20
    assert abs(st.b1_scale - (1.0 / 1.50)) < 0.12
    assert abs(st.b2_scale - (1.0 / 1.50)) < 0.12


def _simple_reacher_chooser(_mode: str):
    class _Chooser:
        def reset(self, seed: int) -> None:
            pass

        def decide(self, state, last_event=None, last_choice=None):
            return Choice("fine_hold", 25)

    return _Chooser()


def test_reacher_distilled_2dof_fast_skill_solves_real_mujoco():
    model = DistilledReacherModel.load("artifacts/reacher/distilled_world.json")
    policy, stats = distill_reacher_fast_skill(model, n_samples=10000, hidden=32, steps=900, seed=1)
    assert stats["mae"] < 0.08
    assert stats["ms_per_step"] < 0.08

    dom = REACHER.using(controller="distilled")
    solved = 0
    src = dom.source("memory", "Standard")
    for seed in range(6):
        w = dom.real_world("Standard")
        ag = Agent(src, _simple_reacher_chooser, dom.controller, dom.idle)
        ag.reset(seed, "reach")
        res = play(w, ag, 55, 0)
        if res["end"] == "finished":
            solved += 1
        w.close()
    assert solved >= 5, f"2-DOF fast skill only solved {solved}/6 real MuJoCo Reacher episodes"
