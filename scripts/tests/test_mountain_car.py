"""Tests for Phase 5 third unseen domain (MountainCar-v0): Stage 1 nonlinear
ODE distillation, passive online dynamics adaptation, compiled block-world
speed, and full framework interface compliance."""

from pathlib import Path
import time

from retroagi.domains.mountain_car.distill import (
    collect_exploratory_transitions,
    distill_from_transitions,
    verify_against_real_mountain_car,
)
from retroagi.domains.mountain_car.distilled_world import (
    DistilledMountainCarModel,
    DistilledMountainCarWorld,
    MountainCarState,
    OnlineCarDynamics,
)
from retroagi.framework import registry
from retroagi.framework.interfaces import Candidate, Practice, Step


def test_distills_nonlinear_mountain_car_ode_from_bounded_interaction(tmp_path: Path):
    transitions, starts = collect_exploratory_transitions(episodes=18, seed=7)
    model = distill_from_transitions(transitions, starts)

    assert abs(model.force - 0.001) < 1e-4
    assert abs(model.grav_cos - (-0.0025)) < 1e-4
    assert abs(model.freq - 3.0) < 0.02
    assert abs(model.x_min - (-1.2)) < 0.02
    assert abs(model.goal_x - 0.5) < 0.03
    assert model.left_wall_stops is True

    stats = verify_against_real_mountain_car(model, episodes=6, seed=101)
    assert stats["err1_mean"] < 1e-4
    assert stats["err50_mean"] < 1e-3
    assert stats["fps"] > 50_000, f"too slow: {stats['fps']:.0f} fps"

    out = tmp_path / "mc.json"
    model.save(out)
    assert DistilledMountainCarModel.load(out).to_dict() == model.to_dict()


def test_online_dynamics_adapts_to_perturbed_gravity_and_force():
    base = DistilledMountainCarModel(force=0.001, grav_cos=-0.0025, freq=3.0)
    perturbed = DistilledMountainCarModel(force=0.0008, grav_cos=-0.0035, freq=3.0)
    online = OnlineCarDynamics(base)

    st = MountainCarState(x=-0.5, v=0.0)
    for t in range(180):
        act = 0 if (t // 15) % 2 == 0 else 2
        online.observe(st)
        online.record_action(st, act)
        perturbed.step(st, act)

    assert online.updates >= 50
    assert abs(online.model.grav_cos - perturbed.grav_cos) < abs(base.grav_cos - perturbed.grav_cos) * 0.4
    assert abs(online.model.force - perturbed.force) < abs(base.force - perturbed.force) * 0.5


def test_mountain_car_domain_meets_framework_interfaces():
    domain = registry.load("mountain_car")
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, DistilledMountainCarWorld) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, _ = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        ctrl = domain.controller()
        ctrl.start(options[0].choice, state)
        saved = world.snapshot()
        assert isinstance(world.step(ctrl.press(state)), Step)
        world.restore(saved)
        assert source.read(world) == state
