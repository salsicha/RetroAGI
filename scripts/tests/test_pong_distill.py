"""Tests for Phase 4 Stage 1: Pong AI World Distillation (distill.py &
distilled_world.py) — both unsupervised raw-pixel entity discovery and
compiled fast Distilled Block Pong."""

from pathlib import Path
import time

from retroagi.domains.pong.controller import Choice
from retroagi.domains.pong.distill import collect_exploratory_traces, distill_from_traces
from retroagi.domains.pong.distilled_world import DistilledController, DistilledPongModel, DistilledPongWorld
from retroagi.framework import registry
from retroagi.framework.interfaces import Practice, Step


def test_distilled_pong_recovers_physics_and_runs_fast(tmp_path: Path):
    traces, _ = collect_exploratory_traces(total_frames=6000, seed=7, source="observations")
    model = distill_from_traces(traces)

    assert model.ball_vx == 1
    assert model.top_wall == 45 and model.bottom_wall == 206
    assert model.wall_nudge == 1
    assert model.our_turn_x == (188, 192)
    assert model.their_turn_x[1] == 68
    assert model.opp_step == 2 and model.opp_rest == 8
    assert model.our_cadence == 2
    assert model.past_us == 205 and model.past_them == 52
    assert model.serve_wait == 63
    assert model.our_top == 38 and model.our_bottom == 219

    # Monotonic empirical bounce law from steep-up to steep-down.
    assert model.band(-2) <= -2
    assert model.band(6) == 0
    assert model.band(14) >= 2
    keys = sorted(model.bounce_table)
    assert all(model.bounce_table[keys[i]] <= model.bounce_table[keys[i + 1]] for i in range(len(keys) - 1))

    # Save / reload round-trip.
    out = tmp_path / "distilled.json"
    model.save(out)
    reloaded = DistilledPongModel.load(out)
    assert reloaded.to_dict() == model.to_dict()

    # Compiled block world runs well over 50,000 fps (> 800x real-time).
    state = reloaded.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        reloaded.step(state, i % 3)
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 50_000, f"too slow: {fps:.0f} fps"


def test_unsupervised_screen_discovery_finds_entities_without_ram():
    traces, layout = collect_exploratory_traces(total_frames=2400, seed=11, source="pixels")
    assert layout is not None
    # Static playfield walls found automatically from median background.
    assert 30 <= layout.play_y_min <= 36
    assert 190 <= layout.play_y_max <= 198
    # Our paddle (right) identified by action-motion correlation; theirs on left.
    assert 134 <= layout.our_x_band[0] <= 144
    assert 12 <= layout.their_x_band[0] <= 22

    model = distill_from_traces(traces)
    assert model.ball_vx == 1
    assert model.opp_step == 2 and model.opp_rest == 8
    assert model.our_cadence == 2
    assert abs(model.serve_wait - 63) <= 2


def test_pong_domain_supports_distilled_world_and_controller():
    domain = registry.load("pong").using(world="distilled")
    assert domain.chosen["world"] == "distilled"
    ctrl = domain.controller()
    assert isinstance(ctrl, DistilledController)

    world = domain.practice(3, "return")
    assert isinstance(world, DistilledPongWorld) and isinstance(world, Practice)
    world.reset()
    source = domain.truth_source()
    state = source.read(world)
    saved = world.snapshot()
    ctrl.start(Choice("return", 0), state)
    assert ctrl.event is None
    assert isinstance(world.step(ctrl.press(state)), Step)
    world.restore(saved)
    assert source.read(world) == state
