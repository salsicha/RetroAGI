"""Tests for zero-RAM 10-lane Atari Freeway discovery, parameterized 46-D SMB
jump fast skill, Hopper ballistic leap_skill, and unified framework scorecard."""

import time

import numpy as np

from retroagi.domains.freeway.controller import Choice as FreewayChoice
from retroagi.domains.freeway.distill import distill_freeway_world
from retroagi.domains.freeway.distilled_world import DistilledFreewayModel
from retroagi.domains.freeway.domain import DOMAIN as FREEWAY_DOMAIN
from retroagi.domains.smb.controller import smb_skill_features
from retroagi.domains.smb.domain import DOMAIN as SMB_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.scorecard import format_markdown, run_scorecard


def test_freeway_zero_ram_10_lane_discovery_and_real_pixel_play(tmp_path):
    model, layout = distill_freeway_world(frames=240, seed=0)
    assert model.n_lanes == 10
    # Upper 5 lanes move left (< 0), lower 5 lanes move right (> 0), symmetric speeds!
    assert all(v < 0.0 for v in model.lane_speeds[:5])
    assert all(v > 0.0 for v in model.lane_speeds[5:])
    assert abs(model.lane_speeds[4] + 2.0) < 0.25
    assert abs(model.lane_speeds[5] - 2.0) < 0.25

    out = tmp_path / "freeway_world.json"
    model.save(out)
    loaded = DistilledFreewayModel.load(out)
    st = loaded.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(10_000):
        hit, crossed = loaded.step(st, 1 if (i % 2 == 0) else 0)
        if hit or crossed:
            st = loaded.random_situation(i + 1, "level")
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 30_000.0

    # Zero-RAM PixelSource + compiled fast skill run cleanly on real ALE/Freeway-v5.
    dom = FREEWAY_DOMAIN.using(controller="distilled")
    w = dom.real_world("Start")
    src = dom.source("pixels")
    ctrl = dom.controller()
    w.reset()
    src.reset()
    st = src.read(w)
    assert len(st.lane_cars) == 10
    assert sum(len(c) for c in st.lane_cars) >= 8
    ctrl.start(FreewayChoice("advance", 1), st)
    for _ in range(30):
        st = src.read(w)
        act = ctrl.press(st)
        w.step(act)
        if ctrl.event is not None:
            ctrl.start(FreewayChoice("wait", 4), st)
    w.close()


def test_smb_parameterized_46d_geometry_fast_skill():
    dom = SMB_DOMAIN.using(controller="distilled")
    w = dom.practice(0, "level")
    w.reset()
    src = dom.truth_source()
    st = src.read(w)
    cands = dom.space.candidates(st)
    jump_c = next(c.choice for c in cands if c.choice.verb == "jump")
    feats = smb_skill_features(st, jump_c, 0)
    assert feats.shape == (46,)
    ctrl = dom.controller()
    ctrl.start(jump_c, st)
    # Single O(1) pass either marks infeasible or populates (pre_run, hold, direction, tx).
    assert ctrl.event == "infeasible" or ctrl._fast_params is not None


def test_compiled_skill_tanh_and_unified_scorecard():
    pol = CompiledSkillPolicy.load("artifacts/hopper/leap_skill.json")
    assert pol.activation == "tanh"
    u = pol.act(np.zeros(11, dtype=np.float32))
    assert u.shape == (3,) and np.all(np.abs(u) <= 1.0 + 1e-5)

    rows = run_scorecard(["mountain_car", "pendulum", "reacher", "hopper", "freeway"], block_steps=1000, eval_real_envs=False)
    assert len(rows) == 5
    assert all(r["block_fps"] > 10_000.0 for r in rows)
    md = format_markdown(rows)
    assert "| `freeway` |" in md and "| `hopper` |" in md
