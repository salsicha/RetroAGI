"""Tests for Track A (unified unsupervised PixelWorldSpec discovery across all
Atari topologies), Track B (SAC-MBPO compiled skills for Hopper & HalfCheetah),
and Track C (zero-RAM 2D maze ALE/MsPacman-v5 domain)."""

import time

import gymnasium as gym
import ale_py
import numpy as np

from retroagi.domains.ms_pacman.controller import Choice as PacChoice
from retroagi.domains.ms_pacman.distill import distill_mspacman_world
from retroagi.domains.ms_pacman.distilled_world import DistilledMsPacmanModel
from retroagi.domains.ms_pacman.domain import DOMAIN as PAC_DOMAIN
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.scorecard import DOMAIN_DEFAULTS, run_scorecard
from retroagi.framework.world_distill import discover_pixel_world, extract_pixel_world

gym.register_envs(ale_py)


def _sample_ale_frames(env_id: str, n: int, actions_cycle):
    env = gym.make(env_id, frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=0)
    frames, acts = [obs], []
    for i in range(n):
        a = int(actions_cycle[i % len(actions_cycle)])
        obs, _, term, trunc, _ = env.step(a)
        acts.append(a)
        frames.append(obs)
        if term or trunc:
            obs, _ = env.reset(seed=i + 1)
    env.close()
    return frames, acts


def test_unified_discover_pixel_world_classifies_all_atari_topologies():
    cases = [
        ("ALE/Breakout-v5", [1, 2, 2, 3, 3], 100, "brick_grid", "1d_x", {"right": (2,), "left": (3,)}),
        ("ALE/Freeway-v5", [1, 1, 2, 0], 100, "traffic_lanes", "1d_y", {"up": (1,), "down": (2,)}),
        ("ALE/SpaceInvaders-v5", [1, 2, 3, 4, 5], 120, "combat_formation", "1d_x", {"right": (2, 4), "left": (3, 5)}),
        ("ALE/MsPacman-v5", [2, 2, 3, 3, 1, 1, 4, 4], 180, "maze_2d", "2d_xy", {"up": (1, 5, 6), "right": (2, 5, 7), "left": (3, 6, 8), "down": (4, 7, 8)}),
    ]
    for env_id, cycle, n_frames, expected_topo, expected_dof, action_axes in cases:
        frames, acts = _sample_ale_frames(env_id, n_frames, cycle)
        spec = discover_pixel_world(frames, acts, action_axes=action_axes)
        assert spec.topology == expected_topo, f"{env_id}: got {spec.topology}"
        assert spec.agent_dof == expected_dof, f"{env_id}: got {spec.agent_dof}"
        ent = extract_pixel_world(frames[-1], spec)
        assert ent["topology"] == expected_topo


def test_mspacman_zero_ram_distillation_and_real_pixel_play(tmp_path):
    model, spec = distill_mspacman_world(frames=220, seed=0)
    assert spec.topology == "maze_2d"
    assert spec.agent_dof == "2d_xy"
    layout = spec.layout
    # Agent RGB must lock onto Yellow Ms. Pac-Man, not a red/pink ghost.
    r, g, b = layout.agent_rgb
    assert r > 170 and g > 130 and b < 110, f"Unexpected agent_rgb={layout.agent_rgb}"
    assert len(layout.enemy_rgbs) >= 2
    assert int(model._walk.sum()) > 150

    out = tmp_path / "mspacman_world.json"
    model.save(out)
    loaded = DistilledMsPacmanModel.load(out)
    st = loaded.random_situation(0, "level")
    t0 = time.perf_counter()
    for i in range(5_000):
        died, cleared = loaded.step(st, 1 + (i % 4))
        if died or cleared:
            st = loaded.random_situation(i + 1, "level")
    fps = 5_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 10_000.0

    # Zero-RAM PixelSource + analytic & distilled controllers on real ALE/MsPacman-v5.
    for ctrl_opt in ("analytic", "distilled"):
        dom = PAC_DOMAIN.using(controller=ctrl_opt)
        w = dom.real_world("Start")
        src = dom.source("pixels")
        ctrl = dom.controller()
        w.reset()
        src.reset()
        st = src.read(w)
        assert int(st.pellets.sum()) >= 50
        ctrl.start(PacChoice("seek", 6), st)
        for _ in range(40):
            st = src.read(w)
            act = ctrl.press(st)
            w.step(act)
            if ctrl.event is not None:
                ctrl.start(PacChoice("seek", 6), st)
        w.close()


def test_sac_mbpo_compiled_skills_hopper_and_half_cheetah():
    hopper_skill = CompiledSkillPolicy.load("artifacts/hopper/leap_skill.json")
    assert hopper_skill.activation == "tanh"
    assert hopper_skill.act(np.zeros(11, dtype=np.float32)).shape == (3,)

    cheetah_skill = CompiledSkillPolicy.load("artifacts/half_cheetah/sprint_skill.json")
    assert cheetah_skill.activation == "tanh"
    assert cheetah_skill.act(np.zeros(17, dtype=np.float32)).shape == (6,)

    # Verify fast pure-NumPy HalfCheetah SAC-MBPO skill actually sprints strongly forward.
    env = gym.make("HalfCheetah-v5")
    obs, _ = env.reset(seed=0)
    ret = 0.0
    for _ in range(250):
        obs, r, term, trunc, _ = env.step(cheetah_skill.act(obs))
        ret += float(r)
        if term or trunc:
            break
    env.close()
    assert ret > 450.0, f"Expected strong SAC-MBPO sprint > 450, got {ret:.1f}"


def test_11_domain_scorecard_includes_mspacman():
    assert "ms_pacman" in DOMAIN_DEFAULTS
    assert len(DOMAIN_DEFAULTS) == 11
    rows = run_scorecard(["ms_pacman"], block_steps=1000, eval_real_envs=False)
    assert len(rows) == 1
    assert rows[0]["block_fps"] > 10_000.0
