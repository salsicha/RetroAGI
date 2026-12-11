"""Turnkey domain-agnostic Stage 1 auto-onboarding CLI (zero domain imports).

Given any Gymnasium, MuJoCo, or ALE Atari environment ID, automatically:
  1. Inspects the observation and action spaces.
  2. Runs bounded exploratory interaction (zero policy trial-and-error).
  3. Dispatches to the matching Stage 1 distiller in ``world_distill.py`` (and
     optionally ``skill_distill.py`` for high-DOF continuous robotics):
       - Raw RGB images -> ``discover_scrolling_world`` /
         ``discover_pixel_interactions`` / ``discover_pixel_world``
       - Low-D vector physics (<= 6-D) -> sparse SINDy ``distill_sparse_ode``
       - High-D continuous robotics (> 6-D) -> 2-regime ``distill_hybrid_ode``
         (+ optional SAC-MBPO pure-NumPy motor skill)
  4. Benchmarks the compiled pure-NumPy block world throughput (FPS) and saves
     a portable JSON report + distilled specification.

Usage:
    python -m retroagi.framework.onboard --env MountainCar-v0
    python -m retroagi.framework.onboard --env ALE/Asterix-v5
    python -m retroagi.framework.onboard --env ALE/Riverraid-v5
    python -m retroagi.framework.onboard --env Ant-v5 --steps 600
"""

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .agent import Agent, play
from .chooser import OutcomeChooser, network_choosers
from .fast_skill import CompiledSkillPolicy, distill_fast_skill
from .interfaces import Candidate, Step
from .outcome_network import ChoiceSpec, Kind, OutcomeConfig, TokenGroup
from .world_distill import (
    CompiledCombatWorld,
    CompiledInteractionWorld,
    CompiledScrollingWorld,
    HybridODEModel,
    InteractionState,
    ScrollingState,
    VisualKinematicsSpec,
    discover_pixel_interactions,
    discover_pixel_world,
    discover_scrolling_world,
    discover_visual_kinematics,
    distill_hybrid_ode,
    distill_sparse_ode,
    extract_combat_state,
    extract_interaction_entities,
    extract_scrolling_entities,
    extract_visual_kinematics,
)

# ---------------------------------------------------------------------------
# Generic Zero-Code AutoContinuousDomain (Stage 1 -> Stage 2 -> Zero-Shot)
# ---------------------------------------------------------------------------

_AUTO_CHOICES = (
    ("skill", 14),
    ("skill", 26),
    ("cruise", 14),
    ("stabilize", 12),
    ("brake", 10),
)


@dataclass(frozen=True)
class _AutoChoice:
    kind: str
    hold: int = 14


@dataclass
class _AutoState:
    obs: np.ndarray
    score: float = 0.0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "_AutoState":
        return _AutoState(
            obs=self.obs.copy(),
            score=self.score,
            step_count=self.step_count,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _AutoState):
            return False
        return np.allclose(self.obs, other.obs, atol=1e-6) and self.step_count == other.step_count


class _AutoSpace:
    new_ground = 6.0

    def __init__(self, obs_dim: int, obs_mean: np.ndarray, obs_std: np.ndarray):
        self.obs_dim = obs_dim
        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = np.maximum(obs_std.astype(np.float32), 1e-2)
        self.spec = ChoiceSpec(
            groups=(
                TokenGroup(
                    name="body",
                    slots=0,
                    width=obs_dim,
                    heads=len(_AUTO_CHOICES),
                    scale=(1.0,) * obs_dim,
                ),
            ),
            kinds=(Kind(name="gait", group=0, first=0, modifiers=len(_AUTO_CHOICES)),),
        )

    def candidates(self, state: _AutoState) -> List[Candidate]:
        return [
            Candidate(choice=_AutoChoice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(_AUTO_CHOICES)
        ]

    def tokens(self, state: _AutoState) -> Tuple[List[np.ndarray], dict]:
        vec = np.clip((state.obs.astype(np.float32) - self.obs_mean) / self.obs_std, -5.0, 5.0)
        return [vec], {}

    def place(self, state: _AutoState) -> Tuple[float, None]:
        return float(state.score + 0.5 * state.step_count), None

    def signature(self, candidate: Candidate, state: _AutoState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: _AutoState) -> bool:
        return True


class _AutoController:
    def __init__(self, skill: CompiledSkillPolicy, act_dim: int, act_scale: float):
        self.skill = skill
        self.act_dim = act_dim
        self.act_scale = float(act_scale)
        self.choice: Optional[_AutoChoice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: _AutoState) -> None:
        pass

    def another(self) -> "_AutoController":
        return _AutoController(self.skill, self.act_dim, self.act_scale)

    def start(self, choice: _AutoChoice, state: _AutoState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: _AutoState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(self.act_dim, dtype=np.float32)
        self.frame += 1
        u_base = np.asarray(self.skill.act(state.obs.astype(np.float32)), dtype=np.float64).reshape(
            self.act_dim
        )
        k = self.choice.kind
        if k == "skill":
            u = u_base
        elif k == "cruise":
            u = 0.80 * u_base
        elif k == "stabilize":
            u = 0.55 * u_base
        else:
            u = 0.25 * u_base
        if self.frame >= self.choice.hold:
            self.event = "done"
        return np.clip(u, -self.act_scale, self.act_scale).astype(np.float32)


class _AutoBehaviour:
    def __init__(self):
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6197 + 13)

    def decide(self, state: _AutoState, last_event=None, last_choice=None) -> _AutoChoice:
        if self.rng.random() < 0.45:
            k, h = self.rng.choice(_AUTO_CHOICES)
            return _AutoChoice(k, h)
        return _AutoChoice("skill", 14)


class _AutoPracticeWorld:
    settled = True

    def __init__(
        self,
        hybrid: HybridODEModel,
        obs_init: np.ndarray,
        obs_low: np.ndarray,
        obs_high: np.ndarray,
        rew_w: np.ndarray,
        act_dim: int,
        act_scale: float,
        seed: int = 0,
        max_steps: int = 200,
    ):
        self.hybrid = hybrid
        self.obs_init = obs_init
        self.obs_low = obs_low
        self.obs_high = obs_high
        self.rew_w = rew_w
        self.act_dim = act_dim
        self.act_scale = act_scale
        self.seed = seed
        self.budget = max_steps
        self.max_steps = max_steps
        self.state = _AutoState(obs=obs_init.copy())
        self.finished = False
        self.died = False

    def reset(self) -> None:
        rng = np.random.default_rng(self.seed * 7919 + 11)
        noise = rng.normal(0.0, 0.04, size=self.obs_init.shape)
        self.state = _AutoState(obs=(self.obs_init + noise).astype(np.float64))
        self.finished = False
        self.died = False

    def step(self, action) -> Step:
        u = np.clip(
            np.asarray(action, dtype=np.float64).reshape(self.act_dim),
            -self.act_scale,
            self.act_scale,
        )
        phi = np.concatenate([self.state.obs, u, np.array([1.0], dtype=np.float64)])
        mode = 1 if float(self.state.obs[0]) >= 0.0 else 0
        if mode not in self.hybrid._W:
            mode = next(iter(self.hybrid._W))
        nobs = self.state.obs + self.hybrid.predict_delta(phi, mode)
        nobs = np.clip(nobs, -50.0, 50.0)
        r = float(np.concatenate([nobs, u, np.array([1.0])]) @ self.rew_w)
        self.state.obs = nobs
        self.state.score += r
        self.state.step_count += 1
        out_of_bounds = bool(
            np.any(nobs < self.obs_low)
            or np.any(nobs > self.obs_high)
            or not np.all(np.isfinite(nobs))
        )
        if out_of_bounds:
            self.died = True
            return Step(over=True, died=True, finished=False)
        if self.state.step_count >= self.max_steps:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    def snapshot(self):
        return (self.state.copy(), self.finished, self.died)

    def restore(self, saved) -> None:
        st, fin, died = saved
        self.state = st.copy()
        self.finished = fin
        self.died = died

    @property
    def progress(self) -> float:
        return self.state.score + 0.5 * self.state.step_count

    furthest = progress

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class _AutoTruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: _AutoPracticeWorld) -> _AutoState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass


class _AutoRealWorld:
    settled = True
    _next_seed = 0

    def __init__(self, env_id: str, eff_obs_dim: int, max_steps: int = 200):
        import gymnasium as gym

        self.env = gym.make(env_id)
        self.eff_obs_dim = eff_obs_dim
        self.max_steps = max_steps
        self.obs = None
        self.steps = 0
        self.total_reward = 0.0
        self._seed = _AutoRealWorld._next_seed
        _AutoRealWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 41 + 3)
        self.obs = np.asarray(obs, dtype=np.float64).reshape(-1)[: self.eff_obs_dim]
        self.steps = 0
        self.total_reward = 0.0

    def step(self, action) -> Step:
        obs, reward, term, trunc, _ = self.env.step(np.asarray(action, dtype=np.float32))
        self.obs = np.asarray(obs, dtype=np.float64).reshape(-1)[: self.eff_obs_dim]
        self.steps += 1
        self.total_reward += float(reward)
        if term:
            return Step(over=True, died=True, finished=False)
        if trunc or self.steps >= self.max_steps:
            return Step(over=True, died=False, finished=True)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class _AutoRealSource:
    def reset(self) -> None:
        pass

    def read(self, world: _AutoRealWorld) -> _AutoState:
        return _AutoState(obs=world.obs.copy(), score=world.total_reward, step_count=world.steps)

    def acted(self, action) -> None:
        pass


class AutoContinuousDomain:
    """Zero-boilerplate Domain built dynamically in-memory for ANY unseen
    continuous-control Gymnasium/MuJoCo environment ID (zero domain files!)."""

    modes = ("run",)
    wait_between_runs = False
    ends = ("done", "infeasible", "timeout", "died", "finished")
    longest = 32
    pace = 1.0
    practices = ("level",)
    sources = ("memory",)
    parts = {}
    network_parts = ()

    def __init__(
        self,
        env_id: str,
        hybrid: HybridODEModel,
        skill: CompiledSkillPolicy,
        obs_init: np.ndarray,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_low: np.ndarray,
        obs_high: np.ndarray,
        rew_w: np.ndarray,
        act_dim: int,
        act_scale: float,
        max_steps: int = 200,
    ):
        self.name = f"auto_{_slug(env_id)}"
        self.env_id = env_id
        self.hybrid = hybrid
        self.skill = skill
        self.obs_init = obs_init
        self.obs_low = obs_low
        self.obs_high = obs_high
        self.rew_w = rew_w
        self.act_dim = act_dim
        self.act_scale = act_scale
        self.max_steps = max_steps
        self.idle = np.zeros(act_dim, dtype=np.float32)
        self.chosen = {}
        self.space = _AutoSpace(len(obs_init), obs_mean, obs_std)

    def controller(self) -> _AutoController:
        return _AutoController(self.skill, self.act_dim, self.act_scale)

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> _AutoBehaviour:
        return _AutoBehaviour()

    def practice(self, seed: int, kind: str = "level") -> _AutoPracticeWorld:
        return _AutoPracticeWorld(
            self.hybrid,
            self.obs_init,
            self.obs_low,
            self.obs_high,
            self.rew_w,
            self.act_dim,
            self.act_scale,
            seed=seed,
            max_steps=self.max_steps,
        )

    def truth_source(self) -> _AutoTruthSource:
        return _AutoTruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Standard", start_state=None) -> _AutoRealWorld:
        return _AutoRealWorld(self.env_id, len(self.obs_init), max_steps=self.max_steps)

    def source(
        self, kind: str = "memory", level: str = "Standard", vision: str = None
    ) -> _AutoRealSource:
        return _AutoRealSource()


def _train_and_eval_auto_domain(
    dom: AutoContinuousDomain,
    work_dir: Path,
    *,
    train_levels: int = 60,
    fresh_levels: int = 15,
    train_steps: int = 1800,
    real_runs: int = 5,
) -> dict:
    """Run Stage 2 (snapshot-and-branch sampling + OutcomeNetwork training)
    entirely inside ``dom``'s compiled pure-NumPy world, then evaluate zero-shot
    on the real unseen environment!"""
    from .sampling import sample as sample_one
    from .training import train as train_outcome

    data_dir = work_dir / "data_train"
    fresh_dir = work_dir / "data_fresh"
    net_dir = work_dir / "outcome_net"
    data_dir.mkdir(parents=True, exist_ok=True)
    fresh_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_choices = 0
    for s in range(train_levels):
        shard = sample_one(dom, s, "run", kind="level", then=0)
        n_choices += int(len(shard["outcomes"]))
        np.savez_compressed(data_dir / f"level_{s:05d}.npz", **shard)
    for s in range(fresh_levels):
        shard = sample_one(dom, 10000 + s, "run", kind="level", then=0)
        np.savez_compressed(fresh_dir / f"level_{s:05d}.npz", **shard)
    sample_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    train_outcome(
        dom,
        str(data_dir),
        str(fresh_dir),
        str(net_dir),
        steps=train_steps,
        config=OutcomeConfig(width=64, layers=2, heads=4),
        half_life=0.0,
    )
    train_s = time.perf_counter() - t1

    mc = network_choosers(dom, str(net_dir / "outcome.pt"))
    src = dom.source(dom.sources[0])
    scores, lens, fins = [], [], 0
    for r in range(real_runs):
        w = dom.real_world()
        ag = Agent(src, mc, dom.controller, dom.idle)
        ag.reset(r, "run")
        res = play(w, ag, dom.max_steps, 0)
        scores.append(float(w.score))
        lens.append(int(res["frames"]))
        fins += int(res["end"] == "finished")
        w.close()

    return {
        "stage2_choices": n_choices,
        "sample_s": round(sample_s, 2),
        "train_s": round(train_s, 2),
        "real_runs": real_runs,
        "real_finished": fins,
        "real_mean_score": round(float(np.mean(scores)), 1),
        "real_std_score": round(float(np.std(scores)), 1),
        "real_max_score": round(float(np.max(scores)), 1),
        "real_mean_frames": round(float(np.mean(lens)), 1),
        "model_path": str(net_dir / "outcome.pt"),
    }


# ---------------------------------------------------------------------------
# Generic Zero-Code AutoPixelDomain (Raw RGB -> Stage 1 -> Stage 2 -> Zero-Shot)
# ---------------------------------------------------------------------------

_PIXEL_CHOICES = {
    "combat": (
        ("hunt_fire", 6),
        ("left_fire", 5),
        ("right_fire", 5),
        ("dodge_left", 5),
        ("dodge_right", 5),
        ("fire_hold", 5),
    ),
    "interaction": (
        ("seek", 5),
        ("up", 4),
        ("down", 4),
        ("left", 5),
        ("right", 5),
        ("hold", 4),
    ),
    "scrolling": (
        ("hunt_enemy", 6),
        ("center_fire", 6),
        ("left_fire", 5),
        ("right_fire", 5),
        ("refuel", 6),
        ("dodge_center", 5),
    ),
}


def _pixel_action_map(meanings: List[str]) -> Dict[str, int]:
    """Map canonical action roles directly from ALE ``get_action_meanings()``."""
    m_up = [m.upper() for m in meanings]

    def _find(*names: str, default: int = 0) -> int:
        for n in names:
            if n in m_up:
                return m_up.index(n)
        for n in names:
            for idx, u in enumerate(m_up):
                if n in u:
                    return idx
        return default

    noop = _find("NOOP", default=0)
    fire = _find("FIRE", default=noop)
    left = _find("LEFT", default=noop)
    right = _find("RIGHT", default=noop)
    up = _find("UP", default=noop)
    down = _find("DOWN", default=noop)
    leftfire = _find("LEFTFIRE", default=left if left != noop else fire)
    rightfire = _find("RIGHTFIRE", default=right if right != noop else fire)
    return {
        "noop": noop,
        "fire": fire,
        "left": left,
        "right": right,
        "up": up,
        "down": down,
        "leftfire": leftfire,
        "rightfire": rightfire,
    }


class _AutoPixelSpace:
    new_ground = 10.0
    MAX_OBJS = 8

    def __init__(self, kind: str, engine):
        self.kind = kind
        self.engine = engine
        self.choices = _PIXEL_CHOICES[kind]
        self.spec = ChoiceSpec(
            groups=(
                TokenGroup(
                    name="agent", slots=0, width=10, heads=len(self.choices), scale=(1.0,) * 10
                ),
                TokenGroup(name="objects", slots=self.MAX_OBJS, width=5, heads=1, scale=(1.0,) * 5),
            ),
            kinds=(Kind(name="act", group=0, first=0, modifiers=len(self.choices)),),
        )

    def candidates(self, state) -> List[Candidate]:
        return [
            Candidate(choice=_AutoChoice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(self.choices)
        ]

    def tokens(self, state) -> Tuple[List[np.ndarray], dict]:
        obj_arr = np.zeros((self.MAX_OBJS, 5), dtype=np.float32)
        if self.kind == "combat":
            py = self.engine.player_y
            ax = state.agent_x
            near_e_dx, near_e_dy = 0.0, 120.0
            if state.enemies:
                ex, ey = min(
                    state.enemies, key=lambda e: abs(e[0] - ax) + max(0.0, py - e[1]) * 0.4
                )
                near_e_dx, near_e_dy = ex - ax, py - ey
            near_p_dx, near_p_dy = 120.0, 120.0
            if state.projectiles:
                px, py_p = min(
                    state.projectiles, key=lambda p: max(0.0, py - p[1]) + abs(p[0] - ax) * 1.5
                )
                near_p_dx, near_p_dy = px - ax, py - py_p
            body = np.array(
                [
                    (ax - 80.0) / 65.0,
                    (ax - self.engine.x_min) / 60.0,
                    (self.engine.x_max - ax) / 60.0,
                    float(np.clip(near_e_dx / 50.0, -2.5, 2.5)),
                    float(np.clip(near_e_dy / 120.0, 0.0, 2.0)),
                    float(np.clip(near_p_dx / 40.0, -3.0, 3.0)),
                    float(np.clip(near_p_dy / 100.0, 0.0, 2.0)),
                    1.0 if state.player_shot is None else 0.0,
                    float(len(state.enemies)) / 10.0,
                    float(min(state.score / 500.0, 3.0)),
                ],
                dtype=np.float32,
            )
            items = [
                (max(0.0, py - y) + abs(x - ax) * 1.2, x - ax, py - y, -1.0)
                for x, y in state.projectiles
            ]
            items += [
                (max(0.0, py - y) * 0.5 + abs(x - ax), x - ax, py - y, 1.0)
                for x, y in state.enemies
            ]
            items.sort(key=lambda it: it[0])
            for i, (_, dx, dy, ok) in enumerate(items[: self.MAX_OBJS]):
                obj_arr[i] = [
                    float(np.clip(dx / 50.0, -2.5, 2.5)),
                    float(np.clip(dy / 120.0, -0.5, 2.0)),
                    ok,
                    1.0 if abs(dx) < 8.0 else 0.0,
                    1.0 if (ok < 0 and dy < 45.0) else 0.0,
                ]
        elif self.kind == "interaction":
            spec = self.engine.spec
            n_lanes = max(1, len(spec.lane_bands))
            ax, al = state.agent_x, state.agent_lane
            min_haz, best_p, pdx, pdl = 120.0, 1e9, 0.0, 0.0
            flat = []
            for li, objs in enumerate(state.lane_objs):
                for ox, ok in objs:
                    dx, dl = ox - ax, float(li - al)
                    dist = abs(dx) + abs(dl) * 24.0
                    if ok < 0 and li == al:
                        min_haz = min(min_haz, abs(dx))
                    if ok > 0 and dist < best_p:
                        best_p, pdx, pdl = dist, dx, dl
                    flat.append((dist, dx, dl, float(ok)))
            body = np.array(
                [
                    (ax - 80.0) / 70.0,
                    al / float(n_lanes),
                    1.0 if al > 0 else 0.0,
                    1.0 if al < n_lanes - 1 else 0.0,
                    float(np.clip(min_haz / 40.0, 0.0, 3.0)),
                    float(np.clip(pdx / 50.0, -2.5, 2.5)),
                    float(np.clip(pdl / 4.0, -2.0, 2.0)),
                    float(min(state.score / 500.0, 3.0)),
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            flat.sort(key=lambda it: it[0])
            for i, (_, dx, dl, ok) in enumerate(flat[: self.MAX_OBJS]):
                obj_arr[i] = [
                    float(np.clip(dx / 50.0, -2.5, 2.5)),
                    float(np.clip(dl / 4.0, -2.0, 2.0)),
                    ok,
                    1.0 if abs(dl) < 0.5 else 0.0,
                    1.0 if (ok < 0 and abs(dx) < 25.0) else 0.0,
                ]
        else:  # scrolling
            ay = self.engine.agent_y
            ax = state.agent_x
            l0, r0 = state.corridor[0]
            l1, r1 = state.corridor[1]
            l2, r2 = state.corridor[2]
            body = np.array(
                [
                    (ax - 80.0) / 60.0,
                    (ax - l0) / 40.0,
                    (r0 - ax) / 40.0,
                    (ax - 0.5 * (l0 + r0)) / 40.0,
                    (ax - 0.5 * (l1 + r1)) / 40.0,
                    (ax - 0.5 * (l2 + r2)) / 40.0,
                    (r0 - l0) / 80.0,
                    (r1 - l1) / 80.0,
                    state.fuel,
                    1.0 if state.bullet is None else 0.0,
                ],
                dtype=np.float32,
            )
            ranked = sorted(state.objects, key=lambda o: max(0.0, ay - o[1]) + abs(o[0] - ax) * 0.5)
            for i, (ox, oy, ok) in enumerate(ranked[: self.MAX_OBJS]):
                dx, dy = ox - ax, ay - oy
                obj_arr[i] = [
                    float(np.clip(dx / 50.0, -2.5, 2.5)),
                    float(np.clip(dy / 110.0, -0.5, 2.0)),
                    float(ok),
                    1.0 if abs(dx) < 10.0 else 0.0,
                    1.0 if (0.0 <= dy <= 40.0) else 0.0,
                ]
        return [body, obj_arr], {}

    def place(self, state) -> Tuple[float, None]:
        return float(state.score + 0.5 * state.step_count), None

    def signature(self, candidate: Candidate, state) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("hold", "fire_hold", "dodge_center")

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state) -> bool:
        return True


def _pixel_skill_features(kind: str, engine, state, choice_kind: str) -> np.ndarray:
    """Compact 16-D pure-NumPy feature vector for AutoPixelDomain's compiled fast skill."""
    choices = [c[0] for c in _PIXEL_CHOICES[kind]]
    oh = [1.0 if choice_kind == c else 0.0 for c in choices]
    if kind == "combat":
        py = engine.player_y
        ax = state.agent_x
        ex, ey = (
            min(state.enemies, key=lambda e: abs(e[0] - ax) + max(0.0, py - e[1]) * 0.3)
            if state.enemies
            else (80.0, 40.0)
        )
        px, py_p = (
            min(state.projectiles, key=lambda p: max(0.0, py - p[1]) + abs(p[0] - ax) * 1.5)
            if state.projectiles
            else (ax + 80.0, 20.0)
        )
        base = [
            (ax - 80.0) / 65.0,
            (ax - engine.x_min) / 60.0,
            (engine.x_max - ax) / 60.0,
            float(np.clip((ex - ax) / 50.0, -2.5, 2.5)),
            float(np.clip((py - ey) / 120.0, 0.0, 2.0)),
            float(np.clip((px - ax) / 40.0, -3.0, 3.0)),
            float(np.clip((py - py_p) / 100.0, 0.0, 2.0)),
            1.0 if state.player_shot is None else 0.0,
            1.0 if (state.step_count % 2 == 0) else 0.0,
            float(len(state.enemies)) / 10.0,
        ]
    elif kind == "interaction":
        n_lanes = max(1, len(engine.spec.lane_bands))
        ax, al = state.agent_x, state.agent_lane
        hdx, pdx, pdl, best_p = 80.0, 0.0, 0.0, 1e9
        for li, objs in enumerate(state.lane_objs):
            for ox, ok in objs:
                dx = ox - ax
                if ok < 0 and li == al and abs(dx) < abs(hdx):
                    hdx = dx
                if ok > 0 and (abs(dx) + abs(li - al) * 24.0) < best_p:
                    best_p, pdx, pdl = abs(dx) + abs(li - al) * 24.0, dx, float(li - al)
        base = [
            (ax - 80.0) / 70.0,
            al / float(n_lanes),
            1.0 if al > 0 else 0.0,
            1.0 if al < n_lanes - 1 else 0.0,
            float(np.clip(hdx / 40.0, -2.5, 2.5)),
            float(np.clip(pdx / 50.0, -2.5, 2.5)),
            float(np.clip(pdl / 4.0, -2.0, 2.0)),
            1.0 if abs(hdx) < 24.0 else 0.0,
            0.0,
            0.0,
        ]
    else:
        ay = engine.agent_y
        ax = state.agent_x
        l0, r0 = state.corridor[0]
        l1, r1 = state.corridor[1]
        en = [(o[0] - ax, ay - o[1]) for o in state.objects if o[2] < 0 and o[1] <= ay]
        fu = [(o[0] - ax, ay - o[1]) for o in state.objects if o[2] > 0 and o[1] <= ay]
        edx, edy = min(en, key=lambda d: d[1] + abs(d[0]) * 0.6) if en else (0.0, 120.0)
        fdx, fdy = min(fu, key=lambda d: d[1] + abs(d[0]) * 0.6) if fu else (0.0, 120.0)
        base = [
            (ax - 0.5 * (l0 + r0)) / 40.0,
            (ax - 0.5 * (l1 + r1)) / 40.0,
            (ax - l0) / 40.0,
            (r0 - ax) / 40.0,
            float(np.clip(edx / 40.0, -2.5, 2.5)),
            float(np.clip(edy / 100.0, 0.0, 2.0)),
            float(np.clip(fdx / 40.0, -2.5, 2.5)),
            float(np.clip(fdy / 100.0, 0.0, 2.0)),
            state.fuel,
            1.0 if (state.step_count % 2 == 0) else 0.0,
        ]
    return np.array(base + oh, dtype=np.float32)


class _AutoPixelController:
    def __init__(
        self,
        kind: str,
        engine,
        amap: Dict[str, int],
        fast_skill: Optional[CompiledSkillPolicy] = None,
        action_table: Tuple[int, ...] = (),
    ):
        self.kind = kind
        self.engine = engine
        self.amap = amap
        self.fast_skill = fast_skill
        self.action_table = action_table or tuple(sorted(set(amap.values())))
        self.choice: Optional[_AutoChoice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state) -> None:
        pass

    def another(self) -> "_AutoPixelController":
        return _AutoPixelController(
            self.kind, self.engine, self.amap, self.fast_skill, self.action_table
        )

    def start(self, choice: _AutoChoice, state) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def analytic_action(self, state, choice_kind: str) -> int:
        a = self.amap
        fire_tick = self.frame % 2 == 1
        if self.kind == "combat":
            ax = state.agent_x
            py = self.engine.player_y
            # Immediate projectile dodge if a descending shot is directly overhead.
            if state.projectiles:
                px, py_p = min(
                    state.projectiles, key=lambda p: max(0.0, py - p[1]) + abs(p[0] - ax) * 2.0
                )
                if 0.0 <= (py - py_p) <= 38.0 and abs(px - ax) <= 10.0:
                    if ax < self.engine.x_min + 12.0:
                        return a["rightfire"] if fire_tick else a["right"]
                    if ax > self.engine.x_max - 12.0:
                        return a["leftfire"] if fire_tick else a["left"]
                    return (
                        (a["leftfire"] if fire_tick else a["left"])
                        if px >= ax
                        else (a["rightfire"] if fire_tick else a["right"])
                    )
            if choice_kind == "left_fire":
                return a["leftfire"] if fire_tick else a["left"]
            if choice_kind == "right_fire":
                return a["rightfire"] if fire_tick else a["right"]
            if choice_kind == "dodge_left":
                return a["left"]
            if choice_kind == "dodge_right":
                return a["right"]
            if choice_kind == "fire_hold":
                return a["fire"] if fire_tick else a["noop"]
            # hunt_fire: align under nearest enemy and shoot!
            if state.enemies:
                ex, _ = min(
                    state.enemies, key=lambda e: abs(e[0] - ax) + max(0.0, py - e[1]) * 0.25
                )
                if ex > ax + 4.0:
                    return a["rightfire"] if fire_tick else a["right"]
                if ex < ax - 4.0:
                    return a["leftfire"] if fire_tick else a["left"]
            return a["fire"] if fire_tick else a["noop"]
        if self.kind == "interaction":
            ax, al = state.agent_x, state.agent_lane
            if choice_kind == "up":
                return a["up"]
            if choice_kind == "down":
                return a["down"]
            if choice_kind == "left":
                return a["left"]
            if choice_kind == "right":
                return a["right"]
            if choice_kind == "hold":
                return a["noop"]
            # seek nearest collectible while stepping off immediate same-lane hazards.
            for ox, ok in state.lane_objs[al]:
                if ok < 0 and abs(ox - ax) < 18.0:
                    return a["up"] if al > 0 else a["down"]
            best = (1e9, 0.0, 0)
            for li, objs in enumerate(state.lane_objs):
                for ox, ok in objs:
                    if ok > 0:
                        d = abs(ox - ax) + abs(li - al) * 20.0
                        if d < best[0]:
                            best = (d, ox - ax, li - al)
            if best[0] < 1e8:
                if best[2] < 0:
                    return a["up"]
                if best[2] > 0:
                    return a["down"]
                return a["right"] if best[1] > 3.0 else (a["left"] if best[1] < -3.0 else a["noop"])
            return a["noop"]
        # scrolling
        l0, r0 = state.corridor[0]
        l1, r1 = state.corridor[1]
        safe_mid = 0.5 * (0.5 * (l0 + r0) + 0.5 * (l1 + r1))
        ax = state.agent_x
        ay = self.engine.agent_y
        if ax < l0 + 10.0:
            return a["rightfire"] if (fire_tick and choice_kind != "refuel") else a["right"]
        if ax > r0 - 10.0:
            return a["leftfire"] if (fire_tick and choice_kind != "refuel") else a["left"]
        if choice_kind == "left_fire":
            return a["leftfire"] if fire_tick else a["left"]
        if choice_kind == "right_fire":
            return a["rightfire"] if fire_tick else a["right"]
        if choice_kind == "dodge_center":
            return (
                a["right"]
                if ax < safe_mid - 4.0
                else (a["left"] if ax > safe_mid + 4.0 else a["noop"])
            )
        if choice_kind == "refuel":
            fu = [(o[0] - ax, ay - o[1]) for o in state.objects if o[2] > 0 and o[1] <= ay]
            if fu:
                fdx, _ = min(fu, key=lambda d: d[1] + abs(d[0]) * 0.6)
                if abs(fdx) > 3.0:
                    return a["right"] if fdx > 0 else a["left"]
            return (
                a["right"]
                if ax < safe_mid - 4.0
                else (a["left"] if ax > safe_mid + 4.0 else a["noop"])
            )
        if choice_kind == "hunt_enemy":
            en = [(o[0] - ax, ay - o[1]) for o in state.objects if o[2] < 0 and o[1] <= ay]
            if en:
                edx, _ = min(en, key=lambda d: d[1] + abs(d[0]) * 0.6)
                if edx > 4.0:
                    return a["rightfire"] if fire_tick else a["right"]
                if edx < -4.0:
                    return a["leftfire"] if fire_tick else a["left"]
                return a["fire"]
        return (
            a["rightfire"]
            if ax < safe_mid - 4.0
            else (a["leftfire"] if ax > safe_mid + 4.0 else (a["fire"] if fire_tick else a["noop"]))
        )

    def press(self, state) -> int:
        if self.choice is None or self.event is not None:
            return self.amap["noop"]
        self.frame += 1
        if self.fast_skill is not None:
            idx = int(
                self.fast_skill.act(
                    _pixel_skill_features(self.kind, self.engine, state, self.choice.kind)
                )
            )
            act = self.action_table[idx % len(self.action_table)]
        else:
            act = self.analytic_action(state, self.choice.kind)
        if self.frame >= self.choice.hold:
            self.event = "done"
        return int(act)


class _AutoPixelBehaviour:
    def __init__(self, kind: str):
        self.choices = _PIXEL_CHOICES[kind]
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6311 + 19)

    def decide(self, state, last_event=None, last_choice=None) -> _AutoChoice:
        if self.rng.random() < 0.50:
            k, h = self.rng.choice(self.choices)
            return _AutoChoice(k, h)
        k, h = self.choices[0]
        return _AutoChoice(k, h)


class _AutoPixelPracticeWorld:
    settled = True

    def __init__(self, engine, seed: int = 0, kind: str = "level", max_steps: int = 300):
        self.engine = engine
        self.seed = seed
        self.kind = kind
        self.budget = max_steps
        self.max_steps = max_steps
        self.state = engine.random_situation(seed, kind)
        self.finished = False
        self.died = False

    def reset(self) -> None:
        self.state = self.engine.random_situation(self.seed, self.kind)
        self.finished = False
        self.died = False

    def step(self, action) -> Step:
        died, _ = self.engine.step(self.state, int(action))
        if died:
            self.died = True
            return Step(over=True, died=True, finished=False)
        if self.state.step_count >= self.max_steps:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    def snapshot(self):
        return (self.state.copy(), self.finished, self.died)

    def restore(self, saved) -> None:
        st, fin, died = saved
        self.state = st.copy()
        self.finished = fin
        self.died = died

    @property
    def progress(self) -> float:
        return float(self.state.score + 0.5 * self.state.step_count)

    furthest = progress

    @property
    def score(self) -> float:
        return float(self.state.score)

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class _AutoPixelRealWorld:
    settled = True
    _next_seed = 0

    def __init__(self, env_id: str, max_steps: int = 600):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.env = gym.make(env_id, obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        self.max_steps = max_steps
        self.screen = None
        self.total_reward = 0.0
        self.steps = 0
        self._lives = 0
        self._seed = _AutoPixelRealWorld._next_seed
        _AutoPixelRealWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 37 + 5)
        # Non-aliased start offset (0..18 no-op frames) for genuine multi-seed diversity.
        for _ in range((self._seed * 5) % 19):
            obs, _, tm, tr, info = self.env.step(0)
            if tm or tr:
                obs, info = self.env.reset(seed=self._seed * 37 + 7)
        self.screen = obs
        self.total_reward = 0.0
        self.steps = 0
        self._lives = int(info.get("lives", 0)) if isinstance(info, dict) else 0

    def step(self, action) -> Step:
        obs, r, term, trunc, info = self.env.step(int(action))
        self.screen = obs
        self.total_reward += float(r)
        self.steps += 1
        if term:
            return Step(over=True, died=True, finished=False)
        if trunc or self.steps >= self.max_steps:
            return Step(over=True, died=False, finished=True)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class _AutoPixelRealSource:
    """Zero-RAM, zero-CNN RGB pixel extractor for ``AutoPixelDomain``."""

    def __init__(self, kind: str, engine):
        self.kind = kind
        self.engine = engine
        self._prev_x = 80.0
        self._prev_lane = 0

    def reset(self) -> None:
        self._prev_x = 80.0
        self._prev_lane = 0

    def read(self, world: _AutoPixelRealWorld):
        if self.kind == "combat":
            st = extract_combat_state(
                world.screen,
                self.engine.layout,
                prev_x=self._prev_x,
                score=world.total_reward,
                step_count=world.steps,
            )
            self._prev_x = st.agent_x
            return st
        if self.kind == "interaction":
            agent_pos, objs = extract_interaction_entities(world.screen, self.engine.spec)
            if agent_pos is None:
                ax, al = self._prev_x, self._prev_lane
            else:
                ax, al = agent_pos
                self._prev_x, self._prev_lane = ax, al
            return InteractionState(
                agent_x=float(ax),
                agent_lane=int(al),
                lane_objs=objs,
                score=float(world.total_reward),
                step_count=int(world.steps),
            )
        ax, corr, objs = extract_scrolling_entities(world.screen, self.engine.spec)
        if ax is None:
            ax = self._prev_x
        else:
            self._prev_x = ax
        return ScrollingState(
            agent_x=float(ax),
            corridor=corr,
            objects=objs,
            bullet=None,
            fuel=0.85,
            score=float(world.total_reward),
            step_count=int(world.steps),
        )

    def acted(self, action) -> None:
        pass


class AutoPixelDomain:
    """Zero-boilerplate Domain built dynamically in-memory for ANY unseen
    raw-RGB Atari environment ID (zero domain files, zero RAM, zero CNN!)."""

    modes = ("run",)
    wait_between_runs = False
    ends = ("done", "infeasible", "timeout", "died", "finished")
    longest = 16
    pace = 1.0
    practices = ("level",)
    sources = ("pixels",)
    parts = {}
    network_parts = ()

    def __init__(
        self,
        env_id: str,
        kind: str,
        engine,
        amap: Dict[str, int],
        *,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        action_table: Tuple[int, ...] = (),
        max_steps: int = 600,
    ):
        self.name = f"auto_{_slug(env_id)}"
        self.env_id = env_id
        self.kind = kind
        self.engine = engine
        self.amap = amap
        self.fast_skill = fast_skill
        self.action_table = action_table or tuple(sorted(set(amap.values())))
        self.max_steps = max_steps
        self.idle = amap["noop"]
        self.chosen = {}
        self.space = _AutoPixelSpace(kind, engine)

    def controller(self) -> _AutoPixelController:
        return _AutoPixelController(
            self.kind,
            self.engine,
            self.amap,
            fast_skill=self.fast_skill,
            action_table=self.action_table,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> _AutoPixelBehaviour:
        return _AutoPixelBehaviour(self.kind)

    def practice(self, seed: int, kind: str = "level") -> _AutoPixelPracticeWorld:
        return _AutoPixelPracticeWorld(self.engine, seed=seed, kind=kind, max_steps=240)

    def truth_source(self) -> _AutoTruthSource:
        return _AutoTruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Standard", start_state=None) -> _AutoPixelRealWorld:
        return _AutoPixelRealWorld(self.env_id, max_steps=self.max_steps)

    def source(
        self, kind: str = "pixels", level: str = "Standard", vision: str = None
    ) -> _AutoPixelRealSource:
        return _AutoPixelRealSource(self.kind, self.engine)


def _distill_auto_pixel_fast_skill(
    kind: str,
    engine,
    amap: Dict[str, int],
    *,
    n_samples: int = 12_000,
    seed: int = 0,
) -> Tuple[CompiledSkillPolicy, Tuple[int, ...], dict]:
    """Compile the generic analytic pixel controller into a tiny pure-NumPy
    MLP fast skill directly inside the discovered block world."""
    action_table = tuple(sorted(set(amap.values())))
    act_to_idx = {a: i for i, a in enumerate(action_table)}
    ctrl = _AutoPixelController(kind, engine, amap, fast_skill=None, action_table=action_table)
    choices = _PIXEL_CHOICES[kind]
    rng = random.Random(seed + 42)
    X, Y = [], []
    ep = 0
    while len(X) < n_samples:
        st = engine.random_situation(ep, "level")
        ep += 1
        for _ in range(120):
            ck, ch = rng.choice(choices)
            ctrl.start(_AutoChoice(ck, ch), st)
            for _ in range(ch):
                feat = _pixel_skill_features(kind, engine, st, ck)
                act = ctrl.press(st)
                X.append(feat)
                Y.append(act_to_idx[act])
                died, _ = engine.step(st, act)
                if died or len(X) >= n_samples:
                    break
            if len(X) >= n_samples:
                break
    pol = distill_fast_skill(
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.int64),
        mode="discrete",
        hidden=48,
        steps=900,
        seed=seed,
    )
    preds = np.array([int(pol.act(x)) for x in X[:2000]], dtype=np.int64)
    acc = float(np.mean(preds == np.asarray(Y[:2000], dtype=np.int64)))
    return (
        pol,
        action_table,
        {"samples": len(X), "classes": len(action_table), "accuracy": round(acc, 4)},
    )


def _slug(env_id: str) -> str:
    return env_id.lower().replace("/", "_").replace("-", "_")


# ---------------------------------------------------------------------------
# Generic Zero-Code AutoCameraDomain (Camera RGB -> Platonic ODE -> Zero-Shot)
# ---------------------------------------------------------------------------

_CAMERA_CHOICES = (
    ("stabilize", 10),
    ("aggressive", 10),
    ("gentle", 10),
    ("hold", 8),
)


def _solve_dlqr(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, iters: int = 120
) -> np.ndarray:
    """Pure-NumPy discrete-time LQR Riccati solver derived directly from
    camera-distilled ODE matrices ``(A, B)`` (zero hand-coded gains)."""
    P = Q.copy()
    for _ in range(iters):
        bt_p = B.T @ P
        K = np.linalg.solve(R + bt_p @ B, bt_p @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if float(np.max(np.abs(P_next - P))) < 1e-8:
            P = P_next
            break
        P = P_next
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class _AutoCameraController:
    def __init__(
        self,
        kind: str,
        *,
        is_discrete: bool,
        act_scale: float,
        lqr_k: Optional[np.ndarray] = None,
        a_grav: float = 0.75,
        b_ctrl: float = 0.15,
        dt: float = 0.05,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.kind = kind
        self.is_discrete = is_discrete
        self.act_scale = float(act_scale)
        self.lqr_k = lqr_k
        self.a_grav = float(a_grav)
        self.b_ctrl = float(b_ctrl)
        self.dt = float(dt)
        self.fast_skill = fast_skill
        self.choice: Optional[_AutoChoice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: _AutoState) -> None:
        pass

    def another(self) -> "_AutoCameraController":
        return _AutoCameraController(
            self.kind,
            is_discrete=self.is_discrete,
            act_scale=self.act_scale,
            lqr_k=self.lqr_k,
            a_grav=self.a_grav,
            b_ctrl=self.b_ctrl,
            dt=self.dt,
            fast_skill=self.fast_skill,
        )

    def start(self, choice: _AutoChoice, state: _AutoState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def analytic_action(self, obs: np.ndarray, choice_kind: str):
        gain = (
            1.0
            if choice_kind == "stabilize"
            else (
                1.35 if choice_kind == "aggressive" else (0.70 if choice_kind == "gentle" else 0.45)
            )
        )
        if self.kind == "cart_pole":
            u_val = float(-(self.lqr_k @ obs.reshape(-1))[0]) * gain
            return 1 if u_val >= 0.0 else 0
        th, om = float(obs[0]), float(obs[1])
        a_g, b_c, dt = max(self.a_grav, 1e-3), max(abs(self.b_ctrl), 1e-3), self.dt
        sign_b = 1.0 if self.b_ctrl >= 0 else -1.0
        ratio = (
            a_g / b_c
        )  # exact gravity/control torque ratio from camera-distilled ODE (~5.0 for Pendulum)
        if abs(th) < 0.70:
            u = sign_b * (
                -ratio * np.sin(th) - (1.6 * ratio * gain) * th - (0.45 * ratio * gain) * om
            )
        else:
            g_eff = a_g / dt
            energy = 0.5 * om * om + g_eff * (np.cos(th) - 1.0)
            pump = -0.35 * gain * energy * (om if abs(om) > 0.15 else (1.0 if th >= 0 else -1.0))
            u = sign_b * float(np.clip(pump, -self.act_scale, self.act_scale))
        return np.array([float(np.clip(u, -self.act_scale, self.act_scale))], dtype=np.float32)

    def _skill_features(self, obs: np.ndarray, choice_kind: str) -> np.ndarray:
        oh = np.array(
            [1.0 if choice_kind == c[0] else 0.0 for c in _CAMERA_CHOICES], dtype=np.float32
        )
        if self.kind == "rotary_1link":
            th, om = float(obs[0]), float(obs[1])
            return np.concatenate(
                [np.array([np.cos(th), np.sin(th), om / 8.0], dtype=np.float32), oh]
            )
        return np.concatenate([obs.astype(np.float32), oh])

    def press(self, state: _AutoState):
        if self.choice is None or self.event is not None:
            return 0 if self.is_discrete else np.zeros(1, dtype=np.float32)
        self.frame += 1
        if self.fast_skill is not None:
            feat = self._skill_features(state.obs, self.choice.kind)
            raw = self.fast_skill.act(feat)
            act = int(raw) if self.is_discrete else np.asarray(raw, dtype=np.float32).reshape(1)
        else:
            act = self.analytic_action(state.obs, self.choice.kind)
        if self.frame >= self.choice.hold:
            self.event = "done"
        return act


class _AutoCameraSpace:
    new_ground = 8.0

    def __init__(self, obs_dim: int, obs_scale: np.ndarray):
        self.obs_dim = obs_dim
        self.obs_scale = np.maximum(obs_scale.astype(np.float32), 1e-2)
        self.spec = ChoiceSpec(
            groups=(
                TokenGroup(
                    name="body",
                    slots=0,
                    width=obs_dim,
                    heads=len(_CAMERA_CHOICES),
                    scale=(1.0,) * obs_dim,
                ),
            ),
            kinds=(Kind(name="ctrl", group=0, first=0, modifiers=len(_CAMERA_CHOICES)),),
        )

    def candidates(self, state: _AutoState) -> List[Candidate]:
        return [
            Candidate(choice=_AutoChoice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(_CAMERA_CHOICES)
        ]

    def tokens(self, state: _AutoState) -> Tuple[List[np.ndarray], dict]:
        vec = np.clip(state.obs.astype(np.float32) / self.obs_scale, -5.0, 5.0)
        return [vec], {}

    def place(self, state: _AutoState) -> Tuple[float, None]:
        return float(state.score + 0.5 * state.step_count), None

    def signature(self, candidate: Candidate, state: _AutoState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: _AutoState) -> bool:
        return True


class _AutoCameraBehaviour:
    def __init__(self):
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6421 + 17)

    def decide(self, state: _AutoState, last_event=None, last_choice=None) -> _AutoChoice:
        if self.rng.random() < 0.45:
            k, h = self.rng.choice(_CAMERA_CHOICES)
            return _AutoChoice(k, h)
        return _AutoChoice("stabilize", 10)


class _AutoCameraPracticeWorld:
    settled = True

    def __init__(
        self,
        kind: str,
        *,
        A: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        a_grav: float = 0.75,
        b_ctrl: float = 0.15,
        dt: float = 0.05,
        u_max: float = 2.0,
        seed: int = 0,
        max_steps: int = 200,
    ):
        self.kind = kind
        self.A = A
        self.B = B
        self.a_grav = a_grav
        self.b_ctrl = b_ctrl
        self.dt = dt
        self.u_max = u_max
        self.seed = seed
        self.budget = max_steps
        self.max_steps = max_steps
        self.state = _AutoState(obs=np.zeros(4 if kind == "cart_pole" else 2, dtype=np.float64))
        self.finished = False
        self.died = False
        self.upright_steps = 0

    def reset(self) -> None:
        rng = np.random.default_rng(self.seed * 8191 + 29)
        if self.kind == "cart_pole":
            obs = rng.uniform([-0.15, -0.2, -0.10, -0.2], [0.15, 0.2, 0.10, 0.2]).astype(np.float64)
        else:
            obs = np.array(
                [float(rng.uniform(-np.pi, np.pi)), float(rng.uniform(-1.5, 1.5))], dtype=np.float64
            )
        self.state = _AutoState(obs=obs, score=0.0, step_count=0)
        self.finished = False
        self.died = False
        self.upright_steps = 0

    def step(self, action) -> Step:
        if self.kind == "cart_pole":
            u = 1.0 if int(action) == 1 else -1.0
            nobs = self.A @ self.state.obs + (self.B[:, 0] * u)
            self.state.obs = nobs
            self.state.score += 1.0
            self.state.step_count += 1
            if abs(nobs[0]) > 2.2 or abs(nobs[2]) > 0.21:
                self.died = True
                return Step(over=True, died=True, finished=False)
            if self.state.step_count >= self.max_steps:
                self.finished = True
                return Step(over=True, died=False, finished=True)
            return Step()
        u = float(
            np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -self.u_max, self.u_max)
        )
        th, om = float(self.state.obs[0]), float(self.state.obs[1])
        om = float(np.clip(om + self.a_grav * np.sin(th) + self.b_ctrl * u, -8.0, 8.0))
        th = float(np.arctan2(np.sin(th + self.dt * om), np.cos(th + self.dt * om)))
        self.state.obs = np.array([th, om], dtype=np.float64)
        self.state.score += -(th * th + 0.1 * om * om + 0.001 * u * u)
        self.state.step_count += 1
        if abs(th) < 0.25 and abs(om) < 1.0:
            self.upright_steps += 1
        else:
            self.upright_steps = 0
        if self.upright_steps >= 35:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.max_steps:
            self.died = True
            return Step(over=True, died=True, finished=False)
        return Step()

    def snapshot(self):
        return (self.state.copy(), self.finished, self.died, self.upright_steps)

    def restore(self, saved) -> None:
        st, fin, died, up = saved
        self.state = st.copy()
        self.finished = fin
        self.died = died
        self.upright_steps = up

    @property
    def progress(self) -> float:
        if self.kind == "cart_pole":
            return float(self.state.score)
        return float(
            np.cos(self.state.obs[0]) * 35.0
            + self.upright_steps * 2.5
            + (120.0 if self.finished else 0.0)
        )

    furthest = progress

    @property
    def score(self) -> float:
        return float(self.state.score)

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class _AutoCameraRealWorld:
    """Real Gymnasium environment evaluated STRICTLY via ``env.render()``
    (never exposes ``obs`` to the agent or state source!)."""

    settled = True
    _next_seed = 0

    def __init__(self, env_id: str, kind: str, max_steps: int = 500):
        import gymnasium as gym

        self.env = gym.make(env_id, render_mode="rgb_array")
        self.kind = kind
        self.max_steps = max_steps
        self.steps = 0
        self.total_reward = 0.0
        self.upright_steps = 0
        self._last_obs_eval_only = None
        self._seed = _AutoCameraRealWorld._next_seed
        _AutoCameraRealWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 43 + 7)
        self._last_obs_eval_only = obs
        self.steps = 0
        self.total_reward = 0.0
        self.upright_steps = 0

    def render_rgb(self) -> np.ndarray:
        return np.asarray(self.env.render(), dtype=np.uint8)

    def step(self, action) -> Step:
        obs, reward, term, trunc, _ = self.env.step(action)
        self._last_obs_eval_only = obs
        self.steps += 1
        self.total_reward += float(reward)
        if self.kind == "rotary_1link":
            th = float(np.arctan2(obs[1], obs[0]))
            om = float(obs[2])
            self.upright_steps = (
                (self.upright_steps + 1) if (abs(th) < 0.25 and abs(om) < 1.0) else 0
            )
            if self.upright_steps >= 35:
                return Step(over=True, died=False, finished=True)
            if term or trunc or self.steps >= self.max_steps:
                return Step(over=True, died=True, finished=False)
            return Step()
        if term:
            return Step(over=True, died=True, finished=False)
        if trunc or self.steps >= self.max_steps:
            return Step(over=True, died=False, finished=True)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class _AutoCameraRealSource:
    """100% camera-only state source for ``AutoCameraDomain`` (zero reads of
    simulator ``obs`` vectors; computes finite-difference velocities from RGB)."""

    def __init__(self, spec: VisualKinematicsSpec, dt: float = 0.02):
        self.spec = spec
        self.dt = float(dt)
        self._prev_x: Optional[float] = None
        self._prev_th: Optional[float] = None
        self._dx: float = 0.0
        self._dth: float = 0.0

    def reset(self) -> None:
        self._prev_x = None
        self._prev_th = None
        self._dx = 0.0
        self._dth = 0.0

    def read(self, world: _AutoCameraRealWorld) -> _AutoState:
        kin = extract_visual_kinematics(world.render_rgb(), self.spec)
        if self.spec.kind == "cart_pole":
            x = kin["x"] if kin["valid"] > 0.5 else (self._prev_x or 0.0)
            th = kin["theta"] if kin["valid"] > 0.5 else (self._prev_th or 0.0)
            if self._prev_x is not None:
                dx_raw = float(np.clip((x - self._prev_x) / self.dt, -6.0, 6.0))
                dth_raw = float(np.clip((th - self._prev_th) / self.dt, -8.0, 8.0))
                self._dx = 0.55 * self._dx + 0.45 * dx_raw
                self._dth = 0.55 * self._dth + 0.45 * dth_raw
            else:
                self._dx, self._dth = 0.0, 0.0
            self._prev_x, self._prev_th = x, th
            obs = np.array([x, self._dx, th, self._dth], dtype=np.float64)
        else:
            th = kin["theta"] if kin["valid"] > 0.5 else (self._prev_th or 0.0)
            if self._prev_th is not None:
                dth = float(np.arctan2(np.sin(th - self._prev_th), np.cos(th - self._prev_th)))
                self._dth = float(np.clip(dth / self.dt, -8.0, 8.0))
            else:
                self._dth = 0.0
            self._prev_th = th
            obs = np.array([th, self._dth], dtype=np.float64)
        return _AutoState(obs=obs, score=world.total_reward, step_count=world.steps)

    def acted(self, action) -> None:
        pass


class AutoCameraDomain:
    """Zero-code camera-only continuous-physics Domain: distills kinematics,
    ODE physics, fast skill, and Stage 2 OutcomeNetwork strictly from rendered
    RGB frames (zero domain files, zero CNNs, zero ``obs`` vector reads)."""

    modes = ("run",)
    wait_between_runs = False
    ends = ("done", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 1.0
    practices = ("level",)
    sources = ("pixels",)
    parts = {}
    network_parts = ()

    def __init__(
        self,
        env_id: str,
        spec: VisualKinematicsSpec,
        *,
        is_discrete: bool,
        dt: float,
        u_max: float,
        A: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        lqr_k: Optional[np.ndarray] = None,
        a_grav: float = 0.75,
        b_ctrl: float = 0.15,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        max_steps: int = 500,
    ):
        self.name = f"auto_cam_{_slug(env_id)}"
        self.env_id = env_id
        self.spec = spec
        self.kind = spec.kind
        self.is_discrete = is_discrete
        self.dt = dt
        self.u_max = u_max
        self.A = A
        self.B = B
        self.lqr_k = lqr_k
        self.a_grav = a_grav
        self.b_ctrl = b_ctrl
        self.fast_skill = fast_skill
        self.max_steps = max_steps
        self.idle = 0 if is_discrete else np.zeros(1, dtype=np.float32)
        self.chosen = {}
        obs_dim = 4 if self.kind == "cart_pole" else 2
        scale = np.array([2.4, 3.0, 0.25, 3.0] if obs_dim == 4 else [np.pi, 8.0], dtype=np.float32)
        self.space = _AutoCameraSpace(obs_dim, scale)

    def controller(self) -> _AutoCameraController:
        return _AutoCameraController(
            self.kind,
            is_discrete=self.is_discrete,
            act_scale=self.u_max,
            lqr_k=self.lqr_k,
            a_grav=self.a_grav,
            b_ctrl=self.b_ctrl,
            dt=self.dt,
            fast_skill=self.fast_skill,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> _AutoCameraBehaviour:
        return _AutoCameraBehaviour()

    def practice(self, seed: int, kind: str = "level") -> _AutoCameraPracticeWorld:
        return _AutoCameraPracticeWorld(
            self.kind,
            A=self.A,
            B=self.B,
            a_grav=self.a_grav,
            b_ctrl=self.b_ctrl,
            dt=self.dt,
            u_max=self.u_max,
            seed=seed,
            max_steps=min(self.max_steps, 200),
        )

    def truth_source(self) -> _AutoTruthSource:
        return _AutoTruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Standard", start_state=None) -> _AutoCameraRealWorld:
        return _AutoCameraRealWorld(self.env_id, self.kind, max_steps=self.max_steps)

    def source(
        self, kind: str = "pixels", level: str = "Standard", vision: str = None
    ) -> _AutoCameraRealSource:
        return _AutoCameraRealSource(self.spec, dt=self.dt)


def _onboard_camera_env(
    env_id: str,
    *,
    steps: int = 360,
    seed: int = 0,
    out_path: Path | None = None,
    train_stage2: bool = False,
    train_steps: int = 1200,
    real_runs: int = 5,
) -> dict:
    """Zero-code camera-only Stage 1 (+ Stage 2) onboarding for continuous-physics
    environments strictly via rendered RGB camera frames (zero ``obs`` reads!)."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    env = gym.make(env_id, render_mode="rgb_array")
    act_space = env.action_space
    is_discrete = not hasattr(act_space, "low")
    u_max = 1.0 if is_discrete else float(np.max(np.abs(act_space.high)))

    episodes_frames: List[List[np.ndarray]] = []
    episodes_acts: List[List[float]] = []
    total = 0
    ep_i = 0
    while total < steps:
        env.reset(seed=int(seed + ep_i * 17))
        ep_i += 1
        ef, ea = [], []
        for _ in range(60):
            ef.append(np.asarray(env.render(), dtype=np.uint8))
            if is_discrete:
                a_env = int(rng.integers(0, act_space.n))
                u_val = 1.0 if a_env == 1 else -1.0
            else:
                u_val = float(rng.uniform(-u_max, u_max))
                a_env = np.array([u_val], dtype=np.float32)
            ea.append(u_val)
            _, _, term, trunc, _ = env.step(a_env)
            total += 1
            if term or trunc or total >= steps:
                ef.append(np.asarray(env.render(), dtype=np.uint8))
                break
        if len(ef) >= 4:
            episodes_frames.append(ef)
            episodes_acts.append(ea)
    env.close()

    cal_frames = [f for ef in episodes_frames for f in ef[::2]][:80]
    spec = discover_visual_kinematics(cal_frames, kind="auto")
    dt = 0.02 if spec.kind == "cart_pole" else 0.05

    if spec.kind == "cart_pole":
        # Regress 2nd-order accelerations [ddx, ddth] directly on [th, u] (immune to finite-diff EIV bias!)
        Phi_acc, Y_acc = [], []
        for ef, ea in zip(episodes_frames, episodes_acts):
            kins = [extract_visual_kinematics(f, spec) for f in ef]
            for t in range(0, min(len(ea), len(ef) - 2)):
                if (
                    kins[t]["valid"] < 0.5
                    or kins[t + 1]["valid"] < 0.5
                    or kins[t + 2]["valid"] < 0.5
                ):
                    continue
                x0, x1, x2 = kins[t]["x"], kins[t + 1]["x"], kins[t + 2]["x"]
                th0, th1, th2 = kins[t]["theta"], kins[t + 1]["theta"], kins[t + 2]["theta"]
                ddx = (x2 - 2.0 * x1 + x0) / (dt * dt)
                ddth = (th2 - 2.0 * th1 + th0) / (dt * dt)
                Phi_acc.append([th0, ea[t]])
                Y_acc.append([ddx, ddth])
        Phi_a = np.asarray(Phi_acc, dtype=np.float64)
        Y_a = np.asarray(Y_acc, dtype=np.float64)
        W_a = np.linalg.solve(Phi_a.T @ Phi_a + 1e-3 * np.eye(2), Phi_a.T @ Y_a)
        err1 = float(np.mean(np.abs(Phi_a @ W_a - Y_a)))
        # Assemble exact discrete-time 4D state-space (A, B) from camera-identified accelerations!
        A = np.array(
            [
                [1.0, dt, 0.0, 0.0],
                [0.0, 1.0, dt * W_a[0, 0], 0.0],
                [0.0, 0.0, 1.0, dt],
                [0.0, 0.0, dt * W_a[0, 1], 1.0],
            ],
            dtype=np.float64,
        )
        B = np.array([[0.0], [dt * W_a[1, 0]], [0.0], [dt * W_a[1, 1]]], dtype=np.float64)
        Q = np.diag([1.0, 0.5, 16.0, 2.5])
        R = np.array([[0.15]])
        K = _solve_dlqr(A, B, Q, R)

        pw = _AutoCameraPracticeWorld("cart_pole", A=A, B=B, dt=dt, max_steps=200)
        pw.reset()
        tb = time.perf_counter()
        for i in range(10_000):
            st = pw.step(i % 2)
            if st.over:
                pw.reset()
        fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
        report: dict = {
            "env_id": env_id,
            "modality": "camera_rgb_ode",
            "visual_kind": spec.kind,
            "distiller": "discover_visual_kinematics+linear_ode",
            "err1_mae": round(err1, 5),
            "lqr_gain": [round(float(v), 4) for v in K.reshape(-1)],
            "compiled_fps": round(fps, 1),
            "distill_s": round(time.perf_counter() - t0, 2),
        }
        if train_stage2:
            ctrl_ref = _AutoCameraController(
                "cart_pole", is_discrete=True, act_scale=1.0, lqr_k=K, dt=dt
            )
            Xf, Yf = [], []
            for s_i in range(10_000):
                o_s = rng.uniform([-1.6, -2.0, -0.22, -2.5], [1.6, 2.0, 0.22, 2.5])
                ck = _CAMERA_CHOICES[s_i % len(_CAMERA_CHOICES)][0]
                oh = np.array(
                    [1.0 if ck == c[0] else 0.0 for c in _CAMERA_CHOICES], dtype=np.float32
                )
                Xf.append(np.concatenate([o_s.astype(np.float32), oh]))
                Yf.append(int(ctrl_ref.analytic_action(o_s, ck)))
            pol = distill_fast_skill(
                np.asarray(Xf),
                np.asarray(Yf, dtype=np.int64),
                mode="discrete",
                hidden=32,
                steps=900,
                seed=seed,
            )
            acc = float(np.mean([int(pol.act(x)) == y for x, y in zip(Xf[:1000], Yf[:1000])]))
            report["fast_skill"] = {"samples": len(Xf), "accuracy": round(acc, 4)}
            auto_dom = AutoCameraDomain(
                env_id=env_id,
                spec=spec,
                is_discrete=True,
                dt=dt,
                u_max=1.0,
                A=A,
                B=B,
                lqr_k=K,
                fast_skill=pol,
                max_steps=500,
            )
            work_dir = (
                (out_path.parent / f"auto_cam_{_slug(env_id)}")
                if out_path
                else Path(f"artifacts/onboard/auto_cam_{_slug(env_id)}")
            )
            report["stage2_zero_code"] = _train_and_eval_auto_domain(
                auto_dom,
                work_dir,
                train_levels=40,
                fresh_levels=10,
                train_steps=train_steps,
                real_runs=real_runs,
            )
    else:
        X_rows, U_rows, dW_rows = [], [], []
        for ef, ea in zip(episodes_frames, episodes_acts):
            ths = [extract_visual_kinematics(f, spec)["theta"] for f in ef]
            for t in range(1, min(len(ea), len(ef) - 1)):
                om_t = float(
                    np.arctan2(np.sin(ths[t] - ths[t - 1]), np.cos(ths[t] - ths[t - 1])) / dt
                )
                om_n = float(
                    np.arctan2(np.sin(ths[t + 1] - ths[t]), np.cos(ths[t + 1] - ths[t])) / dt
                )
                if abs(om_t) < 7.4 and abs(om_n) < 7.4:
                    X_rows.append([ths[t], om_t])
                    U_rows.append([ea[t]])
                    dW_rows.append([om_n - om_t])
        X_arr = np.asarray(X_rows, dtype=np.float64)
        U_arr = np.asarray(U_rows, dtype=np.float64)
        dW_arr = np.asarray(dW_rows, dtype=np.float64)
        ode = distill_sparse_ode(
            X_arr, U_arr, dW_arr, trig_dims=(0,), search_freq=False, threshold=1e-2
        )
        a_grav, b_ctrl = 0.0, 0.0
        for term, row in zip(ode.terms, ode.coef):
            if term == "sin(1*x0)":
                a_grav = float(row[0])
            elif term == "u0":
                b_ctrl = float(row[0])
        preds = np.stack([ode.predict_delta(X_arr[i], U_arr[i]) for i in range(len(X_arr))], axis=0)
        err1 = float(np.mean(np.abs(preds - dW_arr)))

        pw = _AutoCameraPracticeWorld(
            "rotary_1link", a_grav=a_grav, b_ctrl=b_ctrl, dt=dt, u_max=u_max, max_steps=200
        )
        pw.reset()
        tb = time.perf_counter()
        for i in range(10_000):
            st = pw.step([1.0 if i % 2 == 0 else -1.0])
            if st.over:
                pw.reset()
        fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
        report = {
            "env_id": env_id,
            "modality": "camera_rgb_ode",
            "visual_kind": spec.kind,
            "distiller": "discover_visual_kinematics+distill_sparse_ode",
            "equations": ode.active_equations(),
            "err1_mae": round(err1, 5),
            "compiled_fps": round(fps, 1),
            "distill_s": round(time.perf_counter() - t0, 2),
        }
        if train_stage2:
            ctrl_ref = _AutoCameraController(
                "rotary_1link",
                is_discrete=False,
                act_scale=u_max,
                a_grav=a_grav,
                b_ctrl=b_ctrl,
                dt=dt,
            )
            Xf, Yf = [], []
            for s_i in range(16_000):
                o_s = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-6.0, 6.0)])
                ck = _CAMERA_CHOICES[s_i % len(_CAMERA_CHOICES)][0]
                Xf.append(ctrl_ref._skill_features(o_s, ck))
                Yf.append(ctrl_ref.analytic_action(o_s, ck))
            pol = distill_fast_skill(
                np.asarray(Xf),
                np.asarray(Yf, dtype=np.float32),
                mode="continuous",
                out_scale=u_max,
                hidden=48,
                steps=1600,
                seed=seed,
            )
            mae = float(
                np.mean(
                    [abs(float(pol.act(x)[0]) - float(y[0])) for x, y in zip(Xf[:1000], Yf[:1000])]
                )
            )
            report["fast_skill"] = {"samples": len(Xf), "mae": round(mae, 4)}
            auto_dom = AutoCameraDomain(
                env_id=env_id,
                spec=spec,
                is_discrete=False,
                dt=dt,
                u_max=u_max,
                a_grav=a_grav,
                b_ctrl=b_ctrl,
                fast_skill=pol,
                max_steps=200,
            )
            work_dir = (
                (out_path.parent / f"auto_cam_{_slug(env_id)}")
                if out_path
                else Path(f"artifacts/onboard/auto_cam_{_slug(env_id)}")
            )
            report["stage2_zero_code"] = _train_and_eval_auto_domain(
                auto_dom,
                work_dir,
                train_levels=40,
                fresh_levels=10,
                train_steps=train_steps,
                real_runs=real_runs,
            )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def _action_axes_from_meanings(meanings: List[str]) -> Dict[str, List[int]]:
    axes: Dict[str, List[int]] = {"up": [], "down": [], "left": [], "right": [], "fire": []}
    for i, m in enumerate(meanings):
        u = m.upper()
        if "UP" in u:
            axes["up"].append(i)
        if "DOWN" in u:
            axes["down"].append(i)
        if "LEFT" in u:
            axes["left"].append(i)
        if "RIGHT" in u:
            axes["right"].append(i)
        if "FIRE" in u:
            axes["fire"].append(i)
    return {k: v for k, v in axes.items() if v}


def onboard_env(
    env_id: str,
    *,
    steps: int = 400,
    seed: int = 0,
    out_path: Path | None = None,
    camera: bool = False,
    distill_skill: bool = False,
    train_stage2: bool = False,
    skill_rounds: int = 16,
    train_steps: int = 1800,
    real_runs: int = 5,
) -> dict:
    """Automatically inspect ``env_id``, run the appropriate Stage 1 distiller,
    benchmark compiled pure-NumPy speed, and return a structured report."""
    if camera:
        return _onboard_camera_env(
            env_id,
            steps=steps,
            seed=seed,
            out_path=out_path,
            train_stage2=train_stage2,
            train_steps=train_steps,
            real_runs=real_runs,
        )
    import gymnasium as gym

    if env_id.startswith("ALE/"):
        import ale_py

        gym.register_envs(ale_py)
        env = gym.make(env_id, obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    else:
        env = gym.make(env_id)

    obs_space = env.observation_space
    act_space = env.action_space
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Branch 1: Raw RGB Visual Environment (Atari / pixel environments).
    if len(obs_space.shape) == 3 and obs_space.shape[2] == 3:
        meanings = (
            list(env.unwrapped.get_action_meanings())
            if hasattr(env.unwrapped, "get_action_meanings")
            else []
        )
        axes = _action_axes_from_meanings(meanings)
        obs, info = env.reset(seed=seed)
        screens, actions, rewards, deaths = [obs], [], [], []
        prev_lives = int(info.get("lives", 0)) if isinstance(info, dict) else 0
        valid_acts = sorted({a for vals in axes.values() for a in vals}) or list(range(act_space.n))
        a = valid_acts[0]
        for t in range(steps):
            if t % 4 == 0:
                a = int(rng.choice(valid_acts))
            obs, r, term, trunc, info = env.step(a)
            cur_lives = int(info.get("lives", prev_lives)) if isinstance(info, dict) else prev_lives
            screens.append(obs)
            actions.append(a)
            rewards.append(float(r))
            deaths.append(bool(term or (cur_lives < prev_lives)))
            prev_lives = cur_lives
            if term or trunc:
                obs, info = env.reset(seed=seed + t + 1)
                prev_lives = int(info.get("lives", 0)) if isinstance(info, dict) else 0
        env.close()

        # Auto-select visual distiller: scrolling corridor vs multi-lane interactions vs combat/unified pixel world.
        arr_sample = np.stack(screens[:: max(1, len(screens) // 40)], axis=0)
        bg_med = np.median(arr_sample, axis=0).astype(np.float32)
        bg_var = float(
            np.abs(arr_sample[1:].astype(np.int16) - arr_sample[:-1].astype(np.int16)).mean()
        )
        has_fire = "fire" in axes
        has_x = "left" in axes and "right" in axes
        has_y = "up" in axes and "down" in axes
        margin_rgb = 0.5 * (
            bg_med[30:-30, :12].mean(axis=(0, 1)) + bg_med[30:-30, -12:].mean(axis=(0, 1))
        )
        center_rgb = bg_med[30:-30, 68:92].mean(axis=(0, 1))
        has_margins = (
            float(margin_rgb.mean()) > 55.0 and float(np.abs(margin_rgb - center_rgb).mean()) > 25.0
        )
        amap = _pixel_action_map(meanings)
        pixel_kind: Optional[str] = None
        pixel_eng = None

        if has_fire and has_x and bg_var > 4.0 and has_margins:
            spec = discover_scrolling_world(
                screens,
                actions,
                rewards,
                right_actions=axes.get("right", (3,)),
                left_actions=axes.get("left", (4,)),
            )
            eng = CompiledScrollingWorld(spec)
            st = eng.random_situation(0, "level")
            tb = time.perf_counter()
            for i in range(10_000):
                died, _ = eng.step(st, (1, 11, 12, 3, 4)[i % 5])
                if died:
                    st = eng.random_situation(i + 1, "level")
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            pixel_kind, pixel_eng = "scrolling", eng
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_scrolling_world",
                "distill_s": round(time.perf_counter() - t0, 2),
                "compiled_fps": round(fps, 1),
                "spec": spec.to_dict(),
            }
        elif has_x and has_y and sum(r > 0 for r in rewards) >= 2:
            spec = discover_pixel_interactions(
                screens,
                actions,
                rewards,
                deaths,
                up_actions=axes.get("up", (1,)),
                right_actions=axes.get("right", (2,)),
                left_actions=axes.get("left", (3,)),
                down_actions=axes.get("down", (4,)),
            )
            eng = CompiledInteractionWorld(spec)
            st = eng.random_situation(0, "level")
            tb = time.perf_counter()
            for i in range(10_000):
                died, _ = eng.step(st, i % 5)
                if died:
                    st = eng.random_situation(i + 1, "level")
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            pixel_kind, pixel_eng = "interaction", eng
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_pixel_interactions",
                "distill_s": round(time.perf_counter() - t0, 2),
                "compiled_fps": round(fps, 1),
                "spec": spec.to_dict(),
            }
        else:
            pw = discover_pixel_world(screens, actions, action_axes=axes)
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_pixel_world",
                "topology": pw.topology,
                "agent_dof": pw.agent_dof,
                "distill_s": round(time.perf_counter() - t0, 2),
            }
            if pw.topology == "combat_formation":
                pos_rews = [r for r in rewards if r > 0]
                rew_val = float(np.median(pos_rews)) if pos_rews else 20.0
                eng = CompiledCombatWorld(
                    pw.layout,
                    left_actions=axes.get("left", (3, 5)),
                    right_actions=axes.get("right", (2, 4)),
                    fire_actions=axes.get("fire", (1, 4, 5)),
                    reward_value=rew_val,
                )
                st = eng.random_situation(0, "level")
                tb = time.perf_counter()
                a_cycle = (
                    amap["fire"],
                    amap["leftfire"],
                    amap["rightfire"],
                    amap["left"],
                    amap["right"],
                )
                for i in range(10_000):
                    died, _ = eng.step(st, a_cycle[i % len(a_cycle)])
                    if died:
                        st = eng.random_situation(i + 1, "level")
                fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
                report["compiled_fps"] = round(fps, 1)
                pixel_kind, pixel_eng = "combat", eng

        if train_stage2 and pixel_kind is not None and pixel_eng is not None:
            pol, act_tbl, fstats = _distill_auto_pixel_fast_skill(
                pixel_kind, pixel_eng, amap, seed=seed
            )
            report["fast_skill"] = fstats
            work_dir = (
                (out_path.parent / f"auto_{_slug(env_id)}")
                if out_path
                else Path(f"artifacts/onboard/auto_{_slug(env_id)}")
            )
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                pol.save(out_path.with_suffix(".fast_skill.json"))
            auto_dom = AutoPixelDomain(
                env_id=env_id,
                kind=pixel_kind,
                engine=pixel_eng,
                amap=amap,
                fast_skill=pol,
                action_table=act_tbl,
                max_steps=600,
            )
            report["stage2_zero_code"] = _train_and_eval_auto_domain(
                auto_dom,
                work_dir,
                train_steps=train_steps,
                real_runs=real_runs,
            )
    else:
        # Branch 2 & 3: Vector Physics / MuJoCo Robotics.
        obs_dim = int(np.prod(obs_space.shape))
        eff_obs_dim = min(
            obs_dim, 27
        )  # slice high-D contact vectors (e.g., Ant-v5) to core kinematics
        is_cont = hasattr(act_space, "low")
        act_dim = int(np.prod(act_space.shape)) if is_cont else 1
        obs, _ = env.reset(seed=seed)
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
        init_obs_list = [obs.copy()]
        X_obs, U_act, dY, R_rew, modes = [], [], [], [], []
        for t in range(steps):
            if is_cont:
                u = rng.uniform(act_space.low, act_space.high).astype(np.float32)
                u_vec = u.reshape(-1).astype(np.float64)
            else:
                u = int(rng.integers(0, act_space.n))
                u_vec = np.array([float(u)], dtype=np.float64)
            nobs, r, term, trunc, _ = env.step(u)
            nobs = np.asarray(nobs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
            X_obs.append(obs)
            U_act.append(u_vec)
            dY.append(nobs - obs)
            R_rew.append(float(r))
            modes.append(1 if float(obs[0]) >= 0.0 else 0)
            obs = nobs
            if term or trunc:
                obs, _ = env.reset(seed=seed + t + 1)
                obs = np.asarray(obs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
                init_obs_list.append(obs.copy())
        env.close()

        X_arr = np.asarray(X_obs, dtype=np.float64)
        U_arr = np.asarray(U_act, dtype=np.float64)
        dY_arr = np.asarray(dY, dtype=np.float64)
        R_arr = np.asarray(R_rew, dtype=np.float64)
        if eff_obs_dim <= 6 and not train_stage2:
            ode = distill_sparse_ode(
                X_arr, U_arr, dY_arr, trig_dims=(0,), search_freq=True, threshold=1e-4
            )
            preds = np.stack(
                [ode.predict_delta(X_arr[i], U_arr[i]) for i in range(len(X_arr))], axis=0
            )
            err1 = float(np.mean(np.abs(preds - dY_arr)))
            tb = time.perf_counter()
            x0, u0 = X_arr[0].copy(), U_arr[0].copy()
            for _ in range(10_000):
                ode.predict_delta(x0, u0)
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "vector_ode",
                "obs_dim": eff_obs_dim,
                "act_dim": act_dim,
                "distiller": "distill_sparse_ode",
                "err1_mae": err1,
                "compiled_fps": round(fps, 1),
                "distill_s": round(time.perf_counter() - t0, 2),
                "spec": ode.to_dict(),
            }
        else:
            Phi = np.concatenate([X_arr, U_arr, np.ones((len(X_arr), 1), dtype=np.float64)], axis=1)
            hybrid = distill_hybrid_ode(
                Phi, dY_arr, np.asarray(modes, dtype=np.int64), reg=1e-2, threshold=1e-4
            )
            preds = np.stack(
                [hybrid.predict_delta(Phi[i], int(modes[i])) for i in range(len(Phi))], axis=0
            )
            err1 = float(np.mean(np.abs(preds - dY_arr)))
            tb = time.perf_counter()
            p0 = Phi[0].copy()
            for _ in range(10_000):
                hybrid.predict_delta(p0, int(modes[0]))
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "high_dof_robotics",
                "obs_dim": eff_obs_dim,
                "act_dim": act_dim,
                "distiller": "distill_hybrid_ode",
                "modes": sorted(int(k) for k in hybrid._W),
                "err1_mae": err1,
                "compiled_fps": round(fps, 1),
                "distill_s": round(time.perf_counter() - t0, 2),
            }
            if (distill_skill or train_stage2) and is_cont:
                from .skill_distill import distill_mbpo_skill

                act_scale = float(np.max(np.abs(act_space.high)))

                class _SliceEnv:
                    def __init__(self):
                        self.env = gym.make(env_id)

                    def reset(self, seed=None):
                        o, inf = self.env.reset(seed=seed)
                        return np.asarray(o, dtype=np.float32).reshape(-1)[:eff_obs_dim], inf

                    def step(self, a):
                        o, r, tm, tr, inf = self.env.step(a)
                        return (
                            np.asarray(o, dtype=np.float32).reshape(-1)[:eff_obs_dim],
                            r,
                            tm,
                            tr,
                            inf,
                        )

                    def close(self):
                        self.env.close()

                pol, sstats = distill_mbpo_skill(
                    _SliceEnv,
                    obs_dim=eff_obs_dim,
                    act_dim=act_dim,
                    act_scale=act_scale,
                    init_steps=2000,
                    rounds=skill_rounds,
                    steps_per_round=600,
                    episode_len=200,
                    max_horizon=5,
                    sac_updates=450,
                    seed=seed,
                )
                report["skill_distill"] = sstats
                if out_path is not None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    pol.save(out_path.with_suffix(".skill.json"))

                if train_stage2:
                    # Ridge-fit linear reward surrogate + generous empirical bounds for AutoContinuousDomain.
                    reg_I = 1e-2 * np.eye(Phi.shape[1])
                    rew_w = np.linalg.solve(Phi.T @ Phi + reg_I, Phi.T @ R_arr)
                    obs_init = np.mean(np.asarray(init_obs_list), axis=0)
                    obs_mean = np.mean(X_arr, axis=0)
                    obs_std = np.std(X_arr, axis=0)
                    obs_low = np.min(X_arr, axis=0) - 3.0 * np.maximum(obs_std, 0.5)
                    obs_high = np.max(X_arr, axis=0) + 3.0 * np.maximum(obs_std, 0.5)
                    auto_dom = AutoContinuousDomain(
                        env_id=env_id,
                        hybrid=hybrid,
                        skill=pol,
                        obs_init=obs_init,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        obs_low=obs_low,
                        obs_high=obs_high,
                        rew_w=rew_w,
                        act_dim=act_dim,
                        act_scale=act_scale,
                        max_steps=200,
                    )
                    work_dir = (
                        (out_path.parent / f"auto_{_slug(env_id)}")
                        if out_path
                        else Path(f"artifacts/onboard/auto_{_slug(env_id)}")
                    )
                    report["stage2_zero_code"] = _train_and_eval_auto_domain(
                        auto_dom,
                        work_dir,
                        train_steps=train_steps,
                        real_runs=real_runs,
                    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Turnkey Stage 1 (+ zero-code Stage 2) auto-onboarding CLI"
    )
    parser.add_argument("--env", required=True, help="Gymnasium / MuJoCo / ALE environment ID")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Distill & deploy strictly from rendered RGB camera frames (zero obs reads)",
    )
    parser.add_argument("--distill-skill", action="store_true")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run zero-code Stage 2 OutcomeNetwork + zero-shot real eval",
    )
    parser.add_argument("--skill-rounds", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=1800)
    parser.add_argument("--real-runs", type=int, default=5)
    args = parser.parse_args(argv)

    out = args.out or Path(f"artifacts/onboard/{_slug(args.env)}.json")
    rep = onboard_env(
        args.env,
        steps=args.steps,
        seed=args.seed,
        out_path=out,
        camera=args.camera,
        distill_skill=args.distill_skill,
        train_stage2=args.train,
        skill_rounds=args.skill_rounds,
        train_steps=args.train_steps,
        real_runs=args.real_runs,
    )
    summary = {k: v for k, v in rep.items() if k != "spec"}
    print(f"Onboarded {args.env} -> {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
