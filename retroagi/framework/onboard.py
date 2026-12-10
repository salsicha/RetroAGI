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
from .fast_skill import CompiledSkillPolicy
from .interfaces import Candidate, Step
from .outcome_network import ChoiceSpec, Kind, OutcomeConfig, TokenGroup
from .world_distill import (
    CompiledInteractionWorld,
    CompiledScrollingWorld,
    HybridODEModel,
    discover_pixel_interactions,
    discover_pixel_world,
    discover_scrolling_world,
    distill_hybrid_ode,
    distill_sparse_ode,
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
        u_base = np.asarray(self.skill.act(state.obs.astype(np.float32)), dtype=np.float64).reshape(self.act_dim)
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
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(self.act_dim), -self.act_scale, self.act_scale)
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
        out_of_bounds = bool(np.any(nobs < self.obs_low) or np.any(nobs > self.obs_high) or not np.all(np.isfinite(nobs)))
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

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None) -> _AutoRealSource:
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
    src = dom.source("memory")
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


def _slug(env_id: str) -> str:
    return env_id.lower().replace("/", "_").replace("-", "_")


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
    distill_skill: bool = False,
    train_stage2: bool = False,
    skill_rounds: int = 16,
    train_steps: int = 1800,
    real_runs: int = 5,
) -> dict:
    """Automatically inspect ``env_id``, run the appropriate Stage 1 distiller,
    benchmark compiled pure-NumPy speed, and return a structured report."""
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
        meanings = list(env.unwrapped.get_action_meanings()) if hasattr(env.unwrapped, "get_action_meanings") else []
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

        # Auto-select visual distiller: scrolling shooter vs multi-lane interactions vs unified pixel world.
        arr_sample = np.stack(screens[:: max(1, len(screens) // 40)], axis=0)
        bg_var = float(np.abs(arr_sample[1:].astype(np.int16) - arr_sample[:-1].astype(np.int16)).mean())
        has_fire = "fire" in axes
        has_x = "left" in axes and "right" in axes
        has_y = "up" in axes and "down" in axes

        if has_fire and has_x and bg_var > 4.0:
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
    else:
        # Branch 2 & 3: Vector Physics / MuJoCo Robotics.
        obs_dim = int(np.prod(obs_space.shape))
        eff_obs_dim = min(obs_dim, 27)  # slice high-D contact vectors (e.g., Ant-v5) to core kinematics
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
            ode = distill_sparse_ode(X_arr, U_arr, dY_arr, trig_dims=(0,), search_freq=True, threshold=1e-4)
            preds = np.stack([ode.predict_delta(X_arr[i], U_arr[i]) for i in range(len(X_arr))], axis=0)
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
            hybrid = distill_hybrid_ode(Phi, dY_arr, np.asarray(modes, dtype=np.int64), reg=1e-2, threshold=1e-4)
            preds = np.stack([hybrid.predict_delta(Phi[i], int(modes[i])) for i in range(len(Phi))], axis=0)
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
                        return np.asarray(o, dtype=np.float32).reshape(-1)[:eff_obs_dim], r, tm, tr, inf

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
                    work_dir = (out_path.parent / f"auto_{_slug(env_id)}") if out_path else Path(f"artifacts/onboard/auto_{_slug(env_id)}")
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
    parser = argparse.ArgumentParser(description="Turnkey Stage 1 (+ zero-code Stage 2) auto-onboarding CLI")
    parser.add_argument("--env", required=True, help="Gymnasium / MuJoCo / ALE environment ID")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--distill-skill", action="store_true")
    parser.add_argument("--train", action="store_true", help="Run zero-code Stage 2 OutcomeNetwork + zero-shot real eval")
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
