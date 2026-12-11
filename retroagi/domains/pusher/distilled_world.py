"""Distilled Block Pusher: a fast pure-NumPy 7-DOF 3D non-prehensile tabletop
manipulation world (23-D arm + movable object + 3D goal kinematics, 7 continuous
joint torques, arm-object contact regime switching, and 7-channel passive RLS
online identification — zero MuJoCo, zero PyTorch)."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

OBS_DIM = 23
ACT_DIM = 7
MAX_STEPS = 100
SOLVE_DIST = 0.09
CONTACT_RADIUS = 0.15
PRACTICES = ("level", "push")


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs, dtype=np.float64).reshape(OBS_DIM),
            np.asarray(u, dtype=np.float64).reshape(ACT_DIM),
            np.array([1.0], dtype=np.float64),
        ]
    )


@dataclass
class PusherState:
    obs: np.ndarray  # [23]: qpos[7], qvel[7], tip[3], obj[3], goal[3]
    step_count: int = 0
    u_max: float = 2.0
    dt: float = 0.05
    b_scales: Tuple[float, ...] = (1.0,) * ACT_DIM
    decidable: bool = True

    def copy(self) -> "PusherState":
        return PusherState(
            obs=self.obs.copy(),
            step_count=self.step_count,
            u_max=self.u_max,
            dt=self.dt,
            b_scales=tuple(self.b_scales),
            decidable=self.decidable,
        )

    @property
    def tip_to_obj(self) -> float:
        d = self.obs[14:17] - self.obs[17:20]
        return float(math.sqrt(float(np.dot(d, d))))

    @property
    def obj_to_goal(self) -> float:
        d = self.obs[17:20] - self.obs[20:23]
        return float(math.sqrt(float(np.dot(d, d))))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PusherState):
            return False
        return np.allclose(self.obs, other.obs, atol=1e-6) and self.step_count == other.step_count


class DistilledPusherModel:
    """Compiled pure-NumPy 2-regime contact-switched 7-DOF manipulation model:
    mode=0 (free-space arm reach), mode=1 (arm-object push contact)."""

    def __init__(
        self,
        hybrid: HybridODEModel | None = None,
        *,
        dt: float = 0.05,
        u_max: float = 2.0,
        contact_radius: float = CONTACT_RADIUS,
        nominal_obs: List[float] | None = None,
    ):
        self.dt = float(dt)
        self.u_max = float(u_max)
        self.contact_radius = float(contact_radius)
        if nominal_obs is None:
            nom = np.zeros(OBS_DIM, dtype=np.float64)
            nom[14:17] = [0.82, -0.60, 0.0]
            nom[17:20] = [0.25, -0.35, -0.28]
            nom[20:23] = [0.45, -0.05, -0.32]
            self.nominal_obs = nom
        else:
            self.nominal_obs = np.asarray(nominal_obs, dtype=np.float64).reshape(OBS_DIM)
        if hybrid is None:
            zero_w = np.zeros((OBS_DIM + ACT_DIM + 1, OBS_DIM), dtype=np.float64).tolist()
            self.hybrid = HybridODEModel(mode_coefs={0: zero_w, 1: zero_w}, default_mode=0)
        else:
            self.hybrid = hybrid

    def mode_of(self, obs: np.ndarray) -> int:
        d = obs[14:17] - obs[17:20]
        return 1 if float(np.dot(d, d)) <= self.contact_radius * self.contact_radius else 0

    def step_obs(
        self, obs: np.ndarray, u: np.ndarray, *, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        u_arr = np.clip(np.asarray(u, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        mode = self.mode_of(obs)
        if mode not in self.hybrid._W:
            mode = next(iter(self.hybrid._W))
        delta = self.hybrid.predict_delta(_phi(obs, u_arr), mode)
        nobs = obs + delta
        # Goal stays stationary during an episode; keep arm & object bounded cleanly.
        nobs[20:23] = obs[20:23]
        nobs[:7] = np.clip(nobs[:7], -3.2, 3.2)
        nobs[7:14] = np.clip(nobs[7:14], -12.0, 12.0)
        nobs[14:20] = np.clip(nobs[14:20], -1.5, 1.5)
        if rng is not None:
            nobs[:20] += rng.normal(0.0, 0.002, size=20)
        return nobs

    def random_situation(self, seed: int, kind: str = "level") -> PusherState:
        rng = np.random.default_rng(seed * 7919 + 41)
        obs = self.nominal_obs.copy()
        obs[:7] += rng.uniform(-0.15, 0.15, size=7)
        obs[7:14] += rng.uniform(-0.10, 0.10, size=7)
        # Randomize movable cylinder starting position on the tabletop (matching Pusher-v5 reset).
        ox = float(rng.uniform(-0.30, 0.00)) + 0.45
        oy = float(rng.uniform(-0.20, 0.20)) - 0.25
        obs[17] = ox
        obs[18] = oy
        if kind == "push":
            # Start with fingertip near the puck to focus Stage 2 on fine pushing & goal alignment.
            obs[14] = ox - float(rng.uniform(0.03, 0.10))
            obs[15] = oy - float(rng.uniform(0.03, 0.10))
        return PusherState(obs=obs, step_count=0, u_max=self.u_max, dt=self.dt)

    def to_dict(self) -> dict:
        return {
            "dt": self.dt,
            "u_max": self.u_max,
            "contact_radius": self.contact_radius,
            "nominal_obs": self.nominal_obs.tolist(),
            "hybrid": self.hybrid.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledPusherModel":
        return cls(
            hybrid=HybridODEModel.from_dict(data["hybrid"]),
            dt=data.get("dt", 0.05),
            u_max=data.get("u_max", 2.0),
            contact_radius=data.get("contact_radius", CONTACT_RADIUS),
            nominal_obs=data.get("nominal_obs"),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledPusherModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledPusherWorld:
    settled = True

    def __init__(
        self,
        model: DistilledPusherModel,
        initial: PusherState,
        *,
        kind: str = "level",
        seed: int = 0,
        randomize_physics: bool = False,
    ):
        self.model = model
        self.initial = initial.copy()
        self.kind = kind
        self.seed = seed
        self.randomize_physics = randomize_physics
        self.budget = MAX_STEPS
        self.state = initial.copy()
        self.rng = np.random.default_rng(seed * 4099 + 7)
        self.u_scale = 1.0
        self.total_reward = 0.0
        self.min_obj_dist = initial.obj_to_goal
        self.finished = False
        self.died = False
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed * 4099 + 7)
        py_rng = random.Random(self.seed * 4099 + 7)
        self.u_scale = py_rng.uniform(0.80, 1.15) if self.randomize_physics else 1.0
        self.state = self.initial.copy()
        self.total_reward = 0.0
        self.min_obj_dist = self.state.obj_to_goal
        self.finished = False
        self.died = False

    def step(self, action) -> Step:
        u = np.clip(
            np.asarray(action, dtype=np.float64).reshape(ACT_DIM),
            -self.model.u_max,
            self.model.u_max,
        )
        nobs = self.model.step_obs(
            self.state.obs, u * self.u_scale, rng=self.rng if self.randomize_physics else None
        )
        self.state.obs = nobs
        self.state.step_count += 1
        d_goal = self.state.obj_to_goal
        d_near = self.state.tip_to_obj
        self.min_obj_dist = min(self.min_obj_dist, d_goal)
        r = -d_goal - 0.5 * d_near - 0.1 * float(np.dot(u, u))
        self.total_reward += r
        if not np.all(np.isfinite(nobs)):
            self.died = True
            return Step(over=True, died=True, finished=False)
        if d_goal <= SOLVE_DIST:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            self.finished = d_goal <= 0.16
            self.died = not self.finished
            return Step(over=True, died=self.died, finished=self.finished)
        return Step()

    def snapshot(self):
        return (
            self.state.copy(),
            self.total_reward,
            self.min_obj_dist,
            self.finished,
            self.died,
            self.rng.bit_generator.state,
        )

    def restore(self, saved) -> None:
        st, rew, md, fin, died, rng_st = saved
        self.state = st.copy()
        self.total_reward = rew
        self.min_obj_dist = md
        self.finished = fin
        self.died = died
        self.rng.bit_generator.state = rng_st

    @property
    def progress(self) -> float:
        return float(
            (0.80 - self.state.obj_to_goal) * 80.0
            + (0.60 - self.state.tip_to_obj) * 20.0
            + (40.0 if self.finished else 0.0)
        )

    @property
    def furthest(self) -> float:
        return float((0.80 - self.min_obj_dist) * 80.0 + (40.0 if self.finished else 0.0))

    @property
    def score(self) -> float:
        return float(self.total_reward)

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledPusherWorld) -> PusherState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass


def make_rls() -> MultiChannelRLS:
    return MultiChannelRLS.create(
        priors=tuple([1.0] for _ in range(ACT_DIM)),
        init_cov=0.06,
        lam=0.985,
        bounds=([0.55], [1.60]),
        min_excitation=2e-3,
    )
