"""Distilled Block HalfCheetah: a fast pure-NumPy 6-DOF locomotion world
distilled from bounded MuJoCo ``HalfCheetah-v5`` interaction + passive
6-channel RLS online torque-gain identification (zero MuJoCo, zero PyTorch)."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

OBS_DIM = 17
ACT_DIM = 6
MAX_STEPS = 250
PRACTICES = ("level", "recover")


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs, dtype=np.float64).reshape(OBS_DIM),
            np.asarray(u, dtype=np.float64).reshape(ACT_DIM),
            np.array([1.0], dtype=np.float64),
        ]
    )


@dataclass
class CheetahState:
    obs: np.ndarray  # [17] float64
    x_pos: float = 0.0
    step_count: int = 0
    u_max: float = 1.0
    dt: float = 0.05
    b_scales: Tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    decidable: bool = True

    def copy(self) -> "CheetahState":
        return CheetahState(
            obs=self.obs.copy(),
            x_pos=self.x_pos,
            step_count=self.step_count,
            u_max=self.u_max,
            dt=self.dt,
            b_scales=self.b_scales,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CheetahState):
            return False
        return (
            np.allclose(self.obs, other.obs, atol=1e-6)
            and abs(self.x_pos - other.x_pos) < 1e-6
            and self.step_count == other.step_count
        )


@dataclass
class DistilledCheetahModel:
    """2-regime hybrid (upright vs pitched/airborne) 6-DOF HalfCheetah model
    distilled from bounded MuJoCo ``HalfCheetah-v5`` interaction."""

    hybrid: HybridODEModel
    dt: float = 0.05
    u_max: float = 1.0
    nominal_obs: List[float] = field(default_factory=lambda: [0.0] * OBS_DIM)

    def __post_init__(self):
        self._nom = np.asarray(self.nominal_obs, dtype=np.float64)

    def mode_of(self, obs: np.ndarray) -> int:
        # Mode 1: upright grounded stride; Mode 0: pitched or high flight.
        return 1 if (abs(float(obs[1])) < 0.35 and float(obs[0]) < 0.15) else 0

    def step_obs(
        self,
        obs: np.ndarray,
        u: np.ndarray,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> np.ndarray:
        u_c = np.clip(np.asarray(u, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        u_eff = u_c / max(mass_scale, 0.5)
        mode = self.mode_of(obs)
        d_obs = self.hybrid.predict_delta(_phi(obs, u_eff), mode)
        if damp_scale != 1.0:
            d_obs[8:] -= (damp_scale - 1.0) * 0.03 * obs[8:]
        nobs = obs + d_obs
        nobs[0] = float(np.clip(nobs[0], -0.6, 1.0))
        nobs[1] = float(np.clip(nobs[1], -2.5, 2.5))
        nobs[8:] = np.clip(nobs[8:], -25.0, 25.0)
        return nobs

    def step(
        self,
        state: CheetahState,
        action,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> Tuple[bool, float]:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        nobs = self.step_obs(state.obs, u, mass_scale=mass_scale, damp_scale=damp_scale)
        vx = 0.5 * (float(state.obs[8]) + float(nobs[8]))
        dx = vx * self.dt
        state.obs = nobs
        state.x_pos += dx
        state.step_count += 1
        flipped = abs(float(nobs[1])) > 1.4 or not np.all(np.isfinite(nobs))
        reward = vx - 0.1 * float(u @ u)
        return flipped, reward

    def random_situation(self, seed: int, kind: str = "level") -> CheetahState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 991))
        obs = self._nom.copy()
        if kind == "recover":
            obs[0] = rng.uniform(-0.15, 0.20)
            obs[1] = rng.uniform(-0.65, 0.65)
            for k in range(2, 8):
                obs[k] = rng.uniform(-0.4, 0.4)
            obs[8] = rng.uniform(-1.0, 4.0)
            for k in range(9, OBS_DIM):
                obs[k] = rng.uniform(-2.0, 2.0)
        else:
            for k in range(8):
                obs[k] += rng.uniform(-0.08, 0.08)
            for k in range(8, OBS_DIM):
                obs[k] += rng.uniform(-0.1, 0.1)
        return CheetahState(obs=obs, x_pos=0.0, step_count=0, u_max=self.u_max, dt=self.dt)

    def to_dict(self) -> dict:
        return {
            "hybrid": self.hybrid.to_dict(),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "nominal_obs": [float(x) for x in self._nom.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledCheetahModel":
        return cls(
            hybrid=HybridODEModel.from_dict(data["hybrid"]),
            dt=float(data.get("dt", 0.05)),
            u_max=float(data.get("u_max", 1.0)),
            nominal_obs=data.get("nominal_obs", [0.0] * OBS_DIM),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledCheetahModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineCheetahDynamics:
    """Passive 6-channel RLS online torque-gain estimator for HalfCheetah's 6
    joints backed by ``framework/online_id.MultiChannelRLS``."""

    def __init__(self, prior: DistilledCheetahModel, lam: float = 0.985):
        self.prior = prior
        self.rls = MultiChannelRLS.create(
            priors=tuple([1.0] for _ in range(ACT_DIM)),
            init_cov=0.06,
            lam=lam,
            bounds=([0.65], [1.45]),
            min_excitation=2e-3,
        )
        self.prev_obs: np.ndarray | None = None
        self.prev_u: np.ndarray | None = None
        self.updates = 0

    def observe(self, state: CheetahState) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            mode_prev = self.prior.mode_of(self.prev_obs)
            mode_now = self.prior.mode_of(state.obs)
            if mode_prev == mode_now:
                d_passive = self.prior.hybrid.predict_delta(_phi(self.prev_obs, np.zeros(ACT_DIM)), mode_prev)
                d_full = self.prior.hybrid.predict_delta(_phi(self.prev_obs, self.prev_u), mode_prev)
                d_ctrl = d_full - d_passive
                d_obs = state.obs - self.prev_obs
                updated = False
                # Joint angular velocities sit at obs indices 11..16.
                for j in range(ACT_DIM):
                    phi_j = float(d_ctrl[11 + j])
                    y_j = float(d_obs[11 + j] - d_passive[11 + j])
                    if abs(phi_j) > 0.15 and abs(y_j - phi_j) < 3.0:
                        if self.rls.channels[j].update([phi_j], y_j):
                            updated = True
                if updated:
                    self.rls.updates += 1
                self.updates = self.rls.updates
        th = self.rls.params()
        state.b_scales = tuple(float(th[j, 0]) for j in range(ACT_DIM))

    def record_action(self, state: CheetahState, action) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(action, dtype=np.float64).reshape(ACT_DIM).copy()


class DistilledCheetahWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(
        self,
        model: DistilledCheetahModel,
        start: CheetahState,
        kind: str = "level",
        seed: int = 0,
        randomize_physics: bool = False,
    ):
        self.model = model
        self.start = start.copy()
        self.kind = kind
        self.seed = seed
        self.randomize_physics = randomize_physics
        if randomize_physics:
            rng = random.Random(seed * 7919 + 31)
            self.mass_scale = rng.uniform(0.80, 1.35)
            self.damp_scale = rng.uniform(0.80, 1.40)
        else:
            self.mass_scale = 1.0
            self.damp_scale = 1.0
        self.budget = MAX_STEPS
        self.state = start.copy()
        self.total_reward = 0.0
        self.best = 0.0
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.total_reward = 0.0
        self.best = 0.0
        self.finished = False

    def step(self, action) -> Step:
        flipped, rew = self.model.step(
            self.state,
            action,
            mass_scale=self.mass_scale,
            damp_scale=self.damp_scale,
        )
        self.total_reward += rew
        self.best = max(self.best, self.progress)
        if flipped:
            return Step(over=True, died=True, finished=False)
        if self.state.step_count >= self.budget:
            self.finished = self.state.x_pos > 1.0 or (self.kind == "recover" and abs(float(self.state.obs[1])) < 0.6)
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.state.x_pos * 20.0 + self.state.step_count * 0.2

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.total_reward

    @property
    def passed(self) -> bool:
        return self.kind == "recover" and self.state.step_count >= 40 and abs(float(self.state.obs[1])) < 0.45

    def snapshot(self):
        return self.state.copy(), self.total_reward, self.best, self.finished

    def restore(self, saved) -> None:
        st, self.total_reward, self.best, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledCheetahWorld) -> CheetahState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass
