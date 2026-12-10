"""Distilled Block Walker2d: a fast pure-NumPy 6-DOF unstable bipedal
locomotion world with fatal fall termination distilled from bounded MuJoCo
``Walker2d-v5`` interaction + passive 6-channel RLS online torque-gain
identification (zero MuJoCo, zero PyTorch)."""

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
MAX_STEPS = 300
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
class WalkerState:
    obs: np.ndarray  # [17] float64
    x_pos: float = 0.0
    step_count: int = 0
    u_max: float = 1.0
    dt: float = 0.008
    b_scales: Tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    decidable: bool = True

    def copy(self) -> "WalkerState":
        return WalkerState(
            obs=self.obs.copy(),
            x_pos=self.x_pos,
            step_count=self.step_count,
            u_max=self.u_max,
            dt=self.dt,
            b_scales=self.b_scales,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WalkerState):
            return False
        return (
            np.allclose(self.obs, other.obs, atol=1e-6)
            and abs(self.x_pos - other.x_pos) < 1e-6
            and self.step_count == other.step_count
        )


@dataclass
class DistilledWalkerModel:
    """2-regime hybrid (flight vs stance) 6-DOF unstable Walker2d model
    distilled from bounded MuJoCo ``Walker2d-v5`` interaction."""

    hybrid: HybridODEModel
    contact_z: float = 1.24
    z_min: float = 0.80
    z_max: float = 2.00
    pitch_max: float = 1.00
    dt: float = 0.008
    u_max: float = 1.0
    nominal_obs: List[float] = field(default_factory=lambda: [1.25] + [0.0] * (OBS_DIM - 1))

    def __post_init__(self):
        self._nom = np.asarray(self.nominal_obs, dtype=np.float64)

    def mode_of(self, obs: np.ndarray) -> int:
        return 1 if float(obs[0]) <= self.contact_z else 0

    def fallen(self, obs: np.ndarray) -> bool:
        z = float(obs[0])
        pitch = abs(float(obs[1]))
        return z < self.z_min or z > self.z_max or pitch > self.pitch_max or not np.all(np.isfinite(obs))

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
            d_obs[8:] -= (damp_scale - 1.0) * 0.025 * obs[8:]
        nobs = obs + d_obs
        nobs[0] = float(np.clip(nobs[0], 0.3, 2.5))
        nobs[1] = float(np.clip(nobs[1], -1.8, 1.8))
        nobs[8:] = np.clip(nobs[8:], -15.0, 15.0)
        return nobs

    def step(
        self,
        state: WalkerState,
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
        died = self.fallen(nobs)
        reward = (1.0 if not died else 0.0) + vx - 0.001 * float(u @ u)
        return died, reward

    def random_situation(self, seed: int, kind: str = "level") -> WalkerState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 991))
        obs = self._nom.copy()
        if kind == "recover":
            obs[0] = rng.uniform(1.02, 1.32)
            obs[1] = rng.uniform(-0.35, 0.35)
            for k in range(2, 8):
                obs[k] = rng.uniform(-0.35, 0.35)
            obs[8] = rng.uniform(-0.5, 2.5)
            for k in range(9, OBS_DIM):
                obs[k] = rng.uniform(-1.5, 1.5)
        else:
            obs[0] += rng.uniform(-0.04, 0.04)
            obs[1] += rng.uniform(-0.06, 0.06)
            for k in range(2, 8):
                obs[k] += rng.uniform(-0.06, 0.06)
            for k in range(8, OBS_DIM):
                obs[k] += rng.uniform(-0.08, 0.08)
        return WalkerState(obs=obs, x_pos=0.0, step_count=0, u_max=self.u_max, dt=self.dt)

    def to_dict(self) -> dict:
        return {
            "hybrid": self.hybrid.to_dict(),
            "contact_z": float(self.contact_z),
            "z_min": float(self.z_min),
            "z_max": float(self.z_max),
            "pitch_max": float(self.pitch_max),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "nominal_obs": [float(x) for x in self._nom.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledWalkerModel":
        return cls(
            hybrid=HybridODEModel.from_dict(data["hybrid"]),
            contact_z=float(data.get("contact_z", 1.24)),
            z_min=float(data.get("z_min", 0.80)),
            z_max=float(data.get("z_max", 2.00)),
            pitch_max=float(data.get("pitch_max", 1.00)),
            dt=float(data.get("dt", 0.008)),
            u_max=float(data.get("u_max", 1.0)),
            nominal_obs=data.get("nominal_obs", [1.25] + [0.0] * (OBS_DIM - 1)),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledWalkerModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineWalkerDynamics:
    """Passive 6-channel RLS torque-gain estimator for MuJoCo Walker2d-v5."""

    def __init__(self, model: DistilledWalkerModel, lam: float = 0.985):
        self.prior = model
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

    def observe(self, state: WalkerState) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            mode_prev = self.prior.mode_of(self.prev_obs)
            mode_now = self.prior.mode_of(state.obs)
            if mode_prev == mode_now and mode_prev == 1 and abs(float(self.prev_obs[1])) < 0.35:
                d_passive = self.prior.hybrid.predict_delta(_phi(self.prev_obs, np.zeros(ACT_DIM)), mode_prev)
                d_full = self.prior.hybrid.predict_delta(_phi(self.prev_obs, self.prev_u), mode_prev)
                d_ctrl = d_full - d_passive
                d_obs = state.obs - self.prev_obs
                updated = False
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

    def record_action(self, state: WalkerState, u) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(u, dtype=np.float64).reshape(ACT_DIM).copy()


class DistilledWalkerWorld:
    """Fast pure-NumPy Block Walker2d practice world (~60k fps, zero MuJoCo)."""

    settled = True

    def __init__(self, model: DistilledWalkerModel, seed: int = 0, kind: str = "level", noisy: bool = False):
        self.model = model
        self.seed = seed
        self.kind = kind
        self.noisy = noisy
        self.budget = 70 if kind == "recover" else MAX_STEPS
        self.rng = random.Random(seed * 7919 + 29)
        self.mass_scale = 1.0
        self.damp_scale = 1.0
        self.state = model.random_situation(seed, kind)
        self.total_reward = 0.0
        self.best_x = 0.0
        self.finished = False
        self.died = False

    def reset(self) -> None:
        self.rng = random.Random(self.seed * 7919 + 29)
        if self.noisy:
            self.mass_scale = self.rng.uniform(0.85, 1.28)
            self.damp_scale = self.rng.uniform(0.85, 1.38)
        else:
            self.mass_scale = 1.0
            self.damp_scale = 1.0
        self.state = self.model.random_situation(self.seed, self.kind)
        self.total_reward = 0.0
        self.best_x = 0.0
        self.finished = False
        self.died = False

    def step(self, action) -> Step:
        died, reward = self.model.step(
            self.state, action, mass_scale=self.mass_scale, damp_scale=self.damp_scale
        )
        self.total_reward += reward
        self.best_x = max(self.best_x, self.state.x_pos)
        if died:
            self.died = True
            return Step(over=True, died=True, finished=False)
        if self.kind == "recover" and self.state.step_count >= 50 and abs(float(self.state.obs[1])) < 0.25 and float(self.state.obs[0]) > 1.05:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= MAX_STEPS:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    def snapshot(self):
        return (
            self.state.copy(),
            self.total_reward,
            self.best_x,
            self.finished,
            self.died,
            self.mass_scale,
            self.damp_scale,
            self.rng.getstate(),
        )

    def restore(self, saved) -> None:
        st, rew, bx, fin, died, ms, ds, rstate = saved
        self.state = st.copy()
        self.total_reward = rew
        self.best_x = bx
        self.finished = fin
        self.died = died
        self.mass_scale = ms
        self.damp_scale = ds
        self.rng.setstate(rstate)

    @property
    def progress(self) -> float:
        return self.state.x_pos * 25.0 + self.state.step_count * 0.5

    @property
    def furthest(self) -> float:
        return self.best_x * 25.0 + self.state.step_count * 0.5

    @property
    def score(self) -> float:
        return self.total_reward

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class TruthSource:
    def __init__(self, noisy: bool = False):
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(31337)

    def read(self, world: DistilledWalkerWorld) -> WalkerState:
        st = world.state.copy()
        if self.noisy:
            for k in range(8):
                st.obs[k] += self.rng.gauss(0.0, 0.008)
            for k in range(8, OBS_DIM):
                st.obs[k] += self.rng.gauss(0.0, 0.05)
        return st

    def acted(self, action) -> None:
        pass
