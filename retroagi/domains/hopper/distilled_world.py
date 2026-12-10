"""Distilled Block Hopper: a fast, pure-NumPy hybrid piecewise-dynamics model
of MuJoCo ``Hopper-v5`` (flight mode vs ground-stance contact mode) compiled
from bounded interaction via ``framework/world_distill.distill_hybrid_ode``
(zero mujoco, zero gymnasium, zero deep-learning imports).

Includes:
- ``DistilledHopperModel``: hybrid flight/stance dynamics, distilled contact
  height threshold, distilled fall termination bounds, and the 3x11 LQR gain
  matrix derived directly from the distilled stance ``(A, B)``.
- ``OnlineHopperDynamics``: passive 3-channel RLS online dynamics ID backed by
  ``framework/online_id.MultiChannelRLS``.
- ``DistilledHopperWorld`` & ``TruthSource`` implementing ``Practice`` and
  ``StateSource`` with exact ``snapshot()`` / ``restore()``.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

PRACTICES = ("level", "recover")
OBS_DIM = 11
ACT_DIM = 3
MAX_STEPS = 250
GOAL_X = 1.60


@dataclass
class HopperState:
    obs: np.ndarray  # [11] float64: [z, pitch, qt, ql, qf, vx, vz, dpitch, dqt, dql, dqf]
    x_pos: float = 0.0
    step_count: int = 0
    b_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    u_max: float = 1.0
    dt: float = 0.008
    decidable: bool = True

    def copy(self) -> "HopperState":
        return HopperState(
            obs=self.obs.copy(),
            x_pos=self.x_pos,
            step_count=self.step_count,
            b_scales=self.b_scales,
            u_max=self.u_max,
            dt=self.dt,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HopperState):
            return False
        return (
            np.allclose(self.obs, other.obs)
            and abs(self.x_pos - other.x_pos) < 1e-9
            and self.step_count == other.step_count
            and self.b_scales == other.b_scales
        )


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """15-term affine hybrid basis: [obs(11), u(3), 1]."""
    out = np.empty(OBS_DIM + ACT_DIM + 1, dtype=np.float64)
    out[:OBS_DIM] = obs
    out[OBS_DIM : OBS_DIM + ACT_DIM] = u
    out[OBS_DIM + ACT_DIM] = 1.0
    return out


@dataclass
class DistilledHopperModel:
    """Hybrid (flight vs ground-stance) 3-DOF Hopper model distilled from real
    MuJoCo ``Hopper-v5``."""

    hybrid: HybridODEModel
    lqr_K: List[List[float]]  # [3, 11] feedback gain derived from distilled stance (A, B)
    contact_z: float = 1.22
    z_min: float = 0.72
    pitch_max: float = 0.20
    dt: float = 0.008
    u_max: float = 1.0
    nominal_obs: List[float] = field(
        default_factory=lambda: [1.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )

    def __post_init__(self):
        self._K = np.asarray(self.lqr_K, dtype=np.float64)
        self._nom = np.asarray(self.nominal_obs, dtype=np.float64)

    def mode_of(self, obs: np.ndarray) -> int:
        """Hybrid contact regime: ``1`` = stance (ground contact), ``0`` = flight."""
        return 1 if float(obs[0]) < self.contact_z else 0

    def fallen(self, obs: np.ndarray) -> bool:
        return (
            float(obs[0]) < self.z_min
            or abs(float(obs[1])) > self.pitch_max
            or not np.all(np.isfinite(obs))
            or float(np.max(np.abs(obs[5:]))) > 15.0
        )

    def step_obs(
        self,
        obs: np.ndarray,
        u: np.ndarray,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> np.ndarray:
        u_c = np.clip(np.asarray(u, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        # Under heavier mass, effective control authority scales ~ 1/mass_scale.
        u_eff = u_c / max(mass_scale, 0.5)
        mode = self.mode_of(obs)
        d_obs = self.hybrid.predict_delta(_phi(obs, u_eff), mode)
        if damp_scale != 1.0:
            # Mild velocity damping shift for domain randomization.
            d_obs[5:] -= (damp_scale - 1.0) * 0.02 * obs[5:]
        nobs = obs + d_obs
        # Clamp velocities and height to sane physical bounds.
        nobs[0] = max(0.3, min(2.2, float(nobs[0])))
        nobs[5:] = np.clip(nobs[5:], -12.0, 12.0)
        return nobs

    def step(
        self,
        state: HopperState,
        action,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> Tuple[bool, float]:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        nobs = self.step_obs(state.obs, u, mass_scale=mass_scale, damp_scale=damp_scale)
        dx = 0.5 * (float(state.obs[5]) + float(nobs[5])) * self.dt
        state.obs = nobs
        state.x_pos += dx
        state.step_count += 1
        died = self.fallen(nobs)
        reward = (1.0 if not died else 0.0) + dx / max(self.dt, 1e-4) - 1e-3 * float(u @ u)
        return died, reward

    def random_situation(self, seed: int, kind: str = "level") -> HopperState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 991))
        obs = self._nom.copy()
        if kind == "recover":
            # Start tilted or dropping close to fall boundary to train strategic recovery!
            obs[0] = rng.uniform(0.95, 1.32)
            obs[1] = rng.uniform(-0.14, 0.14)
            obs[2] = rng.uniform(-0.25, 0.0)
            obs[3] = rng.uniform(-0.30, 0.0)
            obs[4] = rng.uniform(-0.20, 0.20)
            obs[5] = rng.uniform(-0.5, 2.0)
            obs[6] = rng.uniform(-1.0, 0.8)
            obs[7] = rng.uniform(-0.8, 0.8)
        else:
            obs[0] += rng.uniform(-0.02, 0.02)
            obs[1] += rng.uniform(-0.04, 0.04)
            for k in range(2, 5):
                obs[k] += rng.uniform(-0.03, 0.03)
            for k in range(5, OBS_DIM):
                obs[k] += rng.uniform(-0.05, 0.05)
        return HopperState(obs=obs, x_pos=0.0, step_count=0, u_max=self.u_max, dt=self.dt)

    def to_dict(self) -> dict:
        return {
            "hybrid": self.hybrid.to_dict(),
            "lqr_K": [[float(x) for x in row] for row in self._K.tolist()],
            "contact_z": float(self.contact_z),
            "z_min": float(self.z_min),
            "pitch_max": float(self.pitch_max),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "nominal_obs": [float(x) for x in self._nom.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledHopperModel":
        return cls(
            hybrid=HybridODEModel.from_dict(data["hybrid"]),
            lqr_K=data["lqr_K"],
            contact_z=float(data.get("contact_z", 1.22)),
            z_min=float(data.get("z_min", 0.72)),
            pitch_max=float(data.get("pitch_max", 0.20)),
            dt=float(data.get("dt", 0.008)),
            u_max=float(data.get("u_max", 1.0)),
            nominal_obs=data.get("nominal_obs", [1.24] + [0.0] * 10),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledHopperModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineHopperDynamics:
    """Passive 3-channel RLS online torque-gain estimator for Hopper's 3 joints
    (thigh, leg, foot) backed by ``framework/online_id.MultiChannelRLS``."""

    def __init__(self, prior: DistilledHopperModel, lam: float = 0.985):
        self.prior = prior
        self.rls = MultiChannelRLS.create(
            priors=([1.0], [1.0], [1.0]),
            init_cov=0.05,
            lam=lam,
            bounds=([0.65], [1.45]),
            min_excitation=2e-3,
        )
        self.prev_obs: np.ndarray | None = None
        self.prev_u: np.ndarray | None = None
        self.updates = 0

    def observe(self, state: HopperState) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            mode_prev = self.prior.mode_of(self.prev_obs)
            mode_now = self.prior.mode_of(state.obs)
            # Only adapt on smooth steady-stance frames (skip flight/impact impulses).
            if mode_prev == 1 and mode_now == 1:
                d_passive = self.prior.hybrid.predict_delta(_phi(self.prev_obs, np.zeros(ACT_DIM)), 1)
                d_full = self.prior.hybrid.predict_delta(_phi(self.prev_obs, self.prev_u), 1)
                d_ctrl = d_full - d_passive
                d_obs = state.obs - self.prev_obs
                updated = False
                for j in range(3):
                    phi_j = float(d_ctrl[8 + j])
                    y_j = float(d_obs[8 + j] - d_passive[8 + j])
                    if abs(phi_j) > 0.05 and abs(y_j - phi_j) < 0.8:
                        if self.rls.channels[j].update([phi_j], y_j):
                            updated = True
                if updated:
                    self.rls.updates += 1
                self.updates = self.rls.updates
        th = self.rls.params()
        state.b_scales = (float(th[0, 0]), float(th[1, 0]), float(th[2, 0]))

    def record_action(self, state: HopperState, action) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(action, dtype=np.float64).reshape(ACT_DIM).copy()


class DistilledHopperWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(
        self,
        model: DistilledHopperModel,
        start: HopperState,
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
            rng = random.Random(seed * 7919 + 19)
            self.mass_scale = rng.uniform(0.80, 1.35)
            self.damp_scale = rng.uniform(0.80, 1.40)
        else:
            self.mass_scale = 1.0
            self.damp_scale = 1.0
        self.budget = MAX_STEPS
        self.state = start.copy()
        self.total_reward = 0.0
        self.best_x = 0.0
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.total_reward = 0.0
        self.best_x = 0.0
        self.finished = False

    def step(self, action) -> Step:
        died, rew = self.model.step(self.state, action, mass_scale=self.mass_scale, damp_scale=self.damp_scale)
        self.total_reward += rew
        self.best_x = max(self.best_x, self.state.x_pos)
        if died:
            return Step(over=True, died=True, finished=False)
        if self.kind == "recover" and self.state.step_count >= 60:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= MAX_STEPS or self.state.x_pos >= GOAL_X:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    @property
    def progress(self) -> float:
        return self.state.x_pos * 100.0 + self.state.step_count * 0.4 + (80.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return self.best_x * 100.0 + self.state.step_count * 0.4 + (80.0 if self.finished else 0.0)

    @property
    def score(self) -> float:
        return self.total_reward

    @property
    def passed(self) -> bool:
        return self.kind == "recover" and self.finished

    def snapshot(self):
        return self.state.copy(), self.total_reward, self.best_x, self.finished

    def restore(self, saved) -> None:
        st, self.total_reward, self.best_x, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledHopperWorld) -> HopperState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass
