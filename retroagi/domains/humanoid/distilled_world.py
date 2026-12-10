"""Distilled Block Humanoid: a fast pure-NumPy 17-DOF 3D humanoid locomotion
world (45-D 3D kinematics + quaternion orientation + 17 continuous joint
torques + fatal fall termination) distilled from bounded MuJoCo ``Humanoid-v5``
interaction + passive 17-channel RLS online torque-gain identification
(zero MuJoCo, zero PyTorch)."""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

OBS_DIM = 45
ACT_DIM = 17
MAX_STEPS = 500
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
class HumanoidState:
    obs: np.ndarray  # [45] float64
    x_pos: float = 0.0
    step_count: int = 0
    u_max: float = 0.4
    dt: float = 0.015
    b_scales: Tuple[float, ...] = (1.0,) * ACT_DIM
    decidable: bool = True

    def copy(self) -> "HumanoidState":
        return HumanoidState(
            obs=self.obs.copy(),
            x_pos=self.x_pos,
            step_count=self.step_count,
            u_max=self.u_max,
            dt=self.dt,
            b_scales=tuple(self.b_scales),
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HumanoidState):
            return False
        return (
            np.allclose(self.obs, other.obs, atol=1e-6)
            and abs(self.x_pos - other.x_pos) < 1e-6
            and self.step_count == other.step_count
        )


@dataclass
class DistilledHumanoidModel:
    """2-regime hybrid (upright stance vs tilted/falling) 17-DOF 3D Humanoid
    model distilled from bounded MuJoCo ``Humanoid-v5`` interaction."""

    hybrid: HybridODEModel
    z_min: float = 1.00
    z_max: float = 2.00
    dt: float = 0.015
    u_max: float = 0.4
    nominal_obs: List[float] = field(default_factory=lambda: [1.40, 1.0] + [0.0] * (OBS_DIM - 2))

    def __post_init__(self):
        self._nom = np.asarray(self.nominal_obs, dtype=np.float64)

    def mode_of(self, obs: np.ndarray) -> int:
        z = float(obs[0])
        qw = abs(float(obs[1]))
        return 1 if (1.15 <= z <= 1.65 and qw >= 0.80) else 0

    def fallen(self, obs: np.ndarray) -> bool:
        z = float(obs[0])
        return z < self.z_min or z > self.z_max or not np.all(np.isfinite(obs))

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
        if mode not in self.hybrid._W:
            mode = next(iter(self.hybrid._W))
        d_obs = self.hybrid.predict_delta(_phi(obs, u_eff), mode)
        if damp_scale != 1.0:
            d_obs[22:] -= (damp_scale - 1.0) * 0.025 * obs[22:]
        nobs = obs + d_obs
        nobs[0] = float(np.clip(nobs[0], 0.3, 2.5))
        q = nobs[1:5]
        qn = float(np.linalg.norm(q))
        if qn > 1e-6:
            nobs[1:5] = q / qn
        nobs[22:] = np.clip(nobs[22:], -20.0, 20.0)
        return nobs

    def step(
        self,
        state: HumanoidState,
        action,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> Tuple[bool, float]:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        nobs = self.step_obs(state.obs, u, mass_scale=mass_scale, damp_scale=damp_scale)
        vx = 0.5 * (float(state.obs[22]) + float(nobs[22]))
        dx = vx * self.dt
        state.obs = nobs
        state.x_pos += dx
        state.step_count += 1
        died = self.fallen(nobs)
        reward = (5.0 if not died else 0.0) + 1.25 * vx - 0.1 * float(u @ u)
        return died, reward

    def random_situation(self, seed: int, kind: str = "level") -> HumanoidState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 991))
        obs = self._nom.copy()
        if kind == "recover":
            obs[0] = rng.uniform(1.12, 1.44)
            obs[1] = rng.uniform(0.82, 0.99)
            for k in range(2, 5):
                obs[k] = rng.uniform(-0.22, 0.22)
            qn = float(np.linalg.norm(obs[1:5]))
            if qn > 1e-6:
                obs[1:5] /= qn
            for k in range(5, 22):
                obs[k] = rng.uniform(-0.22, 0.22)
            for k in range(22, OBS_DIM):
                obs[k] = rng.uniform(-1.0, 1.0)
        else:
            obs[0] += rng.uniform(-0.02, 0.02)
            for k in range(5, 22):
                obs[k] += rng.uniform(-0.03, 0.03)
            for k in range(22, OBS_DIM):
                obs[k] += rng.uniform(-0.05, 0.05)
        return HumanoidState(obs=obs, x_pos=0.0, step_count=0, u_max=self.u_max, dt=self.dt)

    def to_dict(self) -> dict:
        return {
            "hybrid": self.hybrid.to_dict(),
            "z_min": float(self.z_min),
            "z_max": float(self.z_max),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "nominal_obs": [float(x) for x in self._nom.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledHumanoidModel":
        return cls(
            hybrid=HybridODEModel.from_dict(data["hybrid"]),
            z_min=float(data.get("z_min", 1.00)),
            z_max=float(data.get("z_max", 2.00)),
            dt=float(data.get("dt", 0.015)),
            u_max=float(data.get("u_max", 0.4)),
            nominal_obs=data.get("nominal_obs", [1.40, 1.0] + [0.0] * (OBS_DIM - 2)),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledHumanoidModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineHumanoidDynamics:
    """Passive 17-channel RLS torque-gain estimator for 17-DOF MuJoCo Humanoid-v5."""

    def __init__(self, model: DistilledHumanoidModel, lam: float = 0.985):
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

    def observe(self, state: HumanoidState) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            mode_prev = self.prior.mode_of(self.prev_obs)
            mode_now = self.prior.mode_of(state.obs)
            if mode_prev == mode_now and mode_prev in self.prior.hybrid._W:
                d_passive = self.prior.hybrid.predict_delta(_phi(self.prev_obs, np.zeros(ACT_DIM)), mode_prev)
                d_full = self.prior.hybrid.predict_delta(_phi(self.prev_obs, self.prev_u), mode_prev)
                d_ctrl = d_full - d_passive
                d_obs = state.obs - self.prev_obs
                updated = False
                # 17 actuated joint angular velocities live at obs[28:45].
                for j in range(ACT_DIM):
                    phi_j = float(d_ctrl[28 + j])
                    y_j = float(d_obs[28 + j] - d_passive[28 + j])
                    if abs(phi_j) > 0.10 and abs(y_j - phi_j) < 3.5:
                        if self.rls.channels[j].update([phi_j], y_j):
                            updated = True
                if updated:
                    self.rls.updates += 1
                self.updates = self.rls.updates
        th = self.rls.params()
        state.b_scales = tuple(float(th[j, 0]) for j in range(ACT_DIM))

    def record_action(self, state: HumanoidState, u) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(u, dtype=np.float64).reshape(ACT_DIM).copy()


class DistilledHumanoidWorld:
    """Fast pure-NumPy 17-DOF 3D Block Humanoid practice world (~30k fps, zero MuJoCo)."""

    settled = True

    def __init__(self, model: DistilledHumanoidModel, seed: int = 0, kind: str = "level", noisy: bool = False):
        self.model = model
        self.seed = seed
        self.kind = kind
        self.noisy = noisy
        self.budget = 70 if kind == "recover" else MAX_STEPS
        self.rng = random.Random(seed * 7919 + 41)
        self.mass_scale = 1.0
        self.damp_scale = 1.0
        self.state = model.random_situation(seed, kind)
        self.total_reward = 0.0
        self.best_x = 0.0
        self.finished = False
        self.died = False

    def reset(self) -> None:
        self.rng = random.Random(self.seed * 7919 + 41)
        if self.noisy:
            self.mass_scale = self.rng.uniform(0.85, 1.25)
            self.damp_scale = self.rng.uniform(0.85, 1.35)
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
        if self.kind == "recover" and self.state.step_count >= 45 and float(self.state.obs[0]) > 1.15:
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
        return self.state.x_pos * 25.0 + self.state.step_count * 1.0

    @property
    def furthest(self) -> float:
        return self.best_x * 25.0 + self.state.step_count * 1.0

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
        self.rng = random.Random(51517)

    def read(self, world: DistilledHumanoidWorld) -> HumanoidState:
        st = world.state.copy()
        if self.noisy:
            for k in range(22):
                st.obs[k] += self.rng.gauss(0.0, 0.006)
            for k in range(22, OBS_DIM):
                st.obs[k] += self.rng.gauss(0.0, 0.04)
        return st

    def acted(self, action) -> None:
        pass
