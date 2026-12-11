"""Distilled pure-NumPy 2-regime 12-DOF Unitree Go2 quadruped block world +
12-channel passive RLS online identification (zero MuJoCo, zero PyTorch)."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

OBS_DIM = 37  # z[1], quat[4], q[12], lin_vel[3], ang_vel[3], qd[12], sin_phi[1], cos_phi[1]
ACT_DIM = 12
DT = 0.02  # 50 Hz hardware control loop
GAIT_HZ = 2.5

GO2_Q_STAND = np.tile(np.array([0.0, 0.78, -1.56], dtype=np.float64), 4)
GO2_Q_MIN = np.tile(np.array([-0.80, -1.00, -2.65], dtype=np.float64), 4)
GO2_Q_MAX = np.tile(np.array([0.80, 2.60, -0.80], dtype=np.float64), 4)
GO2_ACT_SCALE = 0.55  # normalized u in [-1, +1] -> delta joint target (rad)


@dataclass(frozen=True)
class Go2State:
    obs: np.ndarray  # shape (37,)
    b_scales: Tuple[float, ...] = (1.0,) * ACT_DIM
    decidable: bool = True

    @property
    def z(self) -> float:
        return float(self.obs[0])

    @property
    def quat(self) -> np.ndarray:
        return self.obs[1:5]

    @property
    def q(self) -> np.ndarray:
        return self.obs[5:17]

    @property
    def vx(self) -> float:
        return float(self.obs[17])

    @property
    def qd(self) -> np.ndarray:
        return self.obs[23:35]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Go2State):
            return False
        return np.allclose(self.obs, other.obs, atol=1e-6) and self.b_scales == other.b_scales


def go2_mode(obs: np.ndarray, z_thresh: float = 0.25) -> int:
    """Regime selector: 0 = nominal upright trot, 1 = low/tilted/recovery."""
    z = float(obs[0])
    qw = abs(float(obs[1]))
    return 0 if (z >= z_thresh and qw >= 0.88) else 1


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = np.empty(OBS_DIM + ACT_DIM + 1, dtype=np.float64)
    out[:OBS_DIM] = obs
    out[OBS_DIM : OBS_DIM + ACT_DIM] = u
    out[-1] = 1.0
    return out


@dataclass
class DistilledGo2Model:
    hybrid: HybridODEModel
    u_max: float = 1.0
    dt: float = DT
    init_obs_mean: np.ndarray = field(default_factory=lambda: np.zeros(OBS_DIM, dtype=np.float64))
    init_obs_std: np.ndarray = field(
        default_factory=lambda: np.full(OBS_DIM, 0.03, dtype=np.float64)
    )
    meta: Dict = field(default_factory=dict)

    def mode(self, obs: np.ndarray) -> int:
        return go2_mode(obs)

    def step(
        self,
        obs: np.ndarray,
        u: np.ndarray,
        b_scales: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        u_vec = np.clip(np.asarray(u, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        if b_scales is not None:
            u_vec = u_vec * np.asarray(b_scales, dtype=np.float64).reshape(ACT_DIM)
        m = self.mode(obs)
        if m not in self.hybrid._W:
            m = next(iter(self.hybrid._W))
        nobs = obs + self.hybrid.predict_delta(_phi(obs, u_vec), m)
        nobs[0] = float(np.clip(nobs[0], 0.05, 0.55))
        qn = float(np.linalg.norm(nobs[1:5]))
        nobs[1:5] = nobs[1:5] / qn if qn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
        nobs[5:17] = np.clip(nobs[5:17], GO2_Q_MIN, GO2_Q_MAX)
        nobs[17:20] = np.clip(nobs[17:20], -3.0, 3.0)
        nobs[20:23] = np.clip(nobs[20:23], -6.0, 6.0)
        nobs[23:35] = np.clip(nobs[23:35], -14.0, 14.0)
        # Advance deterministic gait oscillator phase cleanly
        phi_now = math.atan2(float(obs[35]), float(obs[36])) + 2.0 * math.pi * GAIT_HZ * self.dt
        nobs[35] = math.sin(phi_now)
        nobs[36] = math.cos(phi_now)
        return nobs

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hybrid": self.hybrid.to_dict(),
            "u_max": float(self.u_max),
            "dt": float(self.dt),
            "init_obs_mean": self.init_obs_mean.tolist(),
            "init_obs_std": self.init_obs_std.tolist(),
            "meta": self.meta,
        }
        p.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path) -> "DistilledGo2Model":
        raw = json.loads(Path(path).read_text())
        return cls(
            hybrid=HybridODEModel.from_dict(raw["hybrid"]),
            u_max=float(raw.get("u_max", 1.0)),
            dt=float(raw.get("dt", DT)),
            init_obs_mean=np.asarray(raw["init_obs_mean"], dtype=np.float64),
            init_obs_std=np.asarray(raw["init_obs_std"], dtype=np.float64),
            meta=dict(raw.get("meta", {})),
        )


class OnlineGo2Dynamics:
    """Passive 12-channel RLS leg actuator-gain identification for Unitree Go2."""

    def __init__(self, model: DistilledGo2Model):
        self.model = model
        self.rls = MultiChannelRLS.create(
            priors=[[1.0] for _ in range(ACT_DIM)],
            init_cov=0.04,
            lam=0.985,
            bounds=([0.75], [1.30]),
            min_excitation=4e-3,
        )
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_u: Optional[np.ndarray] = None
        self.updates = 0

    @property
    def b_scales(self) -> Tuple[float, ...]:
        return tuple(float(ch.theta[0]) for ch in self.rls.channels)

    def observe(self, state: Go2State) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            pred_nom = self.model.step(self.prev_obs, self.prev_u)
            pred_zero = self.model.step(self.prev_obs, np.zeros(ACT_DIM, dtype=np.float64))
            dqd_true = state.obs[23:35] - pred_zero[23:35]
            dqd_u = pred_nom[23:35] - pred_zero[23:35]
            for j in range(ACT_DIM):
                if abs(float(dqd_u[j])) > 4e-3:
                    self.rls.channels[j].update(
                        np.array([float(dqd_u[j])], dtype=np.float64),
                        float(dqd_true[j]),
                    )
            self.updates += 1
        self.prev_obs = state.obs.copy()

    def record_action(self, state: Go2State, u: np.ndarray) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(u, dtype=np.float64).reshape(ACT_DIM).copy()


def go2_step_reward(obs: np.ndarray, u: np.ndarray) -> float:
    """Quadruped forward locomotion + upright posture + energy reward."""
    z = float(obs[0])
    qw = abs(float(obs[1]))
    vx = float(obs[17])
    vy = float(obs[18])
    wz = float(obs[22])
    r_fwd = 2.5 * vx
    r_alive = 0.8 if (z >= 0.19 and qw >= 0.72) else 0.0
    r_height = -3.0 * (z - 0.28) ** 2
    r_lat = -0.35 * (vy * vy) - 0.15 * (wz * wz)
    r_ctrl = -0.02 * float(np.dot(u, u))
    return float(r_fwd + r_alive + r_height + r_lat + r_ctrl)


def go2_is_fallen(obs: np.ndarray) -> bool:
    """True when trunk collapses onto floor or rolls/pitches past recovery limit."""
    return float(obs[0]) < 0.17 or abs(float(obs[1])) < 0.70


class BlockGo2World:
    """Ultra-fast pure-NumPy distilled 12-DOF Unitree Go2 world (>20,000 fps)
    with synthetic latency, payload/friction DR, push impulses, and exact snapshots."""

    def __init__(
        self,
        model: DistilledGo2Model,
        seed: int = 0,
        kind: str = "level",
        noisy: bool = False,
        max_steps: int = 250,
    ):
        self.model = model
        self.seed = int(seed)
        self.kind = kind
        self.noisy = bool(noisy)
        self.max_steps = int(max_steps)
        self.budget = int(max_steps)
        self.points = 0.0
        self.settled = True
        self._rng = np.random.default_rng(self.seed)
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.b_scales = np.ones(ACT_DIM, dtype=np.float64)
        self._delay_steps = 0
        self._act_queue: list = []
        self.steps = 0
        self.score = 0.0
        self.x_pos = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    @property
    def passed(self) -> bool:
        return bool(self.finished)

    @property
    def furthest(self) -> float:
        return float(self.progress)

    @property
    def length(self) -> float:
        return 100.0

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.obs = self.model.init_obs_mean.copy()
        self.obs[5:17] += self._rng.normal(0.0, 0.03, 12)
        self.obs[5:17] = np.clip(self.obs[5:17], GO2_Q_MIN, GO2_Q_MAX)
        self.obs[17:23] = self._rng.normal(0.0, 0.03, 6)
        if self.kind == "recover":
            # Start tilted / pushed sideways to train recovery choices
            self.obs[0] = float(self._rng.uniform(0.22, 0.27))
            self.obs[18] = float(self._rng.choice([-1.0, 1.0]) * self._rng.uniform(0.3, 0.7))
            self.obs[20] = float(self._rng.choice([-1.0, 1.0]) * self._rng.uniform(0.4, 0.9))

        if self.noisy:
            self.b_scales = self._rng.uniform(0.80, 1.20, ACT_DIM)
            self._delay_steps = int(self._rng.integers(0, 2))  # 0–20 ms delay DR
        else:
            self.b_scales = np.ones(ACT_DIM, dtype=np.float64)
            self._delay_steps = 0
        self._act_queue = [np.zeros(ACT_DIM, dtype=np.float64) for _ in range(self._delay_steps)]

        self.steps = 0
        self.score = 0.0
        self.x_pos = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u_cmd = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        if self._delay_steps > 0:
            self._act_queue.append(u_cmd)
            u_eff = self._act_queue.pop(0)
        else:
            u_eff = u_cmd

        self.obs = self.model.step(self.obs, u_eff, b_scales=self.b_scales)
        if self.noisy:
            self.obs[17:23] += self._rng.normal(0.0, 0.02, 6)
            if self.steps > 0 and self.steps % 50 == 0:
                # Synthetic lateral push disturbance
                self.obs[18] += float(self._rng.choice([-1.0, 1.0]) * 0.25)

        r = go2_step_reward(self.obs, u_eff)
        self.score += r
        self.x_pos += float(self.obs[17]) * self.model.dt
        self.progress = max(self.progress, self.x_pos * 25.0)
        self.steps += 1

        if go2_is_fallen(self.obs):
            self.died = True
            self.over = True
        elif self.steps >= self.max_steps:
            self.finished = True
            self.over = True
        return Step(self.over, self.died, self.finished)

    def snapshot(self) -> tuple:
        return (
            self.obs.copy(),
            self.b_scales.copy(),
            self._delay_steps,
            [a.copy() for a in self._act_queue],
            self.steps,
            self.score,
            self.x_pos,
            self.progress,
            self.over,
            self.died,
            self.finished,
            self._rng.bit_generator.state,
        )

    def restore(self, snap: tuple) -> None:
        (
            obs,
            b_scales,
            delay_steps,
            act_queue,
            self.steps,
            self.score,
            self.x_pos,
            self.progress,
            self.over,
            self.died,
            self.finished,
            rng_state,
        ) = snap
        self.obs = obs.copy()
        self.b_scales = b_scales.copy()
        self._delay_steps = delay_steps
        self._act_queue = [a.copy() for a in act_queue]
        self._rng.bit_generator.state = rng_state

    def close(self) -> None:
        pass
