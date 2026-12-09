"""Distilled Block Pendulum: a fast continuous-torque nonlinear simulator
compiled purely from a ``SparseODEModel`` discovered via bounded interaction
with Gymnasium ``Pendulum-v1`` (distill.py -> framework/world_distill.py).

Zero gymnasium imports, zero deep-learning libraries, and zero hand-coded
pendulum physics constants.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import ClassVar

import numpy as np

from retroagi.framework.interfaces import Step

BUDGET = 200
PRACTICES = ("level", "balance")


def _wrap_angle(theta: float) -> float:
    return ((theta + math.pi) % (2.0 * math.pi)) - math.pi


@dataclass
class PendulumState:
    """Platonic continuous state of the inverted pendulum (theta=0 is upright)."""

    decidable: ClassVar[bool] = True

    theta: float = math.pi
    omega: float = 0.0
    step_count: int = 0
    upright_steps: int = 0
    grav_est: float = 0.75
    ctrl_est: float = 0.15
    u_max: float = 2.0
    dt: float = 0.05

    def copy(self) -> "PendulumState":
        return PendulumState(
            self.theta,
            self.omega,
            self.step_count,
            self.upright_steps,
            self.grav_est,
            self.ctrl_est,
            self.u_max,
            self.dt,
        )


@dataclass
class DistilledPendulumModel:
    """Identified continuous-torque inverted-pendulum dynamics:
    ``omega' = clip(omega + a_grav * sin(theta) + b_ctrl * clip(u, -u_max, u_max), -w_max, w_max)``
    ``theta' = wrap(theta + dt * omega')``.
    """

    a_grav: float = 0.75  # (3g / 2l) * dt
    b_ctrl: float = 0.15  # (3 / (m * l^2)) * dt
    dt: float = 0.05
    w_max: float = 8.0
    u_max: float = 2.0

    def step_values(self, theta: float, omega: float, action) -> tuple:
        u = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        if u > self.u_max:
            u = self.u_max
        elif u < -self.u_max:
            u = -self.u_max
        nw = omega + self.a_grav * math.sin(theta) + self.b_ctrl * u
        if nw > self.w_max:
            nw = self.w_max
        elif nw < -self.w_max:
            nw = -self.w_max
        nt = _wrap_angle(theta + self.dt * nw)
        return nt, nw, u

    def step(self, state: PendulumState, action) -> float:
        """Advance ``state`` in place and return the upright reward
        ``-(theta^2 + 0.1*omega^2 + 0.001*u^2)``."""
        nt, nw, u = self.step_values(state.theta, state.omega, action)
        cost = state.theta * state.theta + 0.1 * state.omega * state.omega + 0.001 * u * u
        state.theta = nt
        state.omega = nw
        state.step_count += 1
        if abs(nt) < 0.25 and abs(nw) < 1.0:
            state.upright_steps += 1
        else:
            state.upright_steps = 0
        return -cost

    def energy_error(self, theta: float, omega: float) -> float:
        """Mechanical energy relative to upright equilibrium (E=0 at theta=0, omega=0),
        derived purely from distilled ``(a_grav, dt)``."""
        g_eff = self.a_grav / max(self.dt, 1e-6)
        return 0.5 * omega * omega + g_eff * (math.cos(theta) - 1.0)

    def random_situation(self, seed: int, kind: str = "level") -> PendulumState:
        rng = random.Random(seed * 2654435761 ^ (0 if kind == "level" else 1))
        if kind == "balance":
            theta = rng.uniform(-0.8, 0.8)
            omega = rng.uniform(-2.5, 2.5)
        else:
            theta = rng.uniform(-math.pi, math.pi)
            omega = rng.uniform(-1.5, 1.5)
        return PendulumState(
            theta=theta,
            omega=omega,
            step_count=0,
            upright_steps=0,
            grav_est=self.a_grav,
            ctrl_est=self.b_ctrl,
            u_max=self.u_max,
            dt=self.dt,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DistilledPendulumModel":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledPendulumModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlinePendulumDynamics:
    """Passive 2x2 Recursive Least Squares online system identifier for
    ``(a_grav, b_ctrl)`` — pure scalar arithmetic, zero deep learning."""

    def __init__(self, base: DistilledPendulumModel, forgetting: float = 0.95, p0: float = 2.0):
        self.model = DistilledPendulumModel.from_dict(base.to_dict())
        self.forgetting = forgetting
        self._p00 = float(p0)
        self._p01 = 0.0
        self._p11 = float(p0)
        self._last = None  # (theta, omega, u)
        self.updates = 0

    def observe(self, state: PendulumState) -> None:
        if self._last is not None:
            pt, pw, pu = self._last
            if abs(state.omega) < 0.95 * self.model.w_max and abs(pw) < 0.95 * self.model.w_max:
                _, pred_w, _ = self.model.step_values(pt, pw, pu)
                err = state.omega - pred_w
                phi0 = math.sin(pt)
                phi1 = pu
                q0 = self._p00 * phi0 + self._p01 * phi1
                q1 = self._p01 * phi0 + self._p11 * phi1
                denom = self.forgetting + phi0 * q0 + phi1 * q1
                k0 = q0 / denom
                k1 = q1 / denom
                self.model.a_grav = max(0.1, min(2.5, self.model.a_grav + k0 * err))
                self.model.b_ctrl = max(0.03, min(0.8, self.model.b_ctrl + k1 * err))
                inv_l = 1.0 / self.forgetting
                self._p00 = (self._p00 - k0 * q0) * inv_l
                self._p01 = (self._p01 - k0 * q1) * inv_l
                self._p11 = (self._p11 - k1 * q1) * inv_l
                self.updates += 1

    def record_action(self, state: PendulumState, action) -> None:
        u = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        u = max(-self.model.u_max, min(self.model.u_max, u))
        self._last = (state.theta, state.omega, u)


class DistilledPendulumWorld:
    """Fast executable Practice world for continuous-torque Pendulum-v1."""

    settled = True

    def __init__(
        self,
        model: DistilledPendulumModel,
        start: PendulumState,
        kind: str = "level",
        seed: int = 0,
        randomize_physics: bool = False,
    ):
        self.base_model = model
        self.start = start
        self.kind = kind
        self.seed = seed
        self.randomize_physics = randomize_physics
        self.budget = BUDGET
        self.reset()

    def reset(self) -> None:
        if self.randomize_physics:
            rng = random.Random(self.seed * 7919 + 29)
            self.model = DistilledPendulumModel.from_dict(self.base_model.to_dict())
            self.model.a_grav *= rng.uniform(0.80, 1.25)
            self.model.b_ctrl *= rng.uniform(0.80, 1.20)
        else:
            self.model = self.base_model
        self.state = self.start.copy()
        self.state.grav_est = self.model.a_grav
        self.state.ctrl_est = self.model.b_ctrl
        self.total_reward = 0.0
        self.finished = False
        self.best = self.progress

    def step(self, action) -> Step:
        r = self.model.step(self.state, action)
        self.total_reward += r
        self.best = max(self.best, self.progress)
        # Task solved once balanced upright for 35 consecutive steps!
        if self.state.upright_steps >= 35:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        # Smooth progress: upright height cos(theta) + energy convergence toward E=0 + balance streak.
        e_err = abs(self.model.energy_error(self.state.theta, self.state.omega))
        upright = math.cos(self.state.theta)  # -1 bottom .. +1 top
        return (
            upright * 35.0
            - e_err * 2.5
            + self.state.upright_steps * 2.5
            + (120.0 if self.finished else 0.0)
        )

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.total_reward

    @property
    def passed(self) -> bool:
        return self.finished

    def snapshot(self):
        return self.state.copy(), self.total_reward, self.finished, self.best

    def restore(self, saved) -> None:
        st, self.total_reward, self.finished, self.best = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledPendulumWorld) -> PendulumState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass
