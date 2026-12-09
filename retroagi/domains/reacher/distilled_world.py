"""Distilled Block Reacher: a fast, pure-arithmetic 2-DOF articulated robot
arm compiled from bounded interaction with real MuJoCo ``Reacher-v5``
(zero mujoco, zero gymnasium, zero deep-learning imports).

Includes:
- ``DistilledReacherModel``: distilled link lengths ``(l1, l2)`` and coupled
  2-DOF joint-velocity update identified from interaction.
- ``OnlineReacherDynamics``: passive per-joint 2x2 Recursive Least Squares
  online ID refining ``(damping_i, gain_i)`` live from step-to-step residuals.
- ``DistilledReacherWorld`` & ``TruthSource`` implementing ``Practice`` and
  ``StateSource`` with exact ``snapshot()`` / ``restore()``.
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step

PRACTICES = ("level", "hold")
SOLVE_DIST = 0.025
SOLVE_HOLD_STEPS = 8
MAX_STEPS = 50


def _wrap_angle(a: float) -> float:
    return ((a + math.pi) % (2.0 * math.pi)) - math.pi


def _basis(q2: float, dq1: float, dq2: float, u1: float, u2: float) -> np.ndarray:
    """Compact 10-term physical manipulator basis for 2-DOF planar arm:
    velocity damping, direct/cross torque, cos(q2)-modulated inertia coupling,
    and sin(q2)-modulated Coriolis/centrifugal forces."""
    c2 = math.cos(q2)
    s2 = math.sin(q2)
    return np.array(
        [
            dq1,
            dq2,
            u1,
            u2,
            c2 * dq1,
            c2 * dq2,
            c2 * u1,
            c2 * u2,
            s2 * dq2 * (2.0 * dq1 + dq2),
            s2 * dq1 * dq1,
        ],
        dtype=np.float64,
    )


@dataclass
class ReacherState:
    q1: float
    q2: float
    dq1: float
    dq2: float
    tx: float
    ty: float
    step_count: int = 0
    hold_steps: int = 0
    # Active per-joint online-identified (damping_scale, torque_gain_scale)
    d1_scale: float = 1.0
    d2_scale: float = 1.0
    b1_scale: float = 1.0
    b2_scale: float = 1.0
    l1: float = 0.1
    l2: float = 0.11
    dt: float = 0.02
    u_max: float = 1.0
    decidable: bool = True

    def copy(self) -> "ReacherState":
        return ReacherState(
            self.q1,
            self.q2,
            self.dq1,
            self.dq2,
            self.tx,
            self.ty,
            self.step_count,
            self.hold_steps,
            self.d1_scale,
            self.d2_scale,
            self.b1_scale,
            self.b2_scale,
            self.l1,
            self.l2,
            self.dt,
            self.u_max,
            self.decidable,
        )

    def tip(self) -> Tuple[float, float]:
        x = self.l1 * math.cos(self.q1) + self.l2 * math.cos(self.q1 + self.q2)
        y = self.l1 * math.sin(self.q1) + self.l2 * math.sin(self.q1 + self.q2)
        return x, y

    def dist(self) -> float:
        x, y = self.tip()
        return math.hypot(x - self.tx, y - self.ty)


@dataclass
class DistilledReacherModel:
    """Factored 2-DOF manipulator kinematics & dynamics distilled from real
    MuJoCo ``Reacher-v5``."""

    l1: float = 0.1000
    l2: float = 0.1100
    dt: float = 0.0200
    u_max: float = 1.0
    # 10x2 regression weights mapping _basis(q2, dq1, dq2, u1, u2) -> (ddq1, ddq2)
    coef: List[List[float]] = field(
        default_factory=lambda: [
            [-0.45, 0.0],
            [0.0, -0.45],
            [4.0, 0.0],
            [0.0, 4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    # Effective nominal gains (extracted from coef rows 0..3 for fast controller)
    b1_nom: float = 4.0
    b2_nom: float = 4.0
    d1_nom: float = 0.45
    d2_nom: float = 0.45

    def __post_init__(self):
        self._W = np.asarray(self.coef, dtype=np.float64)

    def fk(self, q1: float, q2: float) -> Tuple[float, float]:
        return (
            self.l1 * math.cos(q1) + self.l2 * math.cos(q1 + q2),
            self.l1 * math.sin(q1) + self.l2 * math.sin(q1 + q2),
        )

    def ik(self, tx: float, ty: float, elbow: int = 1) -> Tuple[float, float]:
        """Exact analytical 2-link inverse kinematics from distilled ``(l1, l2)``.
        ``elbow = +1`` gives elbow-up (q2 >= 0); ``elbow = -1`` gives elbow-down (q2 <= 0)."""
        r2 = tx * tx + ty * ty
        r = math.sqrt(max(r2, 1e-12))
        r_max = (self.l1 + self.l2) * 0.995
        r_min = abs(self.l1 - self.l2) * 1.005
        if r > r_max:
            scale = r_max / r
            tx, ty = tx * scale, ty * scale
            r2 = tx * tx + ty * ty
        elif r < r_min:
            scale = r_min / r
            tx, ty = tx * scale, ty * scale
            r2 = tx * tx + ty * ty
        cos_q2 = (r2 - self.l1 * self.l1 - self.l2 * self.l2) / max(2.0 * self.l1 * self.l2, 1e-9)
        cos_q2 = max(-1.0, min(1.0, cos_q2))
        q2 = math.acos(cos_q2) * (1.0 if elbow >= 0 else -1.0)
        k1 = self.l1 + self.l2 * math.cos(q2)
        k2 = self.l2 * math.sin(q2)
        q1 = math.atan2(ty, tx) - math.atan2(k2, k1)
        return _wrap_angle(q1), _wrap_angle(q2)

    def step_values(
        self,
        q1: float,
        q2: float,
        dq1: float,
        dq2: float,
        u1: float,
        u2: float,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> Tuple[float, float, float, float]:
        u1 = max(-self.u_max, min(self.u_max, float(u1)))
        u2 = max(-self.u_max, min(self.u_max, float(u2)))
        phi = _basis(q2, dq1, dq2, u1, u2)
        W = self._W
        # Separate damping rows (0,1,4,5) from torque/inertia rows (2,3,6,7,8,9) for physics DR.
        ddq = phi @ W
        if mass_scale != 1.0 or damp_scale != 1.0:
            damp_part = phi[0] * W[0] + phi[1] * W[1] + phi[4] * W[4] + phi[5] * W[5]
            ctrl_part = ddq - damp_part
            ddq = (damp_scale / mass_scale) * damp_part + (1.0 / mass_scale) * ctrl_part
        ndq1 = max(-25.0, min(25.0, dq1 + float(ddq[0])))
        ndq2 = max(-25.0, min(25.0, dq2 + float(ddq[1])))
        nq1 = _wrap_angle(q1 + 0.5 * (dq1 + ndq1) * self.dt)
        nq2 = _wrap_angle(q2 + 0.5 * (dq2 + ndq2) * self.dt)
        return nq1, nq2, ndq1, ndq2

    def step(
        self,
        state: ReacherState,
        action,
        mass_scale: float = 1.0,
        damp_scale: float = 1.0,
    ) -> float:
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        u1 = float(arr[0])
        u2 = float(arr[1]) if len(arr) > 1 else 0.0
        nq1, nq2, ndq1, ndq2 = self.step_values(
            state.q1, state.q2, state.dq1, state.dq2, u1, u2, mass_scale=mass_scale, damp_scale=damp_scale
        )
        state.q1, state.q2, state.dq1, state.dq2 = nq1, nq2, ndq1, ndq2
        state.step_count += 1
        d = state.dist()
        if d < SOLVE_DIST:
            state.hold_steps += 1
        else:
            state.hold_steps = 0
        return -d - (u1 * u1 + u2 * u2)

    def random_situation(self, seed: int, kind: str = "level") -> ReacherState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        # Uniform random target inside annular workspace [0.05, 0.195] matching Reacher-v5.
        while True:
            tx = rng.uniform(-0.2, 0.2)
            ty = rng.uniform(-0.2, 0.2)
            r = math.hypot(tx, ty)
            if 0.04 <= r <= (self.l1 + self.l2) * 0.95:
                break
        if kind == "hold":
            # Start near the target (testing precision stabilization & low-torque holding).
            q1, q2 = self.ik(tx, ty, elbow=1 if (seed % 2 == 0) else -1)
            q1 = _wrap_angle(q1 + rng.uniform(-0.25, 0.25))
            q2 = _wrap_angle(q2 + rng.uniform(-0.25, 0.25))
            dq1, dq2 = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        else:
            q1 = rng.uniform(-math.pi, math.pi)
            q2 = rng.uniform(-2.6, 2.6)
            dq1 = rng.uniform(-0.2, 0.2)
            dq2 = rng.uniform(-0.2, 0.2)
        return ReacherState(
            q1=q1,
            q2=q2,
            dq1=dq1,
            dq2=dq2,
            tx=tx,
            ty=ty,
            l1=self.l1,
            l2=self.l2,
            dt=self.dt,
            u_max=self.u_max,
        )

    def to_dict(self) -> dict:
        return {
            "l1": float(self.l1),
            "l2": float(self.l2),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "coef": [[float(v) for v in row] for row in self._W.tolist()],
            "b1_nom": float(self.b1_nom),
            "b2_nom": float(self.b2_nom),
            "d1_nom": float(self.d1_nom),
            "d2_nom": float(self.d2_nom),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledReacherModel":
        return cls(**data)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledReacherModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineReacherDynamics:
    """Passive per-joint 2x2 Recursive Least Squares online dynamics ID
    refining ``(damping_scale, torque_gain_scale)`` for both robot joints live
    from step-to-step velocity residuals (zero policy updates, zero PyTorch)."""

    def __init__(self, prior: DistilledReacherModel, lam: float = 0.96):
        self.prior = prior
        self.lam = lam
        self.theta = [np.array([1.0, 1.0], dtype=np.float64) for _ in range(2)]  # [damp_s, gain_s]
        self.P = [np.eye(2, dtype=np.float64) * 0.25 for _ in range(2)]
        self.prev_state: ReacherState | None = None
        self.prev_action: np.ndarray | None = None
        self.updates = 0

    def observe(self, state: ReacherState) -> None:
        if self.prev_state is not None and self.prev_action is not None:
            ps = self.prev_state
            u1, u2 = float(self.prev_action[0]), float(self.prev_action[1])
            phi = _basis(ps.q2, ps.dq1, ps.dq2, u1, u2)
            W = self.prior._W
            damp_pred = phi[0] * W[0] + phi[1] * W[1] + phi[4] * W[4] + phi[5] * W[5]
            ctrl_pred = (phi @ W) - damp_pred
            obs_ddq = (state.dq1 - ps.dq1, state.dq2 - ps.dq2)
            for j in range(2):
                x = np.array([float(damp_pred[j]), float(ctrl_pred[j])], dtype=np.float64)
                if float(x @ x) < 1e-4:
                    continue
                y = float(obs_ddq[j])
                Px = self.P[j] @ x
                denom = self.lam + float(x @ Px)
                k = Px / max(denom, 1e-9)
                err = y - float(x @ self.theta[j])
                self.theta[j] = np.clip(self.theta[j] + k * err, [0.35, 0.35], [2.5, 2.5])
                self.P[j] = (self.P[j] - np.outer(k, Px)) / self.lam
            self.updates += 1
        state.d1_scale = float(self.theta[0][0])
        state.b1_scale = float(self.theta[0][1])
        state.d2_scale = float(self.theta[1][0])
        state.b2_scale = float(self.theta[1][1])

    def record_action(self, state: ReacherState, action) -> None:
        self.prev_state = state.copy()
        self.prev_action = np.asarray(action, dtype=np.float64).reshape(2).copy()


class DistilledReacherWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(
        self,
        model: DistilledReacherModel,
        start: ReacherState,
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
            rng = random.Random(seed * 7919 + 13)
            self.mass_scale = rng.uniform(0.75, 1.65)
            self.damp_scale = rng.uniform(0.75, 1.55)
        else:
            self.mass_scale = 1.0
            self.damp_scale = 1.0
        self.budget = MAX_STEPS
        self.state = start.copy()
        self.total_reward = 0.0
        self.best_dist = start.dist()
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.total_reward = 0.0
        self.best_dist = self.state.dist()
        self.finished = False

    def step(self, action) -> Step:
        r = self.model.step(self.state, action, mass_scale=self.mass_scale, damp_scale=self.damp_scale)
        self.total_reward += r
        d = self.state.dist()
        self.best_dist = min(self.best_dist, d)
        if self.state.hold_steps >= SOLVE_HOLD_STEPS:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= MAX_STEPS:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        return (0.40 - self.state.dist()) * 100.0 + self.state.hold_steps * 5.0 + (80.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return (0.40 - self.best_dist) * 100.0 + (80.0 if self.finished else 0.0)

    @property
    def score(self) -> float:
        return self.total_reward

    @property
    def passed(self) -> bool:
        return self.kind == "hold" and (self.finished or self.state.hold_steps >= 4)

    def snapshot(self):
        return self.state.copy(), self.total_reward, self.best_dist, self.finished

    def restore(self, saved) -> None:
        st, self.total_reward, self.best_dist, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledReacherWorld) -> ReacherState:
        return world.state.copy()

    def acted(self, action) -> None:
        pass
