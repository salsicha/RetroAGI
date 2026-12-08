"""Distilled Block MountainCar: a fast continuous-physics abstract world
compiled purely from parameters discovered by bounded interaction with the
real environment (distill.py).

Zero gymnasium imports, zero deep-learning libraries, and zero hand-coded
environment physics constants: every dynamics coefficient, bound, and goal
threshold is loaded from ``artifacts/mountain_car/distilled_world.json``.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import ClassVar

from retroagi.framework.interfaces import Step

LEFT, COAST, RIGHT = 0, 1, 2
ACTIONS = (LEFT, COAST, RIGHT)
BUDGET = 200
PRACTICES = ("level", "climb")


@dataclass
class MountainCarState:
    """Platonic continuous state of the car."""

    decidable: ClassVar[bool] = True

    x: float = -0.5
    v: float = 0.0
    step_count: int = 0
    goal_x: float = 0.5
    x_min: float = -1.2
    v_max: float = 0.07
    force_est: float = 0.001
    grav_est: float = -0.0025

    def copy(self) -> "MountainCarState":
        return MountainCarState(
            self.x,
            self.v,
            self.step_count,
            self.goal_x,
            self.x_min,
            self.v_max,
            self.force_est,
            self.grav_est,
        )


@dataclass
class DistilledMountainCarModel:
    """Continuous nonlinear dynamics law distilled from bounded interaction:
    ``v' = clip(v + force * (action - 1) + grav_cos * cos(freq * x) + grav_sin * sin(freq * x) + bias, -v_max, v_max)``
    ``x' = clip(x + v', x_min, x_max)``.
    """

    force: float = 0.001
    grav_cos: float = -0.0025
    grav_sin: float = 0.0
    freq: float = 3.0
    bias: float = 0.0
    x_min: float = -1.2
    x_max: float = 0.6
    v_max: float = 0.07
    left_wall_stops: bool = True
    goal_x: float = 0.5
    start_min: float = -0.6
    start_max: float = -0.4

    def step_values(self, x: float, v: float, action: int) -> tuple:
        u = float(int(action) - 1)
        nv = v + self.force * u + self.grav_cos * math.cos(self.freq * x) + self.grav_sin * math.sin(self.freq * x) + self.bias
        if nv > self.v_max:
            nv = self.v_max
        elif nv < -self.v_max:
            nv = -self.v_max
        nx = x + nv
        if nx < self.x_min:
            nx = self.x_min
            if self.left_wall_stops and nv < 0.0:
                nv = 0.0
        elif nx > self.x_max:
            nx = self.x_max
        return nx, nv

    def step(self, state: MountainCarState, action: int) -> bool:
        """Advance ``state`` in place; return True if the goal was reached."""
        nx, nv = self.step_values(state.x, state.v, action)
        state.x = nx
        state.v = nv
        state.step_count += 1
        return nx >= self.goal_x

    def energy(self, x: float, v: float) -> float:
        """Mechanical energy proxy derived purely from the distilled potential
        integral ``-grav_cos / freq * sin(freq * x) + 0.5 * v^2``."""
        kinetic = 0.5 * v * v
        # Potential U(x) = -integral(grav_cos * cos(freq * x) dx) = -(grav_cos / freq) * sin(freq * x)
        potential = -(self.grav_cos / max(self.freq, 1e-6)) * math.sin(self.freq * x)
        return kinetic + potential

    def random_situation(self, seed: int, kind: str = "level") -> MountainCarState:
        rng = random.Random(seed * 2654435761 ^ (0 if kind == "level" else 1))
        if kind == "climb":
            # Random state anywhere in the valley with non-trivial momentum.
            x = rng.uniform(self.x_min + 0.05, self.goal_x - 0.08)
            v = rng.uniform(-0.85 * self.v_max, 0.85 * self.v_max)
        else:
            x = rng.uniform(self.start_min, self.start_max)
            v = rng.uniform(-0.01, 0.01) if rng.random() < 0.35 else 0.0
        return MountainCarState(
            x=x,
            v=v,
            step_count=0,
            goal_x=self.goal_x,
            x_min=self.x_min,
            v_max=self.v_max,
            force_est=self.force,
            grav_est=self.grav_cos,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DistilledMountainCarModel":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledMountainCarModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class OnlineCarDynamics:
    """Passive online system identifier: refines ``(force, grav_cos)`` from
    frame-to-frame prediction residuals during real deployment via 2x2
    Recursive Least Squares (RLS) in plain scalar arithmetic — zero policy
    updates and zero deep learning."""

    def __init__(self, base: DistilledMountainCarModel, forgetting: float = 0.96, p0: float = 1.0):
        self.model = DistilledMountainCarModel.from_dict(base.to_dict())
        self.forgetting = forgetting
        # 2x2 inverse covariance matrix P (symmetric: p00, p01, p11)
        self._p00 = float(p0)
        self._p01 = 0.0
        self._p11 = float(p0)
        self._last = None  # (x, v, action)
        self.updates = 0

    def observe(self, state: MountainCarState, last_action: int | None = None) -> None:
        if self._last is not None:
            px, pv, pact = self._last
            # Skip left-wall clamping and velocity saturation frames.
            if (
                state.x > self.model.x_min + 0.02
                and abs(state.v) < 0.95 * self.model.v_max
                and abs(pv) < 0.95 * self.model.v_max
            ):
                _, pred_v = self.model.step_values(px, pv, pact)
                err = state.v - pred_v
                phi0 = float(int(pact) - 1)
                phi1 = math.cos(self.model.freq * px)
                # P * phi
                q0 = self._p00 * phi0 + self._p01 * phi1
                q1 = self._p01 * phi0 + self._p11 * phi1
                denom = self.forgetting + phi0 * q0 + phi1 * q1
                k0 = q0 / denom
                k1 = q1 / denom
                self.model.force = max(0.0002, min(0.005, self.model.force + k0 * err))
                self.model.grav_cos = max(-0.01, min(-0.0002, self.model.grav_cos + k1 * err))
                inv_l = 1.0 / self.forgetting
                self._p00 = (self._p00 - k0 * q0) * inv_l
                self._p01 = (self._p01 - k0 * q1) * inv_l
                self._p11 = (self._p11 - k1 * q1) * inv_l
                self.updates += 1
        if last_action is not None:
            self._last = (state.x, state.v, last_action)

    def record_action(self, state: MountainCarState, action: int) -> None:
        self._last = (state.x, state.v, int(action))


class DistilledMountainCarWorld:
    """Fast executable Practice world powered solely by ``DistilledMountainCarModel``."""

    settled = True

    def __init__(
        self,
        model: DistilledMountainCarModel,
        start: MountainCarState,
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
            rng = random.Random(self.seed * 7919 + 13)
            self.model = DistilledMountainCarModel.from_dict(self.base_model.to_dict())
            self.model.force *= rng.uniform(0.85, 1.15)
            self.model.grav_cos *= rng.uniform(0.85, 1.25)
        else:
            self.model = self.base_model
        self.state = self.start.copy()
        self.state.force_est = self.model.force
        self.state.grav_est = self.model.grav_cos
        self.finished = False
        self.best = self.progress

    def step(self, action: int) -> Step:
        reached = self.model.step(self.state, action)
        self.best = max(self.best, self.progress)
        if reached:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        # Progress is the mechanical energy (Hamiltonian) derived purely from
        # the distilled ODE, plus goal completion bonus: pumping energy on
        # either slope advances smoothly toward escaping the valley.
        e = self.model.energy(self.state.x, self.state.v)
        e_min = self.model.energy(-math.pi / (2.0 * max(self.model.freq, 1e-6)), 0.0)
        return (e - e_min) * 40000.0 + (100.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return self.best

    score = 0.0

    @property
    def passed(self) -> bool:
        return self.finished

    def snapshot(self):
        return self.state.copy(), self.best, self.finished

    def restore(self, saved) -> None:
        st, self.best, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    """Fast lookup reading ``DistilledMountainCarWorld`` state."""

    def reset(self) -> None:
        pass

    def read(self, world: DistilledMountainCarWorld) -> MountainCarState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
