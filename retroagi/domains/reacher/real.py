"""Real MuJoCo ``Reacher-v5`` wrapper with ``Standard`` and ``Perturbed``
(+50% link mass, +40% joint damping) levels plus clean & noisy sensor sources."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    VisualKinematicsSpec,
    discover_visual_kinematics,
    extract_visual_kinematics,
)

from .distilled_world import (
    MAX_STEPS,
    SOLVE_DIST,
    SOLVE_HOLD_STEPS,
    DistilledReacherModel,
    ReacherState,
)

OVERHEAD_CAMERA_CONFIG = {
    "elevation": -90.0,
    "azimuth": 90.0,
    "distance": 0.72,
    "lookat": np.array([0.0, 0.0, 0.0]),
}


class RealReacherWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        try:
            self.env = gym.make(
                "Reacher-v5",
                render_mode="rgb_array",
                default_camera_config=OVERHEAD_CAMERA_CONFIG,
            )
        except Exception:
            self.env = gym.make("Reacher-v5")
        if level == "Perturbed":
            # +50% link masses & +40% joint damping -> tests online per-joint 2x2 RLS ID!
            self.env.unwrapped.model.body_mass[1:4] *= 1.50
            self.env.unwrapped.model.body_inertia[1:4] *= 1.50
            self.env.unwrapped.model.dof_damping[0:2] *= 1.40
        self.obs = None
        self.steps = 0
        self.hold_steps = 0
        self.total_reward = 0.0
        self.min_dist = 1.0
        self.finished = False
        self._seed = RealReacherWorld._next_seed
        RealReacherWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 37 + 11)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps = 0
        self.hold_steps = 0
        self.total_reward = 0.0
        self.min_dist = float(math.hypot(self.obs[8], self.obs[9]))
        self.finished = False

    def step(self, action) -> Step:
        u = np.asarray(action, dtype=np.float32).reshape(2)
        obs, reward, terminated, truncated, _ = self.env.step(u)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps += 1
        self.total_reward += float(reward)
        d = float(math.hypot(self.obs[8], self.obs[9]))
        self.min_dist = min(self.min_dist, d)
        if d < SOLVE_DIST:
            self.hold_steps += 1
        else:
            self.hold_steps = 0
        if self.hold_steps >= SOLVE_HOLD_STEPS:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if terminated or truncated or self.steps >= MAX_STEPS:
            # Also count solved if end-effector converged inside target radius at horizon.
            if d < SOLVE_DIST:
                self.finished = True
                return Step(over=True, died=False, finished=True)
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        d = float(math.hypot(self.obs[8], self.obs[9]))
        return (0.40 - d) * 100.0 + self.hold_steps * 5.0 + (80.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return (0.40 - self.min_dist) * 100.0 + (80.0 if self.finished else 0.0)

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()

    def render_rgb(self) -> np.ndarray:
        return np.asarray(self.env.render(), dtype=np.uint8)


class SensorSource:
    def __init__(self, model: DistilledReacherModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(98765)

    def read(self, world: RealReacherWorld) -> ReacherState:
        o = world.obs
        q1 = math.atan2(float(o[2]), float(o[0]))
        q2 = math.atan2(float(o[3]), float(o[1]))
        dq1, dq2 = float(o[6]), float(o[7])
        tx, ty = float(o[4]), float(o[5])
        if self.noisy:
            q1 += self.rng.gauss(0.0, 0.015)
            q2 += self.rng.gauss(0.0, 0.015)
            dq1 += self.rng.gauss(0.0, 0.08)
            dq2 += self.rng.gauss(0.0, 0.08)
            tx += self.rng.gauss(0.0, 0.002)
            ty += self.rng.gauss(0.0, 0.002)
        return ReacherState(
            q1=q1,
            q2=q2,
            dq1=dq1,
            dq2=dq2,
            tx=tx,
            ty=ty,
            step_count=world.steps,
            hold_steps=world.hold_steps,
            l1=self.model.l1,
            l2=self.model.l2,
            dt=self.model.dt,
            u_max=self.model.u_max,
        )

    def acted(self, action) -> None:
        pass


class PixelSource:
    """Camera-only overhead RGB-to-platonic source for MuJoCo Reacher-v5
    (zero reads of ``world.obs`` — extracts ``(q1, q2, dq1, dq2, tx, ty)``
    strictly from rendered overhead camera frames via ``discover_visual_kinematics``
    and ``extract_visual_kinematics``)."""

    _spec_cache: VisualKinematicsSpec | None = None

    def __init__(self, model: DistilledReacherModel):
        self.model = model
        self._prev_q1: float | None = None
        self._prev_q2: float | None = None
        self._dq1: float = 0.0
        self._dq2: float = 0.0
        self._tx: float = 0.0
        self._ty: float = 0.0
        self._spec = self._get_spec(model)

    @classmethod
    def _get_spec(cls, model: DistilledReacherModel) -> VisualKinematicsSpec:
        if cls._spec_cache is None:
            import gymnasium as gym

            env = gym.make(
                "Reacher-v5",
                render_mode="rgb_array",
                default_camera_config=OVERHEAD_CAMERA_CONFIG,
            )
            frames = []
            for ep in range(4):
                env.reset(seed=ep * 11 + 3)
                for t in range(20):
                    frames.append(env.render())
                    env.step(np.array([1.0 if ep % 2 == 0 else -1.0, 0.4 * math.sin(t * 0.3)], dtype=np.float32))
            env.close()
            cls._spec_cache = discover_visual_kinematics(
                frames,
                kind="arm_2link",
                link_lengths=(model.l1, model.l2),
            )
        return cls._spec_cache

    def reset(self) -> None:
        self._prev_q1 = None
        self._prev_q2 = None
        self._dq1 = 0.0
        self._dq2 = 0.0
        self._tx = 0.0
        self._ty = 0.0

    def read(self, world: RealReacherWorld) -> ReacherState:
        frame = world.render_rgb()
        kin = extract_visual_kinematics(frame, self._spec)
        q1, q2 = kin["theta1"], kin["theta2"]
        # Target sphere stays fixed within an episode: hold last valid detection when arm occludes it!
        if kin["tgt_valid"] > 0.5 and (self._prev_q1 is None or (abs(self._tx) < 1e-6 and abs(self._ty) < 1e-6)):
            self._tx, self._ty = kin["target_x"], kin["target_y"]
        elif kin["tgt_valid"] > 0.5 and math.hypot(kin["target_x"] - self._tx, kin["target_y"] - self._ty) < 0.03:
            self._tx = 0.7 * self._tx + 0.3 * kin["target_x"]
            self._ty = 0.7 * self._ty + 0.3 * kin["target_y"]

        if self._prev_q1 is not None:
            dq1_raw = math.atan2(math.sin(q1 - self._prev_q1), math.cos(q1 - self._prev_q1)) / self.model.dt
            dq2_raw = math.atan2(math.sin(q2 - self._prev_q2), math.cos(q2 - self._prev_q2)) / self.model.dt
            self._dq1 = float(np.clip(0.5 * self._dq1 + 0.5 * dq1_raw, -12.0, 12.0))
            self._dq2 = float(np.clip(0.5 * self._dq2 + 0.5 * dq2_raw, -12.0, 12.0))
        else:
            self._dq1, self._dq2 = 0.0, 0.0
        self._prev_q1, self._prev_q2 = q1, q2

        return ReacherState(
            q1=q1,
            q2=q2,
            dq1=self._dq1,
            dq2=self._dq2,
            tx=self._tx,
            ty=self._ty,
            step_count=world.steps,
            hold_steps=world.hold_steps,
            l1=self.model.l1,
            l2=self.model.l2,
            dt=self.model.dt,
            u_max=self.model.u_max,
        )

    def acted(self, action) -> None:
        pass
