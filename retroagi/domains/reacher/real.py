"""Real MuJoCo ``Reacher-v5`` wrapper with ``Standard`` and ``Perturbed``
(+50% link mass, +40% joint damping) levels plus clean & noisy sensor sources."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Step

from .distilled_world import MAX_STEPS, SOLVE_DIST, SOLVE_HOLD_STEPS, DistilledReacherModel, ReacherState


class RealReacherWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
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
