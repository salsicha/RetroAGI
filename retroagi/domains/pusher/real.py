"""Real MuJoCo ``Pusher-v5`` wrapper with ``Standard`` and ``Perturbed``
(+35% arm & object mass, +40% joint damping) levels plus clean & noisy sources."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Step

from .distilled_world import MAX_STEPS, SOLVE_DIST, DistilledPusherModel, PusherState


class RealPusherWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        self.env = gym.make("Pusher-v5")
        if level == "Perturbed":
            self.env.unwrapped.model.body_mass[1:] *= 1.35
            self.env.unwrapped.model.body_inertia[1:] *= 1.35
            self.env.unwrapped.model.dof_damping[:] *= 1.40
        self.obs = None
        self.steps = 0
        self.total_reward = 0.0
        self.min_dist = 1.0
        self.finished = False
        self._seed = RealPusherWorld._next_seed
        RealPusherWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 41 + 13)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps = 0
        self.total_reward = 0.0
        d = self.obs[17:20] - self.obs[20:23]
        self.min_dist = float(math.sqrt(float(np.dot(d, d))))
        self.finished = False

    def step(self, action) -> Step:
        u = np.asarray(action, dtype=np.float32).reshape(7)
        obs, reward, term, trunc, _ = self.env.step(u)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps += 1
        self.total_reward += float(reward)
        d_vec = self.obs[17:20] - self.obs[20:23]
        d = float(math.sqrt(float(np.dot(d_vec, d_vec))))
        self.min_dist = min(self.min_dist, d)
        if term or trunc or self.steps >= MAX_STEPS:
            self.finished = d <= SOLVE_DIST or self.min_dist <= SOLVE_DIST
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        d_vec = self.obs[17:20] - self.obs[20:23]
        d = float(math.sqrt(float(np.dot(d_vec, d_vec))))
        return float((0.80 - d) * 80.0 + (40.0 if self.finished else 0.0))

    @property
    def furthest(self) -> float:
        return float((0.80 - self.min_dist) * 80.0 + (40.0 if self.finished else 0.0))

    @property
    def score(self) -> float:
        return float(self.total_reward)

    def close(self) -> None:
        self.env.close()


class SensorSource:
    def __init__(self, model: DistilledPusherModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(71234)

    def read(self, world: RealPusherWorld) -> PusherState:
        obs = world.obs.copy()
        if self.noisy:
            obs[:7] += np.array([self.rng.gauss(0.0, 0.015) for _ in range(7)])
            obs[7:14] += np.array([self.rng.gauss(0.0, 0.05) for _ in range(7)])
            obs[14:20] += np.array([self.rng.gauss(0.0, 0.004) for _ in range(6)])
        return PusherState(
            obs=obs, step_count=world.steps, u_max=self.model.u_max, dt=self.model.dt
        )

    def acted(self, action) -> None:
        pass
