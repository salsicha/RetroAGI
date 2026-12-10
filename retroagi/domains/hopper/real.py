"""Real MuJoCo ``Hopper-v5`` wrapper with ``Standard`` and ``Perturbed``
(+25% body mass, +35% joint damping) levels plus clean & noisy sensor sources."""

import random

import numpy as np

from retroagi.framework.interfaces import Step

from .distilled_world import ACT_DIM, MAX_STEPS, DistilledHopperModel, HopperState


class RealHopperWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        self.env = gym.make("Hopper-v5")
        if level == "Perturbed":
            # +25% body mass & +35% joint damping -> tests online 3-channel RLS ID!
            self.env.unwrapped.model.body_mass[1:] *= 1.25
            self.env.unwrapped.model.body_inertia[1:] *= 1.25
            self.env.unwrapped.model.dof_damping[3:6] *= 1.35
        self.obs = None
        self.steps = 0
        self.x_pos = 0.0
        self.best_x = 0.0
        self.total_reward = 0.0
        self.finished = False
        self._seed = RealHopperWorld._next_seed
        RealHopperWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 41 + 5)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps = 0
        self.x_pos = float(self.env.unwrapped.data.qpos[0])
        self.best_x = self.x_pos
        self.total_reward = 0.0
        self.finished = False

    def step(self, action) -> Step:
        u = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        obs, reward, terminated, truncated, _ = self.env.step(u)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps += 1
        self.x_pos = float(self.env.unwrapped.data.qpos[0])
        self.best_x = max(self.best_x, self.x_pos)
        self.total_reward += float(reward)
        if terminated:
            return Step(over=True, died=True, finished=False)
        if truncated or self.steps >= MAX_STEPS:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    @property
    def progress(self) -> float:
        return self.x_pos * 100.0 + self.steps * 0.4 + (80.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return self.best_x * 100.0 + self.steps * 0.4 + (80.0 if self.finished else 0.0)

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class SensorSource:
    def __init__(self, model: DistilledHopperModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(42424)

    def read(self, world: RealHopperWorld) -> HopperState:
        obs = world.obs.copy()
        if self.noisy:
            for k in range(5):
                obs[k] += self.rng.gauss(0.0, 0.004)
            for k in range(5, 11):
                obs[k] += self.rng.gauss(0.0, 0.03)
        return HopperState(
            obs=obs,
            x_pos=world.x_pos,
            step_count=world.steps,
            u_max=self.model.u_max,
            dt=self.model.dt,
        )

    def acted(self, action) -> None:
        pass
