"""Real 17-DOF 3D MuJoCo ``Humanoid-v5`` wrapper with ``Standard`` and
``Perturbed`` (+20% body mass, +30% joint damping) levels plus clean & noisy
sensor sources."""

import random

import numpy as np

from retroagi.framework.interfaces import Step

from .distilled_world import ACT_DIM, MAX_STEPS, OBS_DIM, DistilledHumanoidModel, HumanoidState


class RealHumanoidWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        self.env = gym.make("Humanoid-v5")
        if level == "Perturbed":
            self.env.unwrapped.model.body_mass[1:] *= 1.20
            self.env.unwrapped.model.body_inertia[1:] *= 1.20
            self.env.unwrapped.model.dof_damping[6:23] *= 1.30
        self.obs = None
        self.steps = 0
        self.x_pos = 0.0
        self.best_x = 0.0
        self.total_reward = 0.0
        self.finished = False
        self._seed = RealHumanoidWorld._next_seed
        RealHumanoidWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 79 + 17)
        self.obs = np.asarray(obs[:OBS_DIM], dtype=np.float64)
        self.steps = 0
        self.x_pos = float(self.env.unwrapped.data.qpos[0])
        self.best_x = self.x_pos
        self.total_reward = 0.0
        self.finished = False

    def step(self, action) -> Step:
        u = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        obs, reward, terminated, truncated, _ = self.env.step(u)
        self.obs = np.asarray(obs[:OBS_DIM], dtype=np.float64)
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
        return self.x_pos * 25.0 + self.steps * 1.0

    @property
    def furthest(self) -> float:
        return self.best_x * 25.0 + self.steps * 1.0

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class SensorSource:
    def __init__(self, model: DistilledHumanoidModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(61617)

    def read(self, world: RealHumanoidWorld) -> HumanoidState:
        obs = world.obs.copy()
        if self.noisy:
            for k in range(22):
                obs[k] += self.rng.gauss(0.0, 0.006)
            for k in range(22, OBS_DIM):
                obs[k] += self.rng.gauss(0.0, 0.04)
        return HumanoidState(
            obs=obs,
            x_pos=world.x_pos,
            step_count=world.steps,
            u_max=self.model.u_max,
            dt=self.model.dt,
        )

    def acted(self, action) -> None:
        pass
