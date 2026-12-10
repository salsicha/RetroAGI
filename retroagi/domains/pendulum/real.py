"""Real Gymnasium ``Pendulum-v1`` wrapper with ``Standard`` and ``Perturbed``
(+30% real gravity, -15% motor torque authority) levels plus clean & noisy
sensor sources."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    VisualKinematicsSpec,
    discover_visual_kinematics,
    extract_visual_kinematics,
)

from .distilled_world import DistilledPendulumModel, PendulumState


class RealPendulumWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        self.env = gym.make("Pendulum-v1", render_mode="rgb_array")
        if level == "Perturbed":
            # +30% real gravity, +18% pendulum mass -> tests online 2x2 RLS ID!
            self.env.unwrapped.g *= 1.30
            self.env.unwrapped.m *= 1.18
        self.obs = None
        self.steps = 0
        self.upright_steps = 0
        self.total_reward = 0.0
        self.finished = False
        self._seed = RealPendulumWorld._next_seed
        RealPendulumWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 31 + 7)
        self.obs = (float(obs[0]), float(obs[1]), float(obs[2]))
        self.steps = 0
        self.upright_steps = 0
        self.total_reward = 0.0
        self.finished = False

    def step(self, action) -> Step:
        u = np.asarray(action, dtype=np.float32).reshape(1)
        obs, reward, terminated, truncated, _ = self.env.step(u)
        self.obs = (float(obs[0]), float(obs[1]), float(obs[2]))
        self.steps += 1
        self.total_reward += float(reward)
        theta = math.atan2(self.obs[1], self.obs[0])
        if abs(theta) < 0.25 and abs(self.obs[2]) < 1.0:
            self.upright_steps += 1
        else:
            self.upright_steps = 0
        if self.upright_steps >= 35:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if terminated or truncated or self.steps >= 200:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        return self.obs[0] * 35.0 + self.upright_steps * 2.5 + (120.0 if self.finished else 0.0)

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()

    def render_rgb(self) -> np.ndarray:
        return np.asarray(self.env.render(), dtype=np.uint8)


class SensorSource:
    def __init__(self, model: DistilledPendulumModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(54321)

    def read(self, world: RealPendulumWorld) -> PendulumState:
        c, s, w = world.obs
        theta = math.atan2(s, c)
        if self.noisy:
            theta += self.rng.gauss(0.0, 0.03)
            w += self.rng.gauss(0.0, 0.08)
        return PendulumState(
            theta=theta,
            omega=w,
            step_count=world.steps,
            upright_steps=world.upright_steps,
            grav_est=self.model.a_grav,
            ctrl_est=self.model.b_ctrl,
            u_max=self.model.u_max,
            dt=self.model.dt,
        )

    def acted(self, action) -> None:
        pass


class PixelSource:
    """Camera-only RGB-to-platonic source for Pendulum-v1 (zero reads of
    ``world.obs`` — estimates ``(theta, omega)`` strictly from rendered
    RGB frames via ``discover_visual_kinematics`` / ``extract_visual_kinematics``)."""

    _spec_cache: VisualKinematicsSpec | None = None

    def __init__(self, model: DistilledPendulumModel):
        self.model = model
        self._prev_theta: float | None = None
        self._omega: float = 0.0
        self._spec = self._get_spec()

    @classmethod
    def _get_spec(cls) -> VisualKinematicsSpec:
        if cls._spec_cache is None:
            import gymnasium as gym

            env = gym.make("Pendulum-v1", render_mode="rgb_array")
            frames = []
            env.reset(seed=0)
            for t in range(28):
                frames.append(env.render())
                env.step(np.array([1.8 if t < 14 else -1.8], dtype=np.float32))
            env.close()
            cls._spec_cache = discover_visual_kinematics(frames, kind="rotary_1link")
        return cls._spec_cache

    def reset(self) -> None:
        self._prev_theta = None
        self._omega = 0.0

    def read(self, world: RealPendulumWorld) -> PendulumState:
        frame = world.render_rgb()
        kin = extract_visual_kinematics(frame, self._spec)
        theta = kin["theta"] if kin["valid"] > 0.5 else (self._prev_theta or 0.0)
        if self._prev_theta is not None:
            dth = math.atan2(math.sin(theta - self._prev_theta), math.cos(theta - self._prev_theta))
            self._omega = float(np.clip(dth / self.model.dt, -8.0, 8.0))
        else:
            self._omega = 0.0
        self._prev_theta = theta
        return PendulumState(
            theta=theta,
            omega=self._omega,
            step_count=world.steps,
            upright_steps=world.upright_steps,
            grav_est=self.model.a_grav,
            ctrl_est=self.model.b_ctrl,
            u_max=self.model.u_max,
            dt=self.model.dt,
        )

    def acted(self, action) -> None:
        pass
