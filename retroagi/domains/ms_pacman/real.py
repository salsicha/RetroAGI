"""Real Atari 2600 Ms. Pac-Man (``ALE/MsPacman-v5``) wrapper & zero-RAM raw-RGB
``PixelSource`` powered directly by unified ``framework/world_distill.discover_pixel_world``
and ``extract_pixel_world`` (zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    PixelWorldSpec,
    discover_pixel_world,
    extract_pixel_world,
)

from .distilled_world import DOWN, LEFT, NOOP, RIGHT, UP, DistilledMsPacmanModel, MsPacmanState


class RealMsPacmanWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/MsPacman-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.lives = 3
        self.finished = False
        self._seed = RealMsPacmanWorld._next_seed
        RealMsPacmanWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 43 + 5)
        self.screen = obs
        self.steps = 0
        self.total_reward = 0.0
        self.lives = int(info.get("lives", 3))
        self.finished = False

    def step(self, action: int) -> Step:
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self.screen = obs
        self.steps += 1
        self.total_reward += float(reward)
        self.lives = int(info.get("lives", self.lives))
        if terminated or truncated:
            self.finished = self.total_reward >= 200.0
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class PixelSource:
    """Zero-RAM, zero-vision-CNN 2D Ms. Pac-Man state source via unified
    ``discover_pixel_world`` + ``extract_pixel_world``."""

    def __init__(self, model: DistilledMsPacmanModel):
        self.model = model
        self.spec: Optional[PixelWorldSpec] = None
        self._calibrate()
        self.reset()

    def _calibrate(self) -> None:
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        env = gym.make("ALE/MsPacman-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        obs, _ = env.reset(seed=0)
        screens, actions = [obs], [NOOP]
        seq = [LEFT, UP, RIGHT, DOWN, RIGHT, UP, LEFT, DOWN]
        for t in range(260):
            a = seq[(t // 14) % len(seq)]
            obs, _, term, trunc, _ = env.step(a)
            screens.append(obs)
            actions.append(a)
            if term or trunc:
                obs, _ = env.reset(seed=t + 1)
        env.close()
        axes = {"up": (UP, 5, 6), "right": (RIGHT, 5, 7), "left": (LEFT, 6, 8), "down": (DOWN, 7, 8)}
        self.spec = discover_pixel_world(screens, actions, axes)

    def reset(self) -> None:
        self._last_xy = (80.0, 98.0)
        self._steps = 0

    def read(self, world: RealMsPacmanWorld) -> Optional[MsPacmanState]:
        if world.screen is None:
            return None
        ent = extract_pixel_world(world.screen, self.spec)
        self._steps += 1
        axy = ent["agent"]
        if axy is None:
            axy = self._last_xy
        self._last_xy = axy
        return MsPacmanState(
            agent_x=axy[0],
            agent_y=axy[1],
            ghosts=tuple(ent["ghosts"]),
            pellets=ent["pellets"],
            score=world.score,
            step_count=self._steps,
        )

    def acted(self, action: int) -> None:
        pass
