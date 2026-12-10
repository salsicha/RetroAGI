"""Real Atari 2600 Riverraid (``ALE/Riverraid-v5``) wrapper & zero-RAM raw-RGB
``PixelSource`` powered directly by ``framework/world_distill.extract_scrolling_entities``
(zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    ScrollingRuleSpec,
    ScrollingState,
    extract_scrolling_entities,
)


class RealRiverraidWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/Riverraid-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.lives = 4
        self.finished = False
        self._seed = RealRiverraidWorld._next_seed
        RealRiverraidWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 73 + 5)
        self.screen = obs
        self.steps = 0
        self.total_reward = 0.0
        self.lives = int(info.get("lives", 4))
        self.finished = False

    def step(self, action: int) -> Step:
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self.screen = obs
        self.steps += 1
        self.total_reward += float(reward)
        self.lives = int(info.get("lives", self.lives))
        if terminated or truncated:
            self.finished = self.total_reward >= 600.0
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
    """Zero-RAM, zero-vision-CNN Riverraid state source via learned
    ``ScrollingRuleSpec``."""

    def __init__(self, spec: ScrollingRuleSpec):
        self.spec = spec
        self._last_x = 80.0
        self._fuel_est = 1.0

    def reset(self) -> None:
        self._last_x = 80.0
        self._fuel_est = 1.0

    def read(self, world: RealRiverraidWorld) -> ScrollingState:
        ax, bounds, objs = extract_scrolling_entities(world.screen, self.spec, n_slices=4)
        if ax is not None:
            self._last_x = ax
        # Rough fuel estimate from bottom HUD yellow gauge bar (pure pixel cue, zero RAM).
        hud = world.screen[184:198, 56:104].astype(np.float32)
        agent_arr = np.asarray(self.spec.agent_rgb, dtype=np.float32)
        needle = np.where((np.abs(hud - agent_arr).mean(axis=2) < 48.0).any(axis=0))[0]
        if len(needle) > 0:
            self._fuel_est = float(np.clip(needle.mean() / 48.0, 0.05, 1.0))
        return ScrollingState(
            agent_x=self._last_x,
            corridor=tuple(bounds),
            objects=tuple(objs),
            bullet=None,
            fuel=self._fuel_est,
            score=world.total_reward,
            step_count=world.steps,
            decidable=True,
        )

    def acted(self, action: int) -> None:
        pass
