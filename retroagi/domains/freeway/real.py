"""Real Atari 2600 Freeway (``ALE/Freeway-v5``) wrapper & zero-RAM raw-RGB
``PixelSource`` powered by ``framework/world_distill.discover_lane_layout`` and
``extract_lane_entities`` (zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import LanePixelLayout, discover_lane_layout, extract_lane_entities

from .distilled_world import DOWN, NOOP, UP, DistilledFreewayModel, FreewayState


class RealFreewayWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/Freeway-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.finished = False
        self._seed = RealFreewayWorld._next_seed
        RealFreewayWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 31 + 7)
        self.screen = obs
        self.steps = 0
        self.total_reward = 0.0
        self.finished = False

    def step(self, action: int) -> Step:
        obs, reward, terminated, truncated, _ = self.env.step(int(action))
        self.screen = obs
        self.steps += 1
        self.total_reward += float(reward)
        if terminated or truncated:
            self.finished = self.total_reward > 0.0
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward * 100.0

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class PixelSource:
    """Zero-RAM, zero-vision-CNN 10-lane Freeway state source from raw RGB."""

    def __init__(self, model: DistilledFreewayModel):
        self.model = model
        self.layout: Optional[LanePixelLayout] = None
        self._calibrate()
        self.reset()

    def _calibrate(self) -> None:
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        env = gym.make("ALE/Freeway-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
        obs, _ = env.reset(seed=0)
        screens, actions = [obs], [NOOP]
        for t in range(300):
            a = UP if (t % 50 < 35) else DOWN
            obs, _, term, trunc, _ = env.step(a)
            screens.append(obs)
            actions.append(a)
            if term or trunc:
                obs, _ = env.reset(seed=t + 1)
        env.close()
        self.layout = discover_lane_layout(screens, actions, up_action=UP, down_action=DOWN, corr_dt=6)

    def reset(self) -> None:
        self._last_y = float(self.model.agent_y_max)
        self._stun = 0
        self._steps = 0

    def read(self, world: RealFreewayWorld) -> Optional[FreewayState]:
        if world.screen is None:
            return None
        ay, lanes = extract_lane_entities(world.screen, self.layout)
        self._steps += 1
        if ay is None:
            ay = self._last_y
        # Detect knockback stun purely from sudden downward jump (> 5 px without pressing DOWN).
        if ay - self._last_y > 5.0 and ay < self.model.agent_y_max - 4.0:
            self._stun = max(self._stun, 4)
        elif self._stun > 0:
            self._stun -= 1
        self._last_y = ay
        return FreewayState(
            agent_y=ay,
            lane_cars=tuple(tuple(ents) for ents in lanes),
            stun_frames=self._stun,
            score=world.score,
            step_count=self._steps,
        )

    def acted(self, action: int) -> None:
        pass
