"""Real Atari 2600 Asterix (``ALE/Asterix-v5``) wrapper & zero-RAM raw-RGB
``PixelSource`` powered directly by ``framework/world_distill.discover_pixel_interactions``
and ``extract_interaction_entities`` (zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    InteractionRuleSpec,
    InteractionState,
    discover_pixel_interactions,
    extract_interaction_entities,
)


class RealAsterixWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/Asterix-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.lives = 3
        self.finished = False
        self._seed = RealAsterixWorld._next_seed
        RealAsterixWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 61 + 7)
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
    """Zero-RAM, zero-vision-CNN Asterix state source via learned
    ``InteractionRuleSpec``."""

    def __init__(self, spec: InteractionRuleSpec):
        self.spec = spec
        self._calibrated = False
        self._last_x = 80.0
        self._last_lane = len(spec.lane_bands) // 2
        self._ensure_bg()

    def _ensure_bg(self) -> None:
        if self._calibrated or float(self.spec.background.max()) > 0.0:
            self._calibrated = True
            return
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        env = gym.make("ALE/Asterix-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        obs, info = env.reset(seed=0)
        screens, actions, rewards, deaths = [obs], [], [], []
        prev_lives = int(info.get("lives", 3))
        rng = np.random.default_rng(0)
        a = 1
        for t in range(450):
            if t % 5 == 0:
                a = int(rng.choice([1, 2, 3, 4]))
            obs, r, term, trunc, info = env.step(a)
            cur_lives = int(info.get("lives", prev_lives))
            screens.append(obs)
            actions.append(a)
            rewards.append(float(r))
            deaths.append(cur_lives < prev_lives or term)
            prev_lives = cur_lives
            if term or trunc:
                obs, info = env.reset(seed=t + 1)
                prev_lives = int(info.get("lives", 3))
        env.close()
        live = discover_pixel_interactions(screens, actions, rewards, deaths)
        self.spec.background = live.background
        self._calibrated = True

    def reset(self) -> None:
        self._last_x = 80.0
        self._last_lane = len(self.spec.lane_bands) // 2

    def read(self, world: RealAsterixWorld) -> InteractionState:
        pos, lane_objs = extract_interaction_entities(world.screen, self.spec)
        if pos is not None:
            self._last_x, self._last_lane = pos
        return InteractionState(
            agent_x=self._last_x,
            agent_lane=self._last_lane,
            lane_objs=tuple(tuple(objs) for objs in lane_objs),
            score=world.total_reward,
            step_count=world.steps,
            decidable=True,
        )

    def acted(self, action: int) -> None:
        pass
