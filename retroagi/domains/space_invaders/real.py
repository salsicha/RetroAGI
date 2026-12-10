"""Real Atari 2600 Space Invaders (``ALE/SpaceInvaders-v5``) wrapper & zero-RAM
raw-RGB ``PixelSource`` powered by ``framework/world_distill.discover_combat_layout``
and ``extract_combat_entities`` (zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import CombatPixelLayout, discover_combat_layout, extract_combat_entities

from .distilled_world import LEFTFIRE, NOOP, RIGHTFIRE, DistilledSpaceInvadersModel, SpaceInvadersState


class RealSpaceInvadersWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/SpaceInvaders-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.lives = 3
        self.finished = False
        self._seed = RealSpaceInvadersWorld._next_seed
        RealSpaceInvadersWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 37 + 11)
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
        if terminated:
            self.finished = self.total_reward >= 200.0
            return Step(over=True, died=not self.finished, finished=self.finished)
        if truncated:
            self.finished = self.total_reward > 0.0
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
    """Zero-RAM, zero-vision-CNN Space Invaders state source from raw RGB."""

    def __init__(self, model: DistilledSpaceInvadersModel):
        self.model = model
        self.layout: Optional[CombatPixelLayout] = None
        self._calibrate()
        self.reset()

    def _calibrate(self) -> None:
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        env = gym.make("ALE/SpaceInvaders-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
        obs, _ = env.reset(seed=0)
        screens, actions = [obs], [NOOP]
        for t in range(220):
            a = RIGHTFIRE if (t // 45) % 2 == 0 else LEFTFIRE
            obs, _, term, trunc, _ = env.step(a)
            screens.append(obs)
            actions.append(a)
            if term or trunc:
                obs, _ = env.reset(seed=t + 1)
        env.close()
        self.layout = discover_combat_layout(screens, actions)

    def reset(self) -> None:
        self._last_px = 0.5 * (self.model.x_min + self.model.x_max)
        self._prev_projs: list = []
        self._prev_alien_mean_x: Optional[float] = None
        self._march_dir = 1
        self._steps = 0

    def read(self, world: RealSpaceInvadersWorld) -> Optional[SpaceInvadersState]:
        if world.screen is None:
            return None
        px, aliens, projs = extract_combat_entities(world.screen, self.layout)
        self._steps += 1
        if px is None:
            px = self._last_px
        self._last_px = px

        if aliens:
            mx = float(np.mean([ax for ax, _ in aliens]))
            if self._prev_alien_mean_x is not None and abs(mx - self._prev_alien_mean_x) > 0.2:
                self._march_dir = 1 if mx > self._prev_alien_mean_x else -1
            self._prev_alien_mean_x = mx

        # Separate player laser (ascending) vs enemy bullets (descending) via nearest-frame matching!
        enemy_bullets = []
        player_bullet = None
        for bx, by in projs:
            match = min(
                (p for p in self._prev_projs if abs(p[0] - bx) <= 4.0 and abs(p[1] - by) <= 18.0),
                key=lambda p: abs(p[0] - bx) + abs(p[1] - by),
                default=None,
            )
            if match is not None and by < match[1] - 0.5:
                player_bullet = (bx, by)
            else:
                enemy_bullets.append((bx, by))
        self._prev_projs = list(projs)

        return SpaceInvadersState(
            player_x=px,
            aliens=tuple(aliens),
            enemy_bullets=tuple(enemy_bullets),
            player_bullet=player_bullet,
            march_dir=self._march_dir,
            score=world.score,
            step_count=self._steps,
        )

    def acted(self, action: int) -> None:
        pass
