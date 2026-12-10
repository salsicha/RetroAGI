"""Real Atari 2600 Breakout (``ALE/Breakout-v5``) wrapper & zero-RAM raw-RGB
``PixelSource`` powered by ``framework/world_distill.discover_grid_layout`` and
``extract_grid_entities`` (zero RAM reads, zero trained vision CNN)."""

from typing import Optional

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import GridPixelLayout, discover_grid_layout, extract_grid_entities

from .distilled_world import FIRE, LEFT, NOOP, RIGHT, BreakoutState, DistilledBreakoutModel


class RealBreakoutWorld:
    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Start", start_state=None):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.level = level
        self.env = gym.make("ALE/Breakout-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
        self.screen: Optional[np.ndarray] = None
        self.steps = 0
        self.total_reward = 0.0
        self.lives = 5
        self.finished = False
        self._seed = RealBreakoutWorld._next_seed
        RealBreakoutWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, info = self.env.reset(seed=self._seed * 29 + 3)
        self.screen = obs
        self.steps = 0
        self.total_reward = 0.0
        self.lives = int(info.get("lives", 5))
        self.finished = False

    def step(self, action: int) -> Step:
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self.screen = obs
        self.steps += 1
        self.total_reward += float(reward)
        self.lives = int(info.get("lives", self.lives))
        if terminated:
            return Step(over=True, died=True, finished=False)
        if truncated:
            self.finished = self.total_reward > 0.0
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.total_reward * 10.0

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class PixelSource:
    """Zero-RAM, zero-vision-CNN Breakout state source from raw RGB screens."""

    def __init__(self, model: DistilledBreakoutModel):
        self.model = model
        self.layout: Optional[GridPixelLayout] = None
        self._calibrate()
        self.reset()

    def _calibrate(self) -> None:
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        env = gym.make("ALE/Breakout-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
        obs, _ = env.reset(seed=0)
        screens, actions = [obs], [NOOP]
        for t in range(180):
            a = FIRE if (t < 3 or t % 55 == 0) else (RIGHT if (t // 18) % 2 == 0 else LEFT)
            obs, _, term, trunc, _ = env.step(a)
            screens.append(obs)
            actions.append(a)
            if term or trunc:
                obs, _ = env.reset(seed=t + 1)
        env.close()
        self.layout = discover_grid_layout(screens, actions, right_action=RIGHT, left_action=LEFT)

    def reset(self) -> None:
        self._prev_ball: Optional[tuple] = None
        self._vx = 0.0
        self._vy = 0.0
        self._returns = 0
        self._prev_vy = 0.0
        self._missed = 0
        self._steps = 0

    def read(self, world: RealBreakoutWorld) -> Optional[BreakoutState]:
        if world.screen is None:
            return None
        bx, by, px, pw, bricks = extract_grid_entities(world.screen, self.layout)
        self._steps += 1
        active = by > 0.0
        if active:
            self._missed = 0
            if self._prev_ball is not None:
                dx = bx - self._prev_ball[0]
                dy = by - self._prev_ball[1]
                if abs(dx) <= 12.0 and abs(dy) <= 12.0:
                    self._vx, self._vy = dx, dy
            # Count paddle returns when ball flips from moving down to moving up near paddle.
            if self._prev_vy > 0.0 and self._vy < 0.0 and by >= self.model.paddle_y - 24.0:
                self._returns += 1
            self._prev_vy = self._vy
            self._prev_ball = (bx, by)
        else:
            self._missed += 1
            if self._missed <= 3 and self._prev_ball is not None:
                # Hold forward briefly through 1–3 frame brick/wall overlap.
                bx = self._prev_ball[0] + self._vx
                by = self._prev_ball[1] + self._vy
                self._prev_ball = (bx, by)
                active = True
            else:
                self._prev_ball = None
                self._vx, self._vy = 0.0, 0.0

        return BreakoutState(
            ball_x=bx,
            ball_y=by,
            ball_vx=self._vx,
            ball_vy=self._vy,
            paddle_x=px,
            paddle_w=pw,
            bricks=bricks,
            score=world.score,
            returns=self._returns,
            step_count=self._steps,
            ball_active=active,
        )

    def acted(self, action: int) -> None:
        pass
