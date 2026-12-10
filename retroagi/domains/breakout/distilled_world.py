"""Distilled Block Breakout: a fast, pure-NumPy abstract block world compiled
purely from unsupervised raw-RGB pixel interaction with real Atari Breakout
(zero RAM reads, zero ale_py/gymnasium imports, zero deep-learning imports)."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Tuple

import numpy as np

from retroagi.framework.interfaces import Step

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
PRACTICES = ("level", "return")
MAX_STEPS = 1200


@dataclass
class BreakoutState:
    ball_x: float
    ball_y: float
    ball_vx: float
    ball_vy: float
    paddle_x: float
    paddle_w: float
    bricks: np.ndarray  # [rows, cols] uint8
    score: float = 0.0
    returns: int = 0
    step_count: int = 0
    ball_active: bool = True
    decidable: bool = True

    def copy(self) -> "BreakoutState":
        return BreakoutState(
            self.ball_x,
            self.ball_y,
            self.ball_vx,
            self.ball_vy,
            self.paddle_x,
            self.paddle_w,
            self.bricks.copy(),
            self.score,
            self.returns,
            self.step_count,
            self.ball_active,
            self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BreakoutState):
            return False
        return (
            abs(self.ball_x - other.ball_x) < 1e-6
            and abs(self.ball_y - other.ball_y) < 1e-6
            and abs(self.ball_vx - other.ball_vx) < 1e-6
            and abs(self.ball_vy - other.ball_vy) < 1e-6
            and abs(self.paddle_x - other.paddle_x) < 1e-6
            and np.array_equal(self.bricks, other.bricks)
            and self.returns == other.returns
        )


@dataclass
class DistilledBreakoutModel:
    """Factored platonic rules of Atari Breakout discovered strictly from raw
    RGB pixels + actions (zero RAM reads)."""

    x_min: float = 8.0
    x_max: float = 152.0
    y_min: float = 32.0
    paddle_y: float = 190.0
    paddle_w: float = 16.0
    paddle_speed: float = 3.0
    grid_y_min: float = 57.0
    grid_y_max: float = 93.0
    grid_rows: int = 6
    grid_cols: int = 18
    ball_vx_mag: float = 1.5
    ball_vy_mag: float = 2.0

    def predict_intercept_x(self, state: BreakoutState) -> Tuple[int, float]:
        """O(1) closed-form wall-reflection intercept x at ``paddle_y``
        (zero rollout search loops)."""
        if not state.ball_active or state.ball_vy <= 0.05:
            return 0, 0.5 * (self.x_min + self.x_max)
        dy = max(0.0, self.paddle_y - state.ball_y)
        frames = int(round(dy / max(state.ball_vy, 0.25)))
        span = max(1.0, self.x_max - self.x_min)
        raw = (state.ball_x - self.x_min) + state.ball_vx * frames
        period = 2.0 * span
        r = raw % period
        ix = (self.x_min + r) if r <= span else (self.x_max - (r - span))
        return frames, float(ix)

    def step(self, state: BreakoutState, action: int) -> Tuple[bool, bool, float]:
        """Advance one block-Breakout frame. Returns ``(died, cleared, d_score)``."""
        a = int(action)
        half_w = 0.5 * state.paddle_w
        if a == RIGHT:
            state.paddle_x = min(self.x_max - half_w, state.paddle_x + self.paddle_speed)
        elif a == LEFT:
            state.paddle_x = max(self.x_min + half_w, state.paddle_x - self.paddle_speed)

        state.step_count += 1
        d_score = 0.0
        if not state.ball_active:
            if a == FIRE:
                state.ball_active = True
            return False, False, 0.0

        nx = state.ball_x + state.ball_vx
        ny = state.ball_y + state.ball_vy

        # Side & top wall reflections.
        if nx <= self.x_min:
            nx = self.x_min + (self.x_min - nx)
            state.ball_vx = abs(state.ball_vx)
        elif nx >= self.x_max:
            nx = self.x_max - (nx - self.x_max)
            state.ball_vx = -abs(state.ball_vx)
        if ny <= self.y_min:
            ny = self.y_min + (self.y_min - ny)
            state.ball_vy = abs(state.ball_vy)

        # Brick grid contact & destruction.
        if self.grid_y_min <= ny < self.grid_y_max and self.x_min <= nx < self.x_max:
            r = int((ny - self.grid_y_min) * self.grid_rows / max(1.0, self.grid_y_max - self.grid_y_min))
            c = int((nx - self.x_min) * self.grid_cols / max(1.0, self.x_max - self.x_min))
            r = max(0, min(self.grid_rows - 1, r))
            c = max(0, min(self.grid_cols - 1, c))
            if state.bricks[r, c]:
                state.bricks[r, c] = 0
                state.ball_vy = -state.ball_vy
                d_score = float(1 + (self.grid_rows - 1 - r))
                state.score += d_score

        # Paddle contact & offset-dependent bounce angle.
        if state.ball_vy > 0.0 and state.ball_y <= self.paddle_y and ny >= self.paddle_y - 2.0:
            offset = (nx - state.paddle_x) / max(half_w, 1.0)
            if abs(offset) <= 1.20:
                ny = self.paddle_y - 2.0
                state.ball_vy = -abs(self.ball_vy_mag)
                # Edge hits bounce steeper horizontally; center hits stay tighter.
                state.ball_vx = float(np.clip(offset * 1.8 * self.ball_vx_mag, -2.5 * self.ball_vx_mag, 2.5 * self.ball_vx_mag))
                if abs(state.ball_vx) < 0.45:
                    state.ball_vx = 0.6 if offset >= 0 else -0.6
                state.returns += 1

        state.ball_x, state.ball_y = nx, ny
        died = ny > self.paddle_y + 8.0
        cleared = int(state.bricks.sum()) == 0
        return died, cleared, d_score

    def random_situation(self, seed: int, kind: str = "level") -> BreakoutState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        bricks = np.ones((self.grid_rows, self.grid_cols), dtype=np.uint8)
        if kind == "level" and seed % 3 != 0:
            # Partially cleared random brick layouts so policy learns aiming at remaining gaps/columns!
            for r in range(self.grid_rows):
                for c in range(self.grid_cols):
                    if rng.random() < 0.35:
                        bricks[r, c] = 0
            if int(bricks.sum()) == 0:
                bricks[0, self.grid_cols // 2] = 1
        bx = rng.uniform(self.x_min + 10.0, self.x_max - 10.0)
        by = rng.uniform(self.grid_y_max + 8.0, self.paddle_y - 30.0)
        bvx = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.6) * self.ball_vx_mag
        bvy = self.ball_vy_mag if (kind == "return" or rng.random() < 0.7) else -self.ball_vy_mag
        px = rng.uniform(self.x_min + self.paddle_w, self.x_max - self.paddle_w)
        return BreakoutState(
            ball_x=bx,
            ball_y=by,
            ball_vx=bvx,
            ball_vy=bvy,
            paddle_x=px,
            paddle_w=self.paddle_w,
            bricks=bricks,
        )

    def to_dict(self) -> dict:
        return {
            "x_min": float(self.x_min),
            "x_max": float(self.x_max),
            "y_min": float(self.y_min),
            "paddle_y": float(self.paddle_y),
            "paddle_w": float(self.paddle_w),
            "paddle_speed": float(self.paddle_speed),
            "grid_y_min": float(self.grid_y_min),
            "grid_y_max": float(self.grid_y_max),
            "grid_rows": int(self.grid_rows),
            "grid_cols": int(self.grid_cols),
            "ball_vx_mag": float(self.ball_vx_mag),
            "ball_vy_mag": float(self.ball_vy_mag),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledBreakoutModel":
        return cls(**data)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledBreakoutModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledBreakoutWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(self, model: DistilledBreakoutModel, start: BreakoutState, kind: str = "level"):
        self.model = model
        self.start = start.copy()
        self.kind = kind
        self.budget = MAX_STEPS
        self.state = start.copy()
        self.best = 0.0
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.best = 0.0
        self.finished = False

    def step(self, action: int) -> Step:
        died, cleared, _ = self.model.step(self.state, action)
        self.best = max(self.best, self.progress)
        if died:
            return Step(over=True, died=True, finished=False)
        if cleared or (self.kind == "level" and self.state.returns >= 10):
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            self.finished = self.state.returns > self.start.returns
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return 12.0 * (self.state.returns - self.start.returns) + 4.0 * self.state.score

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.kind == "return" and self.state.returns > self.start.returns

    def snapshot(self):
        return self.state.copy(), self.best, self.finished

    def restore(self, saved) -> None:
        st, self.best, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledBreakoutWorld) -> BreakoutState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
