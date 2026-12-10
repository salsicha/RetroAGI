"""Fast plain-arithmetic reactive paddle controller for Atari Breakout (zero
emulator, zero deep-learning imports), with optional compiled pure-NumPy
``CompiledSkillPolicy`` execution (``--use controller=distilled``)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import FIRE, LEFT, NOOP, RIGHT, BreakoutState, DistilledBreakoutModel

# Aim offset on paddle in units of half paddle width: negative aims ball left, positive right.
AIMS = (-0.65, -0.30, 0.0, 0.30, 0.65)
CHOICES = (
    ("return", 0),
    ("return", 1),
    ("return", 2),
    ("return", 3),
    ("return", 4),
    ("rest", 0),
)


def breakout_skill_features(
    state: BreakoutState, goal_x: float, frames_left: int, model: DistilledBreakoutModel
) -> np.ndarray:
    """Compact 7-D pure-NumPy observation vector for Breakout's compiled fast skill."""
    span = max(1.0, model.x_max - model.x_min)
    dx = goal_x - state.paddle_x
    return np.array(
        [
            float(np.clip(dx / 24.0, -3.0, 3.0)),
            dx / span,
            (state.paddle_x - model.x_min) / span,
            float(frames_left) / 100.0,
            1.0 if state.ball_active else 0.0,
            1.0 if state.ball_vy > 0.0 else 0.0,
            float(state.ball_vx) / max(model.ball_vx_mag, 0.5),
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str  # "return" or "rest"
    part: int = 2


class Controller:
    """Reactive paddle controller (analytic or pure-NumPy distilled MLP)."""

    def __init__(self, model: DistilledBreakoutModel, fast_skill: Optional[CompiledSkillPolicy] = None):
        self.model = model
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.returns = 0
        self.frame = 0

    def observe(self, state: BreakoutState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.model, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: BreakoutState) -> None:
        self.choice = choice
        self.event = None
        self.returns = state.returns
        self.frame = 0

    def press(self, state: BreakoutState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP
        self.frame += 1

        if not state.ball_active:
            if self.frame >= 4:
                self.event = "done"
            return FIRE

        coming = state.ball_vy > 0.05
        if self.choice.kind == "rest":
            goal_x = 0.5 * (self.model.x_min + self.model.x_max)
            frames_left = 0
            if coming or self.frame >= 25:
                self.event = "turned" if coming else "done"
        else:
            if state.returns > self.returns:
                self.event = "returned"
                return NOOP
            if not coming and self.frame >= 4:
                self.event = "returned"
                return NOOP
            frames_left, ix = self.model.predict_intercept_x(state)
            # To hit ball at offset `aim * half_w`, place paddle center at `ix - aim * half_w`.
            half_w = 0.5 * max(state.paddle_w, 8.0)
            goal_x = ix - AIMS[self.choice.part] * half_w
            goal_x = max(self.model.x_min + half_w, min(self.model.x_max - half_w, goal_x))
            if self.frame >= 160:
                self.event = "done"

        if self.fast_skill is not None:
            return int(self.fast_skill.act(breakout_skill_features(state, goal_x, frames_left, self.model)))

        dx = goal_x - state.paddle_x
        if abs(dx) <= 0.55 * self.model.paddle_speed:
            return NOOP
        return RIGHT if dx > 0.0 else LEFT
