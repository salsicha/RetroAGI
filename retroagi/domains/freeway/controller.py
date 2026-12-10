"""Fast plain-arithmetic controller + compiled pure-NumPy fast skill for Atari
Freeway (zero ale_py/gymnasium, zero deep-learning imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import DOWN, NOOP, UP, DistilledFreewayModel, FreewayState

CHOICES = (
    ("advance", 1),
    ("advance", 2),
    ("wait", 4),
    ("wait", 8),
    ("retreat", 1),
)


def freeway_skill_features(
    state: FreewayState,
    goal_y: float,
    kind: str,
    model: DistilledFreewayModel,
) -> np.ndarray:
    """Compact 8-D pure-NumPy feature vector for Freeway's compiled fast skill."""
    dy = (goal_y - state.agent_y) / 32.0
    y_norm = (state.agent_y - model.agent_y_min) / max(1.0, model.agent_y_max - model.agent_y_min)
    return np.array(
        [
            dy,
            y_norm,
            1.0 if state.stun_frames > 0 else 0.0,
            1.0 if dy < -0.04 else 0.0,
            1.0 if dy > 0.04 else 0.0,
            1.0 if kind == "advance" else 0.0,
            1.0 if kind == "wait" else 0.0,
            1.0 if kind == "retreat" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str  # "advance", "wait", "retreat"
    steps: int = 1


class Controller:
    """Executes lane-crossing macro-skills in plain arithmetic or via a
    compiled pure-NumPy ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""

    def __init__(
        self,
        model: DistilledFreewayModel,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0
        self.goal_y = model.agent_y_max
        self.start_score = 0.0
        self.start_y = model.agent_y_max

    def another(self) -> "Controller":
        return Controller(self.model, fast_skill=self.fast_skill)

    def observe(self, state: FreewayState) -> None:
        pass

    def start(self, choice: Choice, state: FreewayState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0
        self.start_score = state.score
        self.start_y = state.agent_y
        # Lane spacing (~16 px between lane centers)
        lane_dy = 16.0
        if self.model.n_lanes >= 2:
            c = self.model.lane_centers()
            lane_dy = abs(c[1] - c[0])
        if choice.kind == "advance":
            self.goal_y = max(self.model.agent_y_min, state.agent_y - choice.steps * lane_dy)
        elif choice.kind == "retreat":
            self.goal_y = min(self.model.agent_y_max, state.agent_y + choice.steps * lane_dy)
        else:
            self.goal_y = state.agent_y

    def press(self, state: FreewayState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP

        self.frame += 1
        kind, n = self.choice.kind, self.choice.steps

        if state.score > self.start_score:
            self.event = "crossed"
            return NOOP

        if state.stun_frames > 0:
            self.event = "hit"
            return NOOP

        if kind == "wait":
            act = (
                int(self.fast_skill.act(freeway_skill_features(state, self.goal_y, kind, self.model)))
                if self.fast_skill is not None
                else NOOP
            )
            if self.frame >= n:
                self.event = "done"
            return act

        if self.fast_skill is not None:
            act = int(self.fast_skill.act(freeway_skill_features(state, self.goal_y, kind, self.model)))
        else:
            dy = self.goal_y - state.agent_y
            if dy < -1.0:
                act = UP
            elif dy > 1.0:
                act = DOWN
            else:
                act = NOOP

        if kind == "advance" and state.agent_y <= self.goal_y + 1.5:
            self.event = "done"
        elif kind == "retreat" and state.agent_y >= self.goal_y - 1.5:
            self.event = "done"
        elif self.frame >= max(24, n * 16):
            self.event = "timeout"
        return act
