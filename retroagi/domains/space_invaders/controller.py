"""Fast plain-arithmetic controller + compiled pure-NumPy fast skill for Atari
Space Invaders (zero ale_py/gymnasium, zero deep-learning imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import (
    FIRE,
    LEFT,
    LEFTFIRE,
    NOOP,
    RIGHT,
    RIGHTFIRE,
    DistilledSpaceInvadersModel,
    SpaceInvadersState,
)

CHOICES = (
    ("attack_nearest", 8),
    ("attack_lowest", 8),
    ("dodge_left", 6),
    ("dodge_right", 6),
    ("hold_fire", 5),
)


def _target_x(state: SpaceInvadersState, kind: str, model: DistilledSpaceInvadersModel) -> float:
    px = state.player_x
    if kind == "dodge_left":
        return max(model.x_min, px - 22.0)
    if kind == "dodge_right":
        return min(model.x_max, px + 22.0)
    if kind == "hold_fire" or not state.aliens:
        return px
    if kind == "attack_lowest":
        tx, _ = max(state.aliens, key=lambda p: (p[1], -abs(p[0] - px)))
        return float(tx)
    tx, _ = min(state.aliens, key=lambda p: abs(p[0] - px) - 0.15 * p[1])
    return float(tx)


def space_invaders_skill_features(
    state: SpaceInvadersState,
    kind: str,
    model: DistilledSpaceInvadersModel,
) -> np.ndarray:
    """Compact 12-D pure-NumPy feature vector for Space Invaders' compiled fast skill."""
    tx = _target_x(state, kind, model)
    dx = (tx - state.player_x) / 40.0
    b_dx, b_dy, b_tti = model.nearest_threat(state)
    return np.array(
        [
            float(np.clip(dx, -2.5, 2.5)),
            1.0 if dx > 0.06 else 0.0,
            1.0 if dx < -0.06 else 0.0,
            1.0 if abs(tx - state.player_x) <= 5.0 else 0.0,
            1.0 if state.player_bullet is None else 0.0,
            float(np.clip(b_dx / 30.0, -2.0, 2.0)),
            float(np.clip(b_tti / 20.0, 0.0, 3.0)),
            1.0 if kind == "attack_nearest" else 0.0,
            1.0 if kind == "attack_lowest" else 0.0,
            1.0 if kind == "dodge_left" else 0.0,
            1.0 if kind == "dodge_right" else 0.0,
            1.0 if kind == "hold_fire" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 8


class Controller:
    """Executes attack/dodge macro-skills in plain arithmetic or via a compiled
    pure-NumPy ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""

    def __init__(
        self,
        model: DistilledSpaceInvadersModel,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: SpaceInvadersState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.model, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: SpaceInvadersState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: SpaceInvadersState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold

        if self.fast_skill is not None:
            act = int(self.fast_skill.act(space_invaders_skill_features(state, kind, self.model)))
        else:
            tx = _target_x(state, kind, self.model)
            dx = tx - state.player_x
            fire = (state.player_bullet is None) or (self.frame % 2 == 1)
            if dx > 2.5:
                act = RIGHTFIRE if fire else RIGHT
            elif dx < -2.5:
                act = LEFTFIRE if fire else LEFT
            else:
                act = FIRE if fire else NOOP

        # Interrupt early on sudden imminent incoming bullet so OutcomeNetwork can dodge immediately!
        b_dx, _, b_tti = self.model.nearest_threat(state)
        if kind.startswith("attack") and abs(b_dx) < 10.0 and b_tti < 10.0 and self.frame >= 2:
            self.event = "threat"
        elif self.frame >= hold:
            self.event = "done"
        return act
