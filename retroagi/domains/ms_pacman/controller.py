"""Fast plain-arithmetic 2D 4-way controller + compiled pure-NumPy fast skill
for Atari Ms. Pac-Man (zero ale_py/gymnasium, zero deep-learning imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import DOWN, LEFT, NOOP, RIGHT, UP, DistilledMsPacmanModel, MsPacmanState

CHOICES = (
    ("up", 6),
    ("right", 6),
    ("left", 6),
    ("down", 6),
    ("seek", 6),
)

_DIR_MAP = {"up": UP, "right": RIGHT, "left": LEFT, "down": DOWN}


def mspacman_skill_features(
    state: MsPacmanState,
    kind: str,
    model: DistilledMsPacmanModel,
) -> np.ndarray:
    """Compact 13-D pure-NumPy feature vector for Ms. Pac-Man's compiled 2D fast skill."""
    ou, or_, ol, od = model.open_dirs(state.agent_x, state.agent_y)
    pdx, pdy = model.nearest_pellet(state)
    return np.array(
        [
            ou,
            or_,
            ol,
            od,
            float(np.clip(pdx / 40.0, -2.5, 2.5)),
            float(np.clip(pdy / 40.0, -2.5, 2.5)),
            1.0 if abs(pdx) >= abs(pdy) else 0.0,
            1.0 if pdx >= 0.0 else -1.0,
            1.0 if pdy >= 0.0 else -1.0,
            1.0 if kind == "up" else 0.0,
            1.0 if kind == "right" else 0.0,
            1.0 if kind == "left" else 0.0,
            1.0 if kind == "down" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str  # "up", "right", "left", "down", "seek"
    hold: int = 6


class Controller:
    """Executes 2D maze navigation macro-skills in plain arithmetic or via a
    compiled pure-NumPy ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""

    def __init__(
        self,
        model: DistilledMsPacmanModel,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: MsPacmanState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.model, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: MsPacmanState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: MsPacmanState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold

        if self.fast_skill is not None:
            act = int(self.fast_skill.act(mspacman_skill_features(state, kind, self.model)))
        elif kind in _DIR_MAP:
            act = _DIR_MAP[kind]
        else:
            # "seek": head toward nearest pellet along open corridor.
            pdx, pdy = self.model.nearest_pellet(state)
            ou, or_, ol, od = self.model.open_dirs(state.agent_x, state.agent_y)
            cands = []
            if ou > 0.5:
                cands.append((pdy, UP))
            if od > 0.5:
                cands.append((-pdy, DOWN))
            if or_ > 0.5:
                cands.append((-pdx, RIGHT))
            if ol > 0.5:
                cands.append((pdx, LEFT))
            if cands:
                cands.sort(key=lambda item: item[0])
                act = cands[0][1]
            else:
                act = RIGHT if pdx >= 0.0 else LEFT

        # Interrupt early if any chasing ghost gets close so OutcomeNetwork can re-route immediately!
        near_g = min((abs(gx - state.agent_x) + abs(gy - state.agent_y) for gx, gy in state.ghosts), default=999.0)
        if near_g < 18.0 and self.frame >= 2:
            self.event = "threat"
        elif self.frame >= hold:
            self.event = "done"
        return act
