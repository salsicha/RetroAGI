"""Fast plain-arithmetic 2D 4-way controller + compiled pure-NumPy fast skill
for Atari Asterix (zero ale_py/gymnasium, zero deep-learning imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import InteractionRuleSpec, InteractionState

from .distilled_world import DOWN, LEFT, NOOP, RIGHT, UP

CHOICES = (
    ("up", 4),
    ("down", 4),
    ("left", 5),
    ("right", 5),
    ("seek", 5),
    ("hold", 4),
)

_ACT_MAP = {"up": UP, "down": DOWN, "left": LEFT, "right": RIGHT, "hold": NOOP}


def _nearest_prize_delta(state: InteractionState) -> tuple:
    best_d = 1e9
    best = (0.0, 0)
    for li, objs in enumerate(state.lane_objs):
        for ox, okind in objs:
            if okind > 0:
                dx = ox - state.agent_x
                dl = li - state.agent_lane
                d = abs(dx) + abs(dl) * 20.0
                if d < best_d:
                    best_d = d
                    best = (dx, dl)
    return best


def asterix_skill_features(state: InteractionState, kind: str, spec: InteractionRuleSpec) -> np.ndarray:
    """Compact 14-D pure-NumPy feature vector for Asterix's compiled 2D fast skill."""
    pdx, pdl = _nearest_prize_delta(state)
    n_lanes = max(1, len(spec.lane_bands))
    same_haz_dx = 120.0
    for ox, okind in state.lane_objs[state.agent_lane]:
        if okind < 0 and abs(ox - state.agent_x) < abs(same_haz_dx):
            same_haz_dx = ox - state.agent_x
    return np.array(
        [
            (state.agent_x - 80.0) / 70.0,
            state.agent_lane / float(n_lanes),
            1.0 if state.agent_lane > 0 else 0.0,
            1.0 if state.agent_lane < n_lanes - 1 else 0.0,
            float(np.clip(pdx / 50.0, -2.5, 2.5)),
            float(np.clip(pdl / 4.0, -2.0, 2.0)),
            float(np.clip(same_haz_dx / 40.0, -3.0, 3.0)),
            1.0 if abs(same_haz_dx) < 22.0 else 0.0,
            1.0 if kind == "up" else 0.0,
            1.0 if kind == "down" else 0.0,
            1.0 if kind == "left" else 0.0,
            1.0 if kind == "right" else 0.0,
            1.0 if kind == "seek" else 0.0,
            1.0 if kind == "hold" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 4


class Controller:
    def __init__(self, spec: InteractionRuleSpec, fast_skill: Optional[CompiledSkillPolicy] = None):
        self.spec = spec
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: InteractionState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.spec, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: InteractionState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: InteractionState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP
        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold

        if self.fast_skill is not None:
            act = int(self.fast_skill.act(asterix_skill_features(state, kind, self.spec)))
        elif kind == "seek":
            pdx, pdl = _nearest_prize_delta(state)
            if pdl < 0:
                act = UP
            elif pdl > 0:
                act = DOWN
            elif pdx > 4.0:
                act = RIGHT
            elif pdx < -4.0:
                act = LEFT
            else:
                act = NOOP
        elif kind in ("up", "down"):
            # One clean lane switch on frame 1, then hold horizontal alignment.
            act = _ACT_MAP[kind] if self.frame == 1 else NOOP
        else:
            act = _ACT_MAP.get(kind, NOOP)

        if self.frame >= hold:
            self.event = "done"
        return act
