"""Fast plain-arithmetic horizontal steering + firing controller & compiled
pure-NumPy fast skill for Atari Riverraid (zero ale_py/PyTorch imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import ScrollingRuleSpec, ScrollingState

from .distilled_world import FIRE, LEFT, LEFTFIRE, NOOP, RIGHT, RIGHTFIRE

CHOICES = (
    ("center_fire", 6),
    ("left_fire", 5),
    ("right_fire", 5),
    ("hunt_enemy", 6),
    ("refuel", 6),
    ("dodge_center", 5),
)

# Compact 6-action output mapping for compiled discrete fast skill:
ACTION_TABLE = (NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE)
_ACT_TO_IDX = {a: i for i, a in enumerate(ACTION_TABLE)}


def _nearest_obj(state: ScrollingState, kind: int, agent_y: float) -> tuple:
    best_d = 1e9
    best = (0.0, 120.0)
    for ox, oy, ok in state.objects:
        if ok == kind and oy <= agent_y:
            dy = agent_y - oy
            dx = ox - state.agent_x
            d = dy + abs(dx) * 0.6
            if d < best_d:
                best_d = d
                best = (dx, dy)
    return best


def riverraid_skill_features(state: ScrollingState, kind: str, spec: ScrollingRuleSpec) -> np.ndarray:
    """Compact 16-D pure-NumPy feature vector for Riverraid's compiled fast skill."""
    ay = 0.5 * (spec.agent_y_band[0] + spec.agent_y_band[1])
    l0, r0 = state.corridor[0]
    l1, r1 = state.corridor[1]
    mid0 = 0.5 * (l0 + r0)
    mid1 = 0.5 * (l1 + r1)
    edx, edy = _nearest_obj(state, -1, ay)
    fdx, fdy = _nearest_obj(state, 1, ay)
    return np.array(
        [
            (state.agent_x - mid0) / 40.0,
            (state.agent_x - mid1) / 40.0,
            (state.agent_x - l0) / 40.0,
            (r0 - state.agent_x) / 40.0,
            float(np.clip(edx / 40.0, -2.5, 2.5)),
            float(np.clip(edy / 100.0, 0.0, 2.0)),
            float(np.clip(fdx / 40.0, -2.5, 2.5)),
            float(np.clip(fdy / 100.0, 0.0, 2.0)),
            state.fuel,
            1.0 if (state.step_count % 2 == 0) else 0.0,
            1.0 if kind == "center_fire" else 0.0,
            1.0 if kind == "left_fire" else 0.0,
            1.0 if kind == "right_fire" else 0.0,
            1.0 if kind == "hunt_enemy" else 0.0,
            1.0 if kind == "refuel" else 0.0,
            1.0 if kind == "dodge_center" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 6


class Controller:
    def __init__(self, spec: ScrollingRuleSpec, fast_skill: Optional[CompiledSkillPolicy] = None):
        self.spec = spec
        self.fast_skill = fast_skill
        self.agent_y = 0.5 * (spec.agent_y_band[0] + spec.agent_y_band[1])
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: ScrollingState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.spec, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: ScrollingState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: ScrollingState) -> int:
        if self.choice is None or self.event is not None:
            return NOOP
        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold

        if self.fast_skill is not None:
            idx = int(self.fast_skill.act(riverraid_skill_features(state, kind, self.spec)))
            act = ACTION_TABLE[idx % len(ACTION_TABLE)]
        else:
            l0, r0 = state.corridor[0]
            l1, r1 = state.corridor[1]
            safe_mid = 0.5 * (0.5 * (l0 + r0) + 0.5 * (l1 + r1))
            ax = state.agent_x
            fire = (self.frame % 2 == 1)

            # Wall-safety clamp: never steer into the riverbank!
            if ax < l0 + 10.0:
                act = RIGHTFIRE if (fire and kind != "refuel") else RIGHT
            elif ax > r0 - 10.0:
                act = LEFTFIRE if (fire and kind != "refuel") else LEFT
            elif kind == "left_fire":
                act = LEFTFIRE if fire else LEFT
            elif kind == "right_fire":
                act = RIGHTFIRE if fire else RIGHT
            elif kind == "refuel":
                fdx, fdy = _nearest_obj(state, 1, self.agent_y)
                if fdy < 110.0 and abs(fdx) > 3.0:
                    act = RIGHT if fdx > 0 else LEFT
                else:
                    act = RIGHT if ax < safe_mid - 4.0 else (LEFT if ax > safe_mid + 4.0 else NOOP)
            elif kind == "hunt_enemy":
                edx, edy = _nearest_obj(state, -1, self.agent_y)
                if edy < 115.0:
                    if edx > 4.0:
                        act = RIGHTFIRE if fire else RIGHT
                    elif edx < -4.0:
                        act = LEFTFIRE if fire else LEFT
                    else:
                        act = FIRE
                else:
                    act = RIGHTFIRE if ax < safe_mid - 4.0 else (LEFTFIRE if ax > safe_mid + 4.0 else FIRE)
            elif kind == "dodge_center":
                if ax < safe_mid - 4.0:
                    act = RIGHT
                elif ax > safe_mid + 4.0:
                    act = LEFT
                else:
                    act = NOOP
            else:  # center_fire
                if ax < safe_mid - 4.0:
                    act = RIGHTFIRE if fire else RIGHT
                elif ax > safe_mid + 4.0:
                    act = LEFTFIRE if fire else LEFT
                else:
                    act = FIRE if fire else NOOP

        if self.frame >= hold:
            self.event = "done"
        return act
