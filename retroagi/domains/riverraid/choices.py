"""Corridor-lookahead + multi-object shooter choice space for Atari Riverraid."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup
from retroagi.framework.world_distill import ScrollingRuleSpec, ScrollingState

from .controller import CHOICES, Choice

BODY_WIDTH = 10
OBJ_WIDTH = 5
MAX_OBJS = 6

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="plane",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
        TokenGroup(
            name="objects",
            slots=MAX_OBJS,
            width=OBJ_WIDTH,
            heads=1,
            scale=(1.0,) * OBJ_WIDTH,
        ),
    ),
    kinds=(Kind(name="fly", group=0, first=0, modifiers=len(CHOICES)),),
)


class RiverraidSpace:
    spec = SPEC
    new_ground = 12.0

    def __init__(self, rule_spec: ScrollingRuleSpec):
        self.rule_spec = rule_spec
        self.agent_y = 0.5 * (rule_spec.agent_y_band[0] + rule_spec.agent_y_band[1])

    def candidates(self, state: ScrollingState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: ScrollingState) -> Tuple[List[np.ndarray], dict]:
        ax = state.agent_x
        l0, r0 = state.corridor[0]
        l1, r1 = state.corridor[1]
        l2, r2 = state.corridor[2]
        body = np.array(
            [
                (ax - 80.0) / 60.0,
                (ax - l0) / 40.0,
                (r0 - ax) / 40.0,
                (ax - 0.5 * (l0 + r0)) / 40.0,
                (ax - 0.5 * (l1 + r1)) / 40.0,
                (ax - 0.5 * (l2 + r2)) / 40.0,
                (r0 - l0) / 80.0,
                (r1 - l1) / 80.0,
                state.fuel,
                1.0 if state.bullet is None else 0.0,
            ],
            dtype=np.float32,
        )

        # Sort objects by closeness to plane.
        ranked = sorted(
            state.objects,
            key=lambda o: max(0.0, self.agent_y - o[1]) + abs(o[0] - ax) * 0.5,
        )
        obj_arr = np.zeros((MAX_OBJS, OBJ_WIDTH), dtype=np.float32)
        for i, (ox, oy, okind) in enumerate(ranked[:MAX_OBJS]):
            dx = ox - ax
            dy = self.agent_y - oy
            obj_arr[i] = [
                float(np.clip(dx / 50.0, -2.5, 2.5)),
                float(np.clip(dy / 110.0, -0.5, 2.0)),
                float(okind),
                1.0 if abs(dx) < 10.0 else 0.0,
                1.0 if (0.0 <= dy <= 40.0) else 0.0,
            ]
        return [body, obj_arr], {}

    def place(self, state: ScrollingState) -> Tuple[float, None]:
        return state.score + 0.5 * state.step_count, None

    def signature(self, candidate: Candidate, state: ScrollingState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "dodge_center"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: ScrollingState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, spec: ScrollingRuleSpec, mode: str = "score"):
        self.spec = spec
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6151 + 17)

    def decide(self, state: ScrollingState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.45:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if state.fuel < 0.45:
            return Choice("refuel", 6)
        return Choice("hunt_enemy", 6)
