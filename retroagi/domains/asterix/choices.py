"""Multi-object hazard + collectible choice space for Atari Asterix."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup
from retroagi.framework.world_distill import InteractionRuleSpec, InteractionState

from .controller import CHOICES, Choice

BODY_WIDTH = 8
OBJ_WIDTH = 6
MAX_OBJS = 8

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="agent",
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
    kinds=(Kind(name="nav", group=0, first=0, modifiers=len(CHOICES)),),
)


class AsterixSpace:
    spec = SPEC
    new_ground = 10.0

    def __init__(self, rule_spec: InteractionRuleSpec):
        self.rule_spec = rule_spec

    def candidates(self, state: InteractionState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: InteractionState) -> Tuple[List[np.ndarray], dict]:
        n_lanes = max(1, len(self.rule_spec.lane_bands))
        ax, al = state.agent_x, state.agent_lane

        # Closest hazard and collectible summary for body token.
        min_haz = 120.0
        min_prz_dx, min_prz_dl = 0.0, 0.0
        best_p = 1e9
        flat_objs = []
        for li, objs in enumerate(state.lane_objs):
            spd = self.rule_spec.lane_speeds[li] if li < len(self.rule_spec.lane_speeds) else 2.0
            for ox, okind in objs:
                dx = ox - ax
                dl = li - al
                dist = abs(dx) + abs(dl) * 24.0
                if okind < 0 and li == al:
                    min_haz = min(min_haz, abs(dx))
                if okind > 0 and dist < best_p:
                    best_p = dist
                    min_prz_dx, min_prz_dl = dx, float(dl)
                flat_objs.append((dist, dx, float(dl), float(okind), spd, 1.0 if (li == al and dx * spd < 0) else 0.0))

        body = np.array(
            [
                (ax - 80.0) / 70.0,
                al / float(n_lanes),
                1.0 if al > 0 else 0.0,
                1.0 if al < n_lanes - 1 else 0.0,
                float(np.clip(min_haz / 40.0, 0.0, 3.0)),
                float(np.clip(min_prz_dx / 50.0, -2.5, 2.5)),
                float(np.clip(min_prz_dl / 4.0, -2.0, 2.0)),
                float(min(state.score / 500.0, 3.0)),
            ],
            dtype=np.float32,
        )

        flat_objs.sort(key=lambda item: item[0])
        obj_arr = np.zeros((MAX_OBJS, OBJ_WIDTH), dtype=np.float32)
        for idx, (_, dx, dl, okind, spd, approaching) in enumerate(flat_objs[:MAX_OBJS]):
            obj_arr[idx] = [
                float(np.clip(dx / 50.0, -2.5, 2.5)),
                float(np.clip(dl / 4.0, -2.0, 2.0)),
                okind,
                float(np.clip(spd / 5.0, -2.0, 2.0)),
                approaching,
                1.0 if abs(dl) < 0.5 else 0.0,
            ]
        return [body, obj_arr], {}

    def place(self, state: InteractionState) -> Tuple[float, None]:
        return state.score + 0.5 * state.step_count, None

    def signature(self, candidate: Candidate, state: InteractionState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: InteractionState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, spec: InteractionRuleSpec, mode: str = "score"):
        self.spec = spec
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6143 + 11)

    def decide(self, state: InteractionState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.45:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        # Dodge if a hazard is close in the same lane; else seek nearest collectible!
        for ox, okind in state.lane_objs[state.agent_lane]:
            if okind < 0 and abs(ox - state.agent_x) < 26.0:
                if state.agent_lane > 0 and self.rng.random() < 0.5:
                    return Choice("up", 4)
                if state.agent_lane < len(self.spec.lane_bands) - 1:
                    return Choice("down", 4)
                return Choice("up", 4)
        return Choice("seek", 5)
