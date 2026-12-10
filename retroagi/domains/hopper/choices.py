"""Choice space and exploratory behaviour for MuJoCo Hopper-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import HopperState

BODY_WIDTH = 15
SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="hopper",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class HopperSpace:
    spec = SPEC
    new_ground = 12.0

    def candidates(self, state: HopperState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: HopperState) -> Tuple[List[np.ndarray], dict]:
        o = state.obs
        vec = np.array(
            [
                (o[0] - 1.22) * 3.0,
                o[1] * 5.0,
                o[2],
                o[3],
                o[4],
                o[5] / 3.0,
                o[6] / 3.0,
                o[7] / 3.0,
                o[8] / 5.0,
                o[9] / 5.0,
                o[10] / 5.0,
                1.0 if o[0] < 1.22 else 0.0,
                state.b_scales[0],
                state.b_scales[1],
                state.b_scales[2],
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: HopperState) -> Tuple[float, None]:
        return state.x_pos * 100.0 + state.step_count * 0.4, None

    def signature(self, candidate: Candidate, state: HopperState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("recover", "brake")

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: HopperState) -> bool:
        return True


SPACE = HopperSpace()


class ExploratoryChooser:
    def __init__(self, mode: str = "hop"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 9973 + 23)

    def decide(self, state: HopperState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.40:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if abs(float(state.obs[1])) > 0.09 or float(state.obs[0]) < 1.08:
            return Choice("recover", 16)
        return Choice("stride" if self.rng.random() < 0.6 else "fast", 16)
