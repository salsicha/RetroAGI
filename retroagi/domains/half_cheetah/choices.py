"""Choice space and exploratory behaviour for MuJoCo HalfCheetah-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import CheetahState

BODY_WIDTH = 23
SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="cheetah",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class CheetahSpace:
    spec = SPEC
    new_ground = 15.0

    def candidates(self, state: CheetahState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: CheetahState) -> Tuple[List[np.ndarray], dict]:
        o = state.obs
        vec = np.concatenate(
            [
                o[:8].astype(np.float32),
                (o[8:] / 5.0).astype(np.float32),
                np.asarray(state.b_scales, dtype=np.float32),
            ]
        )
        return [vec], {}

    def place(self, state: CheetahState) -> Tuple[float, None]:
        return state.x_pos * 20.0 + state.step_count * 0.2, None

    def signature(self, candidate: Candidate, state: CheetahState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("recover", "brake")

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: CheetahState) -> bool:
        return True


SPACE = CheetahSpace()


class ExploratoryChooser:
    def __init__(self, mode: str = "run"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 9973 + 41)

    def decide(self, state: CheetahState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if abs(float(state.obs[1])) > 0.55:
            return Choice("recover", 14)
        return Choice("sprint" if self.rng.random() < 0.7 else "cruise", 16)
