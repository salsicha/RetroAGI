"""Multi-gait choice space & exploratory behaviour for MuJoCo Walker2d-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import DistilledWalkerModel, WalkerState

STATE_WIDTH = 23  # 17-D obs + 6-D online RLS torque scales

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="walker",
            slots=0,
            width=STATE_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * STATE_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class WalkerSpace:
    spec = SPEC
    new_ground = 6.0

    def __init__(self, model: DistilledWalkerModel):
        self.model = model

    def candidates(self, state: WalkerState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: WalkerState) -> Tuple[List[np.ndarray], dict]:
        obs = state.obs
        vec = np.array(
            [
                (obs[0] - 1.25) * 3.0,
                obs[1] * 3.0,
                obs[2],
                obs[3],
                obs[4],
                obs[5],
                obs[6],
                obs[7],
                obs[8] / 4.0,
                obs[9] / 3.0,
                obs[10] / 4.0,
                obs[11] / 5.0,
                obs[12] / 5.0,
                obs[13] / 5.0,
                obs[14] / 5.0,
                obs[15] / 5.0,
                obs[16] / 5.0,
                *state.b_scales,
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: WalkerState) -> Tuple[float, None]:
        return state.x_pos * 25.0 + state.step_count * 0.5, None

    def signature(self, candidate: Candidate, state: WalkerState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: WalkerState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledWalkerModel, mode: str = "walk"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 7331 + 19)

    def decide(self, state: WalkerState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if abs(float(state.obs[1])) > 0.35 or float(state.obs[0]) < 1.05:
            return Choice("recover", 14)
        return Choice("stride", 16)
