"""Multi-gait 3D choice space & exploratory behaviour for MuJoCo Ant-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import AntState, DistilledAntModel

STATE_WIDTH = 35  # 27-D 3D kinematics + 8-D online RLS torque scales

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="ant",
            slots=0,
            width=STATE_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * STATE_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class AntSpace:
    spec = SPEC
    new_ground = 6.0

    def __init__(self, model: DistilledAntModel):
        self.model = model

    def candidates(self, state: AntState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: AntState) -> Tuple[List[np.ndarray], dict]:
        obs = state.obs
        vec = np.array(
            [
                (obs[0] - 0.65) * 3.0,
                obs[1],
                obs[2],
                obs[3],
                obs[4],
                *obs[5:13],
                *(obs[13:19] / 4.0),
                *(obs[19:27] / 6.0),
                *state.b_scales,
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: AntState) -> Tuple[float, None]:
        return state.x_pos * 20.0 + state.step_count * 0.4, None

    def signature(self, candidate: Candidate, state: AntState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: AntState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledAntModel, mode: str = "run"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 7349 + 23)

    def decide(self, state: AntState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if float(state.obs[0]) < 0.38 or abs(float(state.obs[1])) < 0.72:
            return Choice("recover", 14)
        return Choice("sprint", 16)
