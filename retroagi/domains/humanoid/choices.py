"""Multi-gait 17-DOF 3D choice space & exploratory behaviour for MuJoCo Humanoid-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import DistilledHumanoidModel, HumanoidState

STATE_WIDTH = 62  # 45-D 3D kinematics + 17-D online RLS torque scales

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="humanoid",
            slots=0,
            width=STATE_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * STATE_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class HumanoidSpace:
    spec = SPEC
    new_ground = 6.0

    def __init__(self, model: DistilledHumanoidModel):
        self.model = model

    def candidates(self, state: HumanoidState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: HumanoidState) -> Tuple[List[np.ndarray], dict]:
        obs = state.obs
        vec = np.array(
            [
                (obs[0] - 1.35) * 3.0,
                *obs[1:5],
                *obs[5:22],
                *(obs[22:28] / 4.0),
                *(obs[28:45] / 6.0),
                *state.b_scales,
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: HumanoidState) -> Tuple[float, None]:
        return state.x_pos * 25.0 + state.step_count * 1.0, None

    def signature(self, candidate: Candidate, state: HumanoidState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: HumanoidState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledHumanoidModel, mode: str = "walk"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 7369 + 29)

    def decide(self, state: HumanoidState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if float(state.obs[0]) < 1.18 or abs(float(state.obs[1])) < 0.85:
            return Choice("recover", 12)
        return Choice("stride", 14)
