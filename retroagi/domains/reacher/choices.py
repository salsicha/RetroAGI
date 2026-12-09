"""Choice space and exploratory behaviour for MuJoCo Reacher-v5."""

import math
import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import ReacherState

ARM_WIDTH = 14
SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="arm",
            slots=0,
            width=ARM_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * ARM_WIDTH,
        ),
    ),
    kinds=(Kind(name="arm_skill", group=0, first=0, modifiers=len(CHOICES)),),
)


class ReacherSpace:
    spec = SPEC

    def candidates(self, state: ReacherState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: ReacherState) -> Tuple[List[np.ndarray], dict]:
        tip_x, tip_y = state.tip()
        dx = state.tx - tip_x
        dy = state.ty - tip_y
        dist = math.hypot(dx, dy)
        vec = np.array(
            [
                math.cos(state.q1),
                math.sin(state.q1),
                math.cos(state.q2),
                math.sin(state.q2),
                state.dq1 / 10.0,
                state.dq2 / 10.0,
                state.tx / 0.25,
                state.ty / 0.25,
                dx / 0.25,
                dy / 0.25,
                dist / 0.30,
                state.hold_steps / 10.0,
                state.b1_scale,
                state.b2_scale,
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: ReacherState) -> Tuple[float, None]:
        return self.advance(state), None

    def signature(self, candidate: Candidate, state: ReacherState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: ReacherState) -> bool:
        return True

    def spot(self, state: ReacherState) -> Tuple[int, int, int]:
        return (int(round(state.q1 * 4.0)), int(round(state.q2 * 4.0)), int(round(state.dist() * 20.0)))

    def advance(self, state: ReacherState) -> float:
        return (0.40 - state.dist()) * 100.0 + state.hold_steps * 5.0

    def same_choice(self, a: Choice, b: Choice) -> bool:
        return a == b

    def same_thing(self, a: Choice, b: Choice) -> bool:
        return a.kind == b.kind

    new_ground = 8.0


SPACE = ReacherSpace()


class ExploratoryChooser:
    """Diverse behaviour chooser for snapshot-and-branch sampling in Block Reacher."""

    def __init__(self, mode: str = "reach"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 9973 + 17)

    def decide(self, state: ReacherState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if state.dist() < 0.04:
            return Choice("fine_hold", 25)
        return Choice("reach_up" if state.q2 >= 0.0 else "reach_down", 10)
