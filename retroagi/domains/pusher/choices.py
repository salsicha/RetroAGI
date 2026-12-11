"""Choice space & relational arm/object/goal tokenization for MuJoCo Pusher-v5."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import PusherState

ARM_WIDTH = 14
OBJ_WIDTH = 9

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="arm", slots=0, width=ARM_WIDTH, heads=len(CHOICES), scale=(1.0,) * ARM_WIDTH
        ),
        TokenGroup(name="task", slots=2, width=OBJ_WIDTH, heads=1, scale=(1.0,) * OBJ_WIDTH),
    ),
    kinds=(Kind(name="manip", group=0, first=0, modifiers=len(CHOICES)),),
)


class PusherSpace:
    spec = SPEC
    new_ground = 6.0

    def candidates(self, state: PusherState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: PusherState) -> Tuple[List[np.ndarray], dict]:
        o = state.obs
        arm = np.concatenate([o[:7] / 2.0, np.clip(o[7:14] / 6.0, -3.0, 3.0)]).astype(np.float32)
        tip, obj, goal = o[14:17], o[17:20], o[20:23]
        d_to = tip - obj
        d_og = obj - goal
        d_tg = tip - goal
        task = np.zeros((2, OBJ_WIDTH), dtype=np.float32)
        task[0] = np.concatenate(
            [d_to, obj, [state.tip_to_obj, state.obj_to_goal, float(state.step_count) / 100.0]]
        )
        task[1] = np.concatenate(
            [d_og, d_tg, [1.0 if state.tip_to_obj <= 0.15 else 0.0, state.obj_to_goal, 1.0]]
        )
        return [arm, task], {}

    def place(self, state: PusherState) -> Tuple[float, None]:
        return float((0.80 - state.obj_to_goal) * 80.0 + (0.60 - state.tip_to_obj) * 20.0), None

    def signature(self, candidate: Candidate, state: PusherState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: PusherState) -> bool:
        return True


SPACE = PusherSpace()


class ExploratoryChooser:
    def __init__(self, mode: str = "push"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6553 + 17)

    def decide(self, state: PusherState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.45:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        if state.tip_to_obj > 0.18:
            return Choice("approach", 10)
        if state.obj_to_goal < 0.14:
            return Choice("fine", 12)
        return Choice("push", 10)
