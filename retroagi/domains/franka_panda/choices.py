"""ChoiceSpace and relational arm/object/goal ChoiceSpec for the 7-DOF Franka
Emika Panda domain."""

from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import FrankaState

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


class FrankaChoices:
    """5 macro manipulation candidates + relational TCP/puck/goal token groups."""

    spec = SPEC
    new_ground = 6.0

    def candidates(self, state: FrankaState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: FrankaState) -> Tuple[List[np.ndarray], dict]:
        o = state.obs
        arm = np.concatenate([o[:7] / 2.5, np.clip(o[7:14] / 4.0, -3.0, 3.0)]).astype(np.float32)
        ee, obj, goal = o[14:17], o[17:20], o[20:23]
        d_eo = ee - obj
        d_og = obj - goal
        d_eg = ee - goal
        dist_eo = float(np.linalg.norm(d_eo))
        dist_og = float(np.linalg.norm(d_og[:2]))
        mean_scale = float(np.mean(state.b_scales))
        task = np.zeros((2, OBJ_WIDTH), dtype=np.float32)
        task[0] = np.concatenate([d_eo, obj, [dist_eo, dist_og, mean_scale]])
        task[1] = np.concatenate([d_og, d_eg, [1.0 if dist_eo <= 0.11 else 0.0, dist_og, 1.0]])
        return [arm, task], {}

    def place(self, state: FrankaState) -> Tuple[float, None]:
        dist_og = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        dist_eo = float(np.linalg.norm(state.ee - state.obj))
        return float((0.40 - dist_og) * 100.0 + (0.30 - dist_eo) * 20.0), None

    def signature(self, candidate: Candidate, state: FrankaState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: FrankaState) -> bool:
        return True


class ScriptedFrankaChooser:
    """Simple exploration chooser used only for Stage 2 practice sampling."""

    def __init__(self):
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def decide(self, state: FrankaState, last_event=None, last_choice=None) -> Choice:
        d_obj_goal = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        d_ee_obj = float(np.linalg.norm(state.ee - state.obj))
        if self._rng.random() < 0.35:
            k, h = CHOICES[int(self._rng.integers(0, len(CHOICES)))]
            return Choice(k, h)
        if d_obj_goal < 0.09:
            return Choice("fine", 10)
        if d_ee_obj > 0.14:
            return Choice("approach", 12)
        return Choice("push", 10)
