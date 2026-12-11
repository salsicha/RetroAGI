"""ChoiceSpace and ChoiceSpec for 11-DOF Mobile Manipulator whole-body fetch-and-deliver."""

from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.language import INSTR_WIDTH
from retroagi.framework.spec import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import MobileManipState

BASE_WIDTH = 10
TASK_WIDTH = 12

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="base_arm",
            slots=0,
            width=BASE_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BASE_WIDTH,
        ),
        TokenGroup(name="task", slots=0, width=TASK_WIDTH, heads=1, scale=(1.0,) * TASK_WIDTH),
        TokenGroup(
            name="instruction",
            slots=0,
            width=INSTR_WIDTH,
            heads=1,
            scale=(1.0,) * INSTR_WIDTH,
        ),
    ),
    kinds=(Kind(name="whole_body", group=0, first=0, modifiers=len(CHOICES)),),
)


class MobileManipChoices:
    """5 whole-body locomotion + manipulation macros across base, arm, task & language."""

    spec = SPEC
    new_ground = 0.4

    def candidates(self, state: MobileManipState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: MobileManipState) -> Tuple[List[np.ndarray], dict]:
        pickup_dock = np.array([float(state.obj[0]) - 0.44, float(state.obj[1])])
        dropoff_dock = np.array([float(state.goal[0]) - 0.48, float(state.goal[1])])
        d_pick = float(np.linalg.norm(state.base[:2] - pickup_dock))
        d_drop = float(np.linalg.norm(state.base[:2] - dropoff_dock))
        d_pil = float(np.linalg.norm(state.base[:2] - np.array(state.pillar[:2])))
        base_arm = np.array(
            [
                *state.base,
                *state.base_vel,
                float(state.ee[2]),
                state.gripper * 20.0,
                1.0 if state.grasped else 0.0,
                d_pil,
            ],
            dtype=np.float32,
        )
        task = np.array(
            [
                *state.obj,
                *state.goal[:2],
                float(state.pillar[0] - state.base[0]),
                float(state.pillar[1] - state.base[1]),
                d_pick,
                d_drop,
                1.0 if ((not state.grasped) and d_pick < 0.20) else 0.0,
                1.0 if (state.grasped and d_drop < 0.16) else 0.0,
                float(np.linalg.norm(state.obj[:2] - state.goal[:2])),
            ],
            dtype=np.float32,
        )
        instr = np.asarray(state.instruction, dtype=np.float32).reshape(INSTR_WIDTH)
        return [base_arm, task, instr], {}

    def place(self, state: MobileManipState) -> Tuple[float, None]:
        pickup_dock = np.array([float(state.obj[0]) - 0.44, float(state.obj[1])])
        dropoff_dock = np.array([float(state.goal[0]) - 0.48, float(state.goal[1])])
        d_og = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        if not state.grasped and d_og < 0.25:
            # Delivered to far drop-off zone!
            return float(220.0 - 40.0 * d_og), None
        if not state.grasped:
            d_dock = float(np.linalg.norm(state.base[:2] - pickup_dock))
            d_eo = float(np.linalg.norm(state.ee - state.obj))
            prog = -30.0 * d_dock - 20.0 * d_eo
        else:
            d_dock = float(np.linalg.norm(state.base[:2] - dropoff_dock))
            prog = 165.0 - 45.0 * d_dock - 30.0 * d_og + float(state.obj[2]) * 15.0
        return float(prog), None

    def signature(self, candidate: Candidate, state: MobileManipState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold_safe"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: MobileManipState) -> bool:
        return True


class ScriptedMobileManipChooser:
    """Simple whole-body exploratory chooser used only for Stage 2 block-world seeding."""

    def decide(self, state: MobileManipState, last_event=None, last=None) -> Choice:
        pickup_dock = np.array([float(state.obj[0]) - 0.44, float(state.obj[1])])
        dropoff_dock = np.array([float(state.goal[0]) - 0.48, float(state.goal[1])])
        if not state.grasped:
            if float(np.linalg.norm(state.base[:2] - pickup_dock)) > 0.08:
                return Choice("drive_pickup", 24)
            return Choice("pick_payload", 24)
        if float(np.linalg.norm(state.base[:2] - dropoff_dock)) > 0.08:
            return Choice("drive_dropoff", 24)
        return Choice("place_payload", 24)
