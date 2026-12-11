"""ChoiceSpace and ChoiceSpec for 16-DOF Bimanual Dual-Franka cooperative handover."""

from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.language import INSTR_WIDTH
from retroagi.framework.spec import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import BimanualState

ARM_WIDTH = 10
TASK_WIDTH = 12

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="arm_a",
            slots=0,
            width=ARM_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * ARM_WIDTH,
        ),
        TokenGroup(name="arm_b", slots=0, width=ARM_WIDTH, heads=1, scale=(1.0,) * ARM_WIDTH),
        TokenGroup(name="task", slots=0, width=TASK_WIDTH, heads=1, scale=(1.0,) * TASK_WIDTH),
        TokenGroup(
            name="instruction",
            slots=0,
            width=INSTR_WIDTH,
            heads=1,
            scale=(1.0,) * INSTR_WIDTH,
        ),
    ),
    kinds=(Kind(name="coop", group=0, first=0, modifiers=len(CHOICES)),),
)


class BimanualChoices:
    """4 cooperative macro skills across Arm A, Arm B, handover task & language tokens."""

    spec = SPEC
    new_ground = 0.4

    def candidates(self, state: BimanualState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: BimanualState) -> Tuple[List[np.ndarray], dict]:
        arm_a = np.array(
            [
                *state.ee_a,
                *(state.obj - state.ee_a) * 3.0,
                *(state.handover - state.ee_a) * 3.0,
                state.gripper_a * 20.0,
            ],
            dtype=np.float32,
        )
        arm_b = np.array(
            [
                *state.ee_b,
                *(state.obj - state.ee_b) * 3.0,
                *(state.goal - state.ee_b) * 3.0,
                state.gripper_b * 20.0,
            ],
            dtype=np.float32,
        )
        d_ho = float(np.linalg.norm(state.obj[:2] - state.handover[:2]))
        d_g = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        a_clear = 1.0 if float(state.ee_a[0]) <= 0.54 else 0.0
        on_ho = 1.0 if (d_ho < 0.085 and float(state.obj[2]) < 0.070) else 0.0
        task = np.array(
            [
                *state.obj,
                *state.handover[:2],
                *state.goal[:2],
                d_ho * 4.0,
                d_g * 4.0,
                a_clear,
                on_ho,
                float(state.obstacle[3]),
            ],
            dtype=np.float32,
        )
        instr = np.asarray(state.instruction, dtype=np.float32).reshape(INSTR_WIDTH)
        return [arm_a, arm_b, task, instr], {}

    def place(self, state: BimanualState) -> Tuple[float, None]:
        d_goal = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        prog = (float(state.obj[0]) - 0.40) * 100.0 - 25.0 * d_goal
        if float(state.obj[0]) < 0.57:
            prog -= 35.0 * float(np.linalg.norm(state.ee_a - state.obj))
            if state.gripper_a < 0.039:
                prog += 3.0
        else:
            prog -= 35.0 * float(np.linalg.norm(state.ee_b - state.obj))
            prog -= 25.0 * max(0.0, float(state.ee_a[0]) - 0.50)
            if state.gripper_b < 0.039:
                prog += 3.0
        return float(prog), None

    def signature(self, candidate: Candidate, state: BimanualState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("retract_both", "hold_safe")

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: BimanualState) -> bool:
        return True


class ScriptedBimanualChooser:
    """Simple exploratory cooperative chooser used only for Stage 2 block-world seeding."""

    def decide(self, state: BimanualState, last_event=None, last=None) -> Choice:
        d_ho = float(np.linalg.norm(state.obj[:2] - state.handover[:2]))
        if float(state.obj[0]) < 0.56 or (d_ho > 0.075 and float(state.obj[0]) < 0.65):
            return Choice("arm_a_handover", 24)
        if float(state.ee_a[0]) > 0.54:
            return Choice("retract_both", 12)
        return Choice("arm_b_deliver", 24)
