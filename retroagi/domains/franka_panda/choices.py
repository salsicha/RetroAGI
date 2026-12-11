"""ChoiceSpace and relational arm/object/goal ChoiceSpec for the 7-DOF Franka
Emika Panda domain."""

from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.language import INSTR_WIDTH
from retroagi.framework.spec import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import FrankaState, obstacle_blocks_segment

ARM_WIDTH = 14
OBJ_WIDTH = 9
OBS_WIDTH = 6

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="arm", slots=0, width=ARM_WIDTH, heads=len(CHOICES), scale=(1.0,) * ARM_WIDTH
        ),
        TokenGroup(name="task", slots=2, width=OBJ_WIDTH, heads=1, scale=(1.0,) * OBJ_WIDTH),
        TokenGroup(name="obstacle", slots=0, width=OBS_WIDTH, heads=1, scale=(1.0,) * OBS_WIDTH),
        TokenGroup(
            name="instruction",
            slots=0,
            width=INSTR_WIDTH,
            heads=1,
            scale=(1.0,) * INSTR_WIDTH,
        ),
    ),
    kinds=(Kind(name="manip", group=0, first=0, modifiers=len(CHOICES)),),
)


class FrankaChoices:
    """7 macro manipulation candidates (incl. route_left/route_right/grasp_carry)
    + relational arm, puck/goal, and obstacle/gripper token groups."""

    spec = SPEC
    new_ground = 2.5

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

        blocked, perp = obstacle_blocks_segment(obj, goal, state.obstacle)
        active = 1.0 if (len(state.obstacle) >= 4 and state.obstacle[3] > 0.5) else 0.0
        obs_tok = np.array(
            [
                (state.obstacle[0] - float(obj[0])) * 4.0 if active else 0.0,
                (state.obstacle[1] - float(obj[1])) * 4.0 if active else 0.0,
                float(state.obstacle[2] * 10.0) if active else 0.0,
                active,
                1.0 if blocked else 0.0,
                float(np.clip(perp * 6.0, -2.0, 2.0)) if active else float(state.gripper * 20.0),
            ],
            dtype=np.float32,
        )
        instr = np.asarray(state.instruction, dtype=np.float32).reshape(INSTR_WIDTH)
        return [arm, task, obs_tok, instr], {}

    def place(self, state: FrankaState) -> Tuple[float, None]:
        dist_og = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        dist_eo = float(np.linalg.norm(state.ee - state.obj))
        prog = (0.40 - dist_og) * 100.0 + (0.30 - dist_eo) * 20.0
        instr = state.instruction
        if len(state.obstacle) >= 4 and state.obstacle[3] > 0.5:
            mx, my, hy = state.obstacle[0], state.obstacle[1], state.obstacle[2]
            if float(state.obj[0]) < mx + 0.03:
                if len(instr) >= 4 and instr[2] > 0.5:
                    prog += max(0.0, float(state.obj[1]) - my) * 160.0
                elif len(instr) >= 4 and instr[3] > 0.5:
                    prog += max(0.0, my - float(state.obj[1])) * 160.0
                else:
                    prog += min(abs(float(state.obj[1]) - my), hy + 0.08) * 140.0
        if len(instr) >= 6 and instr[5] > 0.5:
            prog += max(0.0, (0.048 - state.gripper) * 350.0)
        return float(prog), None

    def signature(self, candidate: Candidate, state: FrankaState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: FrankaState) -> bool:
        return True


class ScriptedFrankaChooser:
    """Exploration chooser used only for Stage 2 practice sampling."""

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
        instr = state.instruction
        if len(instr) >= 7:
            if instr[2] > 0.5:
                return Choice("route_left", 14)
            if instr[3] > 0.5:
                return Choice("route_right", 14)
            if instr[5] > 0.5 or instr[4] > 0.5:
                return Choice("lift_over", 18)
            if instr[1] > 0.5:
                return Choice("fine", 10)
            if instr[6] > 0.5:
                return Choice("hold", 8)
        blocked, perp = obstacle_blocks_segment(state.obj, state.goal, state.obstacle)
        if blocked:
            if self._rng.random() < 0.55:
                return Choice("lift_over", 18)
            return Choice("route_right" if perp >= 0.0 else "route_left", 14)
        if d_obj_goal < 0.09:
            return Choice("fine", 10)
        if d_ee_obj > 0.14:
            return Choice("approach", 12)
        return Choice("push", 12)
