"""ChoiceSpace and ChoiceSpec for the 12-DOF Unitree Go2 quadruped domain."""

from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.language import INSTR_WIDTH
from retroagi.framework.spec import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import Go2State

TRUNK_WIDTH = 13
LEG_WIDTH = 8
TERRAIN_WIDTH = 5

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="trunk",
            slots=0,
            width=TRUNK_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * TRUNK_WIDTH,
        ),
        TokenGroup(name="legs", slots=4, width=LEG_WIDTH, heads=1, scale=(1.0,) * LEG_WIDTH),
        TokenGroup(
            name="terrain",
            slots=0,
            width=TERRAIN_WIDTH,
            heads=1,
            scale=(1.0,) * TERRAIN_WIDTH,
        ),
        TokenGroup(
            name="instruction",
            slots=0,
            width=INSTR_WIDTH,
            heads=1,
            scale=(1.0,) * INSTR_WIDTH,
        ),
    ),
    kinds=(Kind(name="gait", group=0, first=0, modifiers=len(CHOICES)),),
)


class Go2Choices:
    """7 macro quadruped gaits + torso IMU, 4-leg, and 5-D terrain height-strip tokens."""

    spec = SPEC
    new_ground = 6.0

    def candidates(self, state: Go2State) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: Go2State) -> Tuple[List[np.ndarray], dict]:
        o = state.obs
        trunk = np.array(
            [
                (o[0] - 0.28) * 5.0,
                o[1],
                o[2],
                o[3],
                o[4],
                o[17],
                o[18],
                o[19],
                o[20] / 3.0,
                o[21] / 3.0,
                o[22] / 3.0,
                o[35],
                o[36],
            ],
            dtype=np.float32,
        )
        legs = np.zeros((4, LEG_WIDTH), dtype=np.float32)
        for li in range(4):
            q3 = o[5 + li * 3 : 5 + (li + 1) * 3]
            qd3 = o[23 + li * 3 : 23 + (li + 1) * 3] / 6.0
            sc = float(np.mean(state.b_scales[li * 3 : (li + 1) * 3]))
            legs[li] = [q3[0], q3[1], q3[2], qd3[0], qd3[1], qd3[2], sc, float(li) / 3.0]
        hl, hc, hr, d_obs, y_obs = state.terrain
        terrain = np.array(
            [
                hl * 10.0,
                hc * 10.0,
                hr * 10.0,
                float(np.clip(d_obs, 0.0, 2.0)) * 0.5,
                float(np.clip(y_obs, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        instr = np.asarray(state.instruction, dtype=np.float32).reshape(INSTR_WIDTH)
        return [trunk, legs, terrain, instr], {}

    def place(self, state: Go2State) -> Tuple[float, None]:
        instr = state.instruction
        if len(instr) >= 4 and instr[2] > 0.5:
            return float(state.y_pos * 45.0 + state.vx * 15.0), None
        if len(instr) >= 4 and instr[3] > 0.5:
            return float(-state.y_pos * 45.0 + state.vx * 15.0), None
        return float(state.vx * 20.0 + (state.z - 0.20) * 30.0), None

    def signature(self, candidate: Candidate, state: Go2State) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "brace"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: Go2State) -> bool:
        return True


class ScriptedGo2Chooser:
    """Exploration chooser used only for Stage 2 practice sampling."""

    def __init__(self):
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def decide(self, state: Go2State, last_event=None, last_choice=None) -> Choice:
        if self._rng.random() < 0.35:
            k, h = CHOICES[int(self._rng.integers(0, len(CHOICES)))]
            return Choice(k, h)
        if state.z < 0.23 or abs(float(state.quat[0])) < 0.85:
            return Choice("recover", 10)
        instr = state.instruction
        if len(instr) >= 8:
            if instr[2] > 0.5:
                return Choice("sidestep_left", 14)
            if instr[3] > 0.5:
                return Choice("sidestep_right", 14)
            if instr[4] > 0.5:
                return Choice("high_step", 14)
            if instr[1] > 0.5 or instr[6] > 0.5:
                return Choice("brace", 12)
            if instr[0] > 0.5:
                return Choice("sprint", 14)
        hl, hc, hr, d_obs, y_obs = state.terrain
        if hc >= 0.08 and d_obs < 0.80:
            return Choice("sidestep_right" if y_obs >= 0.05 else "sidestep_left", 14)
        if max(hl, hc, hr) >= 0.015 and d_obs < 0.65:
            return Choice("high_step", 14)
        return Choice("trot", 12)
