"""Choice space for continuous-torque Pendulum-v1."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import PendulumState

GROUPS = (
    TokenGroup("pendulum", 0, 8, len(CHOICES), (1.0, 1.0, 8.0, 15.0, 1.5, 0.3, 40.0, 200.0)),
    TokenGroup("goal", 1, 2, 1, (2.0, 0.1)),
)
SPEC = ChoiceSpec(GROUPS, (Kind("skill", 0, 0, len(CHOICES)),))


class PendulumSpace:
    spec = SPEC
    new_ground = 10.0

    def candidates(self, state: PendulumState):
        return [
            Candidate(Choice(kind, hold), 0, None, idx)
            for idx, (kind, hold) in enumerate(CHOICES)
        ]

    def tokens(self, state: PendulumState) -> tuple:
        g_eff = state.grav_est / max(state.dt, 1e-4)
        e_err = 0.5 * state.omega * state.omega + g_eff * (math.cos(state.theta) - 1.0)
        pend = np.array(
            [
                math.cos(state.theta),
                math.sin(state.theta),
                state.omega,
                e_err,
                state.grav_est,
                state.ctrl_est,
                float(state.upright_steps),
                float(state.step_count),
            ],
            np.float32,
        )
        goal = np.array([[state.u_max, state.dt]], np.float32)
        return (pend, goal), {}

    def place(self, state: PendulumState) -> tuple:
        return math.cos(state.theta) * 35.0 + state.upright_steps * 2.5, None

    def signature(self, candidate, state: PendulumState) -> tuple:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate) -> bool:
        return candidate.choice.kind == "brake"

    def still(self, candidate) -> bool:
        return False

    def changing(self, state: PendulumState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, mode: str = "upright"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def decide(self, state: PendulumState, last_event, last_choice):
        opts = SPACE.candidates(state)
        return self.rng.choice(opts).choice


SPACE = PendulumSpace()
