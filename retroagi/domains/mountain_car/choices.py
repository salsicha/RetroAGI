"""Choice space for MountainCar (framework/interfaces.ChoiceSpace)."""

import math
import random

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import MountainCarState

GROUPS = (
    TokenGroup("car", 0, 8, len(CHOICES), (1.0, 0.07, 1.0, 1.0, 1.0, 0.002, 0.005, 200.0)),
    TokenGroup("arena", 1, 3, 1, (1.0, 1.0, 0.07)),
)
SPEC = ChoiceSpec(GROUPS, (Kind("skill", 0, 0, len(CHOICES)),))


class MountainCarSpace:
    spec = SPEC
    new_ground = 12.0

    def candidates(self, state: MountainCarState):
        return [
            Candidate(Choice(kind, hold), 0, None, idx)
            for idx, (kind, hold) in enumerate(CHOICES)
        ]

    def tokens(self, state: MountainCarState) -> tuple:
        dist_goal = state.goal_x - state.x
        slope_proxy = math.cos(3.0 * state.x)
        speed_sq = state.v * state.v * 200.0
        car = np.array(
            [
                state.x,
                state.v,
                dist_goal,
                slope_proxy,
                speed_sq,
                state.force_est,
                state.grav_est,
                float(state.step_count),
            ],
            np.float32,
        )
        arena = np.array([[state.goal_x, state.x_min, state.v_max]], np.float32)
        return (car, arena), {}

    def place(self, state: MountainCarState) -> tuple:
        e = 0.5 * state.v * state.v - (state.grav_est / 3.0) * math.sin(3.0 * state.x)
        return e * 40000.0, None

    def signature(self, candidate, state: MountainCarState) -> tuple:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate) -> bool:
        return candidate.choice.kind == "coast"

    def still(self, candidate) -> bool:
        return False

    def changing(self, state: MountainCarState) -> bool:
        return True


class ExploratoryChooser:
    """Simple random/exploratory behaviour used only to visit diverse states
    during round-1 outcome sampling in Distilled Block MountainCar (never a
    hand-crafted optimal solver)."""

    def __init__(self, mode: str = "fast"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def decide(self, state: MountainCarState, last_event, last_choice):
        opts = SPACE.candidates(state)
        # Mildly favor directional pushes over coasting so states span the valley.
        weights = [2.0 if c.choice.kind != "coast" else 0.3 for c in opts]
        return self.rng.choices(opts, weights=weights, k=1)[0].choice


SPACE = MountainCarSpace()
