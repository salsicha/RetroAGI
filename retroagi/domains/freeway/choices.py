"""Multi-entity choice space & exploratory behaviour for Atari Freeway.

Encodes the vertical agent plus one token per discovered horizontal traffic
lane (10 slots) so the OutcomeNetwork transformer attends across all 10
simultaneously moving traffic lanes in one forward pass."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import DistilledFreewayModel, FreewayState

BODY_WIDTH = 6
LANE_WIDTH = 8
MAX_LANES = 10

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="chicken",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
        TokenGroup(
            name="lanes",
            slots=MAX_LANES,
            width=LANE_WIDTH,
            heads=1,
            scale=(1.0,) * LANE_WIDTH,
        ),
    ),
    kinds=(Kind(name="move", group=0, first=0, modifiers=len(CHOICES)),),
)


class FreewaySpace:
    spec = SPEC
    new_ground = 6.0

    def __init__(self, model: DistilledFreewayModel):
        self.model = model

    def candidates(self, state: FreewayState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, steps=s), kind=0, ref=None, modifier=i)
            for i, (k, s) in enumerate(CHOICES)
        ]

    def tokens(self, state: FreewayState) -> Tuple[List[np.ndarray], dict]:
        m = self.model
        span = max(1.0, m.agent_y_max - m.agent_y_min)
        y_frac = (state.agent_y - m.agent_y_min) / span
        # Nearest lane ahead (smaller y) and current lane timing summary.
        centers = m.lane_centers()
        ahead = [i for i, cy in enumerate(centers) if cy < state.agent_y - 2.0]
        next_i = max(ahead) if ahead else 0
        _, next_enter, next_clear = m.lane_hazard_timing(next_i, state.lane_cars[next_i])
        body = np.array(
            [
                y_frac,
                1.0 - y_frac,
                1.0 if state.stun_frames > 0 else 0.0,
                min(next_enter, 40.0) / 20.0,
                min(next_clear, 40.0) / 20.0,
                m.lane_speeds[next_i] / 2.0,
            ],
            dtype=np.float32,
        )

        lane_rows = []
        for li in range(min(MAX_LANES, m.n_lanes)):
            cy = centers[li]
            dy = (cy - state.agent_y) / 64.0
            vx = m.lane_speeds[li]
            d_min, t_enter, t_clear = m.lane_hazard_timing(li, state.lane_cars[li])
            # Also check if a car is right on top of agent_x now!
            overlap = 1.0 if d_min <= 0.1 else 0.0
            n_cars = len(state.lane_cars[li]) / 4.0
            lane_rows.append(
                [
                    dy,
                    1.0 if abs(cy - state.agent_y) < 10.0 else 0.0,
                    vx / 2.0,
                    min(d_min, 80.0) / 40.0,
                    min(t_enter, 40.0) / 20.0,
                    min(t_clear, 40.0) / 20.0,
                    overlap,
                    n_cars,
                ]
            )
        lanes_arr = (
            np.asarray(lane_rows, dtype=np.float32)
            if lane_rows
            else np.zeros((0, LANE_WIDTH), dtype=np.float32)
        )
        return [body, lanes_arr], {}

    def place(self, state: FreewayState) -> Tuple[float, None]:
        span = max(1.0, self.model.agent_y_max - self.model.agent_y_min)
        return (self.model.agent_y_max - state.agent_y) / span * 100.0 + 100.0 * state.score, None

    def signature(self, candidate: Candidate, state: FreewayState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.steps

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("wait", "retreat")

    def still(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "wait"

    def changing(self, state: FreewayState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledFreewayModel, mode: str = "cross"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 8861 + 19)

    def decide(self, state: FreewayState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, s = self.rng.choice(CHOICES)
            return Choice(k, s)
        # Heuristic exploratory chooser: check next lane ahead!
        centers = self.model.lane_centers()
        ahead = [i for i, cy in enumerate(centers) if cy < state.agent_y - 2.0]
        if not ahead:
            return Choice("advance", 1)
        li = max(ahead)
        _, t_enter, _ = self.model.lane_hazard_timing(li, state.lane_cars[li])
        if t_enter > 11.0:
            return Choice("advance", 1)
        return Choice("wait", 4)
