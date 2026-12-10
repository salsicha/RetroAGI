"""Multi-pursuer 2D choice space & exploratory behaviour for Atari Ms. Pac-Man.

Encodes Ms. Pac-Man's 2D position, 4-way corridor openings, and nearest pellet
plus 4 variable-slot ghost tokens so the OutcomeNetwork attends over all 4
simultaneous pursuers in one forward pass."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import DistilledMsPacmanModel, MsPacmanState

BODY_WIDTH = 10
GHOST_WIDTH = 5
MAX_GHOSTS = 4

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="pacman",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
        TokenGroup(
            name="ghosts",
            slots=MAX_GHOSTS,
            width=GHOST_WIDTH,
            heads=1,
            scale=(1.0,) * GHOST_WIDTH,
        ),
    ),
    kinds=(Kind(name="nav", group=0, first=0, modifiers=len(CHOICES)),),
)


class MsPacmanSpace:
    spec = SPEC
    new_ground = 8.0

    def __init__(self, model: DistilledMsPacmanModel):
        self.model = model

    def candidates(self, state: MsPacmanState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: MsPacmanState) -> Tuple[List[np.ndarray], dict]:
        m = self.model
        ax, ay = state.agent_x, state.agent_y
        ou, or_, ol, od = m.open_dirs(ax, ay)
        pdx, pdy = m.nearest_pellet(state)
        min_g = min((abs(gx - ax) + abs(gy - ay) for gx, gy in state.ghosts), default=120.0)
        body = np.array(
            [
                (ax - 80.0) / 80.0,
                (ay - 85.0) / 85.0,
                ou,
                or_,
                ol,
                od,
                float(np.clip(pdx / 40.0, -2.5, 2.5)),
                float(np.clip(pdy / 40.0, -2.5, 2.5)),
                float(np.clip(min_g / 60.0, 0.0, 2.5)),
                float(state.pellets.sum()) / 150.0,
            ],
            dtype=np.float32,
        )

        g_rows = []
        sorted_g = sorted(state.ghosts, key=lambda g: abs(g[0] - ax) + abs(g[1] - ay))
        for gx, gy in sorted_g[:MAX_GHOSTS]:
            dx, dy = gx - ax, gy - ay
            dist = abs(dx) + abs(dy)
            g_rows.append(
                [
                    float(np.clip(dx / 50.0, -2.5, 2.5)),
                    float(np.clip(dy / 50.0, -2.5, 2.5)),
                    float(np.clip(dist / 60.0, 0.0, 3.0)),
                    1.0 if abs(dx) < 10.0 else 0.0,
                    1.0 if abs(dy) < 10.0 else 0.0,
                ]
            )
        g_arr = np.zeros((MAX_GHOSTS, GHOST_WIDTH), dtype=np.float32)
        if g_rows:
            g_arr[: len(g_rows)] = np.asarray(g_rows, dtype=np.float32)
        return [body, g_arr], {}

    def place(self, state: MsPacmanState) -> Tuple[float, None]:
        return state.score + 0.2 * state.step_count, None

    def signature(self, candidate: Candidate, state: MsPacmanState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return False

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: MsPacmanState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledMsPacmanModel, mode: str = "score"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 6131 + 17)

    def decide(self, state: MsPacmanState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.40:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        # If a ghost is close, move away along an open corridor; else seek nearest pellet!
        ax, ay = state.agent_x, state.agent_y
        near_g = min(state.ghosts, key=lambda g: abs(g[0] - ax) + abs(g[1] - ay), default=None)
        if near_g is not None and (abs(near_g[0] - ax) + abs(near_g[1] - ay)) < 28.0:
            dx, dy = ax - near_g[0], ay - near_g[1]
            ou, or_, ol, od = self.model.open_dirs(ax, ay)
            opts = [
                (dy if k == "down" else (-dy if k == "up" else (dx if k == "right" else -dx)), k)
                for k, flag in (("up", ou), ("right", or_), ("left", ol), ("down", od))
                if flag > 0.5
            ]
            if opts:
                opts.sort(key=lambda item: -item[0])
                return Choice(opts[0][1], 6)
        return Choice("seek", 6)
