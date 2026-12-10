"""Choice space and exploratory behaviour for zero-RAM Atari Breakout."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import BreakoutState

# 8 ball/paddle features + 6 column-density summary features (3 left/mid/right + top/bot)
STATE_WIDTH = 14
SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="court",
            slots=0,
            width=STATE_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * STATE_WIDTH,
        ),
    ),
    kinds=(Kind(name="return_aim", group=0, first=0, modifiers=len(CHOICES)),),
)


class BreakoutSpace:
    spec = SPEC
    new_ground = 8.0

    def candidates(self, state: BreakoutState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, part=p), kind=0, ref=None, modifier=i)
            for i, (k, p) in enumerate(CHOICES)
        ]

    def tokens(self, state: BreakoutState) -> Tuple[List[np.ndarray], dict]:
        b = state.bricks.astype(np.float32)
        n_cols = b.shape[1]
        c1, c2 = n_cols // 3, (2 * n_cols) // 3
        vec = np.array(
            [
                (state.ball_x - 80.0) / 80.0,
                (state.ball_y - 110.0) / 100.0,
                state.ball_vx / 3.0,
                state.ball_vy / 3.0,
                (state.paddle_x - 80.0) / 80.0,
                (state.ball_x - state.paddle_x) / 80.0,
                1.0 if state.ball_active else 0.0,
                1.0 if state.ball_vy > 0.0 else 0.0,
                float(b[:, :c1].mean()),
                float(b[:, c1:c2].mean()),
                float(b[:, c2:].mean()),
                float(b[: b.shape[0] // 2, :].mean()),
                float(b[b.shape[0] // 2 :, :].mean()),
                float(b.mean()),
            ],
            dtype=np.float32,
        )
        return [vec], {}

    def place(self, state: BreakoutState) -> Tuple[float, None]:
        return 12.0 * state.returns + 4.0 * state.score, None

    def signature(self, candidate: Candidate, state: BreakoutState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.part

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "rest"

    def still(self, candidate: Candidate) -> bool:
        return False

    def changing(self, state: BreakoutState) -> bool:
        return True


SPACE = BreakoutSpace()


class ExploratoryChooser:
    def __init__(self, mode: str = "points"):
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 9973 + 31)

    def decide(self, state: BreakoutState, last_event=None, last_choice=None) -> Choice:
        if state.ball_vy <= 0.05:
            return Choice("rest", 0)
        return Choice("return", self.rng.randrange(5))
