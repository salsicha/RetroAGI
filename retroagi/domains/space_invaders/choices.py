"""Multi-entity choice space & exploratory behaviour for Atari Space Invaders.

Encodes the player ship + top-3 incoming enemy projectiles + top-6 nearest/lowest
aliens in the marching formation so the OutcomeNetwork attends over both threats
and targets simultaneously."""

import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CHOICES, Choice
from .distilled_world import DistilledSpaceInvadersModel, SpaceInvadersState

BODY_WIDTH = 9
ENTITY_WIDTH = 5
MAX_ENTITIES = 9  # up to 3 incoming bullets + 6 priority aliens

SPEC = ChoiceSpec(
    groups=(
        TokenGroup(
            name="ship",
            slots=0,
            width=BODY_WIDTH,
            heads=len(CHOICES),
            scale=(1.0,) * BODY_WIDTH,
        ),
        TokenGroup(
            name="entities",
            slots=MAX_ENTITIES,
            width=ENTITY_WIDTH,
            heads=1,
            scale=(1.0,) * ENTITY_WIDTH,
        ),
    ),
    kinds=(Kind(name="combat", group=0, first=0, modifiers=len(CHOICES)),),
)


class SpaceInvadersSpace:
    spec = SPEC
    new_ground = 8.0

    def __init__(self, model: DistilledSpaceInvadersModel):
        self.model = model

    def candidates(self, state: SpaceInvadersState) -> List[Candidate]:
        return [
            Candidate(choice=Choice(kind=k, hold=h), kind=0, ref=None, modifier=i)
            for i, (k, h) in enumerate(CHOICES)
        ]

    def tokens(self, state: SpaceInvadersState) -> Tuple[List[np.ndarray], dict]:
        m = self.model
        px = state.player_x
        b_dx, b_dy, b_tti = m.nearest_threat(state)
        low_y = max((ay for _, ay in state.aliens), default=40.0)
        body = np.array(
            [
                (px - 80.0) / 60.0,
                (px - m.x_min) / 60.0,
                (m.x_max - px) / 60.0,
                1.0 if state.player_bullet is None else 0.0,
                float(np.clip(b_dx / 30.0, -2.5, 2.5)),
                float(np.clip(b_dy / 80.0, -1.0, 2.5)),
                float(np.clip(b_tti / 20.0, 0.0, 3.0)),
                (m.player_y - low_y) / 100.0,
                len(state.aliens) / 36.0,
            ],
            dtype=np.float32,
        )

        rows = []
        # Up to 3 closest incoming enemy projectiles (type=1.0).
        bullets = sorted(state.enemy_bullets, key=lambda p: abs(p[0] - px) + max(0.0, m.player_y - p[1]) * 0.5)
        for bx, by in bullets[:3]:
            rows.append(
                [
                    1.0,
                    float(np.clip((bx - px) / 50.0, -2.5, 2.5)),
                    float(np.clip((m.player_y - by) / 100.0, -0.5, 2.0)),
                    1.0 if abs(bx - px) < 12.0 else 0.0,
                    1.0 if (m.player_y - by) < 45.0 else 0.0,
                ]
            )
        # Up to 6 priority aliens (closest + lowest, type=0.0).
        aliens = sorted(state.aliens, key=lambda p: abs(p[0] - px) - 0.5 * p[1])
        for ax, ay in aliens[: MAX_ENTITIES - len(rows)]:
            rows.append(
                [
                    0.0,
                    float(np.clip((ax - px) / 50.0, -2.5, 2.5)),
                    float(np.clip((m.player_y - ay) / 100.0, -0.5, 2.0)),
                    1.0 if abs(ax - px) < 8.0 else 0.0,
                    float(state.march_dir),
                ]
            )
        ent_arr = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, ENTITY_WIDTH), dtype=np.float32)
        return [body, ent_arr], {}

    def place(self, state: SpaceInvadersState) -> Tuple[float, None]:
        return state.score + 8.0 * state.kills + 0.1 * state.step_count, None

    def signature(self, candidate: Candidate, state: SpaceInvadersState) -> Tuple[str, int]:
        return candidate.choice.kind, candidate.choice.hold

    def waits(self, candidate: Candidate) -> bool:
        return candidate.choice.kind in ("dodge_left", "dodge_right", "hold_fire")

    def still(self, candidate: Candidate) -> bool:
        return candidate.choice.kind == "hold_fire"

    def changing(self, state: SpaceInvadersState) -> bool:
        return True


class ExploratoryChooser:
    def __init__(self, model: DistilledSpaceInvadersModel, mode: str = "score"):
        self.model = model
        self.mode = mode
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed * 7717 + 13)

    def decide(self, state: SpaceInvadersState, last_event=None, last_choice=None) -> Choice:
        if self.rng.random() < 0.35:
            k, h = self.rng.choice(CHOICES)
            return Choice(k, h)
        b_dx, _, b_tti = self.model.nearest_threat(state)
        if abs(b_dx) < 12.0 and b_tti < 14.0:
            if b_dx >= 0.0 and state.player_x > self.model.x_min + 14.0:
                return Choice("dodge_left", 6)
            return Choice("dodge_right", 6)
        return Choice("attack_nearest" if self.rng.random() < 0.6 else "attack_lowest", 8)
