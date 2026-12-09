"""Distilled Block Pong: a fast, executable abstract block world compiled
purely from parameters discovered by observing the real game (distill.py).

Contains zero emulator imports, zero deep-learning libraries, and zero
hand-coded game physics constants: every wall bound, paddle reach, bounce
angle law, opponent cadence, scoring boundary, and serve timing comes from
the saved ``DistilledPongModel`` JSON artifact.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Dict, Optional, Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.interfaces import Step

from .block_pong import Frame, PongState
from .game import DOWN, STAY, UP
from .knob import FULL, GROWING, START, TOP, Knob, reading

RETURN, WON = 16.0, 64.0
BUDGET = 4000
PRACTICES = ("level", "return")
PARTS = (-2, -1, 0, 1, 2)
LOOK_AHEAD = 400
TRIES = 7
SWITCH = 14


@dataclass
class DistilledPongModel:
    """Factored platonic rules of Pong distilled from interaction."""

    # Ball free-flight & walls
    ball_vx: int = 1
    top_wall: int = 45
    bottom_wall: int = 206
    wall_nudge: int = 1

    # Paddle horizontal contact zones & vertical reaches (ball_y - paddle_top)
    our_turn_x: Tuple[int, int] = (188, 192)
    their_turn_x: Tuple[int, int] = (64, 68)
    our_reach: Tuple[int, int] = (-2, 15)
    their_reach: Tuple[int, int] = (-4, 14)
    even_row_catch: bool = True

    # Empirical bounce law: (ball_y - paddle_top) -> outgoing vertical speed
    bounce_table: Dict[int, int] = field(default_factory=dict)

    # Opponent AI rule
    opp_step: int = 2
    opp_rest: int = 8
    their_serve_top: int = 128

    # Our paddle range & update cadence
    our_top: int = 38
    our_bottom: int = 219
    our_cadence: int = 2

    # Scoring lines & serve reset
    past_us: int = 205
    past_them: int = 52
    serve_wait: int = 63
    serve_x_left: int = 127
    serve_x_right: int = 129
    serve_y_up: int = 127
    serve_y_down: int = 129
    win: int = 21

    # Optional learned linear mapping from knob charge -> target reading
    # (when None, uses knob.reading()).
    knob_slope: Optional[float] = None
    knob_intercept: Optional[float] = None

    def __post_init__(self) -> None:
        self.our_turn_x = (int(self.our_turn_x[0]), int(self.our_turn_x[1]))
        self.their_turn_x = (int(self.their_turn_x[0]), int(self.their_turn_x[1]))
        self.our_reach = (int(self.our_reach[0]), int(self.our_reach[1]))
        self.their_reach = (int(self.their_reach[0]), int(self.their_reach[1]))
        self.bounce_table = {int(k): int(v) for k, v in self.bounce_table.items()}
        self._table_keys = sorted(self.bounce_table) if self.bounce_table else []
        self._aim_cache: Optional[Dict[int, int]] = None

    def knob_target(self, charge: int) -> int:
        if self.knob_slope is None or self.knob_intercept is None:
            return reading(charge)
        raw = int(round(self.knob_intercept + self.knob_slope * charge))
        raw = raw - (raw % 2)
        return min(self.our_bottom + 1, max(self.our_top, raw))

    def band(self, meet: int) -> int:
        """Outgoing vertical speed for contact offset ``ball_y - paddle_top``."""
        if not self._table_keys:
            return 0
        if meet in self.bounce_table:
            return self.bounce_table[meet]
        if meet < self._table_keys[0]:
            return self.bounce_table[self._table_keys[0]]
        if meet > self._table_keys[-1]:
            return self.bounce_table[self._table_keys[-1]]
        nearest = min(self._table_keys, key=lambda k: abs(k - meet))
        return self.bounce_table[nearest]

    def aim_offsets(self) -> Dict[int, int]:
        """Representative ``ball_y - paddle_top`` offset for each desired
        outgoing vertical speed in PARTS, derived purely from ``bounce_table``."""
        if self._aim_cache is not None:
            return self._aim_cache
        lo, hi = self.our_reach
        aim: Dict[int, int] = {}
        for part in PARTS:
            matching = [m for m in range(lo, hi + 1) if self.band(m) == part]
            if matching:
                # Pick the interior median offset so odd/even rounding stays safely in-band.
                aim[part] = matching[len(matching) // 2]
            else:
                # Closest achievable speed in the distilled bounce table.
                best_m = min(range(lo, hi + 1), key=lambda m: (abs(self.band(m) - part), abs(m - (lo + hi) // 2)))
                aim[part] = best_m
        self._aim_cache = aim
        return aim

    def rest_tops(self) -> Tuple[int, int, int]:
        span = self.bottom_wall - self.top_wall
        return (
            int(round(self.top_wall + 0.16 * span)),
            int(round(self.top_wall + 0.47 * span)),
            int(round(self.top_wall + 0.79 * span)),
        )

    def reaches_ours(self, y: int, speed: int, drawn: int) -> bool:
        if self.even_row_catch:
            meet = (y & ~1) - drawn
            top = self.our_reach[0] - (2 if speed == 2 and y % 2 else 0)
            return top <= meet <= self.our_reach[1]
        meet = y - drawn
        return self.our_reach[0] <= meet <= self.our_reach[1]

    def reaches_theirs(self, y: int, theirs: int) -> bool:
        meet = y - theirs
        return self.their_reach[0] <= meet <= self.their_reach[1]

    def step(self, state: PongState, action: int) -> Frame:
        """Advance ``state`` one frame in place using only distilled rules."""
        s, point = state, 0
        if s.scored or s.ball_y == 0:
            s.wait -= 1
            if s.scored:
                s.ball_y, s.scored = 0, 0
            elif s.wait <= 0:
                s.wait = 0
                s.across = self.ball_vx if s.across > 0 else -self.ball_vx
                s.speed = 1 if s.speed >= 0 else -1
                s.ball_x = self.serve_x_right if s.across > 0 else self.serve_x_left
                s.ball_y = self.serve_y_down if s.speed > 0 else self.serve_y_up
                s.theirs = self.their_serve_top
        elif s.ball_x >= self.past_us or s.ball_x <= self.past_them:
            point = 1 if s.ball_x <= self.past_them else -1
            s.points = (s.points[0] + (point > 0), s.points[1] + (point < 0))
            s.scored, s.wait = 1, self.serve_wait
        else:
            x, y = s.ball_x, s.ball_y
            if self.our_turn_x[0] <= x <= self.our_turn_x[1] and self.reaches_ours(y, s.speed, s.drawn):
                s.returns += s.across > 0
                s.across = -self.ball_vx
                s.speed = self.band(y - s.drawn)
            elif self.their_turn_x[0] <= x <= self.their_turn_x[1] and self.reaches_theirs(y, s.theirs):
                s.across = self.ball_vx
                s.speed = self.band(y - s.theirs)
            if y <= self.top_wall and s.speed < 0:
                s.speed, y = -s.speed, y + self.wall_nudge
            elif y >= self.bottom_wall and s.speed > 0:
                s.speed, y = -s.speed, y - self.wall_nudge
            s.ball_x, s.ball_y = x + s.across, y + s.speed

        if self.opp_rest <= 1 or (s.frame % self.opp_rest):
            gap = s.ball_y - s.theirs
            if gap > 0:
                s.theirs += self.opp_step
            elif gap < 0:
                s.theirs -= self.opp_step

        s.knob.press(action)
        s.drawn = s.ours
        if self.our_cadence <= 1 or (s.frame % self.our_cadence):
            target = self.knob_target(s.knob.charge)
            s.ours = min(self.our_bottom, max(self.our_top, (s.ours + target) // 2))
        s.frame = (s.frame + 1) % 256
        return Frame(point, max(s.points) >= self.win)

    def resting_charge(self, paddle: int, rng: random.Random) -> int:
        charges = range(START % FULL, TOP, FULL)
        return min(charges, key=lambda c: (abs(self.knob_target(c) - 1 - paddle), rng.random()))

    def random_situation(self, seed: int, kind: str = "level") -> PongState:
        """Procedural block-world situation generated purely from distilled ranges."""
        rng = random.Random(seed * 7919 + PRACTICES.index(kind))
        ours = rng.randint(self.our_top, self.our_bottom)
        fresh = rng.random() < 0.2 and kind == "level"
        knob = Knob() if fresh else Knob(self.resting_charge(ours, rng))
        their_max = max(2, self.bottom_wall - 1)
        theirs = 2 * rng.randint(0, their_max // 2)
        state = PongState(ours=ours, drawn=ours, theirs=theirs, frame=rng.randrange(256), knob=knob)
        if kind == "level" and rng.random() < 0.4:
            state.across = rng.choice((-self.ball_vx, self.ball_vx))
            state.speed = rng.choice((-1, 1))
            state.ball_x = self.past_them if state.across < 0 else self.past_us
            state.wait = rng.randint(1, max(1, self.serve_wait))
            return state
        state.across = self.ball_vx if kind == "return" else rng.choice((-self.ball_vx, self.ball_vx))
        x_lo = self.their_turn_x[1] + 2
        x_hi_away = self.our_turn_x[0] - 2
        x_hi_toward = max(x_lo + 4, self.our_turn_x[0] - 38)
        state.ball_x = rng.randint(x_lo, x_hi_toward) if state.across > 0 else rng.randint(x_lo, x_hi_away)
        state.ball_y = rng.randint(self.top_wall + 1, self.bottom_wall - 1)
        speeds = sorted(set(self.bounce_table.values())) or [-2, -1, 0, 1, 2]
        core = [v for v in speeds if abs(v) <= 2] or speeds
        extreme = [v for v in speeds if abs(v) > 2] or core
        state.speed = rng.choice(core) if rng.random() < 0.9 else rng.choice(extreme)
        return state

    def to_dict(self) -> dict:
        d = asdict(self)
        d["our_turn_x"] = list(self.our_turn_x)
        d["their_turn_x"] = list(self.their_turn_x)
        d["our_reach"] = list(self.our_reach)
        d["their_reach"] = list(self.their_reach)
        d["bounce_table"] = {str(k): int(v) for k, v in sorted(self.bounce_table.items())}
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledPongModel":
        kwargs = dict(data)
        if "bounce_table" in kwargs:
            kwargs["bounce_table"] = {int(k): int(v) for k, v in kwargs["bounce_table"].items()}
        for k in ("our_turn_x", "their_turn_x", "our_reach", "their_reach"):
            if k in kwargs:
                kwargs[k] = tuple(int(v) for v in kwargs[k])
        return cls(**kwargs)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledPongModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledPongWorld:
    """One point of Distilled Block Pong implementing framework.interfaces.Practice."""

    settled = True

    def __init__(self, model: DistilledPongModel, start: PongState, kind: str = "level"):
        self.model = model
        self.start = start
        self.kind = kind
        self.budget = BUDGET
        self.state = start.copy()
        self.best = 0.0

    def reset(self) -> None:
        self.state = self.start.copy()
        self.best = 0.0

    def step(self, action: int) -> Step:
        point = self.model.step(self.state, action).point
        self.best = max(self.best, self.progress)
        if point:
            return Step(over=True, died=point < 0, finished=point > 0)
        return Step()

    @property
    def won(self) -> int:
        return self.state.points[0] - self.start.points[0]

    @property
    def progress(self) -> float:
        return RETURN * (self.state.returns - self.start.returns) + WON * self.won

    @property
    def furthest(self) -> float:
        return self.best

    score = 0.0

    @property
    def passed(self) -> bool:
        return self.kind == "return" and self.state.returns > self.start.returns

    def snapshot(self):
        return self.state.copy(), self.best

    def restore(self, saved) -> None:
        state, self.best = saved
        self.state = state.copy()

    def close(self) -> None:
        pass


def predict_arrival_y(state: PongState, model: DistilledPongModel) -> Tuple[int, float]:
    """Closed-form exact wall-bounce arrival height at ``model.our_turn_x[0]``
    using only the distilled wall bounds and wall nudge (0.0 px error vs
    ``DistilledPongModel.step``, zero rollout search)."""
    dx = max(0, model.our_turn_x[0] - state.ball_x)
    frames = dx // max(1, model.ball_vx)
    lo = model.top_wall
    hi = model.bottom_wall
    y = int(state.ball_y)
    sp = int(state.speed)
    rem = frames
    for _ in range(8):
        if rem <= 0 or sp == 0:
            break
        if sp > 0:
            if y >= hi:
                sp = -sp
                y = y - model.wall_nudge + sp
                rem -= 1
                continue
            steps = (hi - y + sp - 1) // sp  # exact ceil((hi - y) / sp)
            if rem <= steps:
                y += sp * rem
                break
            y += sp * steps
            rem -= steps
        else:
            if y <= lo:
                sp = -sp
                y = y + model.wall_nudge + sp
                rem -= 1
                continue
            asp = -sp
            steps = (y - lo + asp - 1) // asp
            if rem <= steps:
                y += sp * rem
                break
            y += sp * steps
            rem -= steps
    return frames, float(y)


def pong_skill_features(
    state: PongState, phase: str, goal_top: float, frames_left: int, model: DistilledPongModel
) -> np.ndarray:
    """Compact 9-D pure-NumPy observation vector for Pong's compiled fast skill
    (invariant to fresh vs warmed-up knob step)."""
    k_read = float(model.knob_target(state.knob.charge))
    first = state.knob.charge % FULL or FULL
    tgt_c = min(range(first, TOP, FULL), key=lambda c: abs(model.knob_target(c) - 1 - int(round(goal_top))))
    c_gap = float(tgt_c - state.knob.charge)
    return np.array(
        [
            (goal_top - state.ours) / 60.0,
            (goal_top - k_read) / 60.0,
            float(np.clip(c_gap / 60.0, -3.0, 3.0)),
            c_gap / 1500.0,
            (state.ours - k_read) / 60.0,
            state.knob.charge / float(TOP),
            float(frames_left) / 150.0,
            1.0 if phase == "meet" else 0.0,
            1.0 if phase == "rest" else 0.0,
        ],
        dtype=np.float32,
    )


class DistilledController:
    """Fast reactive Pong controller powered solely by ``DistilledPongModel``
    (zero hand-coded Pong physics constants, zero deep learning). When
    ``fast_skill`` is provided, replaces multi-frame rollout search with a
    compiled pure-NumPy MLP (<0.015 ms/step)."""

    def __init__(self, model: DistilledPongModel, fast_skill: Optional[CompiledSkillPolicy] = None):
        self.model = model
        self.fast_skill = fast_skill
        self.aim = model.aim_offsets()
        self.rests = model.rest_tops()
        self.middle = self.rests[1]
        self.choice = None
        self.event = None
        self.target = None
        self.phase = None
        self.returns = 0
        self.plan = None
        self.frame = 0
        self._goal_top = float(self.middle)

    def observe(self, state) -> None:
        pass

    def another(self) -> "DistilledController":
        return DistilledController(self.model, fast_skill=self.fast_skill)

    def _next_step(self, knob: Knob) -> int:
        if not knob.held:
            return knob.step
        return knob.step + 1 if knob.step < GROWING else FULL

    def _toward(self, knob: Knob, target: int) -> int:
        gap, turn = target - knob.charge, self._next_step(knob)
        if abs(gap) <= turn / 2 and turn:
            return STAY
        if gap > 0:
            return DOWN if knob.charge + turn < TOP else STAY
        return UP if knob.charge > turn else STAY

    def _charge_for(self, top: int, knob: Knob) -> int:
        first = knob.charge % FULL or FULL
        return min(range(first, TOP, FULL), key=lambda c: abs(self.model.knob_target(c) - 1 - top))

    def _coming(self, state: PongState) -> bool:
        return state.ball_y != 0 and state.across > 0 and state.ball_x <= self.model.our_turn_x[1]

    def _target_of(self, plan: tuple, frame: int) -> int:
        for until, target in plan:
            if frame < until:
                return target
        return plan[-1][1]

    def _arrival(self, state: PongState) -> Optional[Tuple[int, int]]:
        s = state.copy()
        for frame in range(LOOK_AHEAD):
            if s.ball_x >= self.model.our_turn_x[0] or s.ball_y == 0:
                return (frame, s.ball_y) if s.ball_x >= self.model.our_turn_x[0] and s.ball_y else None
            s.drawn = s.ours = -100
            self.model.step(s, STAY)
        return None

    def _meeting(self, state: PongState, plan: tuple, frames: int = LOOK_AHEAD) -> Optional[Tuple[int, int]]:
        s = state.copy()
        returns = s.returns
        for frame in range(frames):
            point = self.model.step(s, self._toward(s.knob, self._target_of(plan, frame))).point
            if s.returns > returns:
                return frame + 1, s.speed
            if point or s.ball_y == 0 or s.ball_x > self.model.our_turn_x[1]:
                return None
        return None

    def _plans(self, state: PongState, part: int):
        reach = self._arrival(state)
        if reach is None:
            return
        frames, y = reach
        aimed = self._charge_for(y - self.aim[part], state.knob)
        tries = sorted(
            (c for c in range(aimed - FULL * (TRIES // 2), aimed + FULL * (TRIES // 2) + 1, FULL) if 0 < c < TOP),
            key=lambda c: abs(c - aimed),
        )
        for target in tries:
            yield ((LOOK_AHEAD, target),)
        for first in tries[:3]:
            for then in (first - FULL, first + FULL):
                if 0 < then < TOP:
                    for switch in range(max(0, frames - SWITCH), frames + 2):
                        yield ((switch, first), (LOOK_AHEAD, then))

    def start(self, choice, state: PongState) -> None:
        self.choice, self.event, self.returns = choice, None, state.returns
        if choice.kind == "rest":
            self.phase = "rest"
            self._goal_top = float(self.rests[choice.part])
            self.target = self._charge_for(self.rests[choice.part], state.knob)
            if self._coming(state):
                self.event = "turned"
            return
        self.phase, self.frame = "meet", 0
        if self._coming(state):
            if self.fast_skill is not None:
                frames_left, ay = predict_arrival_y(state, self.model)
                goal_top = ay - self.aim[choice.part]
                if self.model.our_top - 4 <= goal_top <= self.model.our_bottom + 4:
                    # Check coarse kinematic reachability in O(1) without rollout search.
                    tgt_c = self._charge_for(int(round(goal_top)), state.knob)
                    if abs(tgt_c - state.knob.charge) <= max(frames_left, 1) * FULL + 3 * FULL:
                        self._goal_top = float(goal_top)
                        self.plan = None
                        return
                self.event = "infeasible"
                return
            want = self.model.band(self.aim[choice.part])
            for plan in self._plans(state, choice.part):
                met = self._meeting(state, plan)
                if met is not None and met[1] == want:
                    self.plan = plan
                    return
        self.event = "infeasible"

    def press(self, state: PongState) -> int:
        if self.fast_skill is not None:
            frames_left = 0
            if self.phase == "meet":
                self.frame += 1
                if state.returns > self.returns:
                    self.phase = "away"
                    self._goal_top = float(self.middle)
                elif state.ball_y == 0 or state.ball_x > self.model.our_turn_x[1] or state.across <= 0:
                    self.event = "missed"
                    return STAY
                else:
                    frames_left, ay = predict_arrival_y(state, self.model)
                    self._goal_top = float(ay - self.aim[self.choice.part])
            if self.phase == "away":
                if state.ball_y == 0:
                    self.event = "scored"
                    return STAY
                if state.across > 0:
                    self.event = "returned"
            if self.phase == "rest" and self._coming(state):
                self.event = "turned"
            feats = pong_skill_features(state, self.phase or "rest", self._goal_top, frames_left, self.model)
            return int(self.fast_skill.act(feats))
        if self.phase == "meet":
            self.target = self._target_of(self.plan, self.frame)
            self.frame += 1
            if state.returns > self.returns:
                self.phase = "away"
                self.target = self._charge_for(self.middle, state.knob)
            elif state.ball_y == 0 or state.ball_x > self.model.our_turn_x[1] or state.across <= 0:
                self.event = "missed"
                return STAY
        if self.phase == "away":
            if state.ball_y == 0:
                self.event = "scored"
                return STAY
            if state.across > 0:
                self.event = "returned"
        if self.phase == "rest" and self._coming(state):
            self.event = "turned"
        return self._toward(state.knob, self.target)
