"""Distilled Block Freeway: a fast, pure-NumPy multi-entity 10-lane crossing
world compiled strictly from unsupervised raw-RGB pixel interaction with real
Atari Freeway (zero RAM reads, zero ale_py/gymnasium/PyTorch imports)."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step

NOOP, UP, DOWN = 0, 1, 2
PRACTICES = ("level", "cross")
MAX_STEPS = 400


@dataclass
class FreewayState:
    agent_y: float
    lane_cars: Tuple[Tuple[Tuple[float, float], ...], ...]  # per lane: tuple of (x_center, width)
    stun_frames: int = 0
    hits: int = 0
    score: float = 0.0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "FreewayState":
        return FreewayState(
            agent_y=self.agent_y,
            lane_cars=tuple(tuple(cars) for cars in self.lane_cars),
            stun_frames=self.stun_frames,
            hits=self.hits,
            score=self.score,
            step_count=self.step_count,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FreewayState):
            return False
        if abs(self.agent_y - other.agent_y) > 1e-6 or self.stun_frames != other.stun_frames:
            return False
        if len(self.lane_cars) != len(other.lane_cars):
            return False
        for c1, c2 in zip(self.lane_cars, other.lane_cars):
            if len(c1) != len(c2):
                return False
            for (x1, w1), (x2, w2) in zip(c1, c2):
                if abs(x1 - x2) > 1e-5 or abs(w1 - w2) > 1e-5:
                    return False
        return True


@dataclass
class DistilledFreewayModel:
    """Factored multi-entity traffic rules of Atari Freeway discovered strictly
    from raw RGB pixels + actions (zero RAM reads)."""

    lanes: List[Tuple[int, int]]
    lane_speeds: List[float]
    lane_widths: List[float]
    agent_x: float = 46.5
    agent_w: float = 6.0
    agent_h: float = 7.0
    agent_y_min: float = 19.0
    agent_y_max: float = 191.0
    agent_speed: float = 2.0
    screen_w: float = 160.0
    knockback_px: float = 10.0
    stun_duration: int = 12

    @property
    def n_lanes(self) -> int:
        return len(self.lanes)

    def lane_centers(self) -> List[float]:
        return [0.5 * (y0 + y1) for y0, y1 in self.lanes]

    def nearest_lane_index(self, y: float) -> int:
        centers = self.lane_centers()
        return int(min(range(len(centers)), key=lambda i: abs(centers[i] - y)))

    def lane_hazard_timing(
        self,
        lane_idx: int,
        cars: Tuple[Tuple[float, float], ...],
    ) -> Tuple[float, float, float]:
        """Compute ``(min_dist_ahead, tti_enter, tti_clear)`` for the closest
        vehicle approaching ``agent_x`` in ``lane_idx`` (pure arithmetic)."""
        vx = self.lane_speeds[lane_idx]
        spd = max(abs(vx), 0.1)
        ax = self.agent_x
        aw = 0.5 * self.agent_w + 1.5
        best_enter = 999.0
        best_clear = 0.0
        min_d = self.screen_w
        for cx, cw in cars:
            half = 0.5 * cw + aw
            if abs(cx - ax) <= half:
                # Currently overlapping!
                rem = (half - (cx - ax)) if vx > 0 else (half + (cx - ax))
                return 0.0, 0.0, max(1.0, rem / spd)
            # Signed wrapped distance along the car's travel direction toward agent_x.
            if vx > 0:
                d = (ax - half - cx) % self.screen_w
            else:
                d = (cx - (ax + half)) % self.screen_w
            if d < min_d:
                min_d = d
                best_enter = d / spd
                best_clear = (d + 2.0 * half) / spd
        return float(min_d), float(best_enter), float(best_clear)

    def step(self, state: FreewayState, action: int) -> Tuple[bool, bool]:
        """Advance one block-Freeway frame. Returns ``(hit, crossed)``."""
        a = int(action)
        w = self.screen_w
        # 1. Advance every vehicle across all discovered lanes.
        new_lanes = []
        for li, cars in enumerate(state.lane_cars):
            vx = self.lane_speeds[li]
            new_lanes.append(tuple((((cx + vx) % w), cw) for cx, cw in cars))
        state.lane_cars = tuple(new_lanes)
        state.step_count += 1

        # 2. Move vertical agent (or count down collision stun).
        if state.stun_frames > 0:
            state.stun_frames -= 1
            return False, False

        if a == UP:
            state.agent_y = max(self.agent_y_min, state.agent_y - self.agent_speed)
        elif a == DOWN:
            state.agent_y = min(self.agent_y_max, state.agent_y + self.agent_speed)

        # 3. Check collision against any vehicle in any vertically overlapping lane.
        ay0 = state.agent_y - 0.5 * self.agent_h
        ay1 = state.agent_y + 0.5 * self.agent_h
        ax_half = 0.5 * self.agent_w
        hit = False
        for li, (ly0, ly1) in enumerate(self.lanes):
            if ay1 >= ly0 + 1.0 and ay0 <= ly1 - 1.0:
                for cx, cw in state.lane_cars[li]:
                    if abs(cx - self.agent_x) <= (0.5 * cw + ax_half):
                        hit = True
                        break
            if hit:
                break

        if hit:
            state.hits += 1
            state.agent_y = min(self.agent_y_max, state.agent_y + self.knockback_px)
            state.stun_frames = self.stun_duration
            return True, False

        crossed = state.agent_y <= self.agent_y_min + 2.0
        if crossed:
            state.score += 1.0
            state.agent_y = self.agent_y_max
        return False, crossed

    def random_situation(self, seed: int, kind: str = "level") -> FreewayState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        lanes_cars = []
        for li in range(self.n_lanes):
            cw = self.lane_widths[li]
            # 1–3 evenly-spaced vehicles per lane with randomized phase & mild spacing jitter.
            n_cars = 1 if abs(self.lane_speeds[li]) >= 1.5 else rng.choice([2, 3])
            base = rng.uniform(0.0, self.screen_w)
            stride = self.screen_w / n_cars
            cars = tuple(
                (((base + k * stride + rng.uniform(-10.0, 10.0)) % self.screen_w), cw)
                for k in range(n_cars)
            )
            lanes_cars.append(cars)
        if kind == "cross":
            # Mid-road practice scene: start 1–3 lanes below the top or mid-highway.
            li = rng.randint(1, max(1, self.n_lanes - 1))
            y0, y1 = self.lanes[li]
            ay = float(y1 + 4.0)
        else:
            ay = float(self.agent_y_max)
        return FreewayState(agent_y=ay, lane_cars=tuple(lanes_cars))

    def to_dict(self) -> dict:
        return {
            "lanes": [[int(a), int(b)] for a, b in self.lanes],
            "lane_speeds": [float(v) for v in self.lane_speeds],
            "lane_widths": [float(w) for w in self.lane_widths],
            "agent_x": float(self.agent_x),
            "agent_w": float(self.agent_w),
            "agent_h": float(self.agent_h),
            "agent_y_min": float(self.agent_y_min),
            "agent_y_max": float(self.agent_y_max),
            "agent_speed": float(self.agent_speed),
            "screen_w": float(self.screen_w),
            "knockback_px": float(self.knockback_px),
            "stun_duration": int(self.stun_duration),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledFreewayModel":
        return cls(
            lanes=[(int(a), int(b)) for a, b in data["lanes"]],
            lane_speeds=[float(v) for v in data["lane_speeds"]],
            lane_widths=[float(w) for w in data["lane_widths"]],
            agent_x=float(data.get("agent_x", 46.5)),
            agent_w=float(data.get("agent_w", 6.0)),
            agent_h=float(data.get("agent_h", 7.0)),
            agent_y_min=float(data.get("agent_y_min", 19.0)),
            agent_y_max=float(data.get("agent_y_max", 191.0)),
            agent_speed=float(data.get("agent_speed", 2.0)),
            screen_w=float(data.get("screen_w", 160.0)),
            knockback_px=float(data.get("knockback_px", 10.0)),
            stun_duration=int(data.get("stun_duration", 12)),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledFreewayModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledFreewayWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(self, model: DistilledFreewayModel, start: FreewayState, kind: str = "level"):
        self.model = model
        self.start = start.copy()
        self.kind = kind
        self.budget = MAX_STEPS
        self.state = start.copy()
        self.best = 0.0
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.best = 0.0
        self.finished = False

    def step(self, action: int) -> Step:
        hit, crossed = self.model.step(self.state, action)
        self.best = max(self.best, self.progress)
        # In Block Freeway, treat a vehicle collision as a "died" outcome so the
        # OutcomeNetwork learns high-precision zero-collision gap timing!
        if hit:
            return Step(over=True, died=True, finished=False)
        if crossed:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        span = max(1.0, self.model.agent_y_max - self.model.agent_y_min)
        climbed = (self.start.agent_y - self.state.agent_y) / span * 100.0
        return climbed + 100.0 * self.state.score

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.finished

    def snapshot(self):
        return self.state.copy(), self.best, self.finished

    def restore(self, saved) -> None:
        st, self.best, self.finished = saved
        self.state = st.copy()

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledFreewayWorld) -> FreewayState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
