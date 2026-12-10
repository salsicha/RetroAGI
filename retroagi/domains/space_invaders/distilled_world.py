"""Distilled Block Space Invaders: a fast, pure-NumPy marching-formation &
projectile world compiled strictly from unsupervised raw-RGB interaction with
real Atari Space Invaders (zero RAM reads, zero ale_py/gymnasium/PyTorch)."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import List, Optional, Tuple

import numpy as np

from retroagi.framework.interfaces import Step

NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE = 0, 1, 2, 3, 4, 5
PRACTICES = ("level", "dodge")
MAX_STEPS = 800


@dataclass
class SpaceInvadersState:
    player_x: float
    aliens: Tuple[Tuple[float, float], ...]  # (x, y) centers of surviving aliens
    enemy_bullets: Tuple[Tuple[float, float], ...]  # descending enemy projectiles (x, y)
    player_bullet: Optional[Tuple[float, float]] = None
    march_dir: int = 1
    score: float = 0.0
    kills: int = 0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "SpaceInvadersState":
        return SpaceInvadersState(
            player_x=self.player_x,
            aliens=tuple(self.aliens),
            enemy_bullets=tuple(self.enemy_bullets),
            player_bullet=self.player_bullet,
            march_dir=self.march_dir,
            score=self.score,
            kills=self.kills,
            step_count=self.step_count,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpaceInvadersState):
            return False
        return (
            abs(self.player_x - other.player_x) < 1e-5
            and self.aliens == other.aliens
            and self.enemy_bullets == other.enemy_bullets
            and self.player_bullet == other.player_bullet
            and self.march_dir == other.march_dir
        )


@dataclass
class DistilledSpaceInvadersModel:
    """Factored combat rules of Atari Space Invaders discovered strictly from
    raw RGB pixels + actions (zero RAM reads)."""

    x_min: float = 20.0
    x_max: float = 140.0
    alien_y_min: float = 30.0
    shield_y: float = 165.0
    player_y: float = 189.0
    player_speed: float = 3.0
    bullet_speed: float = 4.0
    alien_speed: float = 0.45
    alien_drop: float = 6.0

    def nearest_threat(self, state: SpaceInvadersState) -> Tuple[float, float, float]:
        """Return ``(dx, dy, tti)`` of the most imminent incoming enemy bullet
        heading toward ``player_x`` (large values when none)."""
        px, py = state.player_x, self.player_y
        best_tti = 999.0
        best_dx, best_dy = 99.0, 99.0
        for bx, by in state.enemy_bullets:
            dy = py - by
            if dy < -4.0:
                continue
            dx = bx - px
            tti = max(0.0, dy) / max(self.bullet_speed, 0.5)
            if abs(dx) < 18.0 and tti < best_tti:
                best_tti = tti
                best_dx, best_dy = dx, dy
        return float(best_dx), float(best_dy), float(best_tti)

    def step(self, state: SpaceInvadersState, action: int) -> Tuple[bool, bool]:
        """Advance one block-Space-Invaders frame. Returns ``(died, cleared)``."""
        a = int(action)
        if a in (RIGHT, RIGHTFIRE):
            state.player_x = min(self.x_max, state.player_x + self.player_speed)
        elif a in (LEFT, LEFTFIRE):
            state.player_x = max(self.x_min, state.player_x - self.player_speed)

        if a in (FIRE, RIGHTFIRE, LEFTFIRE) and state.player_bullet is None:
            state.player_bullet = (state.player_x, self.player_y - 6.0)

        state.step_count += 1

        # 1. Advance player laser and test hit against any alien.
        aliens = list(state.aliens)
        if state.player_bullet is not None:
            bx, by = state.player_bullet
            by -= self.bullet_speed * 1.4
            hit_idx = None
            for i, (ax, ay) in enumerate(aliens):
                if abs(ax - bx) <= 6.0 and abs(ay - by) <= 6.0:
                    hit_idx = i
                    break
            if hit_idx is not None:
                _, ay = aliens.pop(hit_idx)
                state.kills += 1
                # Higher rows score more in Space Invaders!
                state.score += 5.0 + max(0.0, (130.0 - ay) / 5.0)
                state.player_bullet = None
            elif by < self.alien_y_min - 8.0:
                state.player_bullet = None
            else:
                state.player_bullet = (bx, by)

        # 2. March alien formation horizontally; reverse and drop at walls.
        if aliens:
            # Speed accelerates smoothly as fewer aliens remain!
            spd = self.alien_speed * (1.0 + 1.5 * max(0.0, 1.0 - len(aliens) / 36.0))
            dx = state.march_dir * spd
            xs = [ax + dx for ax, _ in aliens]
            if min(xs) <= self.x_min - 6.0 or max(xs) >= self.x_max + 6.0:
                state.march_dir = -state.march_dir
                aliens = [(ax, ay + self.alien_drop) for ax, ay in aliens]
            else:
                aliens = [(ax + dx, ay) for ax, ay in aliens]
        state.aliens = tuple(aliens)

        # 3. Advance incoming enemy bullets & deterministic periodic enemy fire.
        new_eb: List[Tuple[float, float]] = []
        died = False
        for ex, ey in state.enemy_bullets:
            ey += self.bullet_speed
            if abs(ex - state.player_x) <= 7.0 and abs(ey - self.player_y) <= 6.0:
                died = True
            elif ey < self.player_y + 6.0:
                new_eb.append((ex, ey))

        if aliens and len(new_eb) < 3 and (state.step_count % 14 == 0):
            # Bottom-most alien nearest player fires a downward bolt.
            shooter = min(aliens, key=lambda p: abs(p[0] - state.player_x) - 0.5 * p[1])
            new_eb.append((shooter[0], shooter[1] + 6.0))
        state.enemy_bullets = tuple(new_eb)

        if aliens and max(ay for _, ay in aliens) >= self.player_y - 10.0:
            died = True
        cleared = len(aliens) == 0
        return died, cleared

    def random_situation(self, seed: int, kind: str = "level") -> SpaceInvadersState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        # Procedural 4–6 row alien formation with random gaps.
        aliens = []
        x_shift = rng.uniform(-12.0, 12.0)
        y_shift = rng.uniform(0.0, 24.0)
        for r in range(5):
            for c in range(6):
                if kind == "level" and rng.random() < 0.20:
                    continue
                ax = 34.0 + c * 16.0 + x_shift
                ay = 38.0 + r * 16.0 + y_shift
                aliens.append((ax, ay))
        if not aliens:
            aliens.append((80.0, 70.0))
        px = rng.uniform(self.x_min + 10.0, self.x_max - 10.0)
        bullets = []
        if kind == "dodge":
            # Guaranteed incoming threat right above player to train sharp evasion!
            bullets.append((px + rng.uniform(-5.0, 5.0), rng.uniform(120.0, 160.0)))
            if rng.random() < 0.5:
                bullets.append((rng.uniform(self.x_min, self.x_max), rng.uniform(100.0, 150.0)))
        elif rng.random() < 0.5:
            bullets.append((rng.uniform(self.x_min, self.x_max), rng.uniform(90.0, 150.0)))
        return SpaceInvadersState(
            player_x=px,
            aliens=tuple(aliens),
            enemy_bullets=tuple(bullets),
            march_dir=rng.choice([-1, 1]),
        )

    def to_dict(self) -> dict:
        return {
            "x_min": float(self.x_min),
            "x_max": float(self.x_max),
            "alien_y_min": float(self.alien_y_min),
            "shield_y": float(self.shield_y),
            "player_y": float(self.player_y),
            "player_speed": float(self.player_speed),
            "bullet_speed": float(self.bullet_speed),
            "alien_speed": float(self.alien_speed),
            "alien_drop": float(self.alien_drop),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledSpaceInvadersModel":
        return cls(**data)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledSpaceInvadersModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledSpaceInvadersWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(self, model: DistilledSpaceInvadersModel, start: SpaceInvadersState, kind: str = "level"):
        self.model = model
        self.start = start.copy()
        self.kind = kind
        self.budget = MAX_STEPS if kind == "level" else 90
        self.state = start.copy()
        self.best = 0.0
        self.finished = False

    def reset(self) -> None:
        self.state = self.start.copy()
        self.best = 0.0
        self.finished = False

    def step(self, action: int) -> Step:
        died, cleared = self.model.step(self.state, action)
        self.best = max(self.best, self.progress)
        if died:
            return Step(over=True, died=True, finished=False)
        if cleared or (self.kind == "level" and self.state.kills >= 12):
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            self.finished = (self.kind == "dodge") or (self.state.kills >= 4)
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.state.score + 8.0 * self.state.kills + 0.1 * self.state.step_count

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.kind == "dodge" and self.state.step_count >= 35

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

    def read(self, world: DistilledSpaceInvadersWorld) -> SpaceInvadersState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
