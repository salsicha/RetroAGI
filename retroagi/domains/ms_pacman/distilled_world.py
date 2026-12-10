"""Distilled Block Ms. Pac-Man: a fast pure-NumPy 2D 4-way maze, pellet, and
4-ghost pursuit world compiled strictly from unsupervised raw-RGB interaction
via ``framework/world_distill.discover_pixel_world`` (zero RAM reads, zero
ale_py/gymnasium/PyTorch imports)."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from retroagi.framework.interfaces import Step

NOOP, UP, RIGHT, LEFT, DOWN = 0, 1, 2, 3, 4
PRACTICES = ("level", "evade")
MAX_STEPS = 500


@dataclass
class MsPacmanState:
    agent_x: float
    agent_y: float
    ghosts: Tuple[Tuple[float, float], ...]  # up to 4 (x, y) pursuing ghosts
    pellets: np.ndarray  # [H, W] uint8 remaining pellets
    score: float = 0.0
    eaten: int = 0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "MsPacmanState":
        return MsPacmanState(
            agent_x=self.agent_x,
            agent_y=self.agent_y,
            ghosts=tuple(self.ghosts),
            pellets=self.pellets.copy(),
            score=self.score,
            eaten=self.eaten,
            step_count=self.step_count,
            decidable=self.decidable,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MsPacmanState):
            return False
        return (
            abs(self.agent_x - other.agent_x) < 1e-5
            and abs(self.agent_y - other.agent_y) < 1e-5
            and self.ghosts == other.ghosts
            and np.array_equal(self.pellets, other.pellets)
        )


@dataclass
class DistilledMsPacmanModel:
    """Factored 2D maze + 4-ghost rules discovered strictly from raw RGB
    pixels + 4-way actions (zero RAM reads)."""

    walkable_grid: List[List[int]]  # [grid_h, grid_w]
    play_x_min: float = 0.0
    play_x_max: float = 160.0
    play_y_min: float = 2.0
    play_y_max: float = 172.0
    agent_speed: float = 3.0
    ghost_speed: float = 2.1

    def __post_init__(self):
        self._walk = np.asarray(self.walkable_grid, dtype=np.uint8)
        self.grid_h, self.grid_w = self._walk.shape

    def to_cell(self, x: float, y: float) -> Tuple[int, int]:
        c = int((x - self.play_x_min) * self.grid_w / max(1.0, self.play_x_max - self.play_x_min))
        r = int((y - self.play_y_min) * self.grid_h / max(1.0, self.play_y_max - self.play_y_min))
        return max(0, min(self.grid_h - 1, r)), max(0, min(self.grid_w - 1, c))

    def cell_center(self, r: int, c: int) -> Tuple[float, float]:
        x = self.play_x_min + (c + 0.5) * (self.play_x_max - self.play_x_min) / self.grid_w
        y = self.play_y_min + (r + 0.5) * (self.play_y_max - self.play_y_min) / self.grid_h
        return float(x), float(y)

    def is_open(self, x: float, y: float) -> bool:
        if x < self.play_x_min + 2.0 or x > self.play_x_max - 2.0:
            return False
        if y < self.play_y_min + 2.0 or y > self.play_y_max - 2.0:
            return False
        r, c = self.to_cell(x, y)
        return bool(self._walk[r, c])

    def open_dirs(self, x: float, y: float) -> Tuple[float, float, float, float]:
        d = max(5.0, self.agent_speed * 2.0)
        return (
            1.0 if self.is_open(x, y - d) else 0.0,
            1.0 if self.is_open(x + d, y) else 0.0,
            1.0 if self.is_open(x - d, y) else 0.0,
            1.0 if self.is_open(x, y + d) else 0.0,
        )

    def nearest_pellet(self, state: MsPacmanState) -> Tuple[float, float]:
        rs, cs = np.where(state.pellets > 0)
        if not len(rs):
            return 0.0, 0.0
        best_d, best_dx, best_dy = 1e9, 0.0, 0.0
        for r, c in zip(rs, cs):
            px, py = self.cell_center(int(r), int(c))
            d = abs(px - state.agent_x) + abs(py - state.agent_y)
            if d < best_d:
                best_d, best_dx, best_dy = d, px - state.agent_x, py - state.agent_y
        return float(best_dx), float(best_dy)

    def step(self, state: MsPacmanState, action: int) -> Tuple[bool, bool]:
        """Advance one block Ms. Pac-Man frame. Returns ``(died, cleared)``."""
        a = int(action)
        spd = self.agent_speed
        nx, ny = state.agent_x, state.agent_y
        if a == UP:
            ny -= spd
        elif a == DOWN:
            ny += spd
        elif a == RIGHT:
            nx += spd
        elif a == LEFT:
            nx -= spd

        # Tunnel wrap on side corridors.
        if nx < self.play_x_min:
            nx = self.play_x_max - 3.0
        elif nx > self.play_x_max:
            nx = self.play_x_min + 3.0

        if self.is_open(nx, ny):
            state.agent_x, state.agent_y = nx, ny

        # Eat pellet in current cell.
        r, c = self.to_cell(state.agent_x, state.agent_y)
        if state.pellets[r, c]:
            state.pellets[r, c] = 0
            state.eaten += 1
            state.score += 10.0

        # Advance 4 pursuing ghosts along open corridors toward the agent.
        new_ghosts: List[Tuple[float, float]] = []
        gspd = self.ghost_speed
        died = False
        for gi, (gx, gy) in enumerate(state.ghosts):
            # Each ghost greedily picks the open cardinal direction closing distance (with slight diversity).
            cands = []
            for ddx, ddy in ((0.0, -gspd), (gspd, 0.0), (-gspd, 0.0), (0.0, gspd)):
                tx, ty = gx + ddx, gy + ddy
                if self.is_open(tx, ty):
                    # Ghost 0 & 1 chase directly; ghost 2 & 3 aim slightly offset to cut off corridors.
                    ox = 12.0 if gi == 2 else (-12.0 if gi == 3 else 0.0)
                    dist = abs(tx - (state.agent_x + ox)) + abs(ty - state.agent_y)
                    cands.append((dist, tx, ty))
            if cands:
                cands.sort(key=lambda item: item[0])
                _, gx, gy = cands[0]
            new_ghosts.append((gx, gy))
            if abs(gx - state.agent_x) <= 6.5 and abs(gy - state.agent_y) <= 6.5:
                died = True

        state.ghosts = tuple(new_ghosts)
        state.step_count += 1
        cleared = int(state.pellets.sum()) == 0
        return died, cleared

    def random_situation(self, seed: int, kind: str = "level") -> MsPacmanState:
        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        open_cells = list(zip(*np.where(self._walk > 0)))
        if not open_cells:
            open_cells = [(self.grid_h // 2, self.grid_w // 2)]
        ar, ac = rng.choice(open_cells)
        ax, ay = self.cell_center(int(ar), int(ac))

        pellets = self._walk.copy()
        if kind == "level":
            for r, c in open_cells:
                if rng.random() < 0.35:
                    pellets[r, c] = 0
        pellets[ar, ac] = 0
        if int(pellets.sum()) == 0:
            pr, pc = rng.choice(open_cells)
            pellets[pr, pc] = 1

        ghosts = []
        min_d = 18.0 if kind == "evade" else 34.0
        far_cells = [
            cell for cell in open_cells if abs(self.cell_center(*cell)[0] - ax) + abs(self.cell_center(*cell)[1] - ay) >= min_d
        ]
        pool = far_cells if len(far_cells) >= 4 else open_cells
        if kind == "evade":
            # Place one ghost close enough to force sharp 2D evasion!
            near_cells = [
                cell
                for cell in open_cells
                if 16.0 <= abs(self.cell_center(*cell)[0] - ax) + abs(self.cell_center(*cell)[1] - ay) <= 34.0
            ]
            if near_cells:
                gr, gc = rng.choice(near_cells)
                ghosts.append(self.cell_center(int(gr), int(gc)))
        while len(ghosts) < 4:
            gr, gc = rng.choice(pool)
            ghosts.append(self.cell_center(int(gr), int(gc)))

        return MsPacmanState(agent_x=ax, agent_y=ay, ghosts=tuple(ghosts), pellets=pellets)

    def to_dict(self) -> dict:
        return {
            "walkable_grid": [[int(v) for v in row] for row in self._walk.tolist()],
            "play_x_min": float(self.play_x_min),
            "play_x_max": float(self.play_x_max),
            "play_y_min": float(self.play_y_min),
            "play_y_max": float(self.play_y_max),
            "agent_speed": float(self.agent_speed),
            "ghost_speed": float(self.ghost_speed),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DistilledMsPacmanModel":
        return cls(**data)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "DistilledMsPacmanModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class DistilledMsPacmanWorld:
    """Fast procedural practice world implementing ``framework.interfaces.Practice``."""

    settled = True

    def __init__(self, model: DistilledMsPacmanModel, start: MsPacmanState, kind: str = "level"):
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
        if cleared or (self.kind == "level" and self.state.eaten >= 20):
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= self.budget:
            self.finished = (self.kind == "evade") or (self.state.eaten >= 6)
            return Step(over=True, died=not self.finished, finished=self.finished)
        return Step()

    @property
    def progress(self) -> float:
        return self.state.score + 0.2 * self.state.step_count

    @property
    def furthest(self) -> float:
        return self.best

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.kind == "evade" and self.state.step_count >= 35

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

    def read(self, world: DistilledMsPacmanWorld) -> MsPacmanState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
