"""Thin Practice adapter over generic ``framework/world_distill.CompiledScrollingWorld``
for Atari 2600 Riverraid (ZERO hand-written game physics, ZERO ale_py/PyTorch)."""

import json
from pathlib import Path

from retroagi.framework.interfaces import Step
from retroagi.framework.world_distill import (
    CompiledScrollingWorld,
    ScrollingRuleSpec,
    ScrollingState,
)

NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE = 0, 1, 3, 4, 11, 12
PRACTICES = ("level", "dodge")
MAX_STEPS = 500


def save_scrolling_spec(spec: ScrollingRuleSpec, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n")


def load_scrolling_spec(path) -> ScrollingRuleSpec:
    return ScrollingRuleSpec.from_dict(json.loads(Path(path).read_text()))


class DistilledRiverraidWorld:
    """Thin ``Practice`` wrapper directly delegating scrolling terrain, fuel
    refills, and projectile→enemy destruction to generic ``CompiledScrollingWorld``."""

    settled = True

    def __init__(self, spec: ScrollingRuleSpec, seed: int = 0, kind: str = "level"):
        self.spec = spec
        self.engine = CompiledScrollingWorld(spec)
        self.seed = seed
        self.kind = kind
        self.budget = 90 if kind == "dodge" else MAX_STEPS
        self.state: ScrollingState = self.engine.random_situation(seed, kind)
        self.finished = False
        self.died = False

    def reset(self) -> None:
        self.state = self.engine.random_situation(self.seed, self.kind)
        self.finished = False
        self.died = False

    def step(self, action: int) -> Step:
        died, _ = self.engine.step(self.state, int(action))
        if died:
            self.died = True
            return Step(over=True, died=True, finished=False)
        if self.kind == "dodge" and self.state.step_count >= 45:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if self.state.step_count >= MAX_STEPS or self.state.score >= 500.0:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        return Step()

    def snapshot(self):
        return (self.state.copy(), self.finished, self.died)

    def restore(self, saved) -> None:
        st, fin, died = saved
        self.state = st.copy()
        self.finished = fin
        self.died = died

    @property
    def progress(self) -> float:
        return self.state.score + 0.5 * self.state.step_count

    furthest = progress

    @property
    def score(self) -> float:
        return self.state.score

    @property
    def passed(self) -> bool:
        return self.finished

    def close(self) -> None:
        pass


class TruthSource:
    def reset(self) -> None:
        pass

    def read(self, world: DistilledRiverraidWorld) -> ScrollingState:
        return world.state.copy()

    def acted(self, action: int) -> None:
        pass
