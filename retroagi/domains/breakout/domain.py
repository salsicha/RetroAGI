"""Atari 2600 Breakout (zero-RAM, zero-vision-CNN raw-pixel domain)."""

from copy import copy
from pathlib import Path

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import SPACE, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    NOOP,
    PRACTICES,
    DistilledBreakoutModel,
    DistilledBreakoutWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/breakout/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/breakout/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledBreakoutModel:
    p = Path(path)
    return DistilledBreakoutModel.load(p) if p.exists() else DistilledBreakoutModel()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class Breakout:
    name = "breakout"
    modes = ("points",)
    idle = NOOP
    wait_between_runs = False
    ends = ("returned", "turned", "done", "infeasible", "timeout", "died", "finished")
    longest = 180
    pace = 0.5
    space = SPACE
    sources = ("pixels",)
    parts = {
        "controller": {"analytic": lambda: False, "distilled": lambda: True},
    }
    chosen = {"controller": "analytic"}
    network_parts = ()
    practices = PRACTICES
    _model_cache = None
    _skill_cache = None

    def distill(self) -> DistilledBreakoutModel:
        from .distill import distill_breakout_fast_skill, distill_breakout_world

        model, _ = distill_breakout_world()
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        pol, _ = distill_breakout_fast_skill(model)
        pol.save(DEFAULT_FAST_SKILL)
        self._skill_cache = pol
        return model

    def using(self, **choices) -> "Breakout":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in Breakout")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in Breakout: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._skill_cache = None
        return out

    def _model(self) -> DistilledBreakoutModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _fast_skill(self):
        if self._skill_cache is None:
            self._skill_cache = _load_fast_skill()
            if self._skill_cache is None:
                from .distill import distill_breakout_fast_skill

                self._skill_cache, _ = distill_breakout_fast_skill(self._model())
                self._skill_cache.save(DEFAULT_FAST_SKILL)
        return self._skill_cache

    def controller(self) -> Controller:
        use_skill = self.parts["controller"][self.chosen["controller"]]()
        return Controller(self._model(), fast_skill=self._fast_skill() if use_skill else None)

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledBreakoutWorld:
        model = self._model()
        return DistilledBreakoutWorld(model, model.random_situation(seed, kind), kind=kind)

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Start", start_state=None):
        from .real import RealBreakoutWorld

        return RealBreakoutWorld(level, start_state)

    def source(self, kind: str = "pixels", level: str = "Start", vision: str = None):
        from .real import PixelSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return PixelSource(self._model())


DOMAIN = Breakout()
