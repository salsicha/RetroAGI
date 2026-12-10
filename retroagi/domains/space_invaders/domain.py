"""Atari 2600 Space Invaders (zero-RAM, zero-CNN raw-pixel combat domain)."""

from copy import copy
from pathlib import Path

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import ExploratoryChooser, SpaceInvadersSpace
from .controller import Controller
from .distilled_world import (
    NOOP,
    PRACTICES,
    DistilledSpaceInvadersModel,
    DistilledSpaceInvadersWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/space_invaders/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/space_invaders/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledSpaceInvadersModel:
    p = Path(path)
    if p.exists():
        return DistilledSpaceInvadersModel.load(p)
    return DistilledSpaceInvadersModel()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class SpaceInvaders:
    name = "space_invaders"
    modes = ("score",)
    idle = NOOP
    wait_between_runs = False
    ends = ("done", "threat", "infeasible", "timeout", "died", "finished")
    longest = 20
    pace = 0.5
    sources = ("pixels",)
    parts = {
        "controller": {"analytic": lambda: False, "distilled": lambda: True},
    }
    chosen = {"controller": "analytic"}
    network_parts = ()
    practices = PRACTICES
    _model_cache = None
    _skill_cache = None
    _space_cache = None

    def distill(self) -> DistilledSpaceInvadersModel:
        from .distill import distill_space_invaders_fast_skill, distill_space_invaders_world

        model, _ = distill_space_invaders_world()
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        self._space_cache = None
        pol, _ = distill_space_invaders_fast_skill(model)
        pol.save(DEFAULT_FAST_SKILL)
        self._skill_cache = pol
        return model

    def using(self, **choices) -> "SpaceInvaders":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in SpaceInvaders")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in SpaceInvaders: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._skill_cache = None
        out._space_cache = None
        return out

    def _model(self) -> DistilledSpaceInvadersModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    @property
    def space(self) -> SpaceInvadersSpace:
        if self._space_cache is None:
            self._space_cache = SpaceInvadersSpace(self._model())
        return self._space_cache

    def _fast_skill(self):
        if self._skill_cache is None:
            self._skill_cache = _load_fast_skill()
            if self._skill_cache is None:
                from .distill import distill_space_invaders_fast_skill

                self._skill_cache, _ = distill_space_invaders_fast_skill(self._model())
                self._skill_cache.save(DEFAULT_FAST_SKILL)
        return self._skill_cache

    def controller(self) -> Controller:
        use_skill = self.parts["controller"][self.chosen["controller"]]()
        return Controller(self._model(), fast_skill=self._fast_skill() if use_skill else None)

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(self._model(), mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledSpaceInvadersWorld:
        model = self._model()
        return DistilledSpaceInvadersWorld(model, model.random_situation(seed, kind), kind=kind)

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Start", start_state=None):
        from .real import RealSpaceInvadersWorld

        return RealSpaceInvadersWorld(level, start_state)

    def source(self, kind: str = "pixels", level: str = "Start", vision: str = None):
        from .real import PixelSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return PixelSource(self._model())


DOMAIN = SpaceInvaders()
