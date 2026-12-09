"""MountainCar as a RetroAGI domain (framework/interfaces.Domain): Phase 5
third unseen domain proving domain-agnostic two-stage world distillation,
hierarchical control, and zero-shot real transfer with zero framework edits."""

from copy import copy
from pathlib import Path

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import SPACE, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    COAST,
    PRACTICES,
    DistilledMountainCarModel,
    DistilledMountainCarWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/mountain_car/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/mountain_car/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledMountainCarModel:
    p = Path(path)
    return DistilledMountainCarModel.load(p) if p.exists() else DistilledMountainCarModel()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class MountainCar:
    name = "mountain_car"
    modes = ("fast",)
    idle = COAST
    wait_between_runs = False
    ends = ("apex", "done", "reached", "infeasible", "timeout", "died", "finished")
    longest = 90
    pace = 1.2
    space = SPACE
    sources = ("memory", "noisy")
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "online": {"on": lambda: True, "off": lambda: False},
        "controller": {"analytic": lambda: False, "distilled": lambda: True},
    }
    chosen = {"sim": "clean", "online": "on", "controller": "analytic"}
    network_parts = ()
    practices = PRACTICES
    _model_cache = None
    _skill_cache = None

    def distill(self) -> DistilledMountainCarModel:
        from .distill import collect_exploratory_transitions, distill_from_transitions, distill_mountain_car_fast_skill

        transitions, starts = collect_exploratory_transitions()
        model = distill_from_transitions(transitions, starts)
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        pol, _ = distill_mountain_car_fast_skill(model)
        pol.save(DEFAULT_FAST_SKILL)
        self._skill_cache = pol
        return model

    def using(self, **choices) -> "MountainCar":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in MountainCar")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in MountainCar: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._skill_cache = None
        return out

    def _model(self) -> DistilledMountainCarModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _fast_skill(self):
        if self._skill_cache is None:
            self._skill_cache = _load_fast_skill()
            if self._skill_cache is None:
                from .distill import distill_mountain_car_fast_skill

                self._skill_cache, _ = distill_mountain_car_fast_skill(self._model())
                self._skill_cache.save(DEFAULT_FAST_SKILL)
        return self._skill_cache

    def controller(self) -> Controller:
        use_skill = self.parts["controller"][self.chosen["controller"]]()
        return Controller(
            self._model(),
            online_id=self.parts["online"][self.chosen["online"]](),
            fast_skill=self._fast_skill() if use_skill else None,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledMountainCarWorld:
        model = self._model()
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return DistilledMountainCarWorld(
            model, model.random_situation(seed, kind), kind=kind, seed=seed, randomize_physics=noisy
        )

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Standard", start_state=None):
        from .real import RealMountainCarWorld

        return RealMountainCarWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import SensorSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return SensorSource(self._model(), noisy=(kind == "noisy"))


DOMAIN = MountainCar()
