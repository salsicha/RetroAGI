"""Pendulum-v1 as a continuous-torque RetroAGI domain (Track C)."""

from copy import copy
from pathlib import Path

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import SPACE, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    PRACTICES,
    DistilledPendulumModel,
    DistilledPendulumWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/pendulum/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/pendulum/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledPendulumModel:
    p = Path(path)
    return DistilledPendulumModel.load(p) if p.exists() else DistilledPendulumModel()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class Pendulum:
    name = "pendulum"
    modes = ("upright",)
    idle = np.array([0.0], dtype=np.float32)
    wait_between_runs = False
    ends = ("captured", "balanced", "done", "infeasible", "timeout", "died", "finished")
    longest = 60
    pace = 1.5
    space = SPACE
    sources = ("memory", "noisy", "pixels")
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

    def distill(self) -> DistilledPendulumModel:
        from .distill import distill_pendulum_fast_skill, distill_pendulum_world

        model, _ = distill_pendulum_world()
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        policy, _ = distill_pendulum_fast_skill(model)
        policy.save(DEFAULT_FAST_SKILL)
        self._skill_cache = policy
        return model

    def using(self, **choices) -> "Pendulum":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in Pendulum")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in Pendulum: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._skill_cache = None
        return out

    def _model(self) -> DistilledPendulumModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _fast_skill(self):
        if self._skill_cache is None:
            self._skill_cache = _load_fast_skill()
            if self._skill_cache is None:
                from .distill import distill_pendulum_fast_skill

                self._skill_cache, _ = distill_pendulum_fast_skill(self._model())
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

    def practice(self, seed: int, kind: str = "level") -> DistilledPendulumWorld:
        model = self._model()
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return DistilledPendulumWorld(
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
        from .real import RealPendulumWorld

        return RealPendulumWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import PixelSource, SensorSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        if kind == "pixels":
            return PixelSource(self._model())
        return SensorSource(self._model(), noisy=(kind == "noisy"))


DOMAIN = Pendulum()
