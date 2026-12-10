"""MuJoCo HalfCheetah-v5 (6-DOF continuous-torque locomotion) domain plugin."""

from copy import copy
from pathlib import Path

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import HybridODEModel

from .choices import SPACE, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    ACT_DIM,
    OBS_DIM,
    PRACTICES,
    DistilledCheetahModel,
    DistilledCheetahWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/half_cheetah/distilled_world.json"
DEFAULT_SPRINT_SKILL = "artifacts/half_cheetah/sprint_skill.json"
DEFAULT_FAST_SKILL = "artifacts/half_cheetah/fast_skill.json"


def _default_model() -> DistilledCheetahModel:
    z = np.zeros((OBS_DIM + ACT_DIM + 1, OBS_DIM)).tolist()
    return DistilledCheetahModel(hybrid=HybridODEModel(mode_coefs={0: z, 1: z}))


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledCheetahModel:
    p = Path(path)
    return DistilledCheetahModel.load(p) if p.exists() else _default_model()


def _load_skill(path: str):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class HalfCheetah:
    name = "half_cheetah"
    modes = ("run",)
    idle = np.zeros(ACT_DIM, dtype=np.float32)
    wait_between_runs = False
    ends = ("done", "unstable", "infeasible", "timeout", "died", "finished")
    longest = 40
    pace = 1.5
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
    _sprint_cache = None
    _fast_cache = None

    def distill(self) -> DistilledCheetahModel:
        from .distill import main as distill_main

        distill_main(
            [
                "--output",
                DEFAULT_DISTILLED,
                "--sprint-output",
                DEFAULT_SPRINT_SKILL,
                "--fast-skill-output",
                DEFAULT_FAST_SKILL,
            ]
        )
        self._model_cache = None
        self._sprint_cache = None
        self._fast_cache = None
        return self._model()

    def using(self, **choices) -> "HalfCheetah":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in HalfCheetah")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in HalfCheetah: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._sprint_cache = None
        out._fast_cache = None
        return out

    def _model(self) -> DistilledCheetahModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _sprint_skill(self):
        if self._sprint_cache is None:
            self._sprint_cache = _load_skill(DEFAULT_SPRINT_SKILL)
        return self._sprint_cache

    def _fast_skill(self):
        if self._fast_cache is None:
            self._fast_cache = _load_skill(DEFAULT_FAST_SKILL)
        return self._fast_cache

    def controller(self) -> Controller:
        use_fast = self.parts["controller"][self.chosen["controller"]]()
        return Controller(
            self._model(),
            online_id=self.parts["online"][self.chosen["online"]](),
            sprint_skill=self._sprint_skill(),
            fast_skill=self._fast_skill() if use_fast else None,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledCheetahWorld:
        model = self._model()
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return DistilledCheetahWorld(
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
        from .real import RealCheetahWorld

        return RealCheetahWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import SensorSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return SensorSource(self._model(), noisy=(kind == "noisy"))


DOMAIN = HalfCheetah()
