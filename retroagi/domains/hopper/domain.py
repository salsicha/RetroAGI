"""MuJoCo Hopper-v5 (3-DOF contact-rich hopping robot, 3D continuous joint
torques, hybrid flight/stance dynamics) as a RetroAGI domain."""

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
    DistilledHopperModel,
    DistilledHopperWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/hopper/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/hopper/fast_skill.json"
DEFAULT_LEAP_SKILL = "artifacts/hopper/leap_skill.json"


def _default_model() -> DistilledHopperModel:
    return DistilledHopperModel(
        hybrid=HybridODEModel(mode_coefs={0: np.zeros((OBS_DIM + ACT_DIM + 1, OBS_DIM)).tolist(), 1: np.zeros((OBS_DIM + ACT_DIM + 1, OBS_DIM)).tolist()}),
        lqr_K=np.zeros((ACT_DIM, OBS_DIM)).tolist(),
    )


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledHopperModel:
    p = Path(path)
    return DistilledHopperModel.load(p) if p.exists() else _default_model()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class Hopper:
    name = "hopper"
    modes = ("hop",)
    idle = np.zeros(ACT_DIM, dtype=np.float32)
    wait_between_runs = False
    ends = ("done", "unstable", "infeasible", "timeout", "died", "finished")
    longest = 40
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

    def distill(self) -> DistilledHopperModel:
        from .distill import distill_hopper_fast_skill, distill_hopper_world

        model = distill_hopper_world()
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        policy, _ = distill_hopper_fast_skill(model)
        policy.save(DEFAULT_FAST_SKILL)
        self._skill_cache = policy
        return model

    def using(self, **choices) -> "Hopper":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in Hopper")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in Hopper: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._model_cache = None
        out._skill_cache = None
        return out

    def _model(self) -> DistilledHopperModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _fast_skill(self):
        if self._skill_cache is None:
            self._skill_cache = _load_fast_skill()
            if self._skill_cache is None:
                from .distill import distill_hopper_fast_skill

                self._skill_cache, _ = distill_hopper_fast_skill(self._model())
                self._skill_cache.save(DEFAULT_FAST_SKILL)
        return self._skill_cache

    def controller(self) -> Controller:
        use_skill = self.parts["controller"][self.chosen["controller"]]()
        leap = _load_fast_skill(DEFAULT_LEAP_SKILL)
        return Controller(
            self._model(),
            online_id=self.parts["online"][self.chosen["online"]](),
            fast_skill=self._fast_skill() if use_skill else None,
            leap_skill=leap,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledHopperWorld:
        model = self._model()
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return DistilledHopperWorld(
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
        from .real import RealHopperWorld

        return RealHopperWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import SensorSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return SensorSource(self._model(), noisy=(kind == "noisy"))


DOMAIN = Hopper()
