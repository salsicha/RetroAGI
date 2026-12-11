"""MuJoCo Pusher-v5 (7-DOF 3D tabletop non-prehensile manipulation) as a RetroAGI domain."""

from copy import copy
from pathlib import Path

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import SPACE, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    ACT_DIM,
    PRACTICES,
    DistilledPusherModel,
    DistilledPusherWorld,
    TruthSource,
)

DEFAULT_DISTILLED = "artifacts/pusher/distilled_world.json"
DEFAULT_PUSH_SKILL = "artifacts/pusher/push_skill.json"
DEFAULT_FAST_SKILL = "artifacts/pusher/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledPusherModel:
    p = Path(path)
    return DistilledPusherModel.load(p) if p.exists() else DistilledPusherModel()


def _load_skill(path: str) -> CompiledSkillPolicy | None:
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class Pusher:
    name = "pusher"
    modes = ("push",)
    idle = np.zeros(ACT_DIM, dtype=np.float32)
    wait_between_runs = False
    ends = ("done", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 1.0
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
    _push_cache = None
    _fast_cache = None

    def distill(self) -> DistilledPusherModel:
        from .distill import (
            distill_pusher_fast_skill,
            distill_pusher_push_skill,
            distill_pusher_world,
        )

        skill, _ = distill_pusher_push_skill()
        skill.save(DEFAULT_PUSH_SKILL)
        self._push_cache = skill
        model = distill_pusher_world(push_skill=skill)
        model.save(DEFAULT_DISTILLED)
        self._model_cache = model
        fast, _ = distill_pusher_fast_skill(model, skill)
        fast.save(DEFAULT_FAST_SKILL)
        self._fast_cache = fast
        return model

    def using(self, **choices) -> "Pusher":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in Pusher")
            if name not in self.parts[part]:
                raise ValueError(
                    f"no {name!r} for {part} in Pusher: one of {tuple(self.parts[part])}"
                )
            out.chosen[part] = name
        out._model_cache = None
        out._push_cache = None
        out._fast_cache = None
        return out

    def _model(self) -> DistilledPusherModel:
        if self._model_cache is None:
            self._model_cache = _load_distilled()
        return self._model_cache

    def _push_skill(self) -> CompiledSkillPolicy | None:
        if self._push_cache is None:
            self._push_cache = _load_skill(DEFAULT_PUSH_SKILL)
        return self._push_cache

    def _fast_skill(self) -> CompiledSkillPolicy | None:
        if self._fast_cache is None:
            self._fast_cache = _load_skill(DEFAULT_FAST_SKILL)
        return self._fast_cache

    def controller(self) -> Controller:
        use_fast = self.parts["controller"][self.chosen["controller"]]()
        return Controller(
            self._model(),
            self._push_skill(),
            online_id=self.parts["online"][self.chosen["online"]](),
            fast_skill=self._fast_skill() if use_fast else None,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledPusherWorld:
        model = self._model()
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return DistilledPusherWorld(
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
        from .real import RealPusherWorld

        return RealPusherWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import SensorSource

        if kind not in self.sources:
            raise ValueError(f"no state source {kind!r}: one of {self.sources}")
        return SensorSource(self._model(), noisy=(kind == "noisy"))


DOMAIN = Pusher()
