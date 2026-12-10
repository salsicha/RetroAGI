"""MuJoCo Walker2d-v5 plugged into the RetroAGI framework (6-DOF unstable
biped with fatal falls, SAC-MBPO stride skill, 6-channel RLS online ID &
unified pure-NumPy 6-DOF compiled fast skill)."""

from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import HybridODEModel

from .choices import ExploratoryChooser, WalkerSpace
from .controller import Controller
from .distilled_world import (
    ACT_DIM,
    OBS_DIM,
    PRACTICES,
    DistilledWalkerModel,
    DistilledWalkerWorld,
    TruthSource,
)

DEFAULT_ARTIFACT = Path("artifacts/walker2d/distilled_world.json")
DEFAULT_STRIDE_SKILL = Path("artifacts/walker2d/stride_skill.json")
DEFAULT_FAST_SKILL = Path("artifacts/walker2d/fast_skill.json")


def _default_model() -> DistilledWalkerModel:
    z = np.zeros((OBS_DIM + ACT_DIM + 1, OBS_DIM)).tolist()
    return DistilledWalkerModel(hybrid=HybridODEModel(mode_coefs={0: z, 1: z}))


class Walker2dDomain:
    name = "walker2d"
    modes = ("walk",)
    idle = np.zeros(ACT_DIM, dtype=np.float32)
    wait_between_runs = False
    ends = ("done", "unstable", "infeasible", "timeout", "died", "finished")
    longest = 40
    pace = 1.2
    practices = PRACTICES
    sources = ("memory", "noisy")
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "online": {"rls": lambda: True, "off": lambda: False},
        "controller": {"analytic": lambda: False, "distilled": lambda: True},
    }
    network_parts = ()

    def __init__(
        self,
        sim: str = "clean",
        online: str = "rls",
        controller: str = "analytic",
        model: Optional[DistilledWalkerModel] = None,
        stride_skill: Optional[CompiledSkillPolicy] = None,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.sim = sim
        self.online = online
        self.controller_kind = controller
        self.chosen = {"sim": sim, "online": online, "controller": controller}
        self._model = model
        self._stride_skill = stride_skill
        self._fast_skill = fast_skill
        self._space: Optional[WalkerSpace] = None

    def using(self, **chosen) -> "Walker2dDomain":
        bad = {k: v for k, v in chosen.items() if k not in self.parts or v not in self.parts[k]}
        if bad:
            raise ValueError(f"unknown choice(s) for walker2d: {bad}; available: {self.parts}")
        opts = {**self.chosen, **chosen}
        return Walker2dDomain(
            sim=opts["sim"],
            online=opts["online"],
            controller=opts["controller"],
            model=self._model,
            stride_skill=self._stride_skill,
            fast_skill=self._fast_skill,
        )

    @property
    def model(self) -> DistilledWalkerModel:
        if self._model is None:
            self._model = DistilledWalkerModel.load(DEFAULT_ARTIFACT) if DEFAULT_ARTIFACT.exists() else _default_model()
        return self._model

    @property
    def stride_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._stride_skill is None and DEFAULT_STRIDE_SKILL.exists():
            self._stride_skill = CompiledSkillPolicy.load(DEFAULT_STRIDE_SKILL)
        return self._stride_skill

    @property
    def fast_skill(self) -> Optional[CompiledSkillPolicy]:
        if self.controller_kind != "distilled":
            return None
        if self._fast_skill is None and DEFAULT_FAST_SKILL.exists():
            self._fast_skill = CompiledSkillPolicy.load(DEFAULT_FAST_SKILL)
        return self._fast_skill

    @property
    def space(self) -> WalkerSpace:
        if self._space is None:
            self._space = WalkerSpace(self.model)
        return self._space

    def controller(self) -> Controller:
        return Controller(
            self.model,
            online_id=(self.online == "rls"),
            fast_skill=self.fast_skill,
            stride_skill=self.stride_skill,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(self.model, mode=mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledWalkerWorld:
        return DistilledWalkerWorld(self.model, seed=seed, kind=kind, noisy=(self.sim == "noisy"))

    def truth_source(self) -> TruthSource:
        return TruthSource(noisy=(self.sim == "noisy"))

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Standard", start_state=None):
        from .real import RealWalkerWorld

        return RealWalkerWorld(level=level, start_state=start_state)

    def source(self, kind: str = "memory", level: str = "Standard", vision: str = None):
        from .real import SensorSource

        if kind not in self.sources:
            raise ValueError(f"unknown walker2d source {kind!r}; expected one of {self.sources}")
        return SensorSource(self.model, noisy=(kind == "noisy"))


DOMAIN = Walker2dDomain()
