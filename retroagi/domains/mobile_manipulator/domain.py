"""11-DOF Mobile Manipulator whole-body fetch-and-deliver domain plugin (21st domain)."""

from copy import copy
from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

from .choices import MobileManipChoices, ScriptedMobileManipChooser
from .controller import Controller
from .distilled_world import (
    BlockMobileManipWorld,
    DistilledMobileManipModel,
    MobileManipState,
)

DEFAULT_WORLD = Path("artifacts/mobile_manipulator/distilled_world.json")
# Reuses 100%-offline pure-NumPy 24-D 3D pick skill (online_env_queries = 0)
DEFAULT_PICK_SKILL = Path("artifacts/bimanual_franka/pick_skill.json")
FALLBACK_PICK_SKILL = Path("artifacts/franka_panda/pick_skill.json")


class _TruthSource:
    def reset(self) -> None:
        pass

    def acted(self, action) -> None:
        pass

    def read(self, world) -> MobileManipState:
        return MobileManipState(
            obs=np.asarray(world.obs, dtype=np.float64).copy(),
            pillar=tuple(float(x) for x in getattr(world, "pillar", (1.30, 0.0, 0.18, 1.0))),
            gripper=float(getattr(world, "gripper", 0.054)),
            instruction=tuple(
                float(x) for x in getattr(world, "instruction", (0.0,) * INSTR_WIDTH)
            ),
            style=tuple(float(x) for x in getattr(world, "style", DEFAULT_STYLE)),
            decidable=True,
        )


class MobileManipulator:
    name = "mobile_manipulator"
    modes = ("fetch",)
    idle = np.array([0.0] * 10 + [-1.0], dtype=np.float32)
    ends = ("done", "reached", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 0.25
    sources = ("memory",)
    practices = ("fetch_deliver", "pick_stage", "carry_stage")
    scene_kinds = ("pick_stage", "carry_stage")
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "controller": {"distilled": lambda: "distilled"},
    }
    chosen = {"sim": "clean", "controller": "distilled"}
    network_parts = ()

    def __init__(self):
        self.space = MobileManipChoices()
        self._model_cache: Optional[DistilledMobileManipModel] = None
        self._pick_cache: Optional[CompiledSkillPolicy] = None

    def using(self, **choices) -> "MobileManipulator":
        for part, name in choices.items():
            if name not in self.parts.get(part, ()):
                raise ValueError(f"no {part} called {name}")
        other = copy(self)
        other.chosen = {**self.chosen, **choices}
        return other

    def _model(self) -> DistilledMobileManipModel:
        if self._model_cache is None:
            if DEFAULT_WORLD.exists():
                self._model_cache = DistilledMobileManipModel.load(DEFAULT_WORLD)
            else:
                self._model_cache = DistilledMobileManipModel()
        return self._model_cache

    def _pick_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._pick_cache is None:
            p = DEFAULT_PICK_SKILL if DEFAULT_PICK_SKILL.exists() else FALLBACK_PICK_SKILL
            if p.exists():
                self._pick_cache = CompiledSkillPolicy.load(p)
        return self._pick_cache

    def practice(self, seed: int, kind: str = "fetch_deliver") -> BlockMobileManipWorld:
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return BlockMobileManipWorld(
            self._model(), seed=seed, kind=kind, noisy=noisy, max_steps=240
        )

    def truth_source(self) -> _TruthSource:
        return _TruthSource()

    def real_world(self, level: str = "FetchDeliver"):
        from .real import MobileManipulatorWorld

        return MobileManipulatorWorld(level=level)

    def source(self, name: str, level: str = "FetchDeliver"):
        if name == "memory":
            return _TruthSource()
        raise ValueError(f"Unknown mobile_manipulator source: {name}")

    def controller(self) -> Controller:
        return Controller(self._model(), pick_skill=self._pick_skill())

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str = "fetch") -> ScriptedMobileManipChooser:
        return ScriptedMobileManipChooser()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def point_value(self, mode: str = "fetch") -> float:
        return 0.0

    def practice_check(self, world: BlockMobileManipWorld) -> bool:
        return True

    def progress_of(self, state: MobileManipState) -> float:
        return float(self.space.place(state)[0])

    def same_place(self, a: MobileManipState, b: MobileManipState) -> bool:
        return (
            float(np.linalg.norm(a.base[:2] - b.base[:2])) < 0.03
            and float(np.linalg.norm(a.obj[:2] - b.obj[:2])) < 0.02
            and float(np.linalg.norm(a.ee - b.ee)) < 0.04
            and a.grasped == b.grasped
        )

    def remember(self, state: MobileManipState) -> tuple:
        return (round(float(state.base[0]), 2), round(float(state.obj[0]), 2), int(state.grasped))

    def sample_extra(self, world, state, candidates) -> dict:
        return {}


DOMAIN = MobileManipulator()
