"""16-DOF Bimanual Dual-Franka Cooperative Handover domain plugin (20th domain)."""

from copy import copy
from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

from .choices import BimanualChoices, ScriptedBimanualChooser
from .controller import Controller
from .distilled_world import (
    BimanualState,
    BlockBimanualWorld,
    DistilledBimanualModel,
)

DEFAULT_WORLD = Path("artifacts/bimanual_franka/distilled_world.json")
# Bidirectional (+X outward & -X inward) 100%-offline pure-NumPy 24-D pick skill (online_q=0)
DEFAULT_PICK_SKILL = Path("artifacts/bimanual_franka/pick_skill.json")
FALLBACK_PICK_SKILL = Path("artifacts/franka_panda/pick_skill.json")


class _TruthSource:
    def reset(self) -> None:
        pass

    def acted(self, action) -> None:
        pass

    def read(self, world) -> BimanualState:
        return BimanualState(
            obs=np.asarray(world.obs, dtype=np.float64).copy(),
            obstacle=tuple(float(x) for x in getattr(world, "obstacle", (0.52, 0.0, 0.048, 1.0))),
            gripper_a=float(getattr(world, "gripper_a", 0.054)),
            gripper_b=float(getattr(world, "gripper_b", 0.054)),
            instruction=tuple(
                float(x) for x in getattr(world, "instruction", (0.0,) * INSTR_WIDTH)
            ),
            style=tuple(float(x) for x in getattr(world, "style", DEFAULT_STYLE)),
            decidable=True,
        )


class BimanualFranka:
    name = "bimanual_franka"
    modes = ("handover",)
    idle = np.array([0.0] * 7 + [-1.0] + [0.0] * 7 + [-1.0], dtype=np.float32)
    ends = ("done", "reached", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 0.25
    sources = ("memory", "vision_edge")
    practices = ("handover", "arm_b_stage")
    scene_kinds = ("arm_b_stage",)
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "controller": {"distilled": lambda: "distilled"},
    }
    chosen = {"sim": "clean", "controller": "distilled"}
    network_parts = ()

    def __init__(self):
        self.space = BimanualChoices()
        self._model_cache: Optional[DistilledBimanualModel] = None
        self._pick_cache: Optional[CompiledSkillPolicy] = None

    def using(self, **choices) -> "BimanualFranka":
        for part, name in choices.items():
            if name not in self.parts.get(part, ()):
                raise ValueError(f"no {part} called {name}")
        other = copy(self)
        other.chosen = {**self.chosen, **choices}
        return other

    def _model(self) -> DistilledBimanualModel:
        if self._model_cache is None:
            if DEFAULT_WORLD.exists():
                self._model_cache = DistilledBimanualModel.load(DEFAULT_WORLD)
            else:
                self._model_cache = DistilledBimanualModel()
        return self._model_cache

    def _pick_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._pick_cache is None:
            p = DEFAULT_PICK_SKILL if DEFAULT_PICK_SKILL.exists() else FALLBACK_PICK_SKILL
            if p.exists():
                self._pick_cache = CompiledSkillPolicy.load(p)
        return self._pick_cache

    def practice(self, seed: int, kind: str = "handover") -> BlockBimanualWorld:
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return BlockBimanualWorld(self._model(), seed=seed, kind=kind, noisy=noisy, max_steps=160)

    def truth_source(self) -> _TruthSource:
        return _TruthSource()

    def real_world(self, level: str = "Handover"):
        from .real import BimanualFrankaWorld

        return BimanualFrankaWorld(level=level)

    def source(self, name: str, level: str = "Handover"):
        if name == "memory":
            return _TruthSource()
        if name == "vision_edge":
            from .real import BimanualVisionEdgeSource

            return BimanualVisionEdgeSource()
        raise ValueError(f"Unknown bimanual_franka source: {name}")

    def controller(self) -> Controller:
        return Controller(self._model(), pick_skill=self._pick_skill())

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str = "handover") -> ScriptedBimanualChooser:
        return ScriptedBimanualChooser()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def point_value(self, mode: str = "handover") -> float:
        return 0.0

    def practice_check(self, world: BlockBimanualWorld) -> bool:
        return True

    def progress_of(self, state: BimanualState) -> float:
        d_goal = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        prog = (float(state.obj[0]) - 0.40) * 100.0 - 25.0 * d_goal
        if float(state.obj[0]) < 0.57:
            prog -= 14.0 * float(np.linalg.norm(state.ee_a - state.obj))
        else:
            prog -= 14.0 * float(np.linalg.norm(state.ee_b - state.obj))
            prog -= 18.0 * max(0.0, float(state.ee_a[0]) - 0.50)
        return float(prog)

    def same_place(self, a: BimanualState, b: BimanualState) -> bool:
        return (
            float(np.linalg.norm(a.obj[:2] - b.obj[:2])) < 0.02
            and float(np.linalg.norm(a.ee_a - b.ee_a)) < 0.04
            and float(np.linalg.norm(a.ee_b - b.ee_b)) < 0.04
        )

    def remember(self, state: BimanualState) -> tuple:
        return (round(float(state.obj[0]), 2), round(float(state.obj[1]), 2))

    def sample_extra(self, world, state, candidates) -> dict:
        return {}


DOMAIN = BimanualFranka()
