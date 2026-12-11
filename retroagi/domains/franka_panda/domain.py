"""7-DOF Franka Emika Panda tabletop manipulation domain plugin."""

from copy import copy
from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

from .choices import FrankaChoices, ScriptedFrankaChooser
from .controller import Controller
from .distilled_world import ARM_DIM, BlockFrankaWorld, DistilledFrankaModel, FrankaState

DEFAULT_WORLD = Path("artifacts/franka_panda/distilled_world.json")
DEFAULT_PUSH_SKILL = Path("artifacts/franka_panda/push_skill.json")
DEFAULT_PICK_SKILL = Path("artifacts/franka_panda/pick_skill.json")
DEFAULT_FAST_SKILL = Path("artifacts/franka_panda/fast_skill.json")


class _TruthSource:
    def __init__(self, noisy: bool = False):
        self.noisy = bool(noisy)
        self._rng = np.random.default_rng(0)

    def reset(self) -> None:
        self._rng = np.random.default_rng(0)

    def acted(self, action) -> None:
        pass

    def read(self, world) -> FrankaState:
        obs = np.asarray(world.obs, dtype=np.float64).copy()
        if self.noisy:
            obs[:7] += self._rng.normal(0.0, 0.012, 7)
            obs[7:14] += self._rng.normal(0.0, 0.035, 7)
            obs[14:20] += self._rng.normal(0.0, 0.008, 6)
        b_scales = tuple(float(x) for x in getattr(world, "b_scales", np.ones(ARM_DIM)))
        obstacle = tuple(float(x) for x in getattr(world, "obstacle", (0.0, 0.0, 0.0, 0.0)))
        gripper = float(getattr(world, "gripper", 0.054))
        instruction = tuple(float(x) for x in getattr(world, "instruction", (0.0,) * INSTR_WIDTH))
        style = tuple(float(x) for x in getattr(world, "style", DEFAULT_STYLE))
        return FrankaState(
            obs=obs,
            b_scales=b_scales,
            obstacle=obstacle,
            gripper=gripper,
            instruction=instruction,
            style=style,
            decidable=True,
        )


class FrankaPanda:
    name = "franka_panda"
    modes = ("push",)
    idle = np.array([0.0] * ARM_DIM + [-1.0], dtype=np.float32)
    ends = ("done", "reached", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 0.25
    sources = ("memory", "noisy", "pixels", "vision_edge")
    practices = ("level", "close_push", "obstacle", "instructed", "instructed_dir")
    scene_kinds = ("close_push", "obstacle", "instructed", "instructed_dir")
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "controller": {"analytic": lambda: "analytic", "distilled": lambda: "distilled"},
    }
    chosen = {"sim": "clean", "controller": "analytic"}
    network_parts = ()

    def __init__(self):
        self.space = FrankaChoices()
        self._model_cache: Optional[DistilledFrankaModel] = None
        self._push_skill_cache: Optional[CompiledSkillPolicy] = None
        self._pick_skill_cache: Optional[CompiledSkillPolicy] = None
        self._fast_skill_cache: Optional[CompiledSkillPolicy] = None

    def using(self, **choices) -> "FrankaPanda":
        for part, name in choices.items():
            if name not in self.parts.get(part, ()):
                raise ValueError(f"no {part} called {name}")
        other = copy(self)
        other.chosen = {**self.chosen, **choices}
        return other

    def _model(self) -> DistilledFrankaModel:
        if self._model_cache is None:
            self._model_cache = DistilledFrankaModel.load(DEFAULT_WORLD)
        return self._model_cache

    def _push_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._push_skill_cache is None and DEFAULT_PUSH_SKILL.exists():
            self._push_skill_cache = CompiledSkillPolicy.load(DEFAULT_PUSH_SKILL)
        return self._push_skill_cache

    def _pick_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._pick_skill_cache is None and DEFAULT_PICK_SKILL.exists():
            self._pick_skill_cache = CompiledSkillPolicy.load(DEFAULT_PICK_SKILL)
        return self._pick_skill_cache

    def _fast_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._fast_skill_cache is None and DEFAULT_FAST_SKILL.exists():
            self._fast_skill_cache = CompiledSkillPolicy.load(DEFAULT_FAST_SKILL)
        return self._fast_skill_cache

    def practice(self, seed: int, kind: str = "level") -> BlockFrankaWorld:
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return BlockFrankaWorld(self._model(), seed=seed, kind=kind, noisy=noisy, max_steps=100)

    def truth_source(self) -> _TruthSource:
        return _TruthSource(noisy=False)

    def real_world(self, level: str = "Standard"):
        from .real import FrankaPandaWorld

        return FrankaPandaWorld(level=level)

    def source(self, name: str, level: str = "Standard"):
        if name == "memory":
            return _TruthSource(noisy=False)
        if name == "noisy":
            return _TruthSource(noisy=True)
        if name == "pixels":
            from .real import FrankaCameraSource

            return FrankaCameraSource()
        if name == "vision_edge":
            from .real import FrankaVisionEdgeSource

            return FrankaVisionEdgeSource()
        raise ValueError(f"Unknown franka_panda source: {name}")

    def controller(self) -> Controller:
        kind = self.parts["controller"][self.chosen["controller"]]()
        if kind == "distilled":
            return Controller(
                self._model(),
                online_id=True,
                fast_skill=self._fast_skill(),
                pick_skill=self._pick_skill(),
            )
        return Controller(
            self._model(),
            online_id=True,
            push_skill=self._push_skill(),
            pick_skill=self._pick_skill(),
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str = "push") -> ScriptedFrankaChooser:
        return ScriptedFrankaChooser()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def point_value(self, mode: str = "push") -> float:
        return 0.0

    def practice_check(self, world: BlockFrankaWorld) -> bool:
        return True

    def progress_of(self, state: FrankaState) -> float:
        prog = -float(np.linalg.norm(state.obj[:2] - state.goal[:2])) * 100.0
        instr = state.instruction
        if len(state.obstacle) >= 4 and state.obstacle[3] > 0.5:
            mx, my, hy = state.obstacle[0], state.obstacle[1], state.obstacle[2]
            if float(state.obj[0]) < mx + 0.03:
                if len(instr) >= 4 and instr[2] > 0.5:
                    prog += max(0.0, float(state.obj[1]) - my) * 240.0
                elif len(instr) >= 4 and instr[3] > 0.5:
                    prog += max(0.0, my - float(state.obj[1])) * 240.0
                else:
                    prog += min(abs(float(state.obj[1]) - my), hy + 0.08) * 140.0
        if len(instr) >= 6 and instr[5] > 0.5:
            prog += max(0.0, (0.054 - state.gripper) * 400.0) + max(
                0.0, (float(state.obj[2]) - 0.035) * 200.0
            )
        return float(prog)

    def same_place(self, a: FrankaState, b: FrankaState) -> bool:
        return float(np.linalg.norm(a.obj[:2] - b.obj[:2])) < 0.02

    def remember(self, state: FrankaState) -> tuple:
        return (round(float(state.obj[0]), 2), round(float(state.obj[1]), 2))

    def sample_extra(self, world, state, candidates) -> dict:
        return {}


DOMAIN = FrankaPanda()
