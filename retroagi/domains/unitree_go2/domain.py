"""12-DOF Unitree Go2 quadruped locomotion domain plugin."""

from copy import copy
from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

from .choices import Go2Choices, ScriptedGo2Chooser
from .controller import Controller
from .distilled_world import ACT_DIM, BlockGo2World, DistilledGo2Model, Go2State, depth_to_terrain

DEFAULT_WORLD = Path("artifacts/unitree_go2/distilled_world.json")
DEFAULT_TROT_SKILL = Path("artifacts/unitree_go2/trot_skill.json")
DEFAULT_FAST_SKILL = Path("artifacts/unitree_go2/fast_skill.json")


class _TruthSource:
    def __init__(self, noisy: bool = False):
        self.noisy = bool(noisy)
        self._rng = np.random.default_rng(0)

    def reset(self) -> None:
        self._rng = np.random.default_rng(0)

    def acted(self, action) -> None:
        pass

    def read(self, world) -> Go2State:
        obs = np.asarray(world.obs, dtype=np.float64).copy()
        if self.noisy:
            obs[1:5] += self._rng.normal(0.0, 0.015, 4)
            obs[5:17] += self._rng.normal(0.0, 0.015, 12)
            obs[17:23] += self._rng.normal(0.0, 0.04, 6)
        b_scales = tuple(float(x) for x in getattr(world, "b_scales", np.ones(ACT_DIM)))
        terrain = tuple(float(x) for x in getattr(world, "terrain", (0.0, 0.0, 0.0, 2.0, 0.0)))
        instruction = tuple(float(x) for x in getattr(world, "instruction", (0.0,) * INSTR_WIDTH))
        style = tuple(float(x) for x in getattr(world, "style", DEFAULT_STYLE))
        y_pos = float(
            world.data.qpos[1]
            if hasattr(world, "data") and hasattr(world.data, "qpos")
            else getattr(world, "y_pos", 0.0)
        )
        return Go2State(
            obs=obs,
            b_scales=b_scales,
            terrain=terrain,
            instruction=instruction,
            style=style,
            y_pos=y_pos,
            decidable=True,
        )


class _DepthVisionSource:
    """Onboard forward depth-camera perception source (zero ground-truth obstacle coords)."""

    def __init__(self, size: int = 64):
        self.size = int(size)

    def reset(self) -> None:
        pass

    def acted(self, action) -> None:
        pass

    def read(self, world) -> Go2State:
        obs = np.asarray(world.obs, dtype=np.float64).copy()
        b_scales = tuple(float(x) for x in getattr(world, "b_scales", np.ones(ACT_DIM)))
        instruction = tuple(float(x) for x in getattr(world, "instruction", (0.0,) * INSTR_WIDTH))
        style = tuple(float(x) for x in getattr(world, "style", DEFAULT_STYLE))
        y_pos = float(
            world.data.qpos[1]
            if hasattr(world, "data") and hasattr(world.data, "qpos")
            else getattr(world, "y_pos", 0.0)
        )
        if hasattr(world, "render_front_depth"):
            depth = world.render_front_depth(self.size)
            terrain = depth_to_terrain(depth, trunk_z=float(obs[0]))
        else:
            terrain = tuple(float(x) for x in getattr(world, "terrain", (0.0, 0.0, 0.0, 2.0, 0.0)))
        return Go2State(
            obs=obs,
            b_scales=b_scales,
            terrain=terrain,
            instruction=instruction,
            style=style,
            y_pos=y_pos,
            decidable=True,
        )


class UnitreeGo2:
    name = "unitree_go2"
    modes = ("trot",)
    idle = np.zeros(ACT_DIM, dtype=np.float32)
    ends = ("done", "unstable", "infeasible", "timeout", "died", "finished")
    longest = 24
    pace = 0.25
    sources = ("memory", "noisy", "vision")
    practices = ("level", "recover", "obstacles", "instructed", "instructed_dir")
    scene_kinds = ("recover", "obstacles", "instructed", "instructed_dir")
    parts = {
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "controller": {"analytic": lambda: "analytic", "distilled": lambda: "distilled"},
    }
    chosen = {"sim": "clean", "controller": "analytic"}
    network_parts = ()

    def __init__(self):
        self.space = Go2Choices()
        self._model_cache: Optional[DistilledGo2Model] = None
        self._trot_skill_cache: Optional[CompiledSkillPolicy] = None
        self._fast_skill_cache: Optional[CompiledSkillPolicy] = None

    def using(self, **choices) -> "UnitreeGo2":
        for part, name in choices.items():
            if name not in self.parts.get(part, ()):
                raise ValueError(f"no {part} called {name}")
        other = copy(self)
        other.chosen = {**self.chosen, **choices}
        return other

    def _model(self) -> DistilledGo2Model:
        if self._model_cache is None:
            self._model_cache = DistilledGo2Model.load(DEFAULT_WORLD)
        return self._model_cache

    def _trot_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._trot_skill_cache is None and DEFAULT_TROT_SKILL.exists():
            self._trot_skill_cache = CompiledSkillPolicy.load(DEFAULT_TROT_SKILL)
        return self._trot_skill_cache

    def _fast_skill(self) -> Optional[CompiledSkillPolicy]:
        if self._fast_skill_cache is None and DEFAULT_FAST_SKILL.exists():
            self._fast_skill_cache = CompiledSkillPolicy.load(DEFAULT_FAST_SKILL)
        return self._fast_skill_cache

    def practice(self, seed: int, kind: str = "level") -> BlockGo2World:
        noisy = self.parts["sim"][self.chosen["sim"]]()
        return BlockGo2World(self._model(), seed=seed, kind=kind, noisy=noisy, max_steps=250)

    def truth_source(self) -> _TruthSource:
        return _TruthSource(noisy=False)

    def real_world(self, level: str = "Standard"):
        from .real import UnitreeGo2World

        return UnitreeGo2World(level=level)

    def source(self, name: str, level: str = "Standard"):
        if name == "memory":
            return _TruthSource(noisy=False)
        if name == "noisy":
            return _TruthSource(noisy=True)
        if name == "vision":
            return _DepthVisionSource(size=64)
        raise ValueError(f"Unknown unitree_go2 source: {name}")

    def controller(self) -> Controller:
        kind = self.parts["controller"][self.chosen["controller"]]()
        if kind == "distilled":
            return Controller(self._model(), online_id=True, fast_skill=self._fast_skill())
        return Controller(self._model(), online_id=True, trot_skill=self._trot_skill())

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str = "trot") -> ScriptedGo2Chooser:
        return ScriptedGo2Chooser()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def practice_check(self, world: BlockGo2World) -> bool:
        return True

    def progress_of(self, state: Go2State) -> float:
        instr = state.instruction
        if len(instr) >= 4 and instr[2] > 0.5:
            return float(state.y_pos * 180.0 + state.vx * 8.0)
        if len(instr) >= 4 and instr[3] > 0.5:
            return float(-state.y_pos * 180.0 + state.vx * 8.0)
        if len(instr) >= 2 and instr[1] > 0.5:
            return float((state.z - 0.16) * 140.0 + state.vx * 10.0)
        return float(state.vx * 20.0)

    def same_place(self, a: Go2State, b: Go2State) -> bool:
        return abs(a.vx - b.vx) < 0.05 and abs(a.z - b.z) < 0.02

    def remember(self, state: Go2State) -> tuple:
        return (round(state.z, 2), round(state.vx, 1))

    def sample_extra(self, world, state, candidates) -> dict:
        return {}


DOMAIN = UnitreeGo2()
