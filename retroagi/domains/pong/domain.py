"""Pong as a domain (framework/interfaces.Domain): what the framework's
tools (sampling, training, practice, play) need to know of the game.

- Practice worlds: a point of Block Pong from a random situation, and the
  "return" skill scene (world.py), the state read from Block Pong's own.
- The real game: a whole game to 21 in the emulator (real.py), the state
  from the game's memory, or from the screen alone (vision.py, seeing.py).
- The controller (controller.py), the choices (choices.py), and the
  hand-written chooser as the behaviour that visits the states outcomes are
  sampled at (scripted_chooser.py). One way to play: win points.

Pong has no dead ends: no probe is tried after a choice (sampling.py's
"stuck" is then true of every choice that neither loses nor wins the point,
and the chooser's rule on it never decides anything).
"""

from copy import copy
from pathlib import Path

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy

from .choices import SPACE
from .controller import Controller
from .distilled_world import DistilledController, DistilledPongModel, DistilledPongWorld
from .game import STAY
from .scripted_chooser import ScriptedChooser
from .world import PRACTICES, RETURN, BlockPongWorld, TruthSource, random_situation

DEFAULT_DISTILLED = "artifacts/pong/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/pong/fast_skill.json"


def _load_distilled(path: str = DEFAULT_DISTILLED) -> DistilledPongModel:
    p = Path(path)
    if p.exists():
        return DistilledPongModel.load(p)
    return DistilledPongModel()


def _load_fast_skill(path: str = DEFAULT_FAST_SKILL):
    p = Path(path)
    return CompiledSkillPolicy.load(p) if p.exists() else None


class Pong:
    name = "pong"
    modes = ("points",)
    idle = STAY
    ends = ("returned", "turned", "scored", "missed", "infeasible", "timeout", "died", "finished")
    # A return lasts from the ball turning toward us until it comes back:
    # 240 frames across and back, and a serve's wait.
    longest = 400
    pace = RETURN / 240  # a return in the time the ball takes across and back
    space = SPACE
    sources = ("memory", "vision", "pixels")
    parts: dict = {
        "world": {"hand": None, "distilled": _load_distilled},
        "controller": {"search": False, "distilled": True},
    }
    chosen: dict = {"world": "hand", "controller": "search"}
    network_parts = ()

    def using(self, **choices) -> "Pong":
        out = copy(self)
        out.chosen = dict(self.chosen)
        for part, name in choices.items():
            if part not in self.parts:
                raise ValueError(f"no {part} part with alternatives in Pong")
            if name not in self.parts[part]:
                raise ValueError(f"no {name!r} for {part} in Pong: one of {tuple(self.parts[part])}")
            out.chosen[part] = name
        out._distilled_model = None
        out._fast_skill_cache = None
        return out

    def _model(self):
        if self.chosen.get("world") != "distilled":
            return None
        cached = getattr(self, "_distilled_model", None)
        if cached is None:
            cached = self.parts["world"]["distilled"]()
            self._distilled_model = cached
        return cached

    def _fast_skill(self):
        cached = getattr(self, "_fast_skill_cache", None)
        if cached is None:
            cached = _load_fast_skill()
            if cached is None:
                from .distill import distill_pong_fast_skill

                cached, _ = distill_pong_fast_skill(self._model() or _load_distilled())
                cached.save(DEFAULT_FAST_SKILL)
            self._fast_skill_cache = cached
        return cached

    def controller(self):
        model = self._model()
        if self.chosen.get("controller") == "distilled":
            return DistilledController(model or _load_distilled(), fast_skill=self._fast_skill())
        if model is not None:
            return DistilledController(model)
        return Controller()

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ScriptedChooser:
        return ScriptedChooser(mode)

    practices = PRACTICES

    def practice(self, seed: int, kind: str = "level"):
        model = self._model()
        if model is not None:
            return DistilledPongWorld(model, model.random_situation(seed, kind), kind)
        return BlockPongWorld(random_situation(seed, kind), kind)

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Start", start_state: bytes = None):
        from .real import RealPongWorld

        return RealPongWorld(level, start_state)

    def source(self, kind: str = "memory", level: str = "Start", vision: str = None):
        """The state source ``kind`` for the real game: "memory" (the game's
        own memory), "vision" (the screen read by the vision network saved
        at ``vision``, followed by the tracker), or "pixels" (unsupervised
        raw-RGB entity extraction + tracker, zero RAM and zero vision CNN)."""
        from .real import DEFAULT_VISION, MemorySource, PixelSource, VisionSource

        if kind == "memory":
            return MemorySource()
        if kind == "vision":
            from .vision import load

            model = self._model()
            return VisionSource(load(vision or DEFAULT_VISION), step_fn=model.step if model is not None else None)
        if kind == "pixels":
            return PixelSource(self._model())
        raise ValueError(f"no state source {kind!r}: one of {self.sources}")


DOMAIN = Pong()
