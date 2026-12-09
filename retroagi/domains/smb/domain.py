"""Super Mario Bros as a domain (framework/interfaces.Domain): what the
framework's tools (sampling, training, practice, bench, play) need to know
of the game, and nothing they do not.

- Practice worlds: random levels of the real game's pieces in the Block SMB
  simulator (sim/levels.py, sim/world.py), the state read from its truth.
- The real game: a level in the emulator (nes/world.py), the state from the
  game's memory ("memory") or from vision alone ("vision").
- The controller (controller.py), the choices (choices.py), the
  hand-written chooser as the behaviour that visits the states outcomes are
  sampled at (scripted_chooser.py), and the two ways to play: a speed run,
  where points are worth nothing, and max points.
"""

from copy import copy
from pathlib import Path
from typing import Optional

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.observed_dynamics import ObservedDynamics
from retroagi.framework.self_motion import SelfMotionParams

from .choices import KINDS, MENUS, RUN_BACK, RUN_LONG, Choices
from .controller import Choice, Controller
from .planner import (DEFAULT_MOTION_TABLE, ENEMY_FALL, ENEMY_GRAVITY, FEET_BELOW, RULES, WALL_DEPTH, Goal,
                      motion_table_from_params)
from .scripted_chooser import ScriptedChooser
from .sim.levels import SCENE_KINDS

# What a point is worth, in pixels of progress a frame, in each way to play.
POINT_VALUE = {"speed_run": 0.0, "max_points": 0.2}
# In sampling, how often the player bumps a question block in reach, or
# collects an item on screen (so that states with a mushroom out, and big
# Mario, are common enough to learn from).
TRY_POWER_UPS = 0.5
# After a choice, how many of the surfaces ahead are probed for a way on,
# and how far on a probe must take Mario (pixels).
PROBE_SURFACES = 3
PROBE_PROGRESS = 16
DEFAULT_VISION = "data/full_vit/full_vit_scene.pth"
DEFAULT_LEARNED_DYNAMICS = "artifacts/block_smb/learned_dynamics.json"
DEFAULT_DISTILLED_WORLD = "artifacts/smb/distilled_world.json"
DEFAULT_FAST_SKILL = "artifacts/smb/fast_skill.json"


def _load_fast_skill():
    p = Path(DEFAULT_FAST_SKILL)
    return CompiledSkillPolicy.load(p) if p.exists() else None


def _load_learned_motion():
    p = Path(DEFAULT_DISTILLED_WORLD)
    if p.exists():
        import json

        raw = json.loads(p.read_text())
        if "self_motion" in raw:
            return motion_table_from_params(SelfMotionParams.from_dict(raw["self_motion"]))
    return DEFAULT_MOTION_TABLE


class SuperMarioBros:
    name = "smb"
    modes = ("speed_run", "max_points")
    idle = 0
    # How a sampled choice can end: the controller's events, and the
    # sampler's own (the order is the datasets').
    ends = ("landed", "stomped", "arrived", "waited", "threat", "blocked", "infeasible", "timeout", "died",
            "finished", "edge")
    longest = 240
    # Pixels a frame: the networks' finished exam levels, both modes,
    # 2026-11-17 to 2026-11-21, went about 1.6.
    pace = 1.6
    sources = ("memory", "vision")
    # The parts with alternatives (--use PART=NAME). The controller's model
    # of how enemies and items move: "rules", the simulator's own rule for
    # each kind of enemy (Block SMB's behaviour, measured from the game), or
    # "observed", fitted to what is seen of each thing as it plays
    # (framework/observed_dynamics; a new one each play). The second was
    # shaped against recordings of the real game (2026-11-11), which no part
    # of the policy may be, and plays fresh practice levels no better than
    # the rules: an experiment until it earns its place in Block SMB.
    # The menu of choices (choices.MENUS): what the candidates are made of.
    # A network is made for one, kept with it (network_parts).
    parts = {
        "dynamics": {
            "rules": lambda: RULES,
            "observed": lambda: ObservedDynamics(gravity=ENEMY_GRAVITY, fastest=ENEMY_FALL, reach=FEET_BELOW + 2,
                                                 wall_depth=WALL_DEPTH, ignored=("edge",)),
            "learned": lambda: ObservedDynamics.from_priors(
                DEFAULT_LEARNED_DYNAMICS, gravity=ENEMY_GRAVITY, fastest=ENEMY_FALL,
                reach=FEET_BELOW + 2, wall_depth=WALL_DEPTH, ignored=("edge",), uncertainty_pad=True,
            ),
        },
        "menu": {name: (lambda m=menu: m) for name, menu in MENUS.items()},
        "sim": {"clean": lambda: False, "noisy": lambda: True},
        "motion": {"rules": lambda: DEFAULT_MOTION_TABLE, "learned": _load_learned_motion},
        "world": {"hand": lambda: "hand", "distilled": lambda: "distilled"},
        "controller": {"search": lambda: False, "distilled": lambda: True},
    }
    chosen = {"dynamics": "rules", "menu": "usual", "sim": "clean", "motion": "rules", "world": "hand", "controller": "search"}
    network_parts = ("menu",)
    _spaces: dict = {}
    _distilled_model = None
    _fast_skill_cache = None

    @property
    def space(self) -> Choices:
        """The choice space on the chosen menu."""
        name = self.chosen["menu"]
        if name not in self._spaces:
            self._spaces[name] = Choices(MENUS[name])
        return self._spaces[name]

    def using(self, **choices) -> "SuperMarioBros":
        for part, name in choices.items():
            if name not in self.parts.get(part, ()):
                raise ValueError(f"no {part} called {name}: {sorted(self.parts.get(part, ())) or 'no such part'}")
        other = copy(self)
        other.chosen = {**self.chosen, **choices}
        other._distilled_model = None
        return other

    def dynamics(self):
        """A new dynamics model of the chosen kind."""
        return self.parts["dynamics"][self.chosen["dynamics"]]()

    def motion_table(self):
        return self.parts["motion"][self.chosen.get("motion", "rules")]()

    def _fast_skill(self):
        if self._fast_skill_cache is None:
            self._fast_skill_cache = _load_fast_skill()
            if self._fast_skill_cache is None:
                from .distill import distill_smb_fast_skill

                self._fast_skill_cache, _ = distill_smb_fast_skill()
                self._fast_skill_cache.save(DEFAULT_FAST_SKILL)
        return self._fast_skill_cache

    def controller(self) -> Controller:
        use_skill = self.parts["controller"][self.chosen.get("controller", "search")]()
        return Controller(
            self.dynamics(),
            self.motion_table(),
            fast_skill=self._fast_skill() if use_skill else None,
        )

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, POINT_VALUE[mode], self.pace)

    def behaviour(self, mode: str) -> ScriptedChooser:
        return ScriptedChooser(mode)

    # ── practice (the simulator) ─────────────────────────────────────────────

    # The kinds of practice world: whole random levels and the skill scenes
    # (a stretch calling for one skill: sim/levels.SCENE_KINDS). Every one is
    # drawn at random from the game's pieces: no practice world has a real
    # level's layout, which nothing may learn (docs/requirements.md).
    practices = ("level", *SCENE_KINDS)

    def _distilled(self):
        if self._distilled_model is None:
            from .distilled_world import DistilledSMBModel

            p = Path(DEFAULT_DISTILLED_WORLD)
            self._distilled_model = DistilledSMBModel.load(p) if p.exists() else DistilledSMBModel()
        return self._distilled_model

    def practice(self, seed: int, kind: str = "level"):
        if self.chosen.get("world") == "distilled":
            from .distilled_world import DistilledSMBWorld

            model = self._distilled()
            return DistilledSMBWorld(model, model.generate_level(seed, kind))
        from .sim.levels import random_level, skill_scene
        from .sim.world import SimWorld

        noisy = self.chosen.get("sim") == "noisy"
        return SimWorld(random_level(seed) if kind == "level" else skill_scene(seed, kind),
                        seed=seed, jitter_physics=noisy)

    def truth_source(self):
        if self.chosen.get("world") == "distilled":
            from .distilled_world import DistilledSMBSource

            return DistilledSMBSource(noisy=(self.chosen.get("sim") == "noisy"))
        from .sim.world import NoisySimSource, SimSource

        return NoisySimSource() if self.chosen.get("sim") == "noisy" else SimSource()

    def explore(self, state, candidates, rng) -> Optional[Choice]:
        """Collect an item on screen, or bump a question block in reach,
        TRY_POWER_UPS of the time each."""
        questions = {s.ref for s in state.solids if s.kind == "question"}
        bumps = [c for c in candidates if c.kind == KINDS.index("bump") and c.choice.goal.ref in questions]
        items = [c for c in candidates if c.kind == KINDS.index("collect")]
        if items and rng.random() < TRY_POWER_UPS:
            return rng.choice(items).choice
        if bumps and rng.random() < TRY_POWER_UPS:
            return rng.choice(bumps).choice
        return None

    def probes(self, state) -> list:
        """The choices tried after a choice to see whether Mario can go on:
        first a long run, landing on each of the PROBE_SURFACES surfaces
        ahead (the part ahead of him of the one he is on), passing and
        stomping the nearest enemy ahead, which settle most cases at once;
        then every candidate the chooser could take there (the menu). Tried
        with those few alone, the labels "died right after" and "stuck" said
        too much: of the network's picks so labelled on fresh levels, Mario
        lived on after 59 of 94 "died right after", with three or more
        choices that really were safe open, and was 16 pixels or more on
        three seconds later after 62% of those labelled stuck
        (docs/generalization.md, 2026-12-03)."""
        return self._ahead(state) + [c.choice for c in self.space.candidates(state)]

    def _ahead(self, state) -> list:
        body = state.body
        mx = (body[0] + body[2]) / 2
        out = [Choice("run", x=mx + RUN_LONG, keep_speed=True)]
        ahead = sorted((s for s in state.solids if s.kind in ("ground", "pipe", "block", "question", "moving")
                        and s.x1 > mx + PROBE_PROGRESS + 8), key=lambda s: max(s.x0, mx))
        for s in ahead[:PROBE_SURFACES]:
            x0 = max(s.x0, mx + PROBE_PROGRESS)
            out.append(Choice("jump", Goal("land", s.ref, x0, s.x1, top=s.top)))
        coming = [e for e in state.enemies if (e.box[0] + e.box[2]) / 2 > mx]
        if coming:
            e = min(coming, key=lambda e: e.box[0])
            out += [Choice("jump", Goal("pass", e.ref, side=1)), Choice("jump", Goal("stomp", e.ref))]
        return out

    def escapes(self, state) -> list:
        """A brake back: what might save Mario where standing would not."""
        mx = (state.body[0] + state.body[2]) / 2
        return [Choice("run", x=mx - RUN_BACK)]

    # ── the real game (the emulator) ─────────────────────────────────────────

    def real_world(self, level: str, start_state: Optional[bytes] = None):
        from .nes.world import NESWorld

        return NESWorld(level, start_state)

    def source(self, kind: str, level: str, vision: str = DEFAULT_VISION):
        """The state source ``kind`` for the real game: "memory" (the game's
        own memory) or "vision" (the Full SMB vision saved at ``vision``,
        and nothing else)."""
        from .nes.sources import MemorySource, VisionSource

        if kind == "memory":
            return MemorySource(level)
        if kind == "vision":
            from .nes.vision import load_full_vit_checkpoint

            return VisionSource(load_full_vit_checkpoint(vision, device="cuda").model.eval())
        raise ValueError(f"no state source {kind!r}: one of {self.sources}")


DOMAIN = SuperMarioBros()
