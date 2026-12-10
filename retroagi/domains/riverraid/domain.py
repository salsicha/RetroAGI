"""Atari 2600 Riverraid (ALE/Riverraid-v5) plugged into the RetroAGI framework
using generic framework-level ``CompiledScrollingWorld`` (zero RAM reads,
zero vision CNN, zero hand-coded terrain or shooting physics)."""

from pathlib import Path
from typing import Optional

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import ScrollingRuleSpec

from .choices import ExploratoryChooser, RiverraidSpace
from .controller import Controller
from .distilled_world import (
    NOOP,
    PRACTICES,
    DistilledRiverraidWorld,
    TruthSource,
    load_scrolling_spec,
)

DEFAULT_ARTIFACT = Path("artifacts/riverraid/distilled_world.json")
DEFAULT_FAST_SKILL = Path("artifacts/riverraid/fast_skill.json")


def _default_spec() -> ScrollingRuleSpec:
    return ScrollingRuleSpec(
        play_y_min=10,
        play_y_max=163,
        agent_y_band=(141, 161),
        wall_rgb=(108.0, 156.0, 60.0),
        corridor_rgb=(36.0, 60.0, 180.0),
        agent_rgb=(228.0, 228.0, 84.0),
        fuel_rgb=(214.0, 92.0, 92.0),
    )


class RiverraidDomain:
    name = "riverraid"
    modes = ("score",)
    idle = NOOP
    wait_between_runs = False
    ends = ("done", "infeasible", "timeout", "died", "finished")
    longest = 16
    pace = 1.0
    practices = PRACTICES
    sources = ("pixels",)
    parts = {
        "controller": {"analytic": lambda: False, "distilled": lambda: True},
    }
    network_parts = ()

    def __init__(
        self,
        controller: str = "analytic",
        spec: Optional[ScrollingRuleSpec] = None,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.controller_kind = controller
        self.chosen = {"controller": controller}
        self._spec = spec
        self._fast_skill = fast_skill
        self._space: Optional[RiverraidSpace] = None

    def using(self, **chosen) -> "RiverraidDomain":
        bad = {k: v for k, v in chosen.items() if k not in self.parts or v not in self.parts[k]}
        if bad:
            raise ValueError(f"unknown choice(s) for riverraid: {bad}; available: {self.parts}")
        opts = {**self.chosen, **chosen}
        return RiverraidDomain(
            controller=opts["controller"],
            spec=self._spec,
            fast_skill=self._fast_skill,
        )

    @property
    def rule_spec(self) -> ScrollingRuleSpec:
        if self._spec is None:
            self._spec = load_scrolling_spec(DEFAULT_ARTIFACT) if DEFAULT_ARTIFACT.exists() else _default_spec()
        return self._spec

    @property
    def fast_skill(self) -> Optional[CompiledSkillPolicy]:
        if self.controller_kind != "distilled":
            return None
        if self._fast_skill is None and DEFAULT_FAST_SKILL.exists():
            self._fast_skill = CompiledSkillPolicy.load(DEFAULT_FAST_SKILL)
        return self._fast_skill

    @property
    def space(self) -> RiverraidSpace:
        if self._space is None:
            self._space = RiverraidSpace(self.rule_spec)
        return self._space

    def controller(self) -> Controller:
        return Controller(self.rule_spec, fast_skill=self.fast_skill)

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(self.rule_spec, mode=mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledRiverraidWorld:
        return DistilledRiverraidWorld(self.rule_spec, seed=seed, kind=kind)

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Start", start_state=None):
        from .real import RealRiverraidWorld

        return RealRiverraidWorld(level=level, start_state=start_state)

    def source(self, kind: str = "pixels", level: str = "Start", vision: str = None):
        from .real import PixelSource

        if kind != "pixels":
            raise ValueError(f"unknown riverraid source {kind!r}; expected 'pixels'")
        return PixelSource(self.rule_spec)


DOMAIN = RiverraidDomain()
