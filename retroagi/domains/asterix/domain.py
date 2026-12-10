"""Atari 2600 Asterix (ALE/Asterix-v5) plugged into the RetroAGI framework
using generic framework-level ``CompiledInteractionWorld`` (zero RAM reads,
zero vision CNN, zero hand-coded collision or scoring physics)."""

from pathlib import Path
from typing import Optional

from retroagi.framework.chooser import OutcomeChooser
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.world_distill import InteractionRuleSpec

from .choices import AsterixSpace, ExploratoryChooser
from .controller import Controller
from .distilled_world import (
    NOOP,
    PRACTICES,
    DistilledAsterixWorld,
    TruthSource,
    load_interaction_spec,
)

DEFAULT_ARTIFACT = Path("artifacts/asterix/distilled_world.json")
DEFAULT_FAST_SKILL = Path("artifacts/asterix/fast_skill.json")


def _default_spec() -> InteractionRuleSpec:
    import numpy as np

    return InteractionRuleSpec(
        background=np.zeros((210, 160, 3), dtype=np.uint8),
        lane_bands=[(29 + i * 16, 36 + i * 16) for i in range(8)],
        lane_speeds=[4.0 if i % 2 == 0 else -4.0 for i in range(8)],
        play_x_min=8,
        play_x_max=152,
        agent_rgb=(182.0, 182.0, 42.0),
        agent_speed_x=8.0,
        hazard_rgbs=[(238.0, 98.0, 98.0)],
        collectible_rgbs=[(182.0, 182.0, 182.0)],
    )


class AsterixDomain:
    name = "asterix"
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
        spec: Optional[InteractionRuleSpec] = None,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.controller_kind = controller
        self.chosen = {"controller": controller}
        self._spec = spec
        self._fast_skill = fast_skill
        self._space: Optional[AsterixSpace] = None

    def using(self, **chosen) -> "AsterixDomain":
        bad = {k: v for k, v in chosen.items() if k not in self.parts or v not in self.parts[k]}
        if bad:
            raise ValueError(f"unknown choice(s) for asterix: {bad}; available: {self.parts}")
        opts = {**self.chosen, **chosen}
        return AsterixDomain(
            controller=opts["controller"],
            spec=self._spec,
            fast_skill=self._fast_skill,
        )

    @property
    def rule_spec(self) -> InteractionRuleSpec:
        if self._spec is None:
            self._spec = load_interaction_spec(DEFAULT_ARTIFACT) if DEFAULT_ARTIFACT.exists() else _default_spec()
        return self._spec

    @property
    def fast_skill(self) -> Optional[CompiledSkillPolicy]:
        if self.controller_kind != "distilled":
            return None
        if self._fast_skill is None and DEFAULT_FAST_SKILL.exists():
            self._fast_skill = CompiledSkillPolicy.load(DEFAULT_FAST_SKILL)
        return self._fast_skill

    @property
    def space(self) -> AsterixSpace:
        if self._space is None:
            self._space = AsterixSpace(self.rule_spec)
        return self._space

    def controller(self) -> Controller:
        return Controller(self.rule_spec, fast_skill=self.fast_skill)

    def chooser(self, predictor, mode: str) -> OutcomeChooser:
        return OutcomeChooser(predictor, self.space, 0.0, self.pace)

    def behaviour(self, mode: str) -> ExploratoryChooser:
        return ExploratoryChooser(self.rule_spec, mode=mode)

    def practice(self, seed: int, kind: str = "level") -> DistilledAsterixWorld:
        return DistilledAsterixWorld(self.rule_spec, seed=seed, kind=kind)

    def truth_source(self) -> TruthSource:
        return TruthSource()

    def explore(self, state, candidates, rng):
        return None

    def probes(self, state) -> list:
        return []

    def escapes(self, state) -> list:
        return []

    def real_world(self, level: str = "Start", start_state=None):
        from .real import RealAsterixWorld

        return RealAsterixWorld(level=level, start_state=start_state)

    def source(self, kind: str = "pixels", level: str = "Start", vision: str = None):
        from .real import PixelSource

        if kind != "pixels":
            raise ValueError(f"unknown asterix source {kind!r}; expected 'pixels'")
        return PixelSource(self.rule_spec)


DOMAIN = AsterixDomain()
