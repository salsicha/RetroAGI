"""Fast plain-arithmetic 7-DOF Franka Emika Panda controller (zero MuJoCo,
zero deep-learning imports).

Executes macro manipulation choices (``push``, ``approach``, ``fine``, ``hold``)
using either the offline-distilled MOPO pure-NumPy base skill modulated by 7-ch
online RLS torque scales (``--use controller=analytic``) or a unified compiled
pure-NumPy fast skill (``--use controller=distilled``).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import ActionChunkExecutor, CompiledSkillPolicy

from .distilled_world import (
    ACT_DIM,
    DistilledFrankaModel,
    FrankaState,
    OnlineFrankaDynamics,
    franka_push_features,
)

KINDS = ("push", "approach", "fine", "hold")

CHOICES = (
    ("push", 10),
    ("push", 18),
    ("approach", 12),
    ("fine", 10),
    ("hold", 8),
)


def franka_skill_features(state: FrankaState, kind: str) -> np.ndarray:
    """Compact 43-D pure-NumPy feature vector for Franka Panda's unified 7-DOF
    compiled fast skill (32-D push geometry + 7-D RLS + 4-D macro mode)."""
    pf = franka_push_features(state.obs)
    return np.concatenate(
        [
            pf,
            np.asarray(state.b_scales, dtype=np.float32),
            np.array(
                [
                    1.0 if kind == "push" else 0.0,
                    1.0 if kind == "approach" else 0.0,
                    1.0 if kind == "fine" else 0.0,
                    1.0 if kind == "hold" else 0.0,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 10


class Controller:
    """7-DOF Franka Panda continuous-torque controller returning ``np.ndarray([u0..u6], float32)``."""

    def __init__(
        self,
        model: DistilledFrankaModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        push_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.push_skill = push_skill
        self._push_exec = (
            ActionChunkExecutor(push_skill, decay=0.6) if push_skill is not None else None
        )
        self._fast_exec = (
            ActionChunkExecutor(fast_skill, decay=0.6) if fast_skill is not None else None
        )
        self.online = OnlineFrankaDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: FrankaState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            fast_skill=self.fast_skill,
            push_skill=self.push_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: FrankaState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: FrankaState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        scales_tup = self.online.b_scales if self.online is not None else state.b_scales
        if self._fast_exec is not None:
            st_eff = FrankaState(obs=state.obs, b_scales=scales_tup, decidable=state.decidable)
            u = np.asarray(
                self._fast_exec.act(franka_skill_features(st_eff, kind)), dtype=np.float64
            ).reshape(ACT_DIM)
        else:
            obs = state.obs
            scales = np.array([max(0.65, s) for s in scales_tup], dtype=np.float64)
            u_base = (
                np.asarray(
                    self._push_exec.act(franka_push_features(obs)), dtype=np.float64
                ).reshape(ACT_DIM)
                if self._push_exec is not None
                else np.zeros(ACT_DIM, dtype=np.float64)
            )
            qd = obs[7:14]
            if kind == "push":
                u = (1.06 * u_base) / scales
            elif kind == "approach":
                u = u_base / scales
            elif kind == "fine":
                u = (0.92 * u_base - 0.04 * qd) / scales
            else:  # hold
                u = (0.75 * u_base - 0.10 * qd) / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        obj_dist = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        if obj_dist < 0.065 and self.frame >= 2:
            self.event = "reached"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
