"""Fast plain-arithmetic 6-DOF continuous-torque controller for MuJoCo
HalfCheetah-v5 (zero MuJoCo, zero deep-learning imports).

Executes 6-DOF gait macro-skills (``sprint``, ``cruise``, ``recover``,
``brake``) using the MBPO-distilled pure-NumPy 6-DOF ``sprint_skill`` paired
with passive 6-channel RLS online torque adaptation, or via a single unified
6-DOF ``CompiledSkillPolicy`` (``--use controller=distilled``)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import ACT_DIM, CheetahState, DistilledCheetahModel, OnlineCheetahDynamics

KINDS = ("sprint", "cruise", "recover", "brake")

CHOICES = (
    ("sprint", 16),
    ("sprint", 32),
    ("cruise", 16),
    ("recover", 14),
    ("brake", 10),
)


def cheetah_skill_features(state: CheetahState, kind: str) -> np.ndarray:
    """Compact 27-D pure-NumPy feature vector for HalfCheetah's unified 6-DOF
    compiled fast skill (17-D obs + 6-D online RLS scales + 4-D gait one-hot)."""
    o = state.obs
    return np.concatenate(
        [
            o[:8].astype(np.float32),
            (o[8:] / 5.0).astype(np.float32),
            np.asarray(state.b_scales, dtype=np.float32),
            np.array([1.0 if kind == k else 0.0 for k in KINDS], dtype=np.float32),
        ]
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 16


class Controller:
    """6-DOF continuous-torque controller returning ``np.ndarray(6, float32)``."""

    def __init__(
        self,
        model: DistilledCheetahModel,
        online_id: bool = True,
        sprint_skill: Optional[CompiledSkillPolicy] = None,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.sprint_skill = sprint_skill
        self.fast_skill = fast_skill
        self.online = OnlineCheetahDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: CheetahState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            sprint_skill=self.sprint_skill,
            fast_skill=self.fast_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: CheetahState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: CheetahState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        if self.fast_skill is not None:
            u = np.asarray(self.fast_skill.act(cheetah_skill_features(state, kind)), dtype=np.float64).reshape(ACT_DIM)
        else:
            o = state.obs
            scales = np.array([max(0.65, s) for s in state.b_scales], dtype=np.float64)
            if kind == "sprint" and self.sprint_skill is not None:
                u_nom = np.asarray(self.sprint_skill.act(o), dtype=np.float64).reshape(ACT_DIM)
                u = u_nom / scales
            elif kind == "cruise" and self.sprint_skill is not None:
                u_nom = 0.72 * np.asarray(self.sprint_skill.act(o), dtype=np.float64).reshape(ACT_DIM)
                u = u_nom / scales
            elif kind == "recover":
                # Upright joint-centering PD controller (brings torso pitch & joints back to neutral).
                q_err = o[2:8]
                dq = o[11:17]
                u_nom = -1.6 * q_err - 0.25 * dq
                u_nom[0] += 0.8 * o[1]
                u_nom[3] -= 0.8 * o[1]
                u = u_nom / scales
            else:
                # Brake / damp forward velocity smoothly.
                u_nom = -0.30 * o[11:17] - 0.8 * o[2:8]
                u = u_nom / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        if kind != "recover" and abs(float(state.obs[1])) > 0.85 and self.frame >= 3:
            self.event = "unstable"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
