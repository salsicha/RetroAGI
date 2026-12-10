"""Fast plain-arithmetic 6-DOF continuous-torque controller for MuJoCo
Walker2d-v5 (zero MuJoCo, zero deep-learning imports).

Composes the SAC-MBPO distilled pure-NumPy 6-DOF ``stride_skill``
(``artifacts/walker2d/stride_skill.json``) with passive 6-channel RLS online
torque-gain adaptation across 4 gait macro-skills (``stride``, ``cruise``,
``recover``, ``brake``), OR executes all 4 macro-skills + 6-D RLS adaptation
through a single unified pure-NumPy ``CompiledSkillPolicy``
(``--use controller=distilled``)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import ACT_DIM, DistilledWalkerModel, OnlineWalkerDynamics, WalkerState

KINDS = ("stride", "cruise", "recover", "brake")

CHOICES = (
    ("stride", 16),
    ("stride", 32),
    ("cruise", 16),
    ("recover", 14),
    ("brake", 12),
)


def walker_skill_features(state: WalkerState, kind: str) -> np.ndarray:
    """Compact 27-D pure-NumPy observation vector for Walker2d's unified 6-DOF
    compiled fast skill (17-D obs + 6-D online RLS scales + 4-D gait one-hot)."""
    obs = state.obs
    return np.array(
        [
            (obs[0] - 1.25) * 3.0,
            obs[1] * 3.0,
            obs[2],
            obs[3],
            obs[4],
            obs[5],
            obs[6],
            obs[7],
            obs[8] / 4.0,
            obs[9] / 3.0,
            obs[10] / 4.0,
            obs[11] / 5.0,
            obs[12] / 5.0,
            obs[13] / 5.0,
            obs[14] / 5.0,
            obs[15] / 5.0,
            obs[16] / 5.0,
            *state.b_scales,
            1.0 if kind == "stride" else 0.0,
            1.0 if kind == "cruise" else 0.0,
            1.0 if kind == "recover" else 0.0,
            1.0 if kind == "brake" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 16


class Controller:
    """6-DOF continuous-torque controller returning ``np.ndarray([u0..u5], float32)``."""

    def __init__(
        self,
        model: DistilledWalkerModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        stride_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.stride_skill = stride_skill
        self.online = OnlineWalkerDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: WalkerState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            fast_skill=self.fast_skill,
            stride_skill=self.stride_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: WalkerState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: WalkerState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        if self.fast_skill is not None:
            u = np.asarray(self.fast_skill.act(walker_skill_features(state, kind)), dtype=np.float64).reshape(ACT_DIM)
        else:
            obs = state.obs
            scales = np.array([max(0.65, s) for s in state.b_scales], dtype=np.float64)
            u_base = (
                np.asarray(self.stride_skill.act(obs), dtype=np.float64).reshape(ACT_DIM)
                if self.stride_skill is not None
                else np.zeros(ACT_DIM, dtype=np.float64)
            )
            if kind == "stride":
                u = u_base / scales
            elif kind == "cruise":
                u = (0.82 * u_base - 0.12 * obs[2:8] - 0.04 * obs[11:17]) / scales
            elif kind == "recover":
                # Blend upright pitch/joint stabilization with stride skill.
                u_pd = -1.2 * obs[2:8] - 0.18 * obs[11:17]
                u_pd[0] += 1.4 * obs[1]
                u_pd[3] += 1.4 * obs[1]
                u = (0.55 * u_base + 0.45 * u_pd) / scales
            else:  # brake
                u = (0.35 * u_base - 0.8 * obs[2:8] - 0.20 * obs[11:17]) / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        if kind != "recover" and (abs(float(state.obs[1])) > 0.55 or float(state.obs[0]) < 0.98) and self.frame >= 4:
            self.event = "unstable"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
