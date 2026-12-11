"""Fast plain-arithmetic 17-DOF 3D continuous-torque controller for MuJoCo
Humanoid-v5 (zero MuJoCo, zero deep-learning imports)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import ACT_DIM, DistilledHumanoidModel, HumanoidState, OnlineHumanoidDynamics

KINDS = ("stride", "balance", "recover", "brake")

CHOICES = (
    ("stride", 14),
    ("stride", 24),
    ("balance", 14),
    ("recover", 12),
    ("brake", 10),
)


def humanoid_skill_features(state: HumanoidState, kind: str) -> np.ndarray:
    """Compact 66-D pure-NumPy feature vector for Humanoid's unified 17-DOF
    compiled fast skill (45-D 3D kinematics + 17-D online RLS scales + 4-D gait)."""
    obs = state.obs
    return np.array(
        [
            (obs[0] - 1.35) * 3.0,
            *obs[1:5],
            *obs[5:22],
            *(obs[22:28] / 4.0),
            *(obs[28:45] / 6.0),
            *state.b_scales,
            1.0 if kind == "stride" else 0.0,
            1.0 if kind == "balance" else 0.0,
            1.0 if kind == "recover" else 0.0,
            1.0 if kind == "brake" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 14


class Controller:
    """17-DOF 3D continuous-torque controller returning ``np.ndarray([u0..u16], float32)``."""

    def __init__(
        self,
        model: DistilledHumanoidModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        stride_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.stride_skill = stride_skill
        self.online = OnlineHumanoidDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: HumanoidState) -> None:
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

    def start(self, choice: Choice, state: HumanoidState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: HumanoidState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        if self.fast_skill is not None:
            u = np.asarray(
                self.fast_skill.act(humanoid_skill_features(state, kind)), dtype=np.float64
            ).reshape(ACT_DIM)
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
            elif kind == "balance":
                u = (0.94 * u_base - 0.05 * obs[5:22] - 0.015 * obs[28:45]) / scales
            elif kind == "recover":
                u_pd = -0.25 * obs[5:22] - 0.04 * obs[28:45]
                u = (0.85 * u_base + 0.15 * u_pd) / scales
            else:  # brake
                u = (0.80 * u_base - 0.12 * obs[5:22] - 0.03 * obs[28:45]) / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        if (
            kind != "recover"
            and (float(state.obs[0]) < 1.12 or abs(float(state.obs[1])) < 0.78)
            and self.frame >= 4
        ):
            self.event = "unstable"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
