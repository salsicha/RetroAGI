"""Fast plain-arithmetic 12-DOF Unitree Go2 quadruped controller (zero MuJoCo,
zero deep-learning imports)."""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import ActionChunkExecutor, CompiledSkillPolicy

from .distilled_world import (
    ACT_DIM,
    DistilledGo2Model,
    Go2State,
    OnlineGo2Dynamics,
)

KINDS = (
    "trot",
    "sprint",
    "high_step",
    "sidestep_left",
    "sidestep_right",
    "brace",
    "recover",
)

CHOICES = (
    ("trot", 12),
    ("sprint", 14),
    ("high_step", 14),
    ("sidestep_left", 14),
    ("sidestep_right", 14),
    ("brace", 12),
    ("recover", 10),
)


def go2_skill_features(state: Go2State, kind: str) -> np.ndarray:
    """Compact 56-D pure-NumPy feature vector for Unitree Go2's unified 12-DOF
    compiled fast skill (37-D IMU+joints+phase + 12-D RLS + 7-D gait mode)."""
    obs = state.obs
    return np.concatenate(
        [
            obs.astype(np.float32),
            np.asarray(state.b_scales, dtype=np.float32),
            np.array([1.0 if kind == k else 0.0 for k in KINDS], dtype=np.float32),
        ]
    ).astype(np.float32)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 12


class Controller:
    """12-DOF Unitree Go2 controller returning ``np.ndarray([u0..u11], float32)``."""

    def __init__(
        self,
        model: DistilledGo2Model,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        trot_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.trot_skill = trot_skill
        self._trot_exec = (
            ActionChunkExecutor(trot_skill, decay=0.6) if trot_skill is not None else None
        )
        self._fast_exec = (
            ActionChunkExecutor(fast_skill, decay=0.6) if fast_skill is not None else None
        )
        self.online = OnlineGo2Dynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: Go2State) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            fast_skill=self.fast_skill,
            trot_skill=self.trot_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: Go2State) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: Go2State) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        scales_tup = self.online.b_scales if self.online is not None else state.b_scales
        if self._fast_exec is not None:
            st_eff = Go2State(obs=state.obs, b_scales=scales_tup, decidable=state.decidable)
            u = np.asarray(
                self._fast_exec.act(go2_skill_features(st_eff, kind)), dtype=np.float64
            ).reshape(ACT_DIM)
        else:
            obs = state.obs
            scales = np.array([max(0.75, s) for s in scales_tup], dtype=np.float64)
            u_base = (
                np.asarray(self._trot_exec.act(obs), dtype=np.float64).reshape(ACT_DIM)
                if self._trot_exec is not None
                else np.zeros(ACT_DIM, dtype=np.float64)
            )
            # Extract roll/pitch from IMU quaternion for gentle stabilization modulation
            qw, qx, qy, qz = float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
            roll = 2.0 * (qw * qx + qy * qz)
            pitch = 2.0 * (qw * qy - qz * qx)
            stab = np.zeros(ACT_DIM, dtype=np.float64)
            for li in range(4):
                stab[li * 3 + 0] = -0.35 * roll
                stab[li * 3 + 1] = -0.25 * pitch

            phi = math.atan2(float(obs[35]), float(obs[36]))
            if kind == "trot":
                u = (0.96 * u_base + 0.22 * stab) / scales
            elif kind == "sprint":
                u = (1.06 * u_base + 0.18 * stab) / scales
            elif kind == "high_step":
                # Swing calf lift + stance extension to clear 2.4-3.2 cm curbs cleanly
                u = 0.88 * u_base + 0.35 * stab
                for li, ph in enumerate((phi, phi + math.pi, phi + math.pi, phi)):
                    s_ph, c_ph = math.sin(ph), math.cos(ph)
                    if s_ph > 0.0:
                        u[li * 3 + 1] += 0.12 * c_ph
                        u[li * 3 + 2] -= 0.12 * s_ph
                    else:
                        u[li * 3 + 2] += 0.15 * (-s_ph)
                u = u / scales
            elif kind in ("sidestep_left", "sidestep_right"):
                # Coordinated hip abduction/adduction gait to sidestep tall crates
                sgn = 1.0 if kind == "sidestep_left" else -1.0
                u = 0.94 * u_base + 0.28 * stab
                for li, ph in enumerate((phi, phi + math.pi, phi + math.pi, phi)):
                    s_ph = math.sin(ph)
                    u[li * 3 + 0] += sgn * (0.42 if s_ph > 0.0 else -0.20)
                u = u / scales
            elif kind == "brace":
                u = (0.85 * u_base + 0.35 * stab) / scales
            else:  # recover
                u = (0.75 * u_base + 0.65 * stab) / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        if (
            kind != "recover"
            and (state.z < 0.21 or abs(float(state.quat[0])) < 0.82)
            and self.frame >= 4
        ):
            self.event = "unstable"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
