"""Fast plain-arithmetic 3-DOF continuous-torque controller for MuJoCo
Hopper-v5 (zero MuJoCo, zero deep-learning imports).

Executes gait macro-skills (``recover``, ``stride``, ``fast``, ``hop``,
``brake``) either via the distilled stance-LQR feedback matrix ``K`` paired
with passive 3-channel RLS online ID, or via a compiled pure-NumPy 3-DOF
``CompiledSkillPolicy`` (``--use controller=distilled``)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import ACT_DIM, DistilledHopperModel, HopperState, OnlineHopperDynamics

# Macro-gait target references: (ref_z, ref_pitch, ref_vx, ref_vz)
GAIT_REFS = {
    "recover": (1.23, 0.00, 0.00, 0.00),
    "stride": (1.24, 0.035, 1.10, 0.00),
    "fast": (1.25, 0.065, 2.00, 0.00),
    "hop": (1.29, 0.045, 1.50, 0.60),
    "brake": (1.23, -0.035, -0.30, 0.00),
}

KINDS = tuple(GAIT_REFS.keys())

CHOICES = (
    ("recover", 16),
    ("recover", 32),
    ("stride", 16),
    ("stride", 32),
    ("fast", 14),
    ("hop", 14),
    ("brake", 12),
)


def _ref_vec(kind: str) -> np.ndarray:
    rz, rp, rvx, rvz = GAIT_REFS[kind]
    ref = np.zeros(11, dtype=np.float64)
    ref[0], ref[1], ref[5], ref[6] = rz, rp, rvx, rvz
    return ref


def hopper_skill_features(state: HopperState, kind: str) -> np.ndarray:
    """Compact 19-D pure-NumPy observation vector for Hopper's compiled 3-DOF
    fast skill (11-D state + 3-D online RLS torque scales + 5-D gait one-hot)."""
    obs = state.obs
    return np.array(
        [
            (obs[0] - 1.22) * 3.0,
            obs[1] * 5.0,
            obs[2],
            obs[3],
            obs[4],
            obs[5] / 3.0,
            obs[6] / 3.0,
            obs[7] / 3.0,
            obs[8] / 5.0,
            obs[9] / 5.0,
            obs[10] / 5.0,
            state.b_scales[0],
            state.b_scales[1],
            state.b_scales[2],
            1.0 if kind == "recover" else 0.0,
            1.0 if kind == "stride" else 0.0,
            1.0 if kind == "fast" else 0.0,
            1.0 if kind == "hop" else 0.0,
            1.0 if kind == "brake" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 16


class Controller:
    """3-DOF continuous-torque controller returning ``np.ndarray([u0, u1, u2], float32)``."""

    def __init__(
        self,
        model: DistilledHopperModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        leap_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.leap_skill = leap_skill
        self.online = OnlineHopperDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: HopperState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            fast_skill=self.fast_skill,
            leap_skill=self.leap_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: HopperState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: HopperState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        if self.fast_skill is not None:
            u = np.asarray(self.fast_skill.act(hopper_skill_features(state, kind)), dtype=np.float64).reshape(ACT_DIM)
        elif kind == "hop" and self.leap_skill is not None:
            # SAC-MBPO ballistic flight-hopping skill, adapted by passive 3-ch RLS scales.
            u_nom = np.asarray(self.leap_skill.act(state.obs), dtype=np.float64).reshape(ACT_DIM)
            scales = np.array([max(0.65, s) for s in state.b_scales], dtype=np.float64)
            u = u_nom / scales
        else:
            ref = _ref_vec(kind)
            u_nom = -(self.model._K @ (state.obs - ref))
            # Scale each joint torque inversely with online-identified joint gain (adapts to heavier mass!).
            scales = np.array([max(0.5, s) for s in state.b_scales], dtype=np.float64)
            u = u_nom / scales

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        # Interrupt early to let the high-level chooser react if pitch approaches danger!
        p_lim = 0.16 if kind == "hop" else 0.12
        if kind != "recover" and (abs(float(state.obs[1])) > p_lim or float(state.obs[0]) < 1.02) and self.frame >= 4:
            self.event = "unstable"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u)
        return u
