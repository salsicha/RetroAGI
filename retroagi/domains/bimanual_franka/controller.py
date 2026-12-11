"""Plain-arithmetic 16-DOF Bimanual Dual-Franka controller (zero MuJoCo,
zero deep-learning imports: docs/requirements.md §5).

Symmetrically reuses a single 100%-offline pure-NumPy 24-D 3D pick-lift-place
skill (``pick_skill.json``, ``online_env_queries = 0``) in Arm A's base frame
and Arm B's 180-deg rotated local frame while actively retracting the non-active
arm to its ready pose to guarantee collision-free cooperative handovers.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import ActionChunkExecutor, CompiledSkillPolicy

from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    FRANKA_Q_READY,
    BimanualState,
    DistilledBimanualModel,
    bimanual_arm_pick_features,
    world_to_arm_b_local,
)

KINDS = (
    "arm_a_handover",
    "arm_b_deliver",
    "retract_both",
    "hold_safe",
)

CHOICES = (
    ("arm_a_handover", 24),
    ("arm_b_deliver", 24),
    ("retract_both", 12),
    ("hold_safe", 10),
)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 24


def _retract_arm_pd(q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Smooth joint-space PD retraction to ready pose with open parallel fingers."""
    u_arm = np.clip(0.85 * (FRANKA_Q_READY - q) - 0.18 * qd, -0.75, 0.75)
    return np.append(u_arm, -1.0).astype(np.float32)


def _eval_arm_pick(
    exec_obj,
    q: np.ndarray,
    qd: np.ndarray,
    ee_local: np.ndarray,
    obj_local: np.ndarray,
    tgt_local: np.ndarray,
    gripper: float,
    amp_mod: float,
    softness: float,
) -> np.ndarray:
    if exec_obj is None:
        return _retract_arm_pd(q, qd)
    feat = bimanual_arm_pick_features(q, qd, ee_local, obj_local, tgt_local, gripper)
    u_raw = np.asarray(exec_obj.act(feat), dtype=np.float64).reshape(8)
    u_arm = np.clip(amp_mod * u_raw[:ARM_DIM] - 0.05 * softness * qd, -1.0, 1.0)
    d_eo_xy = float(np.linalg.norm(ee_local[:2] - obj_local[:2]))
    d_og_xy = float(np.linalg.norm(obj_local[:2] - tgt_local[:2]))
    anchor_d = float(np.linalg.norm(ee_local - np.array([0.0, 0.0, 0.052]) - obj_local))
    is_holding = gripper < 0.039 and anchor_d < 0.065
    if is_holding:
        u_grip = -1.0 if (d_og_xy < 0.072 and float(obj_local[2]) < 0.076) else 1.0
    else:
        u_grip = 1.0 if (d_eo_xy < 0.048 and float(ee_local[2]) < 0.115) else -1.0
    return np.append(u_arm, u_grip).astype(np.float32)


class Controller:
    """16-DOF dual-Franka cooperative controller (pure NumPy, zero PyTorch)."""

    def __init__(
        self,
        model: DistilledBimanualModel,
        pick_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.pick_skill = pick_skill
        self._pick_a = (
            ActionChunkExecutor(pick_skill, decay=0.6) if pick_skill is not None else None
        )
        self._pick_b = (
            ActionChunkExecutor(pick_skill, decay=0.6) if pick_skill is not None else None
        )
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: BimanualState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.model, pick_skill=self.pick_skill)

    def start(self, choice: Choice, state: BimanualState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0
        if self._pick_a is not None:
            self._pick_a.reset()
        if self._pick_b is not None:
            self._pick_b.reset()

    def press(self, state: BimanualState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            out = np.zeros(ACT_DIM, dtype=np.float32)
            out[7] = -1.0
            out[15] = -1.0
            return out

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        speed_g, softness = float(state.style[0]), float(state.style[1])
        amp_mod = float(np.clip(0.98 + 0.14 * (speed_g - 1.0) - 0.14 * softness, 0.70, 1.15))

        if kind == "arm_a_handover":
            # Arm A lifts puck over barrier -> center handover pad; Arm B retracts clear!
            if float(state.obj[0]) > 0.68:
                self.event = "infeasible"
                return np.concatenate(
                    [_retract_arm_pd(state.q_a, state.qd_a), _retract_arm_pd(state.q_b, state.qd_b)]
                )
            ua = _eval_arm_pick(
                self._pick_a,
                state.q_a,
                state.qd_a,
                state.ee_a,
                state.obj,
                state.handover,
                state.gripper_a,
                amp_mod,
                softness,
            )
            ub = _retract_arm_pd(state.q_b, state.qd_b)
            d_ho = float(np.linalg.norm(state.obj[:2] - state.handover[:2]))
            if d_ho < 0.068 and float(state.obj[2]) < 0.065 and state.gripper_a > 0.042:
                self.event = "reached"
        elif kind == "arm_b_deliver":
            # Arm B picks from handover pad -> far green pad; Arm A retracts clear first!
            if float(state.obj[0]) < 0.55:
                self.event = "infeasible"
                return np.concatenate(
                    [_retract_arm_pd(state.q_a, state.qd_a), _retract_arm_pd(state.q_b, state.qd_b)]
                )
            ua = _retract_arm_pd(state.q_a, state.qd_a)
            # Wait briefly if Arm A is still close to the center handover pad to avoid collision
            if float(state.ee_a[0]) > 0.54:
                ub = _retract_arm_pd(state.q_b, state.qd_b)
            else:
                ub = _eval_arm_pick(
                    self._pick_b,
                    state.q_b,
                    state.qd_b,
                    world_to_arm_b_local(state.ee_b),
                    world_to_arm_b_local(state.obj),
                    world_to_arm_b_local(state.goal),
                    state.gripper_b,
                    amp_mod,
                    softness,
                )
            d_g = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
            if d_g < 0.068 and float(state.obj[2]) < 0.065 and state.gripper_b > 0.042:
                self.event = "reached"
        elif kind == "retract_both":
            ua = _retract_arm_pd(state.q_a, state.qd_a)
            ub = _retract_arm_pd(state.q_b, state.qd_b)
        else:  # hold_safe
            ua = np.append(np.clip(-0.22 * state.qd_a, -0.5, 0.5), -1.0).astype(np.float32)
            ub = np.append(np.clip(-0.22 * state.qd_b, -0.5, 0.5), -1.0).astype(np.float32)

        if self.event is None and self.frame >= hold:
            self.event = "done"
        return np.concatenate([ua, ub]).astype(np.float32)
