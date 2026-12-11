"""Plain-arithmetic 11-DOF Mobile Manipulator controller (zero MuJoCo, zero PyTorch).

Coordinates holonomic obstacle-avoiding base navigation with a 100%-offline
pure-NumPy 24-D 3D pick-lift-place arm skill (``pick_skill.json``,
``online_env_queries = 0``) executed in the mobile base's local coordinate frame.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import ActionChunkExecutor, CompiledSkillPolicy

from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    FRANKA_Q_CARRY,
    FRANKA_Q_READY,
    DistilledMobileManipModel,
    MobileManipState,
    mobile_arm_pick_features,
    world_to_base_local,
)

KINDS = (
    "drive_pickup",
    "pick_payload",
    "drive_dropoff",
    "place_payload",
    "hold_safe",
)

CHOICES = (
    ("drive_pickup", 24),
    ("pick_payload", 24),
    ("drive_dropoff", 24),
    ("place_payload", 24),
    ("hold_safe", 10),
)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 24


def _arm_pd(q: np.ndarray, qd: np.ndarray, q_tgt: np.ndarray, grip: float) -> np.ndarray:
    u_arm = np.clip(0.90 * (q_tgt - q) - 0.20 * qd, -0.75, 0.75)
    return np.append(u_arm, grip).astype(np.float32)


def _nav_base_around_pillar(
    base_xyyaw: np.ndarray,
    target_xy: np.ndarray,
    pillar: tuple,
    speed_gain: float,
) -> np.ndarray:
    """Smooth potential-field holonomic steering to ``target_xy`` avoiding floor pillar."""
    bx, by, byaw = float(base_xyyaw[0]), float(base_xyyaw[1]), float(base_xyyaw[2])
    dx = float(target_xy[0]) - bx
    dy = float(target_xy[1]) - by
    dist = float(np.hypot(dx, dy))
    if dist < 1e-4:
        return np.array([0.0, 0.0, float(np.clip(-1.2 * byaw, -0.5, 0.5))], dtype=np.float32)

    vx = np.clip(dx * 2.2, -1.0, 1.0)
    vy = np.clip(dy * 2.2, -1.0, 1.0)

    # Exact segment-to-circle pillar avoidance (never stalls after passing pillar!)
    if len(pillar) >= 4 and pillar[3] > 0.5:
        px, py, pr = float(pillar[0]), float(pillar[1]), float(pillar[2])
        safe_r = pr + 0.26
        seg_l2 = dx * dx + dy * dy
        t_proj = float(np.clip(((px - bx) * dx + (py - by) * dy) / max(seg_l2, 1e-6), 0.0, 1.0))
        cx = bx + t_proj * dx
        cy = by + t_proj * dy
        seg_d = float(np.hypot(cx - px, cy - py))
        od = float(np.hypot(bx - px, by - py))
        if seg_d < safe_r and 0.0 < t_proj < 1.0:
            side = 1.0 if (by >= py) else -1.0
            # Steer around a clean lateral waypoint beside the pillar
            wp_x = px + (0.18 if dx > 0 else -0.18)
            wp_y = py + side * (safe_r + 0.16)
            vx = np.clip((wp_x - bx) * 2.4, -1.0, 1.0)
            vy = np.clip((wp_y - by) * 2.4, -1.0, 1.0)
        elif od < pr + 0.22:
            vx += ((bx - px) / max(od, 1e-3)) * 0.65
            vy += ((by - py) / max(od, 1e-3)) * 0.65

    n = float(np.hypot(vx, vy))
    if n > 1.0:
        vx /= n
        vy /= n
    v_scale = float(np.clip(speed_gain, 0.65, 1.25))
    vyaw = float(np.clip(-1.5 * byaw, -0.6, 0.6))
    return np.array([vx * v_scale, vy * v_scale, vyaw], dtype=np.float32)


class Controller:
    """11-DOF Whole-Body Mobile Manipulator Controller (pure NumPy, zero PyTorch)."""

    def __init__(
        self,
        model: DistilledMobileManipModel,
        pick_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.pick_skill = pick_skill
        self._pick = ActionChunkExecutor(pick_skill, decay=0.6) if pick_skill is not None else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: MobileManipState) -> None:
        pass

    def another(self) -> "Controller":
        return Controller(self.model, pick_skill=self.pick_skill)

    def start(self, choice: Choice, state: MobileManipState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0
        if self._pick is not None:
            self._pick.reset()

    def _eval_arm(
        self,
        state: MobileManipState,
        tgt_world: np.ndarray,
        carry_only: bool,
        amp_mod: float,
        softness: float,
    ) -> np.ndarray:
        if self._pick is None:
            return _arm_pd(
                state.q, state.qd, FRANKA_Q_CARRY if carry_only else FRANKA_Q_READY, -1.0
            )
        bx, by, byaw = float(state.base[0]), float(state.base[1]), float(state.base[2])
        ee_loc = world_to_base_local(state.ee, bx, by, byaw)
        obj_loc = world_to_base_local(state.obj, bx, by, byaw)
        tgt_loc = world_to_base_local(tgt_world, bx, by, byaw)
        feat = mobile_arm_pick_features(
            state.q, state.qd, ee_loc, obj_loc, tgt_loc, state.gripper, carry_only=carry_only
        )
        u_raw = np.asarray(self._pick.act(feat), dtype=np.float64).reshape(8)
        u_arm = np.clip(amp_mod * u_raw[:ARM_DIM] - 0.05 * softness * state.qd, -1.0, 1.0)
        d_eo_xy = float(np.linalg.norm(ee_loc[:2] - obj_loc[:2]))
        d_og_xy = float(np.linalg.norm(obj_loc[:2] - tgt_loc[:2]))
        anc_d = float(np.linalg.norm(ee_loc - np.array([0.0, 0.0, 0.052]) - obj_loc))
        is_holding = state.gripper < 0.039 and anc_d < 0.068
        if is_holding:
            if carry_only:
                u_grip = 1.0
            else:
                u_grip = -1.0 if (d_og_xy < 0.062 and float(obj_loc[2]) < 0.195) else 1.0
        else:
            u_grip = 1.0 if (d_eo_xy < 0.048 and float(ee_loc[2]) < 0.115) else -1.0
        return np.append(u_arm, u_grip).astype(np.float32)

    def press(self, state: MobileManipState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            out = np.zeros(ACT_DIM, dtype=np.float32)
            out[10] = 1.0 if state.grasped else -1.0
            return out

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        speed_g, softness = float(state.style[0]), float(state.style[1])
        amp_mod = float(np.clip(0.98 + 0.14 * (speed_g - 1.0) - 0.14 * softness, 0.72, 1.15))

        pickup_dock = np.array([float(state.obj[0]) - 0.44, float(state.obj[1])], dtype=np.float64)
        dropoff_dock = np.array(
            [float(state.goal[0]) - 0.48, float(state.goal[1])], dtype=np.float64
        )
        d_pick_dock = float(np.linalg.norm(state.base[:2] - pickup_dock))
        d_drop_dock = float(np.linalg.norm(state.base[:2] - dropoff_dock))

        if kind == "drive_pickup":
            if self.frame == 1 and state.grasped:
                self.event = "infeasible"
                return np.concatenate(
                    [np.zeros(3, dtype=np.float32), _arm_pd(state.q, state.qd, FRANKA_Q_CARRY, 1.0)]
                )
            u_base = _nav_base_around_pillar(state.base, pickup_dock, state.pillar, speed_g)
            u_arm8 = _arm_pd(state.q, state.qd, FRANKA_Q_READY, -1.0)
            if d_pick_dock < 0.065:
                self.event = "reached"
        elif kind == "pick_payload":
            if self.frame == 1 and (d_pick_dock > 0.22 or state.grasped):
                self.event = "infeasible"
                return np.concatenate(
                    [
                        np.zeros(3, dtype=np.float32),
                        _arm_pd(
                            state.q,
                            state.qd,
                            FRANKA_Q_CARRY if state.grasped else FRANKA_Q_READY,
                            1.0 if state.grasped else -1.0,
                        ),
                    ]
                )
            u_base = np.array(
                [
                    float(np.clip(-1.5 * state.base_vel[0], -0.4, 0.4)),
                    float(np.clip(-1.5 * state.base_vel[1], -0.4, 0.4)),
                    float(np.clip(-1.2 * state.base[2], -0.4, 0.4)),
                ],
                dtype=np.float32,
            )
            u_arm8 = self._eval_arm(state, state.obj, True, amp_mod, softness)
            if state.grasped and float(state.obj[2]) >= 0.135:
                self.event = "reached"
        elif kind == "drive_dropoff":
            if self.frame == 1 and not state.grasped:
                self.event = "infeasible"
                return np.concatenate(
                    [
                        np.zeros(3, dtype=np.float32),
                        _arm_pd(state.q, state.qd, FRANKA_Q_READY, -1.0),
                    ]
                )
            u_base = _nav_base_around_pillar(state.base, dropoff_dock, state.pillar, speed_g)
            u_arm8 = self._eval_arm(state, state.goal, True, amp_mod, softness)
            if d_drop_dock < 0.070:
                self.event = "reached"
        elif kind == "place_payload":
            if self.frame == 1 and (not state.grasped or d_drop_dock > 0.18):
                self.event = "infeasible"
                return np.concatenate(
                    [
                        np.zeros(3, dtype=np.float32),
                        _arm_pd(
                            state.q,
                            state.qd,
                            FRANKA_Q_CARRY if state.grasped else FRANKA_Q_READY,
                            1.0 if state.grasped else -1.0,
                        ),
                    ]
                )
            u_base = np.array(
                [
                    float(
                        np.clip(
                            1.6 * (dropoff_dock[0] - state.base[0]) - 0.8 * state.base_vel[0],
                            -0.28,
                            0.28,
                        )
                    ),
                    float(
                        np.clip(
                            1.6 * (dropoff_dock[1] - state.base[1]) - 0.8 * state.base_vel[1],
                            -0.28,
                            0.28,
                        )
                    ),
                    float(np.clip(-1.2 * state.base[2], -0.4, 0.4)),
                ],
                dtype=np.float32,
            )
            u_arm8 = self._eval_arm(state, state.goal, False, amp_mod, softness)
            d_g = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
            if d_g < 0.075 and float(state.obj[2]) < 0.068 and state.gripper > 0.042:
                self.event = "reached"
        else:  # hold_safe
            u_base = np.clip(-1.2 * state.base_vel, -0.5, 0.5).astype(np.float32)
            u_arm8 = np.append(
                np.clip(-0.22 * state.qd, -0.5, 0.5), 1.0 if state.grasped else -1.0
            ).astype(np.float32)

        if self.event is None and self.frame >= hold:
            self.event = "done"
        return np.concatenate([u_base, u_arm8]).astype(np.float32)
