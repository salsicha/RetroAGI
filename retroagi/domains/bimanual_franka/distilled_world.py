"""Pure-NumPy distilled Block Bimanual Franka world (zero MuJoCo, zero deep-learning
imports: docs/requirements.md §5).

Models two opposing 7-DOF Franka Emika Panda arms + 2-finger parallel grippers
(16-DOF total) sharing a central handover pad across a 1.24 m workbench:
  - Arm A mounted at (0.00, 0.00, 0.00), facing +X (reaches x in [0.35, 0.70]).
  - Arm B mounted at (1.24, 0.00, 0.00), rotated 180 deg around Z (reaches x in [0.54, 0.89]).
  - Solid 8.4 cm red barrier sits on Arm A's side (x ~ 0.52), requiring 3D lift-over
    onto the shared center handover pad (x ~ 0.62), where Arm B picks and places
    the puck onto the far green pad (x ~ 0.81, unreachable by Arm A alone!).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

OBS_DIM = 43  # q_a(7), qd_a(7), ee_a(3), q_b(7), qd_b(7), ee_b(3), obj(3), handover(3), goal(3)
ARM_DIM = 7
SINGLE_ACT_DIM = 8  # 7 arm torques + 1 gripper
ACT_DIM = 16  # [u_a(8), u_b(8)]
DT = 0.02  # 50 Hz
ARM_B_BASE_X = 1.24

FRANKA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FRANKA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
FRANKA_Q_READY = np.array([0.0, -0.45, 0.0, -2.35, 0.0, 1.90, 0.785], dtype=np.float64)


@dataclass(frozen=True)
class BimanualState:
    """Platonic state for 16-DOF dual-Franka cooperative handover."""

    obs: np.ndarray
    obstacle: Tuple[float, ...] = (0.52, 0.0, 0.048, 1.0)
    gripper_a: float = 0.054
    gripper_b: float = 0.054
    instruction: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * INSTR_WIDTH)
    style: Tuple[float, float, float] = DEFAULT_STYLE
    decidable: bool = True

    @property
    def q_a(self) -> np.ndarray:
        return self.obs[0:7]

    @property
    def qd_a(self) -> np.ndarray:
        return self.obs[7:14]

    @property
    def ee_a(self) -> np.ndarray:
        return self.obs[14:17]

    @property
    def q_b(self) -> np.ndarray:
        return self.obs[17:24]

    @property
    def qd_b(self) -> np.ndarray:
        return self.obs[24:31]

    @property
    def ee_b(self) -> np.ndarray:
        return self.obs[31:34]

    @property
    def obj(self) -> np.ndarray:
        return self.obs[34:37]

    @property
    def handover(self) -> np.ndarray:
        return self.obs[37:40]

    @property
    def goal(self) -> np.ndarray:
        return self.obs[40:43]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BimanualState):
            return False
        return bool(
            np.allclose(self.obs, other.obs, atol=1e-6)
            and np.allclose(self.obstacle, other.obstacle, atol=1e-4)
            and np.allclose(self.instruction, other.instruction, atol=1e-4)
        )


def world_to_arm_b_local(p3: np.ndarray) -> np.ndarray:
    """Transform a 3D world point into Arm B's 180-deg rotated local base frame."""
    p = np.asarray(p3, dtype=np.float64)
    return np.array([ARM_B_BASE_X - p[0], -p[1], p[2]], dtype=np.float64)


def bimanual_arm_pick_features(
    q: np.ndarray,
    qd: np.ndarray,
    ee_local: np.ndarray,
    obj_local: np.ndarray,
    tgt_local: np.ndarray,
    gripper: float = 0.054,
) -> np.ndarray:
    """24-D workspace-invariant local-frame 3D pick-lift-place feature vector
    matching Franka's single-arm ``franka_pick_features`` layout so one 100%-offline
    pure-NumPy skill controls both Arm A (world frame) and Arm B (180-deg local frame)."""
    q_f = np.asarray(q, dtype=np.float32).reshape(7)
    qd_f = np.asarray(qd, dtype=np.float32).reshape(7)
    ee = np.asarray(ee_local, dtype=np.float32).reshape(3)
    obj = np.asarray(obj_local, dtype=np.float32).reshape(3)
    goal = np.asarray(tgt_local, dtype=np.float32).reshape(3)

    d_ee_obj_xy = float(np.linalg.norm(ee[:2] - obj[:2]))
    d_obj_goal_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
    grasp_anchor = np.array([ee[0], ee[1], ee[2] - 0.052], dtype=np.float32)
    grasped = (
        1.0 if (gripper < 0.039 and float(np.linalg.norm(grasp_anchor - obj)) < 0.064) else 0.0
    )
    if grasped < 0.5:
        tgt_z = 0.155 if d_ee_obj_xy > 0.042 else 0.092
        tgt = np.array([obj[0], obj[1], tgt_z], dtype=np.float32)
    elif d_obj_goal_xy > 0.072:
        tgt = np.array(
            [obj[0], obj[1], 0.188] if obj[2] < 0.105 else [goal[0], goal[1], 0.188],
            dtype=np.float32,
        )
    elif obj[2] > 0.076:
        tgt = np.array([goal[0], goal[1], 0.068], dtype=np.float32)
    else:
        tgt = np.array([goal[0], goal[1], 0.145], dtype=np.float32)

    err = tgt - ee
    en = float(np.linalg.norm(err))
    if en > 0.16:
        err = err * (0.16 / en)
    d_phase = err * 5.0
    meta = np.array(
        [float(obj[2]) * 10.0, float(ee[2]) * 10.0, float(gripper) * 20.0, grasped],
        dtype=np.float32,
    )
    return np.concatenate([q_f, qd_f, ee, d_phase, meta]).astype(np.float32)


@dataclass
class DistilledBimanualModel:
    """Compact pure-NumPy calibrated kinematics/dynamics parameters for BlockBimanualWorld."""

    ee_gain: float = 0.24
    ee_damp: float = 0.80
    lift_z: float = 0.185
    dt: float = DT
    u_max: float = 1.0
    meta: Dict = field(default_factory=dict)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ee_gain": float(self.ee_gain),
            "ee_damp": float(self.ee_damp),
            "lift_z": float(self.lift_z),
            "dt": float(self.dt),
            "u_max": float(self.u_max),
            "meta": self.meta,
        }
        p.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path) -> "DistilledBimanualModel":
        raw = json.loads(Path(path).read_text())
        return cls(
            ee_gain=float(raw.get("ee_gain", 0.24)),
            ee_damp=float(raw.get("ee_damp", 0.80)),
            lift_z=float(raw.get("lift_z", 0.185)),
            dt=float(raw.get("dt", DT)),
            u_max=float(raw.get("u_max", 1.0)),
            meta=dict(raw.get("meta", {})),
        )


class BlockBimanualWorld:
    """Ultra-fast pure-NumPy distilled Block Bimanual Franka world (>30,000 fps)
    capturing Arm A / Arm B reachability envelopes, barrier lift-over clearance,
    inter-arm collision exclusion at the handover zone, and exact snapshot/restore."""

    def __init__(
        self,
        model: DistilledBimanualModel,
        seed: int = 0,
        kind: str = "handover",
        noisy: bool = False,
        max_steps: int = 200,
    ):
        self.model = model
        self.seed = int(seed)
        self.kind = kind
        self.noisy = bool(noisy)
        self.max_steps = int(max_steps)
        self.budget = int(max_steps)
        self.points = 0.0
        self.settled = True
        self._rng = np.random.default_rng(self.seed)
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.obstacle: Tuple[float, ...] = (0.52, 0.0, 0.048, 1.0)
        self.gripper_a = 0.054
        self.gripper_b = 0.054
        self._grasped_by: int = 0  # 0=none, 1=Arm A, 2=Arm B
        self.instruction_text = ""
        self.instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
        self.style: Tuple[float, float, float] = DEFAULT_STYLE
        self.steps = 0
        self.score = 0.0
        self.points = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.obs[0:7] = FRANKA_Q_READY.copy()
        self.obs[14:17] = [0.19, 0.0, 0.57]  # Exact franka_fk(FRANKA_Q_READY)
        self.obs[17:24] = FRANKA_Q_READY.copy()
        self.obs[31:34] = [1.05, 0.0, 0.58]  # Exact Arm B ready pose (1.24 - 0.19)

        hx = 0.62 + float(self._rng.uniform(-0.015, 0.015))
        hy = float(self._rng.uniform(-0.03, 0.03))
        gx = float(self._rng.uniform(0.79, 0.83))
        gy = float(self._rng.uniform(-0.04, 0.04))
        if self.kind == "arm_b_stage":
            # Start with puck already placed on the center handover pad
            ox, oy = hx + float(self._rng.uniform(-0.02, 0.02)), hy + float(
                self._rng.uniform(-0.02, 0.02)
            )
        else:
            ox = float(self._rng.uniform(0.40, 0.44))
            oy = float(self._rng.uniform(-0.04, 0.04))
        self.obs[34:37] = [ox, oy, 0.032]
        self.obs[37:40] = [hx, hy, 0.032]
        self.obs[40:43] = [gx, gy, 0.032]
        self.obstacle = (0.52, 0.5 * (oy + hy), 0.048, 1.0)
        self.gripper_a = 0.054
        self.gripper_b = 0.054
        self._grasped_by = 0
        self.steps = 0
        self.score = 0.0
        self.points = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False

    @property
    def passed(self) -> bool:
        return bool(self.finished)

    @property
    def furthest(self) -> float:
        return float(self.progress)

    @property
    def length(self) -> float:
        return 42.0

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        ua_arm, ua_grip = u[0:7], float(u[7])
        ub_arm, ub_grip = u[8:15], float(u[15])

        # Fast kinematic proxy for Stage 2 cooperative macro planning:
        # map joint drive -> Cartesian EE motion toward active phase target
        ee_a = self.obs[14:17]
        ee_b = self.obs[31:34]
        obj = self.obs[34:37]
        handover = self.obs[37:40]
        goal = self.obs[40:43]

        # Arm A responds when active (norm(ua_arm) > 0.08), else retracts smoothly home
        a_active = float(np.linalg.norm(ua_arm)) > 0.08
        b_active = float(np.linalg.norm(ub_arm)) > 0.08

        self.gripper_a = 0.028 if ua_grip > 0.0 else 0.054
        self.gripper_b = 0.028 if ub_grip > 0.0 else 0.054

        # Arm A motion (within Arm A reach x <= 0.69)
        if a_active:
            if self._grasped_by == 1:
                tgt_a = (
                    np.array([obj[0], obj[1], 0.19])
                    if obj[2] < 0.10 and float(np.linalg.norm(obj[:2] - handover[:2])) > 0.065
                    else (
                        np.array([handover[0], handover[1], 0.19])
                        if float(np.linalg.norm(obj[:2] - handover[:2])) > 0.065
                        else np.array([handover[0], handover[1], 0.075])
                    )
                )
            elif obj[0] <= 0.67:
                d_xy = float(np.linalg.norm(ee_a[:2] - obj[:2]))
                tgt_a = np.array([obj[0], obj[1], 0.155 if d_xy > 0.045 else 0.088])
            else:
                tgt_a = np.array([0.67, obj[1], 0.14])
            ee_a[:] = np.clip(ee_a + 0.24 * (tgt_a - ee_a), [0.15, -0.35, 0.04], [0.70, 0.35, 0.62])
        else:
            ee_a[:] = ee_a + 0.22 * (np.array([0.19, 0.0, 0.57]) - ee_a)

        # Arm B motion (within Arm B reach x >= 0.55)
        if b_active:
            if self._grasped_by == 2:
                tgt_b = (
                    np.array([obj[0], obj[1], 0.19])
                    if obj[2] < 0.10 and float(np.linalg.norm(obj[:2] - goal[:2])) > 0.065
                    else (
                        np.array([goal[0], goal[1], 0.19])
                        if float(np.linalg.norm(obj[:2] - goal[:2])) > 0.065
                        else np.array([goal[0], goal[1], 0.075])
                    )
                )
            elif obj[0] >= 0.56:
                d_xy = float(np.linalg.norm(ee_b[:2] - obj[:2]))
                tgt_b = np.array([obj[0], obj[1], 0.155 if d_xy > 0.045 else 0.088])
            else:
                # Out of Arm B reach!
                tgt_b = np.array([0.56, obj[1], 0.14])
            ee_b[:] = np.clip(ee_b + 0.24 * (tgt_b - ee_b), [0.54, -0.35, 0.04], [1.10, 0.35, 0.62])
        else:
            ee_b[:] = ee_b + 0.22 * (np.array([1.05, 0.0, 0.58]) - ee_b)

        if self.noisy:
            ee_a[:] += self._rng.normal(0.0, 0.004, 3)
            ee_b[:] += self._rng.normal(0.0, 0.004, 3)

        # Inter-arm collision check at shared handover zone!
        if float(np.linalg.norm(ee_a - ee_b)) < 0.085:
            self.died = True
            self.over = True
            return Step(True, True, False)

        # Grasp attachment / release physics
        anc_a = ee_a - np.array([0.0, 0.0, 0.052])
        anc_b = ee_b - np.array([0.0, 0.0, 0.052])
        if self._grasped_by == 1 and ua_grip <= 0.0:
            self._grasped_by = 0
        elif self._grasped_by == 2 and ub_grip <= 0.0:
            self._grasped_by = 0
        if self._grasped_by == 0:
            if ua_grip > 0.25 and float(np.linalg.norm(anc_a - obj)) < 0.065:
                self._grasped_by = 1
            elif ub_grip > 0.25 and float(np.linalg.norm(anc_b - obj)) < 0.065:
                self._grasped_by = 2

        prev_x = float(obj[0])
        if self._grasped_by == 1:
            obj[:] = np.clip(anc_a, [0.25, -0.35, 0.032], [0.95, 0.35, 0.30])
        elif self._grasped_by == 2:
            obj[:] = np.clip(anc_b, [0.25, -0.35, 0.032], [0.95, 0.35, 0.30])
        else:
            obj[2] = max(0.032, float(obj[2]) - 0.035)

        # Solid barrier collision if dragged through x=0.52 below z=0.095
        mx, my, hy, active_obs = self.obstacle
        if active_obs > 0.5 and obj[2] < 0.095 and abs(obj[1] - my) < hy + 0.035:
            if prev_x < mx - 0.015 and obj[0] > mx - 0.025:
                obj[0] = mx - 0.025

        self.steps += 1
        d_goal = float(np.linalg.norm(obj[:2] - goal[:2]))
        self.progress = max(self.progress, (float(obj[0]) - 0.40) * 100.0)
        self.score += -d_goal
        if d_goal < 0.068 and float(obj[2]) < 0.065 and self._grasped_by == 0:
            self.finished = True
            self.over = True
            self.score += 20.0
        elif self.steps >= self.max_steps:
            self.over = True
        return Step(self.over, self.died, self.finished)

    def snapshot(self) -> tuple:
        return (
            self.obs.copy(),
            self.obstacle,
            self.gripper_a,
            self.gripper_b,
            self._grasped_by,
            self.instruction_text,
            self.instruction,
            self.style,
            self.steps,
            self.score,
            self.progress,
            self.over,
            self.died,
            self.finished,
        )

    def restore(self, snap: tuple) -> None:
        (
            obs,
            self.obstacle,
            self.gripper_a,
            self.gripper_b,
            self._grasped_by,
            self.instruction_text,
            self.instruction,
            self.style,
            self.steps,
            self.score,
            self.progress,
            self.over,
            self.died,
            self.finished,
        ) = snap
        self.obs = obs.copy()

    def close(self) -> None:
        pass
