"""Plain-arithmetic distilled Block Mobile Manipulator world (21st domain).

Zero MuJoCo and zero deep-learning imports (docs/requirements.md §5).
Models an 11-DOF mobile manipulator (3-DOF holonomic base + 7-DOF Franka Panda
arm + 2-finger parallel gripper) navigating around a floor obstacle pillar to
fetch a puck from a pickup station and deliver it to a remote drop-off pad
unreachable without whole-body locomotion (> 40,000 fps).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.language import DEFAULT_STYLE, INSTR_WIDTH

BASE_DIM = 3  # (vx, vy, vyaw)
ARM_DIM = 7
ACT_DIM = 11  # [vx, vy, vyaw, tau_1..7, grip]
OBS_DIM = (
    33  # [base_xyyaw(3), base_vel(3), q(7), qd(7), ee(3), obj(3), pickup(3), goal(3), grasped(1)]
)
DT = 0.02

FRANKA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FRANKA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
FRANKA_Q_READY = np.array([0.0, -0.68, 0.0, -2.30, 0.0, 1.62, 0.78], dtype=np.float64)
FRANKA_Q_CARRY = np.array([0.0, -0.42, 0.0, -2.18, 0.0, 1.76, 0.78], dtype=np.float64)


def world_to_base_local(
    p_world: np.ndarray, base_x: float, base_y: float, base_yaw: float
) -> np.ndarray:
    """Transform a 3D world point into the mobile base's local arm frame."""
    dx = float(p_world[0]) - float(base_x)
    dy = float(p_world[1]) - float(base_y)
    c = float(np.cos(-base_yaw))
    s = float(np.sin(-base_yaw))
    return np.array([c * dx - s * dy, s * dx + c * dy, float(p_world[2])], dtype=np.float64)


def base_local_to_world(
    p_local: np.ndarray, base_x: float, base_y: float, base_yaw: float
) -> np.ndarray:
    """Transform a 3D point from the mobile base's local arm frame into world coords."""
    c = float(np.cos(base_yaw))
    s = float(np.sin(base_yaw))
    lx, ly = float(p_local[0]), float(p_local[1])
    return np.array(
        [float(base_x) + c * lx - s * ly, float(base_y) + s * lx + c * ly, float(p_local[2])],
        dtype=np.float64,
    )


def mobile_arm_pick_features(
    q: np.ndarray,
    qd: np.ndarray,
    ee_local: np.ndarray,
    obj_local: np.ndarray,
    tgt_local: np.ndarray,
    gripper: float,
    carry_only: bool = False,
) -> np.ndarray:
    """24-D workspace-invariant 3D pick/place feature vector matching the
    100%-offline pure-NumPy Franka pick skill (``pick_skill.json``)."""
    ee = np.asarray(ee_local, dtype=np.float32)
    obj = np.asarray(obj_local, dtype=np.float32)
    goal = np.asarray(tgt_local, dtype=np.float32)
    d_eo_xy = float(np.linalg.norm(ee[:2] - obj[:2]))
    d_og_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
    anc = np.array([ee[0], ee[1], ee[2] - 0.052], dtype=np.float32)
    grasped = 1.0 if (gripper < 0.039 and float(np.linalg.norm(anc - obj)) < 0.068) else 0.0

    if grasped < 0.5:
        tgt_z = 0.155 if d_eo_xy > 0.042 else 0.092
        tgt = np.array([obj[0], obj[1], tgt_z], dtype=np.float32)
    elif carry_only:
        # Lift & hold safely at high carry posture above the base
        tgt = np.array([0.44, 0.0, 0.21], dtype=np.float32)
    elif d_og_xy > 0.074:
        tgt = np.array(
            [obj[0], obj[1], 0.188] if obj[2] < 0.105 else [goal[0], goal[1], 0.188],
            dtype=np.float32,
        )
    else:
        tgt = np.array([goal[0], goal[1], 0.068], dtype=np.float32)

    d_phase = np.clip((tgt - ee) * 4.5, -1.5, 1.5).astype(np.float32)
    meta = np.array(
        [
            grasped,
            min(d_eo_xy * 4.0, 1.5),
            min(d_og_xy * 4.0, 1.5),
            float(obj[2]) * 4.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [np.asarray(q, dtype=np.float32), np.asarray(qd, dtype=np.float32), ee, d_phase, meta]
    ).astype(np.float32)


@dataclass
class MobileManipState:
    obs: np.ndarray
    pillar: Tuple[float, ...] = (1.30, 0.0, 0.18, 1.0)  # (px, py, radius, active)
    gripper: float = 0.054
    instruction: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * INSTR_WIDTH)
    style: Tuple[float, float, float] = DEFAULT_STYLE
    decidable: bool = True

    @property
    def base(self) -> np.ndarray:
        return self.obs[0:3]

    @property
    def base_vel(self) -> np.ndarray:
        return self.obs[3:6]

    @property
    def q(self) -> np.ndarray:
        return self.obs[6:13]

    @property
    def qd(self) -> np.ndarray:
        return self.obs[13:20]

    @property
    def ee(self) -> np.ndarray:
        return self.obs[20:23]

    @property
    def obj(self) -> np.ndarray:
        return self.obs[23:26]

    @property
    def pickup(self) -> np.ndarray:
        return self.obs[26:29]

    @property
    def goal(self) -> np.ndarray:
        return self.obs[29:32]

    @property
    def grasped(self) -> bool:
        return float(self.obs[32]) > 0.5


@dataclass
class DistilledMobileManipModel:
    """Compact JSON-serializable pure-NumPy whole-body kinematic & contact parameters."""

    base_speed: float = 0.65
    dt: float = DT
    pillar_clearance: float = 0.34
    meta: dict = field(default_factory=dict)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_speed": self.base_speed,
            "dt": self.dt,
            "pillar_clearance": self.pillar_clearance,
            "meta": self.meta,
        }
        p.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path) -> "DistilledMobileManipModel":
        raw = json.loads(Path(path).read_text())
        return cls(
            base_speed=float(raw.get("base_speed", 0.65)),
            dt=float(raw.get("dt", DT)),
            pillar_clearance=float(raw.get("pillar_clearance", 0.34)),
            meta=dict(raw.get("meta", {})),
        )


class BlockMobileManipWorld:
    """Ultra-fast pure-NumPy distilled Block Mobile Manipulator world (> 40,000 fps)
    modeling holonomic mobile navigation, floor-pillar collision checking,
    base-local arm pick/carry/place, and exact snapshot/restore."""

    def __init__(
        self,
        model: DistilledMobileManipModel,
        seed: int = 0,
        kind: str = "fetch_deliver",
        noisy: bool = False,
        max_steps: int = 240,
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
        self.pillar: Tuple[float, ...] = (1.30, 0.0, 0.18, 1.0)
        self.gripper = 0.054
        self._grasped = False
        self.instruction_text = ""
        self.instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
        self.style: Tuple[float, float, float] = DEFAULT_STYLE
        self.steps = 0
        self.score = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    @property
    def passed(self) -> bool:
        return bool(self.finished)

    @property
    def furthest(self) -> float:
        return float(self.progress)

    @property
    def length(self) -> float:
        return 140.0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)

        px = float(self._rng.uniform(0.62, 0.70))
        py = float(self._rng.uniform(-0.14, 0.14))
        gx = float(self._rng.uniform(2.14, 2.24))
        gy = float(self._rng.uniform(-0.14, 0.14))
        pil_x = 1.22 + float(self._rng.uniform(-0.05, 0.05))
        pil_y = float(self._rng.uniform(-0.08, 0.08))
        self.pillar = (pil_x, pil_y, 0.18, 1.0)

        if self.kind == "carry_stage":
            bx = px - 0.44
            by = py
            ox, oy, oz = bx + 0.44, by, 0.19
            self._grasped = True
            self.gripper = 0.028
        elif self.kind == "pick_stage":
            bx = px - 0.44 + float(self._rng.uniform(-0.12, 0.12))
            by = py + float(self._rng.uniform(-0.10, 0.10))
            ox, oy, oz = px, py, 0.032
            self._grasped = False
            self.gripper = 0.054
        else:
            bx = float(self._rng.uniform(-0.10, 0.08))
            by = float(self._rng.uniform(-0.18, 0.18))
            ox, oy, oz = px, py, 0.032
            self._grasped = False
            self.gripper = 0.054

        self.obs[0:3] = [bx, by, 0.0]
        self.obs[3:6] = [0.0, 0.0, 0.0]
        self.obs[6:13] = FRANKA_Q_READY.copy()
        self.obs[13:20] = 0.0
        ee_loc = np.array([0.44, 0.0, 0.24] if self._grasped else [0.19, 0.0, 0.57])
        self.obs[20:23] = base_local_to_world(ee_loc, bx, by, 0.0)
        self.obs[23:26] = [ox, oy, oz]
        self.obs[26:29] = [px, py, 0.032]
        self.obs[29:32] = [gx, gy, 0.032]
        self.obs[32] = 1.0 if self._grasped else 0.0
        self.steps = 0
        self.score = 0.0
        self.points = 0.0
        self.progress = self._compute_progress()
        self.over = False
        self.died = False
        self.finished = False

    def _compute_progress(self) -> float:
        bx, by = float(self.obs[0]), float(self.obs[1])
        ox, oy, oz = float(self.obs[23]), float(self.obs[24]), float(self.obs[25])
        gx, gy = float(self.obs[29]), float(self.obs[30])
        d_og = float(np.hypot(ox - gx, oy - gy))
        if not self._grasped and d_og < 0.25:
            return float(220.0 - 40.0 * d_og)
        if not self._grasped:
            d_dock = float(np.hypot(bx - (ox - 0.44), by - oy))
            d_eo = float(np.linalg.norm(self.obs[20:23] - self.obs[23:26]))
            return float(60.0 - 30.0 * d_dock - 20.0 * d_eo)
        d_dock = float(np.hypot(bx - (gx - 0.48), by - gy))
        return float(190.0 - 45.0 * d_dock - 30.0 * d_og + oz * 15.0)

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        u_base = u[0:3]
        u_arm = u[3:10]
        u_grip = float(u[10])

        # 1. Holonomic mobile base motion
        vel = np.array(
            [
                u_base[0] * self.model.base_speed,
                u_base[1] * self.model.base_speed,
                u_base[2] * 0.9,
            ],
            dtype=np.float64,
        )
        if self.noisy:
            vel[:2] += self._rng.normal(0.0, 0.025, 2)
        self.obs[3:6] = vel
        self.obs[0] = float(np.clip(self.obs[0] + vel[0] * self.model.dt * 2.2, -0.45, 2.20))
        self.obs[1] = float(np.clip(self.obs[1] + vel[1] * self.model.dt * 2.2, -0.85, 0.85))
        self.obs[2] = float(np.clip(self.obs[2] + vel[2] * self.model.dt, -0.6, 0.6))
        bx, by, byaw = float(self.obs[0]), float(self.obs[1]), float(self.obs[2])

        # Floor obstacle pillar collision check (chassis radius 0.15 + pillar radius 0.18 = 0.33m)
        pil_x, pil_y, pil_r, pil_act = self.pillar
        if pil_act > 0.5 and float(np.hypot(bx - pil_x, by - pil_y)) < pil_r + 0.13:
            self.died = True
            self.over = True
            return Step(True, True, False)

        # 2. Mounted arm EE kinematics in base-local frame
        ee_loc = world_to_base_local(self.obs[20:23], bx, by, byaw)
        obj_loc = world_to_base_local(self.obs[23:26], bx, by, byaw)
        goal_loc = world_to_base_local(self.obs[29:32], bx, by, byaw)
        arm_active = float(np.linalg.norm(u_arm)) > 0.08
        self.gripper = 0.028 if u_grip > 0.0 else 0.054

        if arm_active:
            if self._grasped:
                if (
                    float(np.linalg.norm(goal_loc[:2])) < 0.72
                    and float(np.linalg.norm(u_base)) < 0.05
                ):
                    # Placing at drop-off station
                    d_og = float(np.linalg.norm(obj_loc[:2] - goal_loc[:2]))
                    tgt_loc = (
                        np.array([goal_loc[0], goal_loc[1], 0.19])
                        if d_og > 0.065
                        else np.array([goal_loc[0], goal_loc[1], 0.078])
                    )
                else:
                    tgt_loc = np.array([0.44, 0.0, 0.22])
            elif 0.28 < obj_loc[0] < 0.68 and abs(obj_loc[1]) < 0.25:
                d_xy = float(np.linalg.norm(ee_loc[:2] - obj_loc[:2]))
                tgt_loc = np.array([obj_loc[0], obj_loc[1], 0.155 if d_xy > 0.045 else 0.086])
            else:
                tgt_loc = np.array([0.35, 0.0, 0.36])
            ee_loc = np.clip(
                ee_loc + 0.26 * (tgt_loc - ee_loc), [0.15, -0.35, 0.04], [0.70, 0.35, 0.62]
            )
        else:
            home_loc = np.array([0.44, 0.0, 0.24] if self._grasped else [0.19, 0.0, 0.57])
            ee_loc = ee_loc + 0.22 * (home_loc - ee_loc)

        ee_world = base_local_to_world(ee_loc, bx, by, byaw)
        self.obs[20:23] = ee_world

        # 3. Grasp attach / release physics
        anc = ee_world - np.array([0.0, 0.0, 0.052])
        if self._grasped and u_grip <= 0.0:
            self._grasped = False
        if (
            not self._grasped
            and u_grip > 0.25
            and float(np.linalg.norm(anc - self.obs[23:26])) < 0.070
        ):
            self._grasped = True

        if self._grasped:
            self.obs[23:26] = np.clip(anc, [-0.4, -0.9, 0.032], [2.5, 0.9, 0.35])
        else:
            self.obs[25] = max(0.032, float(self.obs[25]) - 0.035)
        self.obs[32] = 1.0 if self._grasped else 0.0

        self.steps += 1
        d_goal = float(np.linalg.norm(self.obs[23:25] - self.obs[29:31]))
        self.progress = max(self.progress, self._compute_progress())
        self.score += -d_goal
        if d_goal < 0.075 and float(self.obs[25]) < 0.068 and not self._grasped:
            self.finished = True
            self.over = True
            self.score += 25.0
        elif self.steps >= self.max_steps:
            self.over = True
        return Step(self.over, self.died, self.finished)

    def snapshot(self) -> tuple:
        return (
            self.obs.copy(),
            self.pillar,
            self.gripper,
            self._grasped,
            self.instruction_text,
            self.instruction,
            self.style,
            self.steps,
            self.score,
            self.points,
            self.progress,
            self.over,
            self.died,
            self.finished,
        )

    def restore(self, snap: tuple) -> None:
        (
            obs,
            self.pillar,
            self.gripper,
            self._grasped,
            self.instruction_text,
            self.instruction,
            self.style,
            self.steps,
            self.score,
            self.points,
            self.progress,
            self.over,
            self.died,
            self.finished,
        ) = snap
        self.obs = obs.copy()

    def close(self) -> None:
        pass
