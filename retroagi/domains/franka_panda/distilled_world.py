"""Distilled pure-NumPy 2-regime contact-switched 7-DOF Franka Emika Panda
block world + 7-channel passive RLS online identification (zero MuJoCo, zero
deep-learning imports)."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.language import (
    DEFAULT_STYLE,
    INSTR_WIDTH,
    encode_instruction,
    encode_motor_style,
)
from retroagi.framework.online_id import MultiChannelRLS
from retroagi.framework.world_distill import HybridODEModel

FRANKA_INSTRUCTION_TEMPLATES = (
    ("route around the left side of the barrier", "left"),
    ("go left around the obstacle", "left"),
    ("route around the right side of the barrier", "right"),
    ("steer right past the wall", "right"),
    ("pick up and lift the puck over the barrier", "grasp"),
    ("grasp and carry the puck carefully", "grasp"),
    ("push the puck gently and precisely", "cautious"),
    ("push the puck straight to the goal quickly", "fast"),
    ("deliver the puck to the green pad", "push"),
)

OBS_DIM = 23  # q[7], qd[7], ee[3], obj[3], goal[3]
ARM_DIM = 7
ACT_DIM = 8  # 7 arm joint torques + 1 parallel 2-finger gripper command [-1=open, +1=close]
DT = 0.02  # 50 Hz realistic Franka FCI torque control loop

FRANKA_Q_MIN = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64
)
FRANKA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
FRANKA_Q_HOME = np.array([0.0, 0.72, 0.0, -1.58, 0.0, 2.30, 0.785], dtype=np.float64)


@dataclass(frozen=True)
class FrankaState:
    obs: np.ndarray  # shape (23,)
    b_scales: Tuple[float, ...] = (1.0,) * ARM_DIM
    obstacle: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)  # (ox, oy, radius, active)
    gripper: float = 0.054  # parallel finger half-opening (m)
    instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
    style: Tuple[float, float, float] = DEFAULT_STYLE
    decidable: bool = True

    @property
    def q(self) -> np.ndarray:
        return self.obs[:7]

    @property
    def qd(self) -> np.ndarray:
        return self.obs[7:14]

    @property
    def ee(self) -> np.ndarray:
        return self.obs[14:17]

    @property
    def obj(self) -> np.ndarray:
        return self.obs[17:20]

    @property
    def goal(self) -> np.ndarray:
        return self.obs[20:23]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FrankaState):
            return False
        return (
            np.allclose(self.obs, other.obs, atol=1e-6)
            and self.b_scales == other.b_scales
            and np.allclose(self.obstacle, other.obstacle, atol=1e-4)
            and np.allclose(self.instruction, other.instruction, atol=1e-4)
        )


def obstacle_blocks_segment(
    p0: np.ndarray, p1: np.ndarray, obstacle: Tuple[float, ...], margin: float = 0.042
) -> Tuple[bool, float]:
    """Check whether cylinder ``(ox, oy, r, active)`` blocks the 2D path ``p0 -> p1``.
    Returns ``(is_blocked, signed_lateral_offset)`` where offset > 0 means obstacle
    sits to the left of ``p0 -> p1``."""
    if len(obstacle) < 4 or obstacle[3] < 0.5:
        return False, 0.0
    ox, oy, r = float(obstacle[0]), float(obstacle[1]), float(obstacle[2])
    v = np.asarray(p1[:2], dtype=np.float64) - np.asarray(p0[:2], dtype=np.float64)
    L = float(np.linalg.norm(v))
    if L < 1e-4:
        return False, 0.0
    d = v / L
    rel = np.array([ox, oy], dtype=np.float64) - np.asarray(p0[:2], dtype=np.float64)
    proj = float(np.dot(rel, d))
    if proj <= -0.02 or proj >= L + 0.02:
        return False, 0.0
    # Signed perpendicular distance (+ = left of p0->p1)
    perp = float(-d[1] * rel[0] + d[0] * rel[1])
    return (abs(perp) < r + margin), perp


def franka_push_features(obs: np.ndarray) -> np.ndarray:
    """Pure-NumPy 32-D geometry-augmented feature vector for Franka's 100%-offline
    IQL-Chunk motor skill (23-D obs + relative TCP->puck, puck->goal, unit push
    direction, and behind-puck alignment vector)."""
    o = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
    d_eo = (o[17:20] - o[14:17]) * 4.0
    d_og = (o[20:22] - o[17:19]) * 4.0
    dn = max(float(np.linalg.norm(o[20:22] - o[17:19])), 1e-4)
    dir_og = (o[20:22] - o[17:19]) / dn
    behind = o[17:19] - 0.085 * dir_og
    d_eb = (behind - o[14:16]) * 4.0
    return np.concatenate([o, d_eo, d_og, dir_og, d_eb]).astype(np.float32)


def franka_fk(q: np.ndarray) -> np.ndarray:
    """Pure-NumPy analytical 7-DOF Franka Emika Panda forward kinematics from joint
    encoders ``q(7)`` -> 3D TCP site position ``ee(3)`` (zero MuJoCo reads)."""
    q = np.asarray(q, dtype=np.float64).ravel()

    def _rz(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _ry(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    p = np.array([0.0, 0.0, 0.333], dtype=np.float64)
    R = _rz(q[0]) @ _ry(q[1])
    p = p + R @ np.array([0.0, 0.0, 0.316], dtype=np.float64)
    R = R @ _rz(q[2])
    p = p + R @ np.array([0.0825, 0.0, 0.0], dtype=np.float64)
    R = R @ _ry(-q[3])
    p = p + R @ np.array([-0.0825, 0.0, 0.384], dtype=np.float64)
    R = R @ _rz(q[4]) @ _ry(q[5])
    p = p + R @ np.array([0.088, 0.0, 0.0], dtype=np.float64)
    R = R @ _rz(q[6])
    return p + R @ np.array([0.0, 0.0, 0.107], dtype=np.float64)


def franka_pick_features(obs: np.ndarray, gripper: float = 0.054) -> np.ndarray:
    """Pure-NumPy 24-D workspace-invariant 3D pick-lift-over-barrier-place feature
    vector ``[q(7), qd(7), ee(3), clipped_d_phase(3), meta(4)]`` for Franka's
    100%-offline IQL-Chunk 2-finger grasp-and-lift skill."""
    o = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
    ee = o[14:17]
    obj = o[17:20]
    goal = o[20:23]
    d_ee_obj_xy = float(np.linalg.norm(ee[:2] - obj[:2]))
    d_obj_goal_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
    grasp_anchor = np.array([ee[0], ee[1], ee[2] - 0.052], dtype=np.float32)
    grasped = (
        1.0 if (gripper < 0.039 and float(np.linalg.norm(grasp_anchor - obj)) < 0.062) else 0.0
    )
    if grasped < 0.5:
        tgt_z = 0.155 if d_ee_obj_xy > 0.042 else 0.092
        tgt = np.array([obj[0], obj[1], tgt_z], dtype=np.float32)
    elif d_obj_goal_xy > 0.074:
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
        [
            float(obj[2]) * 10.0,
            float(ee[2]) * 10.0,
            float(gripper) * 20.0,
            grasped,
        ],
        dtype=np.float32,
    )
    return np.concatenate([o[:17], d_phase, meta]).astype(np.float32)


def franka_mode(obs: np.ndarray, contact_dist: float = 0.095) -> int:
    """Contact regime selector: 1 when TCP is within pushing contact of puck, else 0."""
    ee = obs[14:17]
    obj = obs[17:20]
    return 1 if float(np.linalg.norm(ee - obj)) <= contact_dist else 0


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Feature vector ``[obs(23), u_arm(7), 1]`` for contact-switched linear ODE."""
    out = np.empty(OBS_DIM + ARM_DIM + 1, dtype=np.float64)
    out[:OBS_DIM] = obs
    out[OBS_DIM : OBS_DIM + ARM_DIM] = u[:ARM_DIM]
    out[-1] = 1.0
    return out


@dataclass
class DistilledFrankaModel:
    hybrid: HybridODEModel
    contact_dist: float = 0.11
    u_max: float = 1.0
    dt: float = DT
    init_obs_mean: np.ndarray = field(default_factory=lambda: np.zeros(OBS_DIM, dtype=np.float64))
    init_obs_std: np.ndarray = field(
        default_factory=lambda: np.full(OBS_DIM, 0.04, dtype=np.float64)
    )
    b_eff_norm: np.ndarray = field(default_factory=lambda: np.ones(ARM_DIM, dtype=np.float64))
    meta: Dict = field(default_factory=dict)

    def mode(self, obs: np.ndarray) -> int:
        return franka_mode(obs, self.contact_dist)

    def step(
        self,
        obs: np.ndarray,
        u: np.ndarray,
        b_scales: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64).ravel()
        u_vec = np.clip(u_arr[:ARM_DIM], -self.u_max, self.u_max)
        if b_scales is not None:
            u_vec = u_vec * np.asarray(b_scales, dtype=np.float64).ravel()[:ARM_DIM]
        m = self.mode(obs)
        if m not in self.hybrid._W:
            m = next(iter(self.hybrid._W))
        nobs = obs + self.hybrid.predict_delta(_phi(obs, u_vec), m)
        # Keep joint positions within Franka hardware stops and puck on tabletop
        nobs[:7] = np.clip(nobs[:7], FRANKA_Q_MIN, FRANKA_Q_MAX)
        nobs[7:14] = np.clip(nobs[7:14], -4.5, 4.5)
        nobs[14:17] = np.clip(nobs[14:17], [0.15, -0.55, 0.02], [0.95, 0.55, 0.85])
        nobs[17:19] = np.clip(nobs[17:19], [0.22, -0.42], [0.85, 0.42])
        nobs[19] = float(np.clip(nobs[19], 0.028, 0.28))
        # Goal pad stays fixed during an episode
        nobs[20:23] = obs[20:23]
        return nobs

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hybrid": self.hybrid.to_dict(),
            "contact_dist": float(self.contact_dist),
            "u_max": float(self.u_max),
            "dt": float(self.dt),
            "init_obs_mean": self.init_obs_mean.tolist(),
            "init_obs_std": self.init_obs_std.tolist(),
            "b_eff_norm": self.b_eff_norm.tolist(),
            "meta": self.meta,
        }
        p.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path) -> "DistilledFrankaModel":
        raw = json.loads(Path(path).read_text())
        return cls(
            hybrid=HybridODEModel.from_dict(raw["hybrid"]),
            contact_dist=float(raw.get("contact_dist", 0.095)),
            u_max=float(raw.get("u_max", 1.0)),
            dt=float(raw.get("dt", DT)),
            init_obs_mean=np.asarray(raw["init_obs_mean"], dtype=np.float64),
            init_obs_std=np.asarray(raw["init_obs_std"], dtype=np.float64),
            b_eff_norm=np.asarray(raw.get("b_eff_norm", [1.0] * ARM_DIM), dtype=np.float64),
            meta=dict(raw.get("meta", {})),
        )


class OnlineFrankaDynamics:
    """Passive 7-channel Recursive Least Squares (RLS) torque-gain identification
    for Franka Emika Panda (adapts online to payload mass, friction & droop)."""

    def __init__(self, model: DistilledFrankaModel):
        self.model = model
        self.rls = MultiChannelRLS.create(
            priors=[[1.0] for _ in range(ARM_DIM)],
            init_cov=0.04,
            lam=0.985,
            bounds=([0.78], [1.25]),
            min_excitation=4e-3,
        )
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_u: Optional[np.ndarray] = None
        self.updates = 0

    @property
    def b_scales(self) -> Tuple[float, ...]:
        return tuple(float(ch.theta[0]) for ch in self.rls.channels)

    def observe(self, state: FrankaState) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            obs0 = self.prev_obs
            u0 = self.prev_u
            # Expected velocity delta with nominal torque scale = 1.0 vs zero torque
            pred_nom = self.model.step(obs0, u0)
            pred_zero = self.model.step(obs0, np.zeros(ARM_DIM, dtype=np.float64))
            dqd_true = state.obs[7:14] - pred_zero[7:14]
            dqd_u = pred_nom[7:14] - pred_zero[7:14]
            for j in range(ARM_DIM):
                if abs(float(dqd_u[j])) > 2e-3:
                    self.rls.channels[j].update(
                        np.array([float(dqd_u[j])], dtype=np.float64),
                        float(dqd_true[j]),
                    )
            self.updates += 1
        self.prev_obs = state.obs.copy()

    def record_action(self, state: FrankaState, u: np.ndarray) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(u, dtype=np.float64).ravel()[:ARM_DIM].copy()


def franka_step_reward(prev_obs: np.ndarray, obs: np.ndarray, u: np.ndarray) -> float:
    """Shaped tabletop manipulation reward matching the real Franka Panda task."""
    ee = obs[14:17]
    obj = obs[17:20]
    goal = obs[20:23]
    prev_dist = float(np.linalg.norm(prev_obs[17:19] - prev_obs[20:22]))
    cur_dist = float(np.linalg.norm(obj[:2] - goal[:2]))
    # Push point: 5.5 cm behind puck along the goal -> puck vector
    delta = obj[:2] - goal[:2]
    d_norm = max(float(np.linalg.norm(delta)), 1e-4)
    push_xy = obj[:2] + 0.055 * (delta / d_norm)
    push_pt = np.array([push_xy[0], push_xy[1], obj[2]], dtype=np.float64)
    dist_ee_push = float(np.linalg.norm(ee - push_pt))
    dist_ee_obj = float(np.linalg.norm(ee - obj))
    r_ctrl = -0.04 * float(np.dot(u, u))
    r_prog = 4.0 * (prev_dist - cur_dist)
    return float(-2.2 * cur_dist - 0.55 * min(dist_ee_push, dist_ee_obj) + r_prog + r_ctrl)


class BlockFrankaWorld:
    """Ultra-fast pure-NumPy distilled Block Franka Panda world (>40,000 fps)
    with synthetic hardware latency, friction/torque DR, and exact snapshots."""

    def __init__(
        self,
        model: DistilledFrankaModel,
        seed: int = 0,
        kind: str = "level",
        noisy: bool = False,
        max_steps: int = 100,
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
        self.b_scales = np.ones(ARM_DIM, dtype=np.float64)
        self.obstacle: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
        self.gripper = 0.045
        self._grasped = False
        self.instruction_text: str = ""
        self.instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
        self.style: Tuple[float, float, float] = DEFAULT_STYLE
        self._instr_intent: str = "default"
        self._delay_steps = 0
        self._act_queue: list = []
        self.steps = 0
        self.score = 0.0
        self.init_dist = 0.20
        self.min_dist = 0.20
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
        return max(1.0, float(self.init_dist * 100.0))

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.obs = self.model.init_obs_mean.copy()
        self.obs[:7] += self._rng.normal(0.0, 0.03, 7)
        self.obs[:7] = np.clip(self.obs[:7], FRANKA_Q_MIN, FRANKA_Q_MAX)
        self.obs[7:14] = self._rng.normal(0.0, 0.02, 7)
        # Randomize puck, goal, and optional tabletop barrier obstacle / language instruction
        self.obstacle = (0.0, 0.0, 0.0, 0.0)
        self.instruction_text = ""
        self.instruction = (0.0,) * INSTR_WIDTH
        self.style = DEFAULT_STYLE
        self._instr_intent = "default"
        if self.kind == "close_push":
            gx = float(self._rng.uniform(0.56, 0.66))
            gy = float(self._rng.uniform(-0.12, 0.12))
            ox = gx - float(self._rng.uniform(0.08, 0.14))
            oy = gy + float(self._rng.uniform(-0.06, 0.06))
        elif self.kind == "obstacle":
            ox = float(self._rng.uniform(0.42, 0.45))
            oy = float(self._rng.uniform(-0.04, 0.04))
            gx = float(self._rng.uniform(0.66, 0.70))
            gy = float(self._rng.uniform(-0.04, 0.04))
            mx = 0.5 * (ox + gx)
            my = 0.5 * (oy + gy) + float(self._rng.uniform(-0.012, 0.012))
            self.obstacle = (mx, my, 0.048, 1.0)
        elif self.kind in ("instructed", "instructed_dir"):
            pool = (
                [
                    t
                    for t in FRANKA_INSTRUCTION_TEMPLATES
                    if t[1] in ("left", "right", "grasp", "cautious")
                ]
                if self.kind == "instructed_dir"
                else list(FRANKA_INSTRUCTION_TEMPLATES)
            )
            idx = int(self._rng.integers(0, len(pool)))
            text, intent = pool[idx]
            self.instruction_text = text
            self.instruction = tuple(float(v) for v in encode_instruction(text))
            self.style = encode_motor_style(text)
            self._instr_intent = intent
            if intent in ("left", "right", "grasp"):
                ox = float(self._rng.uniform(0.42, 0.45))
                oy = float(self._rng.uniform(-0.04, 0.04))
                gx = float(self._rng.uniform(0.66, 0.70))
                gy = float(self._rng.uniform(-0.04, 0.04))
                mx = 0.5 * (ox + gx)
                my = 0.5 * (oy + gy)
                self.obstacle = (mx, my, 0.048, 1.0)
            else:
                ox = float(self._rng.uniform(0.44, 0.54))
                oy = float(self._rng.uniform(-0.14, 0.14))
                gx = float(self._rng.uniform(0.58, 0.68))
                gy = float(self._rng.uniform(-0.14, 0.14))
        else:
            ox = float(self._rng.uniform(0.44, 0.54))
            oy = float(self._rng.uniform(-0.14, 0.14))
            gx = float(self._rng.uniform(0.58, 0.68))
            gy = float(self._rng.uniform(-0.14, 0.14))
        self.obs[17:20] = [ox, oy, 0.032]
        self.obs[20:23] = [gx, gy, 0.032]
        self.gripper = 0.045
        self._grasped = False

        if self.noisy:
            self.b_scales = self._rng.uniform(0.72, 1.25, ARM_DIM)
            self._delay_steps = int(self._rng.integers(0, 3))  # 0–40 ms latency DR
        else:
            self.b_scales = np.ones(ARM_DIM, dtype=np.float64)
            self._delay_steps = 0
        self._act_queue = [np.zeros(ACT_DIM, dtype=np.float64) for _ in range(self._delay_steps)]

        self.steps = 0
        self.score = 0.0
        self.init_dist = float(np.linalg.norm(self.obs[17:19] - self.obs[20:22]))
        self.min_dist = self.init_dist
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u_arr = np.asarray(action, dtype=np.float64).ravel()
        if len(u_arr) == ARM_DIM:
            u_arr = np.append(u_arr, -1.0)
        u_cmd = np.clip(u_arr[:ACT_DIM], -1.0, 1.0)
        if self._delay_steps > 0:
            self._act_queue.append(u_cmd)
            u_eff = self._act_queue.pop(0)
        else:
            u_eff = u_cmd

        prev_obs = self.obs.copy()
        self.obs = self.model.step(self.obs, u_eff[:ARM_DIM], b_scales=self.b_scales)
        if self.noisy:
            self.obs[7:14] += self._rng.normal(0.0, 0.015, 7)

        # Actuated 2-finger parallel gripper kinematics + 3D grasp-and-lift coupling
        u_grip = float(u_eff[ARM_DIM])
        target_ap = 0.054 - 0.026 * (0.5 * (u_grip + 1.0))  # -1 -> 0.054 open, +1 -> 0.028 closed
        self.gripper = float(
            np.clip(self.gripper + 0.35 * (target_ap - self.gripper), 0.026, 0.056)
        )
        grasp_anchor = self.obs[14:17] - np.array([0.0, 0.0, 0.052], dtype=np.float64)
        d_anchor = float(np.linalg.norm(grasp_anchor - self.obs[17:20]))
        if u_grip > 0.35 and d_anchor < 0.068:
            self._grasped = True
        elif u_grip < 0.0 or d_anchor > 0.12:
            self._grasped = False
        if self._grasped:
            # Object follows pinched 2-finger gripper smoothly in full 3D (can lift OVER barrier!)
            self.obs[17:20] = 0.35 * self.obs[17:20] + 0.65 * np.clip(
                grasp_anchor, [0.24, -0.40, 0.032], [0.82, 0.40, 0.24]
            )
        else:
            # Gravity settles released object back onto tabletop
            self.obs[19] = float(max(0.032, self.obs[19] - 0.025))

        # Tabletop box barrier wall collision ONLY when object is below wall height (< 0.095 m)!
        if self.obstacle[3] > 0.5 and float(self.obs[19]) < 0.095:
            ox_c, oy_c, hy_c = self.obstacle[0], self.obstacle[1], self.obstacle[2]
            hx_c = 0.016 + 0.038
            hy_eff = hy_c + 0.038
            dx = float(self.obs[17] - ox_c)
            dy = float(self.obs[18] - oy_c)
            if abs(dx) < hx_c and abs(dy) < hy_eff:
                px = hx_c - abs(dx)
                py = hy_eff - abs(dy)
                if px <= py:
                    self.obs[17] = ox_c + (hx_c if dx >= 0.0 else -hx_c)
                else:
                    self.obs[18] = oy_c + (hy_eff if dy >= 0.0 else -hy_eff)
                self.score -= 0.45  # collision drag penalty

        r = franka_step_reward(prev_obs, self.obs, u_eff[:ARM_DIM])
        self.score += r
        self.steps += 1

        cur_dist = float(np.linalg.norm(self.obs[17:19] - self.obs[20:22]))
        self.min_dist = min(self.min_dist, cur_dist)
        base_prog = max(0.0, (self.init_dist - cur_dist) * 100.0)
        if self._instr_intent == "left" and self.obstacle[3] > 0.5:
            base_prog += max(0.0, float(self.obs[18] - self.obstacle[1])) * 240.0
        elif self._instr_intent == "right" and self.obstacle[3] > 0.5:
            base_prog += max(0.0, float(self.obstacle[1] - self.obs[18])) * 240.0
        elif self._instr_intent == "grasp":
            base_prog += max(0.0, (0.054 - self.gripper) * 400.0) + max(
                0.0, (float(self.obs[19]) - 0.035) * 200.0
            )
        self.progress = max(self.progress, base_prog)

        # Out-of-table safety fault
        if self.obs[17] < 0.23 or self.obs[17] > 0.84 or abs(self.obs[18]) > 0.41:
            self.died = True
            self.over = True
        elif cur_dist < 0.065:
            self.finished = True
            self.over = True
            self.score += 10.0
        elif self.steps >= self.max_steps:
            self.over = True
            self.finished = cur_dist < 0.085
        return Step(self.over, self.died, self.finished)

    def snapshot(self) -> tuple:
        return (
            self.obs.copy(),
            self.b_scales.copy(),
            self.obstacle,
            self.gripper,
            self._grasped,
            self.instruction_text,
            self.instruction,
            self.style,
            self._instr_intent,
            self._delay_steps,
            [a.copy() for a in self._act_queue],
            self.steps,
            self.score,
            self.init_dist,
            self.min_dist,
            self.progress,
            self.over,
            self.died,
            self.finished,
            self._rng.bit_generator.state,
        )

    def restore(self, snap: tuple) -> None:
        (
            obs,
            b_scales,
            self.obstacle,
            self.gripper,
            self._grasped,
            self.instruction_text,
            self.instruction,
            self.style,
            self._instr_intent,
            delay_steps,
            act_queue,
            self.steps,
            self.score,
            self.init_dist,
            self.min_dist,
            self.progress,
            self.over,
            self.died,
            self.finished,
            rng_state,
        ) = snap
        self.obs = obs.copy()
        self.b_scales = b_scales.copy()
        self._delay_steps = delay_steps
        self._act_queue = [a.copy() for a in act_queue]
        self._rng.bit_generator.state = rng_state

    def close(self) -> None:
        pass
