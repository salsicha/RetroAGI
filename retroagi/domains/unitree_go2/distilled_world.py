"""Distilled pure-NumPy 2-regime 12-DOF Unitree Go2 quadruped block world +
12-channel passive RLS online identification (zero MuJoCo, zero PyTorch)."""

import json
import math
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

GO2_INSTRUCTION_TEMPLATES = (
    ("sprint forward quickly", "fast"),
    ("run fast straight ahead", "fast"),
    ("walk carefully and stay steady", "cautious"),
    ("brace cautiously and stay upright", "cautious"),
    ("sidestep left to the left lane", "left"),
    ("move leftward around hazards", "left"),
    ("sidestep right to the right lane", "right"),
    ("steer rightward carefully", "right"),
    ("step high over floor curbs", "high_step"),
    ("lift feet high to clear steps", "high_step"),
    ("trot forward steadily", "push"),
)

OBS_DIM = 37  # z[1], quat[4], q[12], lin_vel[3], ang_vel[3], qd[12], sin_phi[1], cos_phi[1]
ACT_DIM = 12
DT = 0.02  # 50 Hz hardware control loop
GAIT_HZ = 2.5

GO2_Q_STAND = np.tile(np.array([0.0, 0.78, -1.56], dtype=np.float64), 4)
GO2_Q_MIN = np.tile(np.array([-0.80, -1.00, -2.65], dtype=np.float64), 4)
GO2_Q_MAX = np.tile(np.array([0.80, 2.60, -0.80], dtype=np.float64), 4)
GO2_ACT_SCALE = 0.55  # normalized u in [-1, +1] -> delta joint target (rad)


@dataclass(frozen=True)
class Go2State:
    obs: np.ndarray  # shape (37,)
    b_scales: Tuple[float, ...] = (1.0,) * ACT_DIM
    terrain: Tuple[float, ...] = (0.0, 0.0, 0.0, 2.0, 0.0)  # h_L, h_C, h_R, d_obs, y_obs
    instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
    style: Tuple[float, float, float] = DEFAULT_STYLE
    y_pos: float = 0.0
    decidable: bool = True

    @property
    def z(self) -> float:
        return float(self.obs[0])

    @property
    def quat(self) -> np.ndarray:
        return self.obs[1:5]

    @property
    def q(self) -> np.ndarray:
        return self.obs[5:17]

    @property
    def vx(self) -> float:
        return float(self.obs[17])

    @property
    def qd(self) -> np.ndarray:
        return self.obs[23:35]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Go2State):
            return False
        return (
            np.allclose(self.obs, other.obs, atol=1e-6)
            and self.b_scales == other.b_scales
            and np.allclose(self.terrain, other.terrain, atol=1e-4)
            and np.allclose(self.instruction, other.instruction, atol=1e-4)
        )


def compute_ego_terrain(
    x: float,
    y: float,
    quat: np.ndarray,
    obstacles: Tuple[Tuple[float, float, float, float, float], ...],
) -> Tuple[float, float, float, float, float]:
    """Compute 5-D egocentric terrain height-strip & obstacle token:
    ``(h_left, h_center, h_right, d_obs, y_obs)`` from box obstacles
    ``(ox, oy, hx, hy, height)`` in world coordinates."""
    if not obstacles:
        return (0.0, 0.0, 0.0, 2.0, 0.0)
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cy, sy = math.cos(yaw), math.sin(yaw)

    h_l = 0.0
    h_c = 0.0
    h_r = 0.0
    best_d = 2.0
    best_y = 0.0
    for ox, oy, hx, hy, h in obstacles:
        rx = ox - x
        ry = oy - y
        dx = cy * rx + sy * ry
        dy = -sy * rx + cy * ry
        front_d = dx - hx
        back_d = dx + hx
        # Check if obstacle intersects forward ego strip [0.02, 0.85] m ahead
        if back_d > 0.02 and front_d < 0.85:
            if abs(dy - 0.20) <= hy + 0.09:
                h_l = max(h_l, h)
            if abs(dy) <= hy + 0.11:
                h_c = max(h_c, h)
            if abs(dy + 0.20) <= hy + 0.09:
                h_r = max(h_r, h)
        # Nearest upcoming obstacle within path corridor
        if back_d > -0.05 and front_d < best_d and abs(dy) <= hy + 0.45:
            best_d = max(0.0, front_d)
            best_y = 0.0 if hy >= 0.45 else dy
    return (
        float(h_l),
        float(h_c),
        float(h_r),
        float(np.clip(best_d, 0.0, 2.0)),
        float(np.clip(best_y, -1.0, 1.0)),
    )


def depth_to_terrain(
    depth: np.ndarray, trunk_z: float = 0.30, fovy_deg: float = 62.0
) -> Tuple[float, float, float, float, float]:
    """Color-free 3D pinhole projection from Go2's nose depth camera (front_cam)
    into the 5-D egocentric terrain height-strip ``(h_L, h_C, h_R, d_obs, y_obs)``."""
    h_px, w_px = depth.shape
    f = 0.5 * h_px / math.tan(math.radians(fovy_deg) * 0.5)
    v, u = np.mgrid[0:h_px, 0:w_px]
    xc = ((u - (w_px - 1) * 0.5) / f) * depth
    yc = (((h_px - 1) * 0.5 - v) / f) * depth
    zc = -depth
    # front_cam pose relative to trunk: pos=(0.21, 0, 0.02), xyaxes=(0,-1,0; 0.28,0,0.96)
    x_ego = 0.21 + 0.28 * yc - 0.96 * zc
    y_ego = -xc
    z_ego = (trunk_z + 0.02) + 0.96 * yc + 0.28 * zc
    mask = (
        (depth > 0.10)
        & (depth < 2.2)
        & (x_ego > 0.15)
        & (x_ego < 1.35)
        & (z_ego > 0.012)
        & (z_ego < 0.35)
    )
    if not np.any(mask):
        return (0.0, 0.0, 0.0, 2.0, 0.0)
    xe, ye, ze = x_ego[mask], y_ego[mask], z_ego[mask]
    near = xe < 1.05

    def _strip(y0: float, y1: float) -> float:
        m = near & (ye >= y0) & (ye <= y1)
        return float(np.percentile(ze[m], 90)) if np.count_nonzero(m) >= 3 else 0.0

    h_l = _strip(0.10, 0.35)
    h_c = _strip(-0.14, 0.14)
    h_r = _strip(-0.35, -0.10)
    corridor = np.abs(ye) < 0.45
    if np.any(corridor):
        d_obs = float(np.percentile(xe[corridor], 5))
        close = corridor & (xe <= d_obs + 0.20)
        y_span = (
            float(np.max(ye[close]) - np.min(ye[close])) if np.count_nonzero(close) >= 3 else 0.0
        )
        y_obs = 0.0 if y_span > 0.55 else float(np.median(ye[close]))
    else:
        d_obs, y_obs = 2.0, 0.0
    return (
        float(h_l),
        float(h_c),
        float(h_r),
        float(np.clip(d_obs, 0.0, 2.0)),
        float(np.clip(y_obs, -1.0, 1.0)),
    )


def sample_go2_obstacles(
    rng: np.random.Generator,
) -> Tuple[Tuple[float, float, float, float, float], ...]:
    """Generate a randomized course of alternating low curb steps (2.4-3.0 cm,
    require high_step) and tall narrow crates (16-20 cm, require sidestep) along
    x in [0.54, 2.0] m."""
    obs_list = []
    x_cur = float(rng.uniform(0.54, 0.66))
    first_curb = bool(rng.integers(0, 2) == 0)
    for i in range(3):
        is_curb = (i % 2 == 0) if first_curb else (i % 2 == 1)
        if is_curb:
            h = float(rng.uniform(0.024, 0.030))
            obs_list.append((x_cur, 0.0, 0.06, 0.85, h))
        else:
            h = float(rng.uniform(0.16, 0.20))
            oy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0, 0.08))
            obs_list.append((x_cur, oy, 0.08, 0.14, h))
        x_cur += float(rng.uniform(0.60, 0.72))
    return tuple(obs_list)


def go2_mode(obs: np.ndarray, z_thresh: float = 0.25) -> int:
    """Regime selector: 0 = nominal upright trot, 1 = low/tilted/recovery."""
    z = float(obs[0])
    qw = abs(float(obs[1]))
    return 0 if (z >= z_thresh and qw >= 0.88) else 1


def _phi(obs: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = np.empty(OBS_DIM + ACT_DIM + 1, dtype=np.float64)
    out[:OBS_DIM] = obs
    out[OBS_DIM : OBS_DIM + ACT_DIM] = u
    out[-1] = 1.0
    return out


@dataclass
class DistilledGo2Model:
    hybrid: HybridODEModel
    u_max: float = 1.0
    dt: float = DT
    init_obs_mean: np.ndarray = field(default_factory=lambda: np.zeros(OBS_DIM, dtype=np.float64))
    init_obs_std: np.ndarray = field(
        default_factory=lambda: np.full(OBS_DIM, 0.03, dtype=np.float64)
    )
    meta: Dict = field(default_factory=dict)

    def mode(self, obs: np.ndarray) -> int:
        return go2_mode(obs)

    def step(
        self,
        obs: np.ndarray,
        u: np.ndarray,
        b_scales: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        u_vec = np.clip(np.asarray(u, dtype=np.float64).reshape(ACT_DIM), -self.u_max, self.u_max)
        if b_scales is not None:
            u_vec = u_vec * np.asarray(b_scales, dtype=np.float64).reshape(ACT_DIM)
        m = self.mode(obs)
        if m not in self.hybrid._W:
            m = next(iter(self.hybrid._W))
        nobs = obs + self.hybrid.predict_delta(_phi(obs, u_vec), m)
        nobs[0] = float(np.clip(nobs[0], 0.05, 0.55))
        qn = float(np.linalg.norm(nobs[1:5]))
        nobs[1:5] = nobs[1:5] / qn if qn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
        nobs[5:17] = np.clip(nobs[5:17], GO2_Q_MIN, GO2_Q_MAX)
        nobs[17:20] = np.clip(nobs[17:20], -3.0, 3.0)
        nobs[20:23] = np.clip(nobs[20:23], -6.0, 6.0)
        nobs[23:35] = np.clip(nobs[23:35], -14.0, 14.0)
        # Advance deterministic gait oscillator phase cleanly
        phi_now = math.atan2(float(obs[35]), float(obs[36])) + 2.0 * math.pi * GAIT_HZ * self.dt
        nobs[35] = math.sin(phi_now)
        nobs[36] = math.cos(phi_now)
        return nobs

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hybrid": self.hybrid.to_dict(),
            "u_max": float(self.u_max),
            "dt": float(self.dt),
            "init_obs_mean": self.init_obs_mean.tolist(),
            "init_obs_std": self.init_obs_std.tolist(),
            "meta": self.meta,
        }
        p.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path) -> "DistilledGo2Model":
        raw = json.loads(Path(path).read_text())
        return cls(
            hybrid=HybridODEModel.from_dict(raw["hybrid"]),
            u_max=float(raw.get("u_max", 1.0)),
            dt=float(raw.get("dt", DT)),
            init_obs_mean=np.asarray(raw["init_obs_mean"], dtype=np.float64),
            init_obs_std=np.asarray(raw["init_obs_std"], dtype=np.float64),
            meta=dict(raw.get("meta", {})),
        )


class OnlineGo2Dynamics:
    """Passive 12-channel RLS leg actuator-gain identification for Unitree Go2."""

    def __init__(self, model: DistilledGo2Model):
        self.model = model
        self.rls = MultiChannelRLS.create(
            priors=[[1.0] for _ in range(ACT_DIM)],
            init_cov=0.04,
            lam=0.985,
            bounds=([0.75], [1.30]),
            min_excitation=4e-3,
        )
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_u: Optional[np.ndarray] = None
        self.updates = 0

    @property
    def b_scales(self) -> Tuple[float, ...]:
        return tuple(float(ch.theta[0]) for ch in self.rls.channels)

    def observe(self, state: Go2State) -> None:
        if self.prev_obs is not None and self.prev_u is not None:
            pred_nom = self.model.step(self.prev_obs, self.prev_u)
            pred_zero = self.model.step(self.prev_obs, np.zeros(ACT_DIM, dtype=np.float64))
            dqd_true = state.obs[23:35] - pred_zero[23:35]
            dqd_u = pred_nom[23:35] - pred_zero[23:35]
            for j in range(ACT_DIM):
                if abs(float(dqd_u[j])) > 4e-3:
                    self.rls.channels[j].update(
                        np.array([float(dqd_u[j])], dtype=np.float64),
                        float(dqd_true[j]),
                    )
            self.updates += 1
        self.prev_obs = state.obs.copy()

    def record_action(self, state: Go2State, u: np.ndarray) -> None:
        self.prev_obs = state.obs.copy()
        self.prev_u = np.asarray(u, dtype=np.float64).reshape(ACT_DIM).copy()


def go2_step_reward(obs: np.ndarray, u: np.ndarray) -> float:
    """Quadruped forward locomotion + upright posture + energy reward."""
    z = float(obs[0])
    qw = abs(float(obs[1]))
    vx = float(obs[17])
    vy = float(obs[18])
    wz = float(obs[22])
    r_fwd = 2.5 * vx
    r_alive = 0.8 if (z >= 0.19 and qw >= 0.72) else 0.0
    r_height = -3.0 * (z - 0.28) ** 2
    r_lat = -0.35 * (vy * vy) - 0.15 * (wz * wz)
    r_ctrl = -0.02 * float(np.dot(u, u))
    return float(r_fwd + r_alive + r_height + r_lat + r_ctrl)


def go2_is_fallen(obs: np.ndarray) -> bool:
    """True when trunk collapses onto floor or rolls/pitches past recovery limit."""
    return float(obs[0]) < 0.17 or abs(float(obs[1])) < 0.70


class BlockGo2World:
    """Ultra-fast pure-NumPy distilled 12-DOF Unitree Go2 world (>20,000 fps)
    with synthetic latency, payload/friction DR, push impulses, and exact snapshots."""

    def __init__(
        self,
        model: DistilledGo2Model,
        seed: int = 0,
        kind: str = "level",
        noisy: bool = False,
        max_steps: int = 250,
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
        self.b_scales = np.ones(ACT_DIM, dtype=np.float64)
        self._delay_steps = 0
        self._act_queue: list = []
        self.steps = 0
        self.score = 0.0
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.obstacles: Tuple[Tuple[float, float, float, float, float], ...] = ()
        self.terrain: Tuple[float, ...] = (0.0, 0.0, 0.0, 2.0, 0.0)
        self.instruction_text: str = ""
        self.instruction: Tuple[float, ...] = (0.0,) * INSTR_WIDTH
        self.style: Tuple[float, float, float] = DEFAULT_STYLE
        self._instr_intent: str = "default"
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
        return 100.0

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.obs = self.model.init_obs_mean.copy()
        self.obs[5:17] += self._rng.normal(0.0, 0.03, 12)
        self.obs[5:17] = np.clip(self.obs[5:17], GO2_Q_MIN, GO2_Q_MAX)
        self.obs[17:23] = self._rng.normal(0.0, 0.03, 6)
        if self.kind == "recover":
            # Start tilted / pushed sideways to train recovery choices
            self.obs[0] = float(self._rng.uniform(0.22, 0.27))
            self.obs[18] = float(self._rng.choice([-1.0, 1.0]) * self._rng.uniform(0.3, 0.7))
            self.obs[20] = float(self._rng.choice([-1.0, 1.0]) * self._rng.uniform(0.4, 0.9))

        if self.noisy:
            self.b_scales = self._rng.uniform(0.80, 1.20, ACT_DIM)
            self._delay_steps = int(self._rng.integers(0, 2))  # 0–20 ms delay DR
        else:
            self.b_scales = np.ones(ACT_DIM, dtype=np.float64)
            self._delay_steps = 0
        self._act_queue = [np.zeros(ACT_DIM, dtype=np.float64) for _ in range(self._delay_steps)]

        self.steps = 0
        self.score = 0.0
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.instruction_text = ""
        self.instruction = (0.0,) * INSTR_WIDTH
        self.style = DEFAULT_STYLE
        self._instr_intent = "default"
        if self.kind == "obstacles":
            self.obstacles = sample_go2_obstacles(self._rng)
        elif self.kind in ("instructed", "instructed_dir"):
            pool = (
                [
                    t
                    for t in GO2_INSTRUCTION_TEMPLATES
                    if t[1] in ("left", "right", "cautious", "high_step")
                ]
                if self.kind == "instructed_dir"
                else list(GO2_INSTRUCTION_TEMPLATES)
            )
            idx = int(self._rng.integers(0, len(pool)))
            text, intent = pool[idx]
            self.instruction_text = text
            self.instruction = tuple(float(v) for v in encode_instruction(text))
            self.style = encode_motor_style(text)
            self._instr_intent = intent
            if intent == "high_step":
                h = float(self._rng.uniform(0.024, 0.030))
                self.obstacles = ((float(self._rng.uniform(0.42, 0.62)), 0.0, 0.06, 0.85, h),)
            elif intent in ("left", "right"):
                oy = -0.04 if intent == "left" else 0.04
                self.obstacles = ((float(self._rng.uniform(0.50, 0.72)), oy, 0.08, 0.14, 0.18),)
            else:
                self.obstacles = ()
        else:
            self.obstacles = ()
        self.terrain = compute_ego_terrain(self.x_pos, self.y_pos, self.obs[1:5], self.obstacles)
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u_cmd = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        if self._delay_steps > 0:
            self._act_queue.append(u_cmd)
            u_eff = self._act_queue.pop(0)
        else:
            u_eff = u_cmd

        self.obs = self.model.step(self.obs, u_eff, b_scales=self.b_scales)
        if self.noisy:
            self.obs[17:23] += self._rng.normal(0.0, 0.02, 6)
            if self.steps > 0 and self.steps % 50 == 0:
                # Synthetic lateral push disturbance
                self.obs[18] += float(self._rng.choice([-1.0, 1.0]) * 0.25)

        # Lateral steering response from hip abduction commands (for sidestep obstacle avoidance)
        hip_mean = float(np.mean(u_eff[0::3]))
        if abs(hip_mean) > 0.06:
            self.obs[18] = float(np.clip(self.obs[18] + 0.16 * hip_mean, -1.2, 1.2))

        self.x_pos += float(self.obs[17]) * self.model.dt
        self.y_pos += float(self.obs[18]) * self.model.dt

        # Physical curb-trip & tall-box collision dynamics in BlockGo2World
        if self.obstacles:
            # High-step signature: stance calf extension + swing calf tuck spread
            calf_spread = float(np.max(u_eff[2::3]) - np.min(u_eff[2::3]))
            for ox, oy, hx, hy, h in self.obstacles:
                dx = ox - self.x_pos
                dy = oy - self.y_pos
                if h >= 0.08:
                    # Tall crate: colliding with front/side trunk stops robot and tips it
                    if abs(dx) < hx + 0.21 and abs(dy) < hy + 0.15:
                        self.obs[17] *= 0.08
                        self.obs[0] -= 0.045
                        self.obs[1] = max(0.55, self.obs[1] - 0.10)
                        self.x_pos = min(self.x_pos, ox - hx - 0.19)
                else:
                    # Low 2.5 cm curb: cleared cleanly by high_step (calf_spread > 0.28), else stub!
                    if -hx - 0.05 < dx < hx + 0.22 and abs(dy) < hy + 0.12:
                        if calf_spread < 0.28:
                            self.obs[17] *= 0.20
                            self.obs[0] -= 0.025
                            self.obs[1] = max(0.62, self.obs[1] - 0.06)
                            self.x_pos = min(self.x_pos, ox - hx - 0.16)
            self.terrain = compute_ego_terrain(
                self.x_pos, self.y_pos, self.obs[1:5], self.obstacles
            )
        else:
            self.terrain = (0.0, 0.0, 0.0, 2.0, 0.0)

        r = go2_step_reward(self.obs, u_eff)
        self.score += r
        # Instruction-conditioned progress for crisp Option 2 Stage 2 supervision
        if self._instr_intent == "left":
            prog_val = self.y_pos * 180.0 + self.x_pos * 10.0
        elif self._instr_intent == "right":
            prog_val = -self.y_pos * 180.0 + self.x_pos * 10.0
        elif self._instr_intent == "cautious":
            prog_val = (float(self.obs[0]) - 0.16) * 140.0 + self.x_pos * 12.0
        else:
            prog_val = self.x_pos * 25.0
        self.progress = max(self.progress, prog_val)
        self.steps += 1

        if go2_is_fallen(self.obs):
            self.died = True
            self.over = True
        elif self.steps >= self.max_steps:
            self.finished = True
            self.over = True
        return Step(self.over, self.died, self.finished)

    def snapshot(self) -> tuple:
        return (
            self.obs.copy(),
            self.b_scales.copy(),
            self._delay_steps,
            [a.copy() for a in self._act_queue],
            self.steps,
            self.score,
            self.x_pos,
            self.y_pos,
            self.obstacles,
            self.terrain,
            self.instruction_text,
            self.instruction,
            self.style,
            self._instr_intent,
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
            delay_steps,
            act_queue,
            self.steps,
            self.score,
            self.x_pos,
            self.y_pos,
            self.obstacles,
            self.terrain,
            self.instruction_text,
            self.instruction,
            self.style,
            self._instr_intent,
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
