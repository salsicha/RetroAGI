"""Realistic 12-DOF Unitree Go2 quadruped MuJoCo simulator with hardware PD
actuators, SafetyShield, 20 ms command delay, slippery terrain, payload mass,
and external lateral push impulses."""

import math
from typing import Optional

import mujoco
import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.robot_bridge import LatencyActionBuffer, SafetyLimits, SafetyShield

from .distilled_world import (
    ACT_DIM,
    DT,
    GAIT_HZ,
    GO2_ACT_SCALE,
    GO2_Q_MAX,
    GO2_Q_MIN,
    GO2_Q_STAND,
    OBS_DIM,
    compute_ego_terrain,
    go2_is_fallen,
    go2_step_reward,
    sample_go2_obstacles,
)

GO2_QD_MAX = np.full(ACT_DIM, 14.0, dtype=np.float64)
GO2_DU_MAX = np.full(ACT_DIM, 0.70, dtype=np.float64)


def _leg_xml(name: str, x: float, y: float) -> str:
    hip_y = 0.065 if y > 0 else -0.065
    return f"""
    <body name="{name}_hip" pos="{x} {y} 0">
      <inertial pos="0 0 0" mass="0.678" diaginertia="0.0005 0.0008 0.0005"/>
      <joint name="{name}_hip_j" axis="1 0 0" range="-0.80 0.80"/>
      <geom type="cylinder" fromto="-0.03 0 0 0.03 0 0" size="0.042" material="go2_dark"/>
      <body name="{name}_thigh" pos="0 {hip_y} 0">
        <inertial pos="0 0 -0.10" mass="1.152" diaginertia="0.005 0.005 0.001"/>
        <joint name="{name}_thigh_j" axis="0 1 0" range="-1.0 2.6"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.213" size="0.024" material="go2_white"/>
        <body name="{name}_calf" pos="0 0 -0.213">
          <inertial pos="0 0 -0.10" mass="0.24" diaginertia="0.002 0.002 0.0004"/>
          <joint name="{name}_calf_j" axis="0 1 0" range="-2.65 -0.80"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.213" size="0.016" material="go2_dark"/>
          <geom name="{name}_foot" type="sphere" pos="0 0 -0.213" size="0.022" contype="1" conaffinity="1" material="go2_foot" friction="0.95 0.01 0.001"/>
        </body>
      </body>
    </body>"""


UNITREE_GO2_MJCF = f"""
<mujoco model="unitree_go2">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="256" offheight="256"/>
  </visual>
  <default>
    <joint armature="0.02" damping="0.6" frictionloss="0.15"/>
    <geom contype="0" conaffinity="0" condim="4" friction="0.95 0.01 0.001"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".84 .86 .90" rgb2=".70 .74 .79" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="20 20" reflectance="0.05"/>
    <material name="go2_white" rgba="0.92 0.93 0.95 1"/>
    <material name="go2_dark" rgba="0.18 0.20 0.24 1"/>
    <material name="go2_foot" rgba="0.12 0.12 0.14 1"/>
    <material name="curb_mat" rgba="0.92 0.56 0.12 1"/>
    <material name="block_mat" rgba="0.82 0.18 0.18 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.0" dir="0 0 -1" diffuse="0.88 0.88 0.88"/>
    <geom name="floor" type="plane" pos="0 0 0" size="40 40 0.1" contype="1" conaffinity="1" material="floor_mat" friction="0.95 0.01 0.001"/>
    <geom name="obs_0" type="box" pos="10 0 -5" size="0.08 0.2 0.05" contype="1" conaffinity="1" material="curb_mat" friction="0.95 0.01 0.001"/>
    <geom name="obs_1" type="box" pos="10 0 -5" size="0.08 0.2 0.05" contype="1" conaffinity="1" material="block_mat" friction="0.95 0.01 0.001"/>
    <geom name="obs_2" type="box" pos="10 0 -5" size="0.08 0.2 0.05" contype="1" conaffinity="1" material="curb_mat" friction="0.95 0.01 0.001"/>
    <geom name="obs_3" type="box" pos="10 0 -5" size="0.08 0.2 0.05" contype="1" conaffinity="1" material="block_mat" friction="0.95 0.01 0.001"/>
    <body name="trunk" pos="0 0 0.34">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="6.92" diaginertia="0.035 0.095 0.11"/>
      <geom name="trunk_box" type="box" size="0.19 0.095 0.055" contype="1" conaffinity="1" material="go2_white"/>
      <camera name="track_cam" mode="trackcom" pos="0.2 -1.25 0.45" xyaxes="1 0 0 0 0.30 0.95" fovy="45"/>
      <camera name="front_cam" pos="0.21 0 0.02" xyaxes="0 -1 0 0.28 0 0.96" fovy="62"/>
      {_leg_xml("FL", 0.193, 0.055)}
      {_leg_xml("FR", 0.193, -0.055)}
      {_leg_xml("RL", -0.193, 0.055)}
      {_leg_xml("RR", -0.193, -0.055)}
    </body>
  </worldbody>
  <actuator>
    <motor joint="FL_hip_j" ctrlrange="-23.7 23.7"/>
    <motor joint="FL_thigh_j" ctrlrange="-23.7 23.7"/>
    <motor joint="FL_calf_j" ctrlrange="-35.5 35.5"/>
    <motor joint="FR_hip_j" ctrlrange="-23.7 23.7"/>
    <motor joint="FR_thigh_j" ctrlrange="-23.7 23.7"/>
    <motor joint="FR_calf_j" ctrlrange="-35.5 35.5"/>
    <motor joint="RL_hip_j" ctrlrange="-23.7 23.7"/>
    <motor joint="RL_thigh_j" ctrlrange="-23.7 23.7"/>
    <motor joint="RL_calf_j" ctrlrange="-35.5 35.5"/>
    <motor joint="RR_hip_j" ctrlrange="-23.7 23.7"/>
    <motor joint="RR_thigh_j" ctrlrange="-23.7 23.7"/>
    <motor joint="RR_calf_j" ctrlrange="-35.5 35.5"/>
  </actuator>
</mujoco>
"""


def make_go2_safety_limits() -> SafetyLimits:
    """Hardware-grade Unitree Go2 safety envelope in normalized action space."""
    return SafetyLimits(
        q_min=GO2_Q_MIN,
        q_max=GO2_Q_MAX,
        qd_max=GO2_QD_MAX,
        u_max=np.ones(ACT_DIM, dtype=np.float64),
        du_max=GO2_DU_MAX,
        q_margin=0.06,
        boundary_kd=0.25,
    )


def go2_cpg_trot_action(
    obs: np.ndarray,
    *,
    stride_amp: float = 0.30,
    rng: Optional[np.random.Generator] = None,
    noise_std: float = 0.0,
) -> np.ndarray:
    """Diagonal-trot CPG controller used ONLY to record realistic offline robot
    locomotion logs before Stage 1 100%-offline distillation."""
    qw, qx, qy, qz = float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
    roll = 2.0 * (qw * qx + qy * qz)
    pitch = 2.0 * (qw * qy - qz * qx)
    vy = float(obs[18])
    wz = float(obs[22])
    phi = math.atan2(float(obs[35]), float(obs[36]))

    dq = np.zeros(ACT_DIM, dtype=np.float64)
    for leg_i, ph in enumerate((phi, phi + math.pi, phi + math.pi, phi)):
        s = math.sin(ph)
        c = math.cos(ph)
        lift = max(0.0, s)
        dq[leg_i * 3 + 0] = -0.50 * roll - 0.12 * vy
        dq[leg_i * 3 + 1] = (
            stride_amp * c - 0.14 * lift - 0.40 * pitch - 0.08 * (wz if leg_i % 2 == 0 else -wz)
        )
        dq[leg_i * 3 + 2] = -0.40 * lift + 0.08 * c
    u = np.clip(dq / GO2_ACT_SCALE, -1.0, 1.0)
    if rng is not None and noise_std > 0.0:
        u = np.clip(u + rng.normal(0.0, noise_std, ACT_DIM), -1.0, 1.0)
    return u.astype(np.float32)


class UnitreeGo2World:
    """Realistic 12-DOF Unitree Go2 quadruped environment with PD motor servos,
    SafetyShield, 20 ms latency, payload/slippery terrain, and push impulses."""

    def __init__(
        self,
        level: str = "Standard",
        seed: int = 0,
        max_steps: int = 250,
        use_safety_shield: bool = True,
    ):
        self.level = level
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(self.seed)

        self.model = mujoco.MjModel.from_xml_string(UNITREE_GO2_MJCF)
        self.data = mujoco.MjData(self.model)
        self.trunk_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.obs_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}") for i in range(4)
        ]

        self.delay_steps = 0
        self.pd_kp = 55.0
        self.pd_kd = 1.8
        self.torque_droop = 1.0
        self.push_force = 0.0
        self.obstacles: tuple = ()
        self.terrain: tuple = (0.0, 0.0, 0.0, 2.0, 0.0)

        if level == "HardwareReal":
            self.delay_steps = 1  # 20 ms IMU + command transport latency at 50 Hz
            self.torque_droop = 0.90  # -10% actuator gain droop
            self.model.dof_damping[6:] *= 1.25
            self.model.dof_frictionloss[6:] *= 1.35
        elif level == "SlipperyPush":
            self.delay_steps = 1  # 20 ms latency
            self.torque_droop = 0.88  # -12% droop
            self.push_force = 22.0  # 22 N lateral push impulses every 50 steps!
            self.model.geom_friction[self.floor_gid, 0] = 0.45
            self.model.body_mass[self.trunk_id] *= 1.25  # +1.7 kg backpack payload
            self.model.body_inertia[self.trunk_id] *= 1.25
            self.model.dof_damping[6:] *= 1.25
            mujoco.mj_setConst(self.model, self.data)
        elif level == "ObstacleCourse":
            self.delay_steps = 1  # 20 ms hardware latency
            self.torque_droop = 0.94  # realistic actuator droop on uneven obstacle course
            self.model.dof_damping[6:] *= 1.15

        self.shield = SafetyShield(make_go2_safety_limits()) if use_safety_shield else None
        self.latency_buf = LatencyActionBuffer(ACT_DIM, delay_steps=self.delay_steps)
        self._renderer: Optional[mujoco.Renderer] = None
        self._front_renderer: Optional[mujoco.Renderer] = None

        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.steps = 0
        self.score = 0.0
        self.x_pos = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    @property
    def qpos_arm(self) -> np.ndarray:
        return self.data.qpos[7:].copy()

    @property
    def qvel_arm(self) -> np.ndarray:
        return self.data.qvel[6:].copy()

    def _read_obs(self) -> np.ndarray:
        phi = 2.0 * math.pi * GAIT_HZ * (self.steps * DT)
        z = float(self.data.qpos[2])
        quat = self.data.qpos[3:7].copy()
        q = self.data.qpos[7:].copy()
        lin_v = self.data.qvel[:3].copy()
        ang_v = self.data.qvel[3:6].copy()
        qd = self.data.qvel[6:].copy()
        return np.concatenate(
            [[z], quat, q, lin_v, ang_v, qd, [math.sin(phi), math.cos(phi)]]
        ).astype(np.float64)

    def render(self, size: int = 160) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=size, width=size)
        self._renderer.update_scene(self.data, camera="track_cam")
        return self._renderer.render().copy()

    def render_front_depth(self, size: int = 64) -> np.ndarray:
        """Render forward egocentric depth map (meters) from Go2's nose camera."""
        if self._front_renderer is None:
            self._front_renderer = mujoco.Renderer(self.model, height=size, width=size)
            self._front_renderer.enable_depth_rendering()
        self._front_renderer.update_scene(self.data, camera="front_cam")
        return self._front_renderer.render().copy()

    def _apply_obstacles(self) -> None:
        for i, gid in enumerate(self.obs_gids):
            if i < len(self.obstacles):
                ox, oy, hx, hy, h = self.obstacles[i]
                self.model.geom_pos[gid] = [ox, oy, 0.5 * h]
                self.model.geom_size[gid] = [hx, hy, 0.5 * h]
                self.model.geom_rgba[gid] = (
                    [0.82, 0.18, 0.18, 1.0] if h >= 0.10 else [0.92, 0.56, 0.12, 1.0]
                )
            else:
                self.model.geom_pos[gid] = [10.0, 0.0, -5.0]
                self.model.geom_size[gid] = [0.05, 0.05, 0.05]

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.obstacles = sample_go2_obstacles(self._rng) if self.level == "ObstacleCourse" else ()
        self._apply_obstacles()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0.0, 0.0, 0.32]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:] = np.clip(
            GO2_Q_STAND + self._rng.normal(0.0, 0.02, ACT_DIM), GO2_Q_MIN + 0.05, GO2_Q_MAX - 0.05
        )
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if self.shield is not None:
            self.shield.reset()
        self.latency_buf.reset()

        self.steps = 0
        self.obs = self._read_obs()
        self.terrain = compute_ego_terrain(
            float(self.data.qpos[0]), float(self.data.qpos[1]), self.data.qpos[3:7], self.obstacles
        )
        self.score = 0.0
        self.x_pos = 0.0
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        return self.obs.copy()

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)

        u_raw = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        if self.shield is not None:
            u_safe = self.shield.filter(u_raw, self.qpos_arm, self.qvel_arm)
        else:
            u_safe = np.clip(u_raw, -1.0, 1.0)

        u_del = self.latency_buf.push_and_pop(u_safe)
        q_des = np.clip(
            GO2_Q_STAND + u_del.astype(np.float64) * GO2_ACT_SCALE, GO2_Q_MIN, GO2_Q_MAX
        )

        # Apply brief external lateral push impulse on SlipperyPush every 50 steps (for 4 steps = 80 ms)
        self.data.xfrc_applied[self.trunk_id, :] = 0.0
        if self.push_force > 0.0 and self.steps > 20 and (self.steps % 50) < 4:
            sign = 1.0 if ((self.steps // 50) % 2 == 0) else -1.0
            self.data.xfrc_applied[self.trunk_id, 1] = sign * self.push_force

        for _ in range(5):
            tau = self.torque_droop * (
                self.pd_kp * (q_des - self.data.qpos[7:]) - self.pd_kd * self.data.qvel[6:]
            )
            self.data.ctrl[:] = np.clip(
                tau, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
            )
            mujoco.mj_step(self.model, self.data)

        self.steps += 1
        self.obs = self._read_obs()
        self.terrain = compute_ego_terrain(
            float(self.data.qpos[0]), float(self.data.qpos[1]), self.data.qpos[3:7], self.obstacles
        )
        r = go2_step_reward(self.obs, u_safe.astype(np.float64))
        self.score += r
        self.x_pos = float(self.data.qpos[0])
        self.progress = max(self.progress, self.x_pos * 25.0)

        if go2_is_fallen(self.obs):
            self.died = True
            self.over = True
        elif self.steps >= self.max_steps:
            self.finished = True
            self.over = True
        return Step(self.over, self.died, self.finished)

    def close(self) -> None:
        for r in (self._renderer, self._front_renderer):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
        self._renderer = None
        self._front_renderer = None
