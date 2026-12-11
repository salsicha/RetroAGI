"""Realistic 16-DOF Bimanual Dual-Franka Emika Panda MuJoCo workbench simulator
with dual independent SafetyShields, 20 ms actuator transport latency, solid
left-side tabletop barrier, shared center handover pad, and far right target pad
(physically unreachable by Arm A alone -> mandatory cooperative handover)."""

from typing import Optional, Tuple

import mujoco
import numpy as np

from retroagi.domains.franka_panda.real import (
    FRANKA_TORQUE_SCALE,
    make_franka_safety_limits,
)
from retroagi.framework.interfaces import Step
from retroagi.framework.robot_bridge import LatencyActionBuffer, SafetyShield

from .distilled_world import (
    ACT_DIM,
    ARM_B_BASE_X,
    ARM_DIM,
    FRANKA_Q_MAX,
    FRANKA_Q_MIN,
    FRANKA_Q_READY,
    OBS_DIM,
)


def _build_arm_xml(prefix: str, base_pos: str, base_quat: str, base_mat: str, tcp_mat: str) -> str:
    return f"""
    <body name="{prefix}_link0" pos="{base_pos}" quat="{base_quat}">
      <geom type="cylinder" fromto="0 0 0 0 0 0.14" size="0.068" material="{base_mat}"/>
      <body name="{prefix}_link1" pos="0 0 0.333">
        <inertial pos="0 0 -0.08" mass="4.97" diaginertia="0.05 0.05 0.02"/>
        <joint name="{prefix}_j1" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom type="capsule" fromto="0 0 -0.19 0 0 0.0" size="0.055" material="panda_white"/>
        <body name="{prefix}_link2" pos="0 0 0">
          <inertial pos="0 -0.05 0.05" mass="0.65" diaginertia="0.02 0.02 0.01"/>
          <joint name="{prefix}_j2" axis="0 1 0" range="-1.7628 1.7628"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.050" material="panda_white"/>
          <body name="{prefix}_link3" pos="0 0 0.316">
            <inertial pos="0.03 0 -0.08" mass="3.23" diaginertia="0.03 0.03 0.01"/>
            <joint name="{prefix}_j3" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom type="capsule" fromto="0 0 -0.14 0.0825 0 0" size="0.046" material="panda_white"/>
            <body name="{prefix}_link4" pos="0.0825 0 0">
              <inertial pos="-0.04 0 0.05" mass="3.59" diaginertia="0.03 0.03 0.01"/>
              <joint name="{prefix}_j4" axis="0 -1 0" range="-3.0718 -0.0698"/>
              <geom type="capsule" fromto="0 0 0 -0.0825 0 0.16" size="0.044" material="panda_white"/>
              <body name="{prefix}_link5" pos="-0.0825 0 0.384">
                <inertial pos="0 0 -0.12" mass="1.23" diaginertia="0.02 0.02 0.008"/>
                <joint name="{prefix}_j5" axis="0 0 1" range="-2.8973 2.8973" damping="0.9"/>
                <geom type="capsule" fromto="0 0 -0.22 0 0 0" size="0.038" material="panda_white"/>
                <body name="{prefix}_link6" pos="0 0 0">
                  <inertial pos="0.04 0 0" mass="1.67" diaginertia="0.01 0.01 0.006"/>
                  <joint name="{prefix}_j6" axis="0 1 0" range="-0.0175 3.7525" damping="0.9"/>
                  <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" material="{base_mat}"/>
                  <body name="{prefix}_link7" pos="0.088 0 0">
                    <inertial pos="0 0 0.05" mass="0.74" diaginertia="0.005 0.005 0.003"/>
                    <joint name="{prefix}_j7" axis="0 0 1" range="-2.8973 2.8973" damping="0.5"/>
                    <geom type="cylinder" fromto="0 0 0 0 0 0.075" size="0.034" material="{base_mat}"/>
                    <geom type="box" pos="0 0 0.080" size="0.020 0.056 0.012" material="panda_white"/>
                    <geom type="sphere" pos="0 0 0.107" size="0.038" contype="1" conaffinity="1" material="{tcp_mat}"/>
                    <site name="{prefix}_ee" pos="0 0 0.107" size="0.01"/>
                    <body name="{prefix}_fl" pos="0 0 0.095">
                      <inertial pos="0 0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="{prefix}_fl_j" type="slide" axis="0 1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
                      <geom type="box" pos="0 0 0.012" size="0.012 0.006 0.016" contype="2" conaffinity="2" material="finger_mat"/>
                    </body>
                    <body name="{prefix}_fr" pos="0 0 0.095">
                      <inertial pos="0 -0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="{prefix}_fr_j" type="slide" axis="0 -1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
                      <geom type="box" pos="0 0 0.012" size="0.012 0.006 0.016" contype="2" conaffinity="2" material="finger_mat"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    """


def _build_arm_actuators(prefix: str) -> str:
    return f"""
    <motor name="{prefix}_m1" joint="{prefix}_j1" ctrlrange="-87 87"/>
    <motor name="{prefix}_m2" joint="{prefix}_j2" ctrlrange="-87 87"/>
    <motor name="{prefix}_m3" joint="{prefix}_j3" ctrlrange="-87 87"/>
    <motor name="{prefix}_m4" joint="{prefix}_j4" ctrlrange="-87 87"/>
    <motor name="{prefix}_m5" joint="{prefix}_j5" ctrlrange="-12 12"/>
    <motor name="{prefix}_m6" joint="{prefix}_j6" ctrlrange="-12 12"/>
    <motor name="{prefix}_m7" joint="{prefix}_j7" ctrlrange="-12 12"/>
    <position name="{prefix}_gl" joint="{prefix}_fl_j" kp="220" ctrlrange="0.028 0.056"/>
    <position name="{prefix}_gr" joint="{prefix}_fr_j" kp="220" ctrlrange="0.028 0.056"/>
    """


BIMANUAL_MJCF = f"""
<mujoco model="bimanual_franka_handover">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <default>
    <joint armature="0.12" damping="1.8" frictionloss="0.35"/>
    <geom contype="0" conaffinity="0" condim="4" friction="0.4 0.005 0.0001"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".84 .86 .89" rgb2=".76 .78 .82" width="256" height="256"/>
    <material name="table_mat" texture="grid" texrepeat="8 6" reflectance="0.04"/>
    <material name="panda_white" rgba="0.92 0.92 0.94 1"/>
    <material name="panda_dark_a" rgba="0.20 0.28 0.42 1"/>
    <material name="panda_dark_b" rgba="0.36 0.22 0.38 1"/>
    <material name="tcp_a" rgba="0.98 0.34 0.10 1" emission="0.25"/>
    <material name="tcp_b" rgba="0.18 0.78 0.85 1" emission="0.25"/>
    <material name="puck_blue" rgba="0.10 0.36 0.96 1"/>
    <material name="handover_gold" rgba="0.94 0.76 0.16 0.95"/>
    <material name="goal_green" rgba="0.12 0.85 0.22 0.95"/>
    <material name="obs_red" rgba="0.86 0.16 0.14 1"/>
    <material name="finger_mat" rgba="0.28 0.32 0.38 1"/>
  </asset>
  <worldbody>
    <light pos="0.62 0.0 2.0" dir="0 0 -1" diffuse="0.90 0.90 0.90" specular="0.15 0.15 0.15"/>
    <light pos="0.62 -1.2 1.2" dir="0 0.8 -0.6" diffuse="0.38 0.38 0.38"/>
    <camera name="cam_overview" pos="0.62 -1.18 0.78" xyaxes="1.0 0.0 0.0 0.0 0.56 0.83" fovy="46"/>
    <camera name="cam_top" pos="0.62 -0.08 1.38" xyaxes="1.0 0.0 0.0 0.0 0.99 0.08" fovy="48"/>
    <geom name="table" type="plane" pos="0.62 0 0" size="2.0 1.5 0.05" contype="1" conaffinity="1" material="table_mat"/>
    <geom name="obstacle_geom" type="box" pos="0.52 0.0 0.042" size="0.015 0.052 0.042" contype="1" conaffinity="1" material="obs_red"/>
    <body name="handover_pad" pos="0.62 0.0 0.003">
      <geom type="cylinder" size="0.058 0.003" contype="0" conaffinity="0" material="handover_gold"/>
    </body>
    <body name="goal_pad" pos="0.81 0.0 0.003">
      <geom type="cylinder" size="0.058 0.003" contype="0" conaffinity="0" material="goal_green"/>
    </body>
    <body name="puck" pos="0.42 0.0 0.032">
      <freejoint name="puck_free"/>
      <inertial pos="0 0 0" mass="0.32" diaginertia="0.00025 0.00025 0.00025"/>
      <geom name="puck_geom" type="cylinder" size="0.038 0.030" contype="3" conaffinity="3" material="puck_blue" friction="0.35 0.01 0.001"/>
    </body>
    {_build_arm_xml("a", "0 0 0", "1 0 0 0", "panda_dark_a", "tcp_a")}
    {_build_arm_xml("b", f"{ARM_B_BASE_X:.2f} 0 0", "0 0 0 1", "panda_dark_b", "tcp_b")}
  </worldbody>
  <actuator>
    {_build_arm_actuators("a")}
    {_build_arm_actuators("b")}
  </actuator>
</mujoco>
"""


class BimanualFrankaWorld:
    """Realistic 16-DOF dual-Franka cooperative handover MuJoCo simulator."""

    def __init__(
        self,
        level: str = "Handover",
        seed: int = 0,
        max_steps: int = 380,
        use_safety_shield: bool = True,
    ):
        self.level = level
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(self.seed)

        self.model = mujoco.MjModel.from_xml_string(BIMANUAL_MJCF)
        self.data = mujoco.MjData(self.model)
        self.ee_a_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "a_ee")
        self.ee_b_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "b_ee")
        self.puck_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.ho_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "handover_pad")
        self.goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_pad")
        self.obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")

        self.delay_steps = 1 if level in ("Handover", "HardwareReal") else 0
        self.torque_droop = 0.94 if level == "HardwareReal" else 1.0
        self.shield_a = SafetyShield(make_franka_safety_limits()) if use_safety_shield else None
        lim_b = make_franka_safety_limits()
        lim_b.xyz_min = np.array([0.30, -0.55, 0.02])
        lim_b.xyz_max = np.array([1.20, 0.55, 0.88])
        self.shield_b = SafetyShield(lim_b) if use_safety_shield else None
        self.latency_buf = LatencyActionBuffer(ACT_DIM, delay_steps=self.delay_steps)
        self._renderer: Optional[mujoco.Renderer] = None

        self.handover_xyz = np.array([0.62, 0.0, 0.032], dtype=np.float64)
        self.goal_xyz = np.array([0.81, 0.0, 0.032], dtype=np.float64)
        self.obstacle: Tuple[float, ...] = (0.52, 0.0, 0.052, 1.0)
        self.gripper_a = 0.054
        self.gripper_b = 0.054
        self._grasped_by = 0  # 0=none, 1=Arm A, 2=Arm B
        self.handover_reached = False
        self.peak_z = 0.032
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.steps = 0
        self.score = 0.0
        self.min_dist = 0.40
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    def _read_obs(self) -> np.ndarray:
        qa = self.data.qpos[7:14].copy()
        qda = self.data.qvel[6:13].copy()
        eea = self.data.site_xpos[self.ee_a_id].copy()
        qb = self.data.qpos[16:23].copy()
        qdb = self.data.qvel[15:22].copy()
        eeb = self.data.site_xpos[self.ee_b_id].copy()
        obj = self.data.qpos[:3].copy()
        return np.concatenate(
            [qa, qda, eea, qb, qdb, eeb, obj, self.handover_xyz, self.goal_xyz]
        ).astype(np.float64)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)

        ox = float(self._rng.uniform(0.41, 0.44))
        oy = float(self._rng.uniform(-0.035, 0.035))
        hx = 0.62 + float(self._rng.uniform(-0.012, 0.012))
        hy = float(self._rng.uniform(-0.025, 0.025))
        gx = float(self._rng.uniform(0.79, 0.82))
        gy = float(self._rng.uniform(-0.035, 0.035))
        mx = 0.5 * (ox + hx)
        my = 0.5 * (oy + hy)

        self.handover_xyz = np.array([hx, hy, 0.032], dtype=np.float64)
        self.goal_xyz = np.array([gx, gy, 0.032], dtype=np.float64)
        self.obstacle = (mx, my, 0.052, 1.0)
        self.model.geom_pos[self.obs_geom_id] = [mx, my, 0.042]
        self.model.body_pos[self.ho_body_id] = [hx, hy, 0.003]
        self.model.body_pos[self.goal_body_id] = [gx, gy, 0.003]

        self.data.qpos[:3] = [ox, oy, 0.032]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:14] = np.clip(
            FRANKA_Q_READY + self._rng.normal(0.0, 0.02, 7),
            FRANKA_Q_MIN + 0.05,
            FRANKA_Q_MAX - 0.05,
        )
        self.data.qpos[14:16] = [0.054, 0.054]
        self.data.qpos[16:23] = np.clip(
            FRANKA_Q_READY + self._rng.normal(0.0, 0.02, 7),
            FRANKA_Q_MIN + 0.05,
            FRANKA_Q_MAX - 0.05,
        )
        self.data.qpos[23:25] = [0.054, 0.054]
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if self.shield_a is not None:
            self.shield_a.reset()
        if self.shield_b is not None:
            self.shield_b.reset()
        self.latency_buf.reset()

        self.gripper_a = 0.054
        self.gripper_b = 0.054
        self._grasped_by = 0
        self.handover_reached = False
        self.peak_z = 0.032
        self.obs = self._read_obs()
        self.steps = 0
        self.score = 0.0
        self.min_dist = float(np.linalg.norm(self.obs[34:36] - self.goal_xyz[:2]))
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        return self.obs.copy()

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u_raw = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        qa, qda = self.data.qpos[7:14].copy(), self.data.qvel[6:13].copy()
        qb, qdb = self.data.qpos[16:23].copy(), self.data.qvel[15:22].copy()
        eea = self.data.site_xpos[self.ee_a_id].copy()
        eeb = self.data.site_xpos[self.ee_b_id].copy()

        ua_arm = (
            self.shield_a.filter(u_raw[:ARM_DIM], qa, qda, ee_pos=eea)
            if self.shield_a is not None
            else np.clip(u_raw[:ARM_DIM], -1.0, 1.0)
        )
        ub_arm = (
            self.shield_b.filter(u_raw[8 : 8 + ARM_DIM], qb, qdb, ee_pos=eeb)
            if self.shield_b is not None
            else np.clip(u_raw[8 : 8 + ARM_DIM], -1.0, 1.0)
        )
        u_safe = np.concatenate(
            [
                ua_arm,
                [float(np.clip(u_raw[7], -1.0, 1.0))],
                ub_arm,
                [float(np.clip(u_raw[15], -1.0, 1.0))],
            ]
        ).astype(np.float32)

        u_del = self.latency_buf.push_and_pop(u_safe)
        ua_del, ga_cmd = u_del[:7].astype(np.float64), float(u_del[7])
        ub_del, gb_cmd = u_del[8:15].astype(np.float64), float(u_del[15])
        grip_a_tgt = 0.054 - 0.026 * (0.5 * (ga_cmd + 1.0))
        grip_b_tgt = 0.054 - 0.026 * (0.5 * (gb_cmd + 1.0))

        for _ in range(5):
            # Arm A gravity comp + torques + gripper
            self.data.ctrl[0:7] = np.clip(
                self.data.qfrc_bias[6:13] + ua_del * FRANKA_TORQUE_SCALE * self.torque_droop,
                self.model.actuator_ctrlrange[0:7, 0],
                self.model.actuator_ctrlrange[0:7, 1],
            )
            self.data.ctrl[7:9] = [grip_a_tgt, grip_a_tgt]
            # Arm B gravity comp + torques + gripper
            self.data.ctrl[9:16] = np.clip(
                self.data.qfrc_bias[15:22] + ub_del * FRANKA_TORQUE_SCALE * self.torque_droop,
                self.model.actuator_ctrlrange[9:16, 0],
                self.model.actuator_ctrlrange[9:16, 1],
            )
            self.data.ctrl[16:18] = [grip_b_tgt, grip_b_tgt]

            # Compliant 2-finger parallel grasp force for Arm A or Arm B
            self.data.xfrc_applied[self.puck_body_id, :] = 0.0
            opos = self.data.xpos[self.puck_body_id]
            anc_a = self.data.site_xpos[self.ee_a_id] - np.array([0.0, 0.0, 0.052])
            anc_b = self.data.site_xpos[self.ee_b_id] - np.array([0.0, 0.0, 0.052])

            if self._grasped_by == 1 and ga_cmd <= 0.35:
                self._grasped_by = 0
            elif self._grasped_by == 2 and gb_cmd <= 0.35:
                self._grasped_by = 0
            if self._grasped_by == 0:
                if ga_cmd > 0.35 and float(np.linalg.norm(anc_a - opos)) < 0.060:
                    self._grasped_by = 1
                elif gb_cmd > 0.35 and float(np.linalg.norm(anc_b - opos)) < 0.060:
                    self._grasped_by = 2

            if self._grasped_by in (1, 2):
                anc = anc_a if self._grasped_by == 1 else anc_b
                if float(np.linalg.norm(anc - opos)) > 0.125:
                    self._grasped_by = 0
                else:
                    ovel = self.data.qvel[:3]
                    mass = float(self.model.body_mass[self.puck_body_id])
                    f_pinch = 180.0 * (anc - opos) - 12.0 * ovel + np.array([0.0, 0.0, mass * 9.81])
                    self.data.xfrc_applied[self.puck_body_id, :3] = np.clip(f_pinch, -28.0, 28.0)

            mujoco.mj_step(self.model, self.data)

        self.gripper_a = float(0.5 * (self.data.qpos[14] + self.data.qpos[15]))
        self.gripper_b = float(0.5 * (self.data.qpos[23] + self.data.qpos[24]))
        self.obs = self._read_obs()
        self.steps += 1
        self.peak_z = max(self.peak_z, float(self.obs[36]))

        d_ho = float(np.linalg.norm(self.obs[34:36] - self.handover_xyz[:2]))
        d_goal = float(np.linalg.norm(self.obs[34:36] - self.goal_xyz[:2]))
        if d_ho < 0.072 and float(self.obs[36]) < 0.065 and self._grasped_by == 0:
            self.handover_reached = True
        self.min_dist = min(self.min_dist, d_goal)
        self.progress = max(self.progress, (float(self.obs[34]) - 0.40) * 100.0)
        self.score += -d_goal

        if float(np.linalg.norm(self.obs[14:17] - self.obs[31:34])) < 0.075:
            self.died = True
            self.over = True
        elif d_goal < 0.072 and float(self.obs[36]) < 0.065 and self._grasped_by == 0:
            self.finished = True
            self.over = True
            self.score += 20.0
        elif self.steps >= self.max_steps:
            self.over = True
            self.finished = d_goal < 0.085 and float(self.obs[36]) < 0.068
        return Step(self.over, self.died, self.finished)

    def render_overview(self, width: int = 320, height: int = 240) -> Tuple[np.ndarray, np.ndarray]:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera="cam_overview")
        img1 = self._renderer.render().copy()
        self._renderer.update_scene(self.data, camera="cam_top")
        img2 = self._renderer.render().copy()
        return img1, img2

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
