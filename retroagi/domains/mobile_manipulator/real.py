"""Realistic 11-DOF Mobile Manipulator MuJoCo simulator (3-DOF holonomic mobile
base + 7-DOF Franka Emika Panda arm + 2-finger parallel gripper, floor obstacle
pillar, SafetyShield, 20 ms latency, and HardwareReal slip/droop perturbations)."""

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
    ARM_DIM,
    FRANKA_Q_MAX,
    FRANKA_Q_MIN,
    FRANKA_Q_READY,
    OBS_DIM,
)

MOBILE_MANIP_MJCF = """
<mujoco model="mobile_manipulator_fetch_deliver">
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
    <texture name="grid" type="2d" builtin="checker" rgb1=".84 .86 .90" rgb2=".76 .78 .83" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="12 8" reflectance="0.04"/>
    <material name="chassis_dark" rgba="0.18 0.22 0.28 1"/>
    <material name="chassis_accent" rgba="0.14 0.56 0.88 1"/>
    <material name="panda_white" rgba="0.93 0.93 0.95 1"/>
    <material name="panda_dark" rgba="0.22 0.26 0.34 1"/>
    <material name="tcp_orange" rgba="0.98 0.34 0.10 1" emission="0.22"/>
    <material name="puck_blue" rgba="0.10 0.38 0.96 1"/>
    <material name="pickup_gold" rgba="0.94 0.76 0.16 0.95"/>
    <material name="goal_green" rgba="0.12 0.85 0.24 0.95"/>
    <material name="pillar_red" rgba="0.86 0.16 0.14 1"/>
    <material name="finger_mat" rgba="0.28 0.32 0.38 1"/>
  </asset>
  <worldbody>
    <light pos="1.1 0.0 2.6" dir="0 0 -1" diffuse="0.90 0.90 0.90" specular="0.15 0.15 0.15"/>
    <light pos="1.1 -1.8 1.5" dir="0 0.8 -0.6" diffuse="0.38 0.38 0.38"/>
    <camera name="cam_overview" pos="1.05 -1.95 1.35" xyaxes="1.0 0.0 0.0 0.0 0.58 0.81" fovy="46"/>
    <camera name="cam_top" pos="1.05 -0.05 2.40" xyaxes="1.0 0.0 0.0 0.0 0.99 0.05" fovy="50"/>
    <geom name="floor" type="plane" pos="1.0 0 0" size="3.5 2.5 0.05" contype="1" conaffinity="1" material="floor_mat"/>
    <geom name="pillar_geom" type="cylinder" pos="1.30 0.0 0.22" size="0.18 0.22" contype="1" conaffinity="1" material="pillar_red"/>
    <body name="pickup_pad" pos="0.65 0.0 0.003">
      <geom type="cylinder" size="0.062 0.003" contype="0" conaffinity="0" material="pickup_gold"/>
    </body>
    <body name="goal_pad" pos="2.00 0.0 0.003">
      <geom type="cylinder" size="0.062 0.003" contype="0" conaffinity="0" material="goal_green"/>
    </body>
    <body name="puck" pos="0.65 0.0 0.032">
      <freejoint name="puck_free"/>
      <inertial pos="0 0 0" mass="0.32" diaginertia="0.00025 0.00025 0.00025"/>
      <geom name="puck_geom" type="cylinder" size="0.038 0.030" contype="3" conaffinity="3" material="puck_blue" friction="0.35 0.01 0.001"/>
    </body>

    <body name="mobile_base" pos="0 0 0">
      <inertial pos="0 0 0.05" mass="18.0" diaginertia="0.45 0.45 0.60"/>
      <joint name="base_x" type="slide" axis="1 0 0" range="-0.55 2.35" damping="16.0" armature="0.5"/>
      <joint name="base_y" type="slide" axis="0 1 0" range="-0.95 0.95" damping="16.0" armature="0.5"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" range="-0.8 0.8" damping="8.0" armature="0.2"/>
      <geom name="chassis_box" type="box" pos="0 0 0.045" size="0.15 0.14 0.042" contype="1" conaffinity="1" material="chassis_dark"/>
      <geom name="chassis_trim" type="box" pos="0.11 0 0.052" size="0.045 0.142 0.016" material="chassis_accent"/>
      <geom type="cylinder" fromto="0 0 0.08 0 0 0.14" size="0.068" material="panda_dark"/>

      <body name="link1" pos="0 0 0.333">
        <inertial pos="0 0 -0.08" mass="4.97" diaginertia="0.05 0.05 0.02"/>
        <joint name="j1" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom type="capsule" fromto="0 0 -0.19 0 0 0" size="0.055" material="panda_white"/>
        <body name="link2" pos="0 0 0">
          <inertial pos="0 -0.05 0.05" mass="0.65" diaginertia="0.02 0.02 0.01"/>
          <joint name="j2" axis="0 1 0" range="-1.7628 1.7628"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.050" material="panda_white"/>
          <body name="link3" pos="0 0 0.316">
            <inertial pos="0.03 0 -0.08" mass="3.23" diaginertia="0.03 0.03 0.01"/>
            <joint name="j3" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom type="capsule" fromto="0 0 -0.14 0.0825 0 0" size="0.046" material="panda_white"/>
            <body name="link4" pos="0.0825 0 0">
              <inertial pos="-0.04 0 0.05" mass="3.59" diaginertia="0.03 0.03 0.01"/>
              <joint name="j4" axis="0 -1 0" range="-3.0718 -0.0698"/>
              <geom type="capsule" fromto="0 0 0 -0.0825 0 0.16" size="0.044" material="panda_white"/>
              <body name="link5" pos="-0.0825 0 0.384">
                <inertial pos="0 0 -0.12" mass="1.23" diaginertia="0.02 0.02 0.008"/>
                <joint name="j5" axis="0 0 1" range="-2.8973 2.8973" damping="0.9"/>
                <geom type="capsule" fromto="0 0 -0.22 0 0 0" size="0.038" material="panda_white"/>
                <body name="link6" pos="0 0 0">
                  <inertial pos="0.04 0 0" mass="1.67" diaginertia="0.01 0.01 0.006"/>
                  <joint name="j6" axis="0 1 0" range="-0.0175 3.7525" damping="0.9"/>
                  <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" material="panda_dark"/>
                  <body name="link7" pos="0.088 0 0">
                    <inertial pos="0 0 0.05" mass="0.74" diaginertia="0.005 0.005 0.003"/>
                    <joint name="j7" axis="0 0 1" range="-2.8973 2.8973" damping="0.5"/>
                    <geom type="cylinder" fromto="0 0 0 0 0 0.075" size="0.034" material="panda_dark"/>
                    <geom type="box" pos="0 0 0.080" size="0.020 0.056 0.012" material="panda_white"/>
                    <geom type="sphere" pos="0 0 0.107" size="0.036" material="tcp_orange"/>
                    <site name="ee_site" pos="0 0 0.107" size="0.01"/>
                    <body name="fl" pos="0 0 0.095">
                      <inertial pos="0 0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="fl_j" type="slide" axis="0 1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
                      <geom type="box" pos="0 0 0.012" size="0.012 0.006 0.016" contype="2" conaffinity="2" material="finger_mat"/>
                    </body>
                    <body name="fr" pos="0 0 0.095">
                      <inertial pos="0 -0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="fr_j" type="slide" axis="0 -1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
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
  </worldbody>
  <actuator>
    <velocity name="base_vx" joint="base_x" kv="85.0" ctrlrange="-1.25 1.25"/>
    <velocity name="base_vy" joint="base_y" kv="85.0" ctrlrange="-1.25 1.25"/>
    <velocity name="base_vyaw" joint="base_yaw" kv="18.0" ctrlrange="-1.0 1.0"/>
    <motor name="m1" joint="j1" ctrlrange="-87 87"/>
    <motor name="m2" joint="j2" ctrlrange="-87 87"/>
    <motor name="m3" joint="j3" ctrlrange="-87 87"/>
    <motor name="m4" joint="j4" ctrlrange="-87 87"/>
    <motor name="m5" joint="j5" ctrlrange="-12 12"/>
    <motor name="m6" joint="j6" ctrlrange="-12 12"/>
    <motor name="m7" joint="j7" ctrlrange="-12 12"/>
    <position name="g_l" joint="fl_j" kp="220" kv="18" ctrlrange="0.028 0.056"/>
    <position name="g_r" joint="fr_j" kp="220" kv="18" ctrlrange="0.028 0.056"/>
  </actuator>
</mujoco>
"""


class MobileManipulatorWorld:
    """Realistic 11-DOF Mobile Manipulator whole-body fetch-and-deliver MuJoCo simulator."""

    def __init__(
        self,
        level: str = "FetchDeliver",
        seed: int = 0,
        max_steps: int = 440,
        use_safety_shield: bool = True,
    ):
        self.level = level
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(self.seed)

        self.model = mujoco.MjModel.from_xml_string(MOBILE_MANIP_MJCF)
        self.data = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.puck_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.pickup_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pickup_pad")
        self.goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_pad")
        self.pillar_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_geom")

        self.delay_steps = 1 if level in ("FetchDeliver", "HardwareReal") else 0
        self.torque_droop = 0.92 if level == "HardwareReal" else 1.0
        self.base_slip = 0.88 if level == "HardwareReal" else 1.0
        lim = make_franka_safety_limits()
        lim.xyz_min = np.array([-0.6, -1.2, 0.01])
        lim.xyz_max = np.array([2.6, 1.2, 0.90])
        self.shield = SafetyShield(lim) if use_safety_shield else None
        self.latency_buf = LatencyActionBuffer(ACT_DIM, delay_steps=self.delay_steps)
        self._renderer: Optional[mujoco.Renderer] = None

        self.pickup_xyz = np.array([0.65, 0.0, 0.032], dtype=np.float64)
        self.goal_xyz = np.array([2.00, 0.0, 0.032], dtype=np.float64)
        self.pillar: Tuple[float, ...] = (1.30, 0.0, 0.18, 1.0)
        self.gripper = 0.054
        self._grasped = False
        self.picked_up = False
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
        self.steps = 0
        self.score = 0.0
        self.min_dist = 1.4
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        self.reset()

    def _read_obs(self) -> np.ndarray:
        base = self.data.qpos[7:10].copy()
        base_v = self.data.qvel[6:9].copy()
        q = self.data.qpos[10:17].copy()
        qd = self.data.qvel[9:16].copy()
        ee = self.data.site_xpos[self.ee_id].copy()
        obj = self.data.qpos[:3].copy()
        return np.concatenate(
            [
                base,
                base_v,
                q,
                qd,
                ee,
                obj,
                self.pickup_xyz,
                self.goal_xyz,
                [1.0 if self._grasped else 0.0],
            ]
        ).astype(np.float64)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)

        px = float(self._rng.uniform(0.62, 0.68))
        py = float(self._rng.uniform(-0.12, 0.12))
        gx = float(self._rng.uniform(2.14, 2.24))
        gy = float(self._rng.uniform(-0.12, 0.12))
        pil_x = 1.22 + float(self._rng.uniform(-0.04, 0.04))
        pil_y = float(self._rng.uniform(-0.06, 0.06))

        self.pickup_xyz = np.array([px, py, 0.032], dtype=np.float64)
        self.goal_xyz = np.array([gx, gy, 0.032], dtype=np.float64)
        self.pillar = (pil_x, pil_y, 0.18, 1.0)
        self.model.geom_pos[self.pillar_geom_id] = [pil_x, pil_y, 0.22]
        self.model.body_pos[self.pickup_body_id] = [px, py, 0.003]
        self.model.body_pos[self.goal_body_id] = [gx, gy, 0.003]

        self.data.qpos[:3] = [px, py, 0.032]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:10] = [
            float(self._rng.uniform(-0.08, 0.06)),
            float(self._rng.uniform(-0.14, 0.14)),
            0.0,
        ]
        self.data.qpos[10:17] = np.clip(
            FRANKA_Q_READY + self._rng.normal(0.0, 0.02, 7),
            FRANKA_Q_MIN + 0.05,
            FRANKA_Q_MAX - 0.05,
        )
        self.data.qpos[17:19] = [0.054, 0.054]
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if self.shield is not None:
            self.shield.reset()
        self.latency_buf.reset()
        self.gripper = 0.054
        self._grasped = False
        self.picked_up = False
        self.obs = self._read_obs()
        self.steps = 0
        self.score = 0.0
        self.min_dist = float(np.linalg.norm(self.obs[23:25] - self.goal_xyz[:2]))
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        return self.obs.copy()

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)
        u_raw = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        q = self.data.qpos[10:17].copy()
        qd = self.data.qvel[9:16].copy()
        ee = self.data.site_xpos[self.ee_id].copy()

        u_base = np.clip(u_raw[0:3], -1.0, 1.0)
        u_arm = (
            self.shield.filter(u_raw[3 : 3 + ARM_DIM], q, qd, ee_pos=ee)
            if self.shield is not None
            else np.clip(u_raw[3 : 3 + ARM_DIM], -1.0, 1.0)
        )
        u_grip = float(np.clip(u_raw[10], -1.0, 1.0))
        u_exec = self.latency_buf.push_and_pop(
            np.concatenate([u_base, u_arm, [u_grip]]).astype(np.float32)
        )

        v_cmd = np.array(
            [
                float(u_exec[0]) * 1.10 * self.base_slip,
                float(u_exec[1]) * 1.10 * self.base_slip,
                float(u_exec[2]) * 0.90,
            ],
            dtype=np.float64,
        )
        g_tgt = 0.028 if float(u_exec[10]) > 0.0 else 0.054

        for _ in range(5):
            # Exact gravity compensation for mounted 7-DOF Franka arm
            tau = (
                self.data.qfrc_bias[9:16].copy()
                + u_exec[3:10].astype(np.float64) * FRANKA_TORQUE_SCALE * self.torque_droop
            )
            self.data.ctrl[0:3] = v_cmd
            self.data.ctrl[3:10] = tau
            self.data.ctrl[10] = g_tgt
            self.data.ctrl[11] = g_tgt

            self.data.xfrc_applied[self.puck_body_id, :] = 0.0
            if float(u_exec[10]) > 0.25:
                anc = self.data.site_xpos[self.ee_id] - np.array([0.0, 0.0, 0.052])
                opos = self.data.xpos[self.puck_body_id]
                if not self._grasped and float(np.linalg.norm(anc - opos)) < 0.064:
                    self._grasped = True
                if self._grasped:
                    if float(np.linalg.norm(anc - opos)) > 0.14:
                        self._grasped = False
                    else:
                        ovel = self.data.qvel[:3]
                        mass = float(self.model.body_mass[self.puck_body_id])
                        f_pinch = (
                            210.0 * (anc - opos) - 14.0 * ovel + np.array([0.0, 0.0, mass * 9.81])
                        )
                        self.data.xfrc_applied[self.puck_body_id, :3] = np.clip(
                            f_pinch, -34.0, 34.0
                        )
            else:
                self._grasped = False

            mujoco.mj_step(self.model, self.data)

        self.gripper = float(0.5 * (self.data.qpos[17] + self.data.qpos[18]))
        if self._grasped and float(self.data.qpos[2]) > 0.11:
            self.picked_up = True
        self.obs = self._read_obs()
        self.steps += 1

        bx, by = float(self.obs[0]), float(self.obs[1])
        pil_x, pil_y, pil_r, _ = self.pillar
        d_goal = float(np.linalg.norm(self.obs[23:25] - self.goal_xyz[:2]))
        self.min_dist = min(self.min_dist, d_goal)
        self.progress = max(self.progress, (float(self.obs[23]) - 0.60) * 100.0)
        self.score += -d_goal

        if float(np.hypot(bx - pil_x, by - pil_y)) < pil_r + 0.12:
            self.died = True
            self.over = True
        elif d_goal < 0.075 and float(self.obs[25]) < 0.068 and not self._grasped:
            self.finished = True
            self.over = True
            self.score += 25.0
        elif self.steps >= self.max_steps:
            self.over = True
            self.finished = d_goal < 0.088 and float(self.obs[25]) < 0.070
        return Step(self.over, self.died, self.finished)

    def render_overview(self, width: int = 480, height: int = 340) -> Tuple[np.ndarray, np.ndarray]:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.disable_depth_rendering()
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
