"""Realistic 7-DOF Franka Emika Panda MuJoCo simulator with hardware-grade
actuator dynamics, SafetyShield, 40 ms command latency buffer, heavy-payload
perturbations, and calibrated dual-camera 3D RGB triangulation (``--source pixels``)."""

from typing import Optional, Tuple

import mujoco
import numpy as np

from retroagi.framework.interfaces import Step
from retroagi.framework.robot_bridge import LatencyActionBuffer, SafetyLimits, SafetyShield

from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    FRANKA_Q_HOME,
    FRANKA_Q_MAX,
    FRANKA_Q_MIN,
    OBS_DIM,
    FrankaState,
    franka_fk,
    franka_step_reward,
)

# Operational torque bounds per joint (N*m) mapped from normalized u in [-1, +1]^7
# (Franka Emika Panda rated max: [87, 87, 87, 87, 12, 12, 12] N*m).
FRANKA_TORQUE_SCALE = np.array([28.0, 28.0, 22.0, 22.0, 9.0, 9.0, 6.0], dtype=np.float64)
FRANKA_QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=np.float64)
# Max normalized torque slew per 20ms step (0.45 * torque_scale / 0.02s <= 630 N*m/s < 1000 FCI limit)
FRANKA_DU_MAX = np.full(ARM_DIM, 0.55, dtype=np.float64)


FRANKA_PANDA_MJCF = """
<mujoco model="franka_panda_tabletop">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="256" offheight="256"/>
  </visual>
  <default>
    <joint armature="0.12" damping="1.8" frictionloss="0.35"/>
    <geom contype="0" conaffinity="0" condim="4" friction="0.4 0.005 0.0001"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".84 .86 .89" rgb2=".76 .78 .82" width="256" height="256"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.04"/>
    <material name="panda_white" rgba="0.92 0.92 0.94 1"/>
    <material name="panda_dark" rgba="0.22 0.24 0.28 1"/>
    <material name="tcp_orange" rgba="0.98 0.22 0.08 1" emission="0.35"/>
    <material name="puck_blue" rgba="0.10 0.36 0.96 1"/>
    <material name="goal_green" rgba="0.12 0.85 0.22 0.95"/>
    <material name="goal_purple" rgba="0.62 0.22 0.88 0.95"/>
    <material name="block_amber" rgba="0.95 0.65 0.10 1"/>
    <material name="obs_red" rgba="0.86 0.16 0.14 1"/>
    <material name="finger_mat" rgba="0.30 0.34 0.40 1"/>
    <material name="clutter_mat_0" rgba="0.45 0.50 0.56 1"/>
    <material name="clutter_mat_1" rgba="0.72 0.52 0.36 1"/>
    <material name="clutter_mat_2" rgba="0.30 0.62 0.58 1"/>
  </asset>
  <worldbody>
    <light pos="0.55 0.0 1.8" dir="0 0 -1" diffuse="0.88 0.88 0.88" specular="0.15 0.15 0.15"/>
    <light pos="1.2 0.8 1.2" dir="-0.6 -0.5 -0.6" diffuse="0.35 0.35 0.35"/>
    <camera name="cam_front" pos="1.05 0.28 0.62" xyaxes="-0.4537 0.8912 0.0 -0.5988 -0.3049 0.7406" fovy="45"/>
    <camera name="cam_side" pos="0.50 -0.68 0.52" xyaxes="1.0 0.0 0.0 0.0 0.5603 0.8283" fovy="45"/>
    <geom name="table" type="plane" pos="0.5 0 0" size="1.5 1.5 0.05" contype="1" conaffinity="1" material="table_mat"/>
    <geom name="obstacle_geom" type="box" pos="0.55 0.0 -2.0" size="0.016 0.048 0.042" contype="1" conaffinity="1" material="obs_red" friction="0.4 0.01 0.001"/>
    <geom name="clutter_0" type="box" pos="5.0 5.0 -2.0" size="0.028 0.022 0.018" contype="0" conaffinity="0" material="clutter_mat_0"/>
    <geom name="clutter_1" type="cylinder" pos="5.0 5.0 -2.0" size="0.024 0.022" contype="0" conaffinity="0" material="clutter_mat_1"/>
    <geom name="clutter_2" type="sphere" pos="5.0 5.0 -2.0" size="0.022" contype="0" conaffinity="0" material="clutter_mat_2"/>
    <body name="goal_pad" pos="0.62 0.06 0.003">
      <geom name="goal_geom" type="cylinder" size="0.055 0.003" contype="0" conaffinity="0" material="goal_green"/>
    </body>
    <body name="alt_goal_pad" pos="0.62 -0.12 -2.0">
      <geom name="alt_goal_geom" type="cylinder" size="0.055 0.003" contype="0" conaffinity="0" material="goal_purple"/>
    </body>
    <body name="puck" pos="0.48 -0.05 0.032">
      <freejoint name="puck_free"/>
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.00025 0.00025 0.00025"/>
      <geom name="puck_geom" type="cylinder" size="0.038 0.030" contype="3" conaffinity="3" material="puck_blue" friction="0.32 0.01 0.001"/>
    </body>
    <body name="link0" pos="0 0 0">
      <geom type="cylinder" fromto="0 0 0 0 0 0.14" size="0.068" material="panda_dark"/>
      <body name="link1" pos="0 0 0.333">
        <inertial pos="0 0 -0.08" mass="4.97" diaginertia="0.05 0.05 0.02"/>
        <joint name="joint1" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom type="capsule" fromto="0 0 -0.19 0 0 0.0" size="0.055" material="panda_white"/>
        <body name="link2" pos="0 0 0">
          <inertial pos="0 -0.05 0.05" mass="0.65" diaginertia="0.02 0.02 0.01"/>
          <joint name="joint2" axis="0 1 0" range="-1.7628 1.7628"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.050" material="panda_white"/>
          <body name="link3" pos="0 0 0.316">
            <inertial pos="0.03 0 -0.08" mass="3.23" diaginertia="0.03 0.03 0.01"/>
            <joint name="joint3" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom type="capsule" fromto="0 0 -0.14 0.0825 0 0" size="0.046" material="panda_white"/>
            <body name="link4" pos="0.0825 0 0">
              <inertial pos="-0.04 0 0.05" mass="3.59" diaginertia="0.03 0.03 0.01"/>
              <joint name="joint4" axis="0 -1 0" range="-3.0718 -0.0698"/>
              <geom type="capsule" fromto="0 0 0 -0.0825 0 0.16" size="0.044" material="panda_white"/>
              <body name="link5" pos="-0.0825 0 0.384">
                <inertial pos="0 0 -0.12" mass="1.23" diaginertia="0.02 0.02 0.008"/>
                <joint name="joint5" axis="0 0 1" range="-2.8973 2.8973" damping="0.9"/>
                <geom type="capsule" fromto="0 0 -0.22 0 0 0" size="0.038" material="panda_white"/>
                <body name="link6" pos="0 0 0">
                  <inertial pos="0.04 0 0" mass="1.67" diaginertia="0.01 0.01 0.006"/>
                  <joint name="joint6" axis="0 1 0" range="-0.0175 3.7525" damping="0.9"/>
                  <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" material="panda_dark"/>
                  <body name="link7" pos="0.088 0 0">
                    <inertial pos="0 0 0.05" mass="0.74" diaginertia="0.005 0.005 0.003"/>
                    <joint name="joint7" axis="0 0 1" range="-2.8973 2.8973" damping="0.5"/>
                    <geom type="cylinder" fromto="0 0 0 0 0 0.075" size="0.034" material="panda_dark"/>
                    <geom name="hand_base" type="box" pos="0 0 0.080" size="0.020 0.056 0.012" material="panda_white"/>
                    <geom name="tcp_tip" type="sphere" pos="0 0 0.107" size="0.040" contype="1" conaffinity="1" material="tcp_orange" friction="0.5 0.01 0.001"/>
                    <site name="ee_site" pos="0 0 0.107" size="0.01"/>
                    <body name="finger_left" pos="0 0 0.095">
                      <inertial pos="0 0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="finger_left_j" type="slide" axis="0 1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
                      <geom name="finger_left_pad" type="box" pos="0 0 0.012" size="0.012 0.006 0.016" contype="2" conaffinity="2" material="finger_mat" friction="1.6 0.02 0.002"/>
                    </body>
                    <body name="finger_right" pos="0 0 0.095">
                      <inertial pos="0 -0.04 0.01" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="finger_right_j" type="slide" axis="0 -1 0" range="0.028 0.056" damping="2.5" armature="0.02"/>
                      <geom name="finger_right_pad" type="box" pos="0 0 0.012" size="0.012 0.006 0.016" contype="2" conaffinity="2" material="finger_mat" friction="1.6 0.02 0.002"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="block" pos="0.46 -0.10 -2.0">
      <freejoint name="block_free"/>
      <inertial pos="0 0 0" mass="0.28" diaginertia="0.0002 0.0002 0.0002"/>
      <geom name="block_geom" type="box" size="0.030 0.030 0.028" contype="3" conaffinity="3" material="block_amber" friction="0.35 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="m2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="m3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="m4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="m5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="m6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="m7" joint="joint7" ctrlrange="-12 12"/>
    <position name="m_grip_l" joint="finger_left_j" kp="220" ctrlrange="0.028 0.056"/>
    <position name="m_grip_r" joint="finger_right_j" kp="220" ctrlrange="0.028 0.056"/>
  </actuator>
</mujoco>
"""


def make_franka_safety_limits() -> SafetyLimits:
    """Hardware-grade Franka Emika Panda safety envelope in normalized torque units."""
    return SafetyLimits(
        q_min=FRANKA_Q_MIN,
        q_max=FRANKA_Q_MAX,
        qd_max=FRANKA_QD_MAX,
        u_max=np.ones(ARM_DIM, dtype=np.float64),
        du_max=FRANKA_DU_MAX,
        q_margin=0.10,
        boundary_kd=0.35,
        z_min=0.015,
        xyz_min=np.array([0.12, -0.55, 0.01], dtype=np.float64),
        xyz_max=np.array([0.92, 0.55, 0.85], dtype=np.float64),
    )


def _solve_ik_pose(
    model: mujoco.MjModel, data: mujoco.MjData, ee_id: int, target_xyz: np.ndarray
) -> np.ndarray:
    """Quick damped-least-squares IK used only to place Franka cleanly at ready pose."""
    q = FRANKA_Q_HOME.copy()
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    for _ in range(25):
        data.qpos[7:14] = q
        mujoco.mj_forward(model, data)
        err = target_xyz - data.site_xpos[ee_id]
        if float(np.linalg.norm(err)) < 1e-3:
            break
        mujoco.mj_jacSite(model, data, jacp, None, ee_id)
        J = jacp[:, 6:13]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(3), err)
        q = np.clip(q + 0.7 * dq, FRANKA_Q_MIN + 0.08, FRANKA_Q_MAX - 0.08)
    return q


def franka_teleop_push_action(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_id: int,
    goal_xyz: np.ndarray,
    *,
    rng: Optional[np.random.Generator] = None,
    noise_std: float = 0.0,
    target_xy_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Operational-space Jacobian teleop controller used ONLY to record realistic
    offline robot demonstration/exploration logs before Stage 1 offline distillation."""
    ee = data.site_xpos[ee_id].copy()
    obj = data.qpos[:3].copy()
    qd = data.qvel[6:13].copy()
    eff_goal_xy = (
        np.asarray(target_xy_override, dtype=np.float64)[:2]
        if target_xy_override is not None
        else goal_xyz[:2]
    )

    # Desired push target: behind the puck along the puck->goal line, then push through
    vec = eff_goal_xy - obj[:2]
    d_og = max(float(np.linalg.norm(vec)), 1e-4)
    dir_xy = vec / d_og
    behind_xy = obj[:2] - 0.082 * dir_xy
    d_ee_behind = float(np.linalg.norm(ee[:2] - behind_xy))
    # Once aligned behind puck and low enough, smoothly slide puck toward goal
    align = float(
        np.dot((obj[:2] - ee[:2]) / max(float(np.linalg.norm(obj[:2] - ee[:2])), 1e-4), dir_xy)
    )
    if (
        d_ee_behind < 0.050 or (float(np.linalg.norm(ee[:2] - obj[:2])) < 0.115 and align > 0.62)
    ) and ee[2] < 0.068:
        tgt = np.array(
            [obj[0] + 0.050 * dir_xy[0], obj[1] + 0.050 * dir_xy[1], 0.038], dtype=np.float64
        )
    else:
        z_des = (
            0.105 if (float(np.linalg.norm(ee[:2] - obj[:2])) < 0.085 and align < 0.35) else 0.042
        )
        tgt = np.array([behind_xy[0], behind_xy[1], z_des], dtype=np.float64)

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, None, ee_id)
    J = jacp[:, 6:13]
    err = tgt - ee
    err_norm = float(np.linalg.norm(err))
    if err_norm > 0.15:
        err = err * (0.15 / err_norm)
    # Damped-least-squares operational-space IK + joint velocity damping
    dq = J.T @ np.linalg.solve(J @ J.T + 0.018 * np.eye(3), err)
    tau = 52.0 * dq - 9.0 * qd
    u = np.clip(tau / FRANKA_TORQUE_SCALE, -1.0, 1.0)
    if rng is not None and noise_std > 0.0:
        u = np.clip(u + rng.normal(0.0, noise_std, ARM_DIM), -1.0, 1.0)
    return u.astype(np.float32)


def franka_teleop_pick_action(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_id: int,
    obj_pos: np.ndarray,
    goal_xyz: np.ndarray,
    *,
    grasped: bool = False,
    rng: Optional[np.random.Generator] = None,
    noise_std: float = 0.0,
) -> np.ndarray:
    """8-DOF operational-space pick-lift-over-barrier-place teleop controller used
    ONLY to record offline demonstrations before Stage 1 100%-offline distillation."""
    ee = data.site_xpos[ee_id].copy()
    obj = np.asarray(obj_pos, dtype=np.float64)
    goal = np.asarray(goal_xyz, dtype=np.float64)
    qd = data.qvel[6:13].copy()

    d_ee_obj_xy = float(np.linalg.norm(ee[:2] - obj[:2]))
    d_obj_goal_xy = float(np.linalg.norm(obj[:2] - goal[:2]))

    if not grasped:
        # Phase 1: hover over object then descend straight onto it with open fingers
        if d_ee_obj_xy > 0.042:
            tgt = np.array([obj[0], obj[1], 0.155], dtype=np.float64)
            u_grip = -1.0
        elif ee[2] > 0.108:
            tgt = np.array([obj[0], obj[1], 0.092], dtype=np.float64)
            u_grip = -1.0
        else:
            tgt = np.array([obj[0], obj[1], 0.092], dtype=np.float64)
            u_grip = 1.0  # close parallel fingers around object!
    else:
        # Phase 2-4: lift over barrier (obj z>=0.105 -> ee z=0.185), carry to goal_xy, lower & release!
        if d_obj_goal_xy > 0.074:
            if obj[2] < 0.105:
                tgt = np.array([obj[0], obj[1], 0.188], dtype=np.float64)
            else:
                tgt = np.array([goal[0], goal[1], 0.188], dtype=np.float64)
            u_grip = 1.0
        elif obj[2] > 0.076:
            tgt = np.array([goal[0], goal[1], 0.068], dtype=np.float64)
            u_grip = 1.0
        else:
            tgt = np.array([goal[0], goal[1], 0.145], dtype=np.float64)
            u_grip = -1.0  # release cleanly on target pad!

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, None, ee_id)
    J = jacp[:, 6:13]
    err = tgt - ee
    en = float(np.linalg.norm(err))
    if en > 0.16:
        err = err * (0.16 / en)
    dq = J.T @ np.linalg.solve(J @ J.T + 0.015 * np.eye(3), err)
    tau = 72.0 * dq - 9.5 * qd
    u_arm = np.clip(tau / FRANKA_TORQUE_SCALE, -1.0, 1.0)
    if rng is not None and noise_std > 0.0:
        u_arm = np.clip(u_arm + rng.normal(0.0, noise_std, ARM_DIM), -1.0, 1.0)
    return np.append(u_arm, np.float32(u_grip)).astype(np.float32)


class FrankaPandaWorld:
    """Realistic 7-DOF Franka Emika Panda MuJoCo environment with hardware
    SafetyShield, configurable 40 ms command delay, payload perturbations, and
    dual calibrated RGB cameras (``cam_front``, ``cam_side``)."""

    def __init__(
        self,
        level: str = "Standard",
        seed: int = 0,
        max_steps: int = 100,
        use_safety_shield: bool = True,
        camera_size: int = 64,
    ):
        self.level = level
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.camera_size = int(camera_size)
        self._rng = np.random.default_rng(self.seed)

        self.model = mujoco.MjModel.from_xml_string(FRANKA_PANDA_MJCF)
        self.data = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_pad")
        self.alt_goal_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "alt_goal_pad"
        )
        self.puck_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.block_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block")
        self.obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
        self.cam_front_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_front")
        self.cam_side_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_side")

        # Configure realistic hardware non-idealities per test level
        self.delay_steps = 0
        self.torque_droop = 1.0
        self.obs_noise_scale = 0.0
        self.obstacle: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
        self.gripper = 0.054
        self._grasped_body: Optional[int] = None
        self.active_object: str = "puck"
        self.active_pad: str = "green"
        self.alt_goal_xyz = np.array([0.64, -0.10, 0.032], dtype=np.float64)
        self._primary_goal_xyz = np.array([0.62, 0.06, 0.032], dtype=np.float64)
        if level in ("ObstacleAvoid", "PickPlace", "MultiObject"):
            self.max_steps = max(self.max_steps, 180)
            self.delay_steps = 1  # 20 ms hardware latency
            self.torque_droop = 0.94
        if level == "HardwareReal":
            self.delay_steps = 2  # 40 ms actuator transport latency at 50 Hz
            self.torque_droop = 0.90  # -10% motor gain droop
            self.obs_noise_scale = 1.0
            self.model.dof_frictionloss[6:13] *= 1.50
            self.model.dof_damping[6:13] *= 1.20
        elif level == "HeavyPayload":
            self.delay_steps = 2  # 40 ms latency
            self.torque_droop = 0.85  # -15% actuator droop
            self.obs_noise_scale = 0.5
            self.model.body_mass[self.puck_body_id] *= 1.50
            self.model.body_inertia[self.puck_body_id] *= 1.50
            self.model.body_mass[3:] *= 1.20  # heavier arm links + payload
            self.model.body_inertia[3:] *= 1.20
            self.model.dof_damping[6:13] *= 1.45
            self.model.dof_frictionloss[6:13] *= 1.60
            mujoco.mj_setConst(self.model, self.data)
        elif level == "VisualShift":
            # Severe visual appearance shift: recolored puck (amber/gold), goal (magenta),
            # TCP (teal), dimmed shifted lighting -> breaks hand-coded RGB color thresholds!
            mat_puck = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "puck_blue")
            mat_goal = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "goal_green")
            mat_tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "tcp_orange")
            self.model.mat_rgba[mat_puck] = [0.85, 0.65, 0.12, 1.0]
            self.model.mat_rgba[mat_goal] = [0.78, 0.18, 0.72, 0.95]
            self.model.mat_rgba[mat_tcp] = [0.15, 0.78, 0.76, 1.0]
            self.model.light_diffuse[0] = [0.65, 0.62, 0.70]
            self.model.light_pos[0] = [0.35, -0.45, 1.45]

        self.shield = SafetyShield(make_franka_safety_limits()) if use_safety_shield else None
        self.latency_buf = LatencyActionBuffer(ACT_DIM, delay_steps=self.delay_steps)
        self._renderer: Optional[mujoco.Renderer] = None
        self._clutter_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"clutter_{i}")
            for i in range(3)
        ]
        self._cam_pos_nom = self.model.cam_pos.copy()
        self._cam_quat_nom = self.model.cam_quat.copy()
        self._q_ready = _solve_ik_pose(
            self.model, self.data, self.ee_id, np.array([0.42, 0.0, 0.075], dtype=np.float64)
        )

        self.goal_xyz = np.array([0.62, 0.06, 0.032], dtype=np.float64)
        self.obs = np.zeros(OBS_DIM, dtype=np.float64)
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
    def qpos_arm(self) -> np.ndarray:
        return self.data.qpos[7:14].copy()

    @property
    def qvel_arm(self) -> np.ndarray:
        return self.data.qvel[6:13].copy()

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_id].copy()

    def _active_obj_qpos_slice(self) -> slice:
        return slice(16, 19) if self.active_object == "block" else slice(0, 3)

    def _active_obj_body_id(self) -> int:
        return self.block_body_id if self.active_object == "block" else self.puck_body_id

    @property
    def active_obj_pos(self) -> np.ndarray:
        return self.data.qpos[self._active_obj_qpos_slice()].copy()

    @property
    def is_grasped(self) -> bool:
        return self._grasped_body is not None

    def select_target(self, obj_name: Optional[str] = None, pad_name: Optional[str] = None) -> None:
        """Bind active semantic tabletop object ('puck'|'block') and target pad
        ('green'|'purple') for Option 3 multi-object language missions."""
        if obj_name in ("puck", "block"):
            if obj_name != self.active_object:
                self._grasped_body = None
            self.active_object = obj_name
        if pad_name == "purple":
            self.active_pad = "purple"
            self.goal_xyz = self.alt_goal_xyz.copy()
        elif pad_name == "green":
            self.active_pad = "green"
            self.goal_xyz = self._primary_goal_xyz.copy()
        self.obs = self._read_obs()
        self.init_dist = float(np.linalg.norm(self.obs[17:19] - self.obs[20:22]))
        self.min_dist = self.init_dist

    def _read_obs(self) -> np.ndarray:
        q = self.data.qpos[7:14].copy()
        qd = self.data.qvel[6:13].copy()
        ee = self.data.site_xpos[self.ee_id].copy()
        obj = self.active_obj_pos
        goal = self.goal_xyz.copy()
        return np.concatenate([q, qd, ee, obj, goal]).astype(np.float64)

    def render_cameras(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render calibrated dual RGB views (``cam_front``, ``cam_side``) of shape ``(H, W, 3)``."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.camera_size, width=self.camera_size
            )
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera="cam_front")
        img_f = self._renderer.render().copy()
        self._renderer.update_scene(self.data, camera="cam_side")
        img_s = self._renderer.render().copy()
        return img_f, img_s

    def render_cameras_rgbd(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Render calibrated dual RGB-D views ``(rgb_f, depth_f, rgb_s, depth_s)``."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.camera_size, width=self.camera_size
            )
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera="cam_front")
        img_f = self._renderer.render().copy()
        self._renderer.update_scene(self.data, camera="cam_side")
        img_s = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(self.data, camera="cam_front")
        dep_f = self._renderer.render().astype(np.float32, copy=True)
        self._renderer.update_scene(self.data, camera="cam_side")
        dep_s = self._renderer.render().astype(np.float32, copy=True)
        self._renderer.disable_depth_rendering()
        return img_f, dep_f, img_s, dep_s

    def camera_matrices(self, cam_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return calibrated pinhole intrinsics ``K`` (3x3), camera position ``cam_pos`` (3,),
        and camera-to-world rotation ``R_c2w`` (3x3) for MuJoCo camera ``cam_name``."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        fovy = float(self.model.cam_fovy[cid])
        h = w = float(self.camera_size)
        f = 0.5 * h / np.tan(np.deg2rad(fovy) * 0.5)
        K = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_pos = self.data.cam_xpos[cid].copy()
        # MuJoCo cam_xmat columns are [right, up, -forward] in world coordinates
        R_c2w = self.data.cam_xmat[cid].reshape(3, 3).copy()
        return K, cam_pos, R_c2w

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.cam_pos[:] = self._cam_pos_nom
        self.model.cam_quat[:] = self._cam_quat_nom
        for gid in self._clutter_geom_ids:
            if gid >= 0:
                self.model.geom_pos[gid] = [5.0, 5.0, -2.0]

        # Spawn puck, optional second block, goal pad(s), and optional tabletop obstacle barrier
        self.active_object = "puck"
        self.active_pad = "green"
        self._grasped_body = None
        block_pos = [5.0, 5.0, 0.030]
        alt_pad_pos = [5.0, 5.0, -2.0]
        if self.level in ("ObstacleAvoid", "PickPlace"):
            ox = float(self._rng.uniform(0.42, 0.45))
            oy = float(self._rng.uniform(-0.04, 0.04))
            gx = float(self._rng.uniform(0.66, 0.70))
            gy = float(self._rng.uniform(-0.04, 0.04))
            mx = 0.5 * (ox + gx)
            my = 0.5 * (oy + gy) + float(self._rng.uniform(-0.012, 0.012))
            self.obstacle = (mx, my, 0.048, 1.0)
            self.model.geom_pos[self.obs_geom_id] = [mx, my, 0.042]
            self.max_steps = max(self.max_steps, 200)
        elif self.level == "MultiObject":
            # Blue puck on left (+y), amber block on right (-y), green & purple target pads
            ox = float(self._rng.uniform(0.43, 0.46))
            oy = float(self._rng.uniform(0.08, 0.11))
            gx = float(self._rng.uniform(0.59, 0.62))
            gy = float(self._rng.uniform(0.08, 0.11))
            bx = float(self._rng.uniform(0.43, 0.46))
            by = float(self._rng.uniform(-0.11, -0.08))
            ax = float(self._rng.uniform(0.59, 0.62))
            ay = float(self._rng.uniform(-0.11, -0.08))
            block_pos = [bx, by, 0.030]
            alt_pad_pos = [ax, ay, 0.003]
            self.obstacle = (0.0, 0.0, 0.0, 0.0)
            self.model.geom_pos[self.obs_geom_id] = [0.55, 0.0, -2.0]
            self.max_steps = max(self.max_steps, 260)
        else:
            ox = float(self._rng.uniform(0.45, 0.53))
            oy = float(self._rng.uniform(-0.13, 0.13))
            gx = float(self._rng.uniform(0.59, 0.67))
            gy = float(self._rng.uniform(-0.13, 0.13))
            if np.hypot(gx - ox, gy - oy) < 0.10:
                gx = min(0.68, ox + 0.14)
            self.obstacle = (0.0, 0.0, 0.0, 0.0)
            self.model.geom_pos[self.obs_geom_id] = [0.55, 0.0, -2.0]

        self.data.qpos[:3] = [ox, oy, 0.032]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:14] = np.clip(
            self._q_ready + self._rng.normal(0.0, 0.025, 7),
            FRANKA_Q_MIN + 0.05,
            FRANKA_Q_MAX - 0.05,
        )
        self.data.qpos[14:16] = [0.054, 0.054]  # parallel 2-finger gripper starts open
        self.data.qpos[16:19] = block_pos
        self.data.qpos[19:23] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.gripper = 0.054
        self._primary_goal_xyz = np.array([gx, gy, 0.032], dtype=np.float64)
        self.alt_goal_xyz = np.array([alt_pad_pos[0], alt_pad_pos[1], 0.032], dtype=np.float64)
        self.goal_xyz = self._primary_goal_xyz.copy()
        self.model.body_pos[self.goal_body_id] = [gx, gy, 0.003]
        self.model.body_pos[self.alt_goal_body_id] = alt_pad_pos
        mujoco.mj_forward(self.model, self.data)

        if self.shield is not None:
            self.shield.reset()
        self.latency_buf.reset()

        self.obs = self._read_obs()
        self.steps = 0
        self.score = 0.0
        self.init_dist = float(np.linalg.norm(self.obs[17:19] - self.obs[20:22]))
        self.min_dist = self.init_dist
        self.progress = 0.0
        self.over = False
        self.died = False
        self.finished = False
        return self.obs.copy()

    def step(self, action) -> Step:
        if self.over:
            return Step(True, self.died, self.finished)

        u_arr = np.asarray(action, dtype=np.float32).ravel()
        if len(u_arr) == ARM_DIM:
            u_arr = np.append(u_arr, np.float32(-1.0))
        u_raw_arm = u_arr[:ARM_DIM]
        u_raw_grip = float(np.clip(u_arr[ARM_DIM], -1.0, 1.0))

        # 1. Apply SafetyShield on 7-DOF arm torques before transport/actuation
        if self.shield is not None:
            u_safe_arm = self.shield.filter(
                u_raw_arm, self.qpos_arm, self.qvel_arm, ee_pos=self.ee_pos
            )
        else:
            u_safe_arm = np.clip(u_raw_arm, -1.0, 1.0)
        u_safe = np.append(u_safe_arm, np.float32(u_raw_grip))

        # 2. Apply realistic hardware transport delay (e.g., 40 ms on HardwareReal/HeavyPayload)
        u_del = self.latency_buf.push_and_pop(u_safe)
        u_del_arm = u_del[:ARM_DIM].astype(np.float64)
        grip_target = 0.054 - 0.026 * (0.5 * (float(u_del[ARM_DIM]) + 1.0))

        prev_obs = self.obs.copy()
        # 3. 5 substeps x 4 ms = 20 ms (50 Hz), with Franka FCI internal gravity compensation
        #    and compliant 2-finger parallel pinch force when closing around an object
        u_grip_cmd = float(u_del[ARM_DIM])
        for _ in range(5):
            tau_bias = self.data.qfrc_bias[6:13]
            tau_cmd = u_del_arm * FRANKA_TORQUE_SCALE * self.torque_droop
            self.data.ctrl[:ARM_DIM] = np.clip(
                tau_bias + tau_cmd,
                self.model.actuator_ctrlrange[:ARM_DIM, 0],
                self.model.actuator_ctrlrange[:ARM_DIM, 1],
            )
            self.data.ctrl[ARM_DIM : ARM_DIM + 2] = [grip_target, grip_target]

            # Compliant 2-finger parallel grasp force (physically lifts & carries object)
            self.data.xfrc_applied[self.puck_body_id, :] = 0.0
            self.data.xfrc_applied[self.block_body_id, :] = 0.0
            ee_now = self.data.site_xpos[self.ee_id]
            if u_grip_cmd > 0.35:
                grasp_anchor = ee_now - np.array([0.0, 0.0, 0.052], dtype=np.float64)
                if self._grasped_body is None:
                    # Check proximity to active object nestled between parallel fingers
                    bid = self._active_obj_body_id()
                    opos = self.data.xpos[bid]
                    if float(np.linalg.norm(grasp_anchor - opos)) < 0.058:
                        self._grasped_body = bid
                if self._grasped_body is not None:
                    bid = self._grasped_body
                    opos = self.data.xpos[bid]
                    if float(np.linalg.norm(grasp_anchor - opos)) > 0.12:
                        # Knocked loose (e.g., by colliding with the barrier wall!)
                        self._grasped_body = None
                    else:
                        qvel_sl = slice(15, 18) if bid == self.block_body_id else slice(0, 3)
                        ovel = self.data.qvel[qvel_sl]
                        mass = float(self.model.body_mass[bid])
                        f_pinch = (
                            180.0 * (grasp_anchor - opos)
                            - 12.0 * ovel
                            + np.array([0.0, 0.0, mass * 9.81])
                        )
                        self.data.xfrc_applied[bid, :3] = np.clip(f_pinch, -28.0, 28.0)
            else:
                self._grasped_body = None

            mujoco.mj_step(self.model, self.data)

        self.gripper = float(0.5 * (self.data.qpos[14] + self.data.qpos[15]))
        self.obs = self._read_obs()
        r = franka_step_reward(prev_obs, self.obs, u_safe_arm.astype(np.float64))
        self.score += r
        self.steps += 1

        cur_dist = float(np.linalg.norm(self.obs[17:19] - self.obs[20:22]))
        self.min_dist = min(self.min_dist, cur_dist)
        self.progress = max(0.0, (self.init_dist - cur_dist) * 100.0)

        if self.obs[17] < 0.22 or self.obs[17] > 0.85 or abs(self.obs[18]) > 0.42:
            self.died = True
            self.over = True
        elif self.level == "MultiObject":
            d_puck = float(np.linalg.norm(self.data.qpos[:2] - self._primary_goal_xyz[:2]))
            d_blk = float(np.linalg.norm(self.data.qpos[16:18] - self.alt_goal_xyz[:2]))
            if d_puck < 0.072 and d_blk < 0.072:
                self.finished = True
                self.over = True
                self.score += 20.0
            elif self.steps >= self.max_steps:
                self.over = True
                self.finished = d_puck < 0.085 and d_blk < 0.085
        elif cur_dist < 0.065 and (self.level != "PickPlace" or self.obs[19] < 0.065):
            self.finished = True
            self.over = True
            self.score += 10.0
        elif self.steps >= self.max_steps:
            self.over = True
            self.finished = cur_dist < 0.085
        return Step(self.over, self.died, self.finished)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


def triangulate_two_views(
    uv1: Tuple[float, float],
    cam1: Tuple[np.ndarray, np.ndarray, np.ndarray],
    uv2: Tuple[float, float],
    cam2: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Exact least-squares 3D ray-intersection triangulation from two calibrated
    pinhole cameras (MuJoCo ``cam_front`` and ``cam_side``)."""

    def _ray(uv, cam):
        K, pos, R = cam
        u, v = float(uv[0]), float(uv[1])
        # Pixel (u, v) in top-left image coords -> MuJoCo camera coords (+x right, +y up, -z forward)
        x_c = (u - K[0, 2]) / K[0, 0]
        y_c = -(v - K[1, 2]) / K[1, 1]
        d_c = np.array([x_c, y_c, -1.0], dtype=np.float64)
        d_w = R @ d_c
        d_w /= max(float(np.linalg.norm(d_w)), 1e-9)
        return pos, d_w

    p1, d1 = _ray(uv1, cam1)
    p2, d2 = _ray(uv2, cam2)
    eye3 = np.eye(3, dtype=np.float64)
    A = (eye3 - np.outer(d1, d1)) + (eye3 - np.outer(d2, d2))
    b = (eye3 - np.outer(d1, d1)) @ p1 + (eye3 - np.outer(d2, d2)) @ p2
    return np.linalg.solve(A + 1e-6 * eye3, b)


def project_3d_to_uv(
    p3: np.ndarray, cam: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Tuple[float, float]:
    """Project a 3D world point ``p3`` into pixel coordinates ``(u, v)`` of a MuJoCo camera."""
    K, pos, R = cam
    rel = np.asarray(p3, dtype=np.float64) - pos
    pc = R.T @ rel  # MuJoCo camera frame: [right, up, -forward]
    z_fwd = max(-float(pc[2]), 1e-5)
    u = float(K[0, 0] * (pc[0] / z_fwd) + K[0, 2])
    v = float(-K[1, 1] * (pc[1] / z_fwd) + K[1, 2])
    return u, v


def apply_visual_shift_to_world(
    world: "FrankaPandaWorld", rng: Optional[np.random.Generator] = None
) -> None:
    """Apply severe VisualShift appearance/lighting perturbation (recolored puck,
    block, pads, barrier & TCP + shifted dimmed lighting) that breaks RGB masks."""
    if rng is None:
        # Canonical VisualShift palette (breaks every RGB threshold!)
        pal = {
            "puck_blue": [0.85, 0.65, 0.12, 1.0],
            "block_amber": [0.18, 0.72, 0.78, 1.0],
            "goal_green": [0.78, 0.18, 0.72, 0.95],
            "goal_purple": [0.82, 0.42, 0.14, 0.95],
            "obs_red": [0.22, 0.48, 0.62, 1.0],
            "tcp_orange": [0.15, 0.78, 0.76, 1.0],
        }
        for name, rgba in pal.items():
            mid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            if mid >= 0:
                world.model.mat_rgba[mid] = rgba
        world.model.light_diffuse[0] = [0.62, 0.60, 0.68]
        world.model.light_pos[0] = [0.35, -0.45, 1.45]
    else:
        for name in (
            "puck_blue",
            "block_amber",
            "goal_green",
            "goal_purple",
            "obs_red",
            "tcp_orange",
        ):
            mid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            if mid >= 0:
                world.model.mat_rgba[mid] = [
                    float(rng.uniform(0.10, 0.95)),
                    float(rng.uniform(0.10, 0.95)),
                    float(rng.uniform(0.10, 0.95)),
                    1.0,
                ]
        d = float(rng.uniform(0.50, 1.05))
        world.model.light_diffuse[0] = [
            d,
            d * float(rng.uniform(0.9, 1.05)),
            d * float(rng.uniform(0.9, 1.08)),
        ]
        world.model.light_pos[0] = [
            float(rng.uniform(0.20, 0.95)),
            float(rng.uniform(-0.55, 0.55)),
            float(rng.uniform(1.25, 2.0)),
        ]


def apply_clutter_to_world(
    world: "FrankaPandaWorld", rng: Optional[np.random.Generator] = None
) -> None:
    """Place 3 visual tabletop clutter distractors around the workspace (avoiding
    active objects/pads by >= 9 cm) with randomized shapes/albedos."""
    r = rng if rng is not None else np.random.default_rng(12345 + int(world.seed))
    avoid = [
        world.data.qpos[:2].copy(),
        world._primary_goal_xyz[:2].copy(),
        world.data.qpos[16:18].copy(),
        world.alt_goal_xyz[:2].copy(),
    ]
    if world.obstacle[3] > 0.5:
        avoid.append(np.array([world.obstacle[0], world.obstacle[1]], dtype=np.float64))
    z_heights = (0.018, 0.022, 0.022)
    for i, gid in enumerate(world._clutter_geom_ids):
        if gid < 0:
            continue
        placed = False
        for _ in range(40):
            cx = float(r.uniform(0.32, 0.78))
            cy = float(r.uniform(-0.24, 0.24))
            pt = np.array([cx, cy], dtype=np.float64)
            if all(float(np.linalg.norm(pt - a)) > 0.095 for a in avoid):
                world.model.geom_pos[gid] = [cx, cy, z_heights[i]]
                avoid.append(pt)
                placed = True
                break
        if not placed:
            world.model.geom_pos[gid] = [0.34, 0.22 * (1 if i % 2 == 0 else -1), z_heights[i]]
        mid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_MATERIAL, f"clutter_mat_{i}")
        if mid >= 0:
            world.model.mat_rgba[mid] = [
                float(r.uniform(0.15, 0.92)),
                float(r.uniform(0.15, 0.92)),
                float(r.uniform(0.15, 0.92)),
                1.0,
            ]
    mujoco.mj_forward(world.model, world.data)


def apply_camera_jitter_to_world(
    world: "FrankaPandaWorld",
    rng: Optional[np.random.Generator] = None,
    pos_range: float = 0.018,
    angle_deg: float = 1.8,
) -> None:
    """Apply bounded camera-extrinsic mount jitter (±pos_range m, ±angle_deg°)
    to ``cam_front`` and ``cam_side`` for sim-to-real calibration robustness."""
    r = rng if rng is not None else np.random.default_rng(777 + int(world.seed))
    for cname in ("cam_front", "cam_side"):
        cid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
        if cid < 0:
            continue
        dp = r.uniform(-pos_range, pos_range, 3)
        world.model.cam_pos[cid] = world._cam_pos_nom[cid] + dp
        axis = r.normal(0.0, 1.0, 3)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        ang = np.deg2rad(float(r.uniform(-angle_deg, angle_deg)))
        dq = np.array([np.cos(0.5 * ang), *(np.sin(0.5 * ang) * axis)], dtype=np.float64)
        q0 = world._cam_quat_nom[cid]
        # Quaternion multiplication dq * q0
        w1, x1, y1, z1 = dq
        w2, x2, y2, z2 = q0
        q_new = np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
        q_new /= max(float(np.linalg.norm(q_new)), 1e-9)
        world.model.cam_quat[cid] = q_new
    mujoco.mj_forward(world.model, world.data)


def ray_intersect_plane(
    uv: Tuple[float, float],
    cam: Tuple[np.ndarray, np.ndarray, np.ndarray],
    z_plane: float = 0.032,
) -> np.ndarray:
    """Intersect a single calibrated camera pixel ray with horizontal tabletop plane ``z = z_plane``."""
    K, pos, R = cam
    x_c = (uv[0] - K[0, 2]) / K[0, 0]
    y_c = -(uv[1] - K[1, 2]) / K[1, 1]
    d_w = R @ np.array([x_c, y_c, -1.0], dtype=np.float64)
    if abs(float(d_w[2])) < 1e-6:
        return np.array([0.50, 0.0, z_plane], dtype=np.float64)
    t = (z_plane - float(pos[2])) / float(d_w[2])
    return pos + t * d_w


def _color_centroid_with_area(
    img: np.ndarray, kind: str, min_pixels: int = 3
) -> Optional[Tuple[float, float, int]]:
    """Find 2D pixel centroid ``(u, v, n_pixels)`` for TCP, puck, block, pads, or barrier."""
    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)
    if kind == "tcp":  # warm orange-red (distinguished from crimson barrier by g - b > 15)
        mask = (r > 125) & (r - g > 42) & (r - b > 70) & (g - b > 15)
    elif kind == "obstacle":  # crimson red barrier wall
        mask = (r > 100) & (r - g > 55) & (r - b > 55) & (g - b <= 14)
    elif kind == "puck":  # vivid blue cylinder
        mask = (b > 130) & (b - r > 65) & (b - g > 30)
    elif kind == "block":  # amber-gold cube
        mask = (r > 140) & (g > 90) & (r - b > 80) & (g - b > 45) & (r - g < 85)
    elif kind == "purple":  # purple alt goal pad
        mask = (r > 85) & (b > 125) & (b - g > 50) & (r - g > 30)
    else:  # green primary goal pad ("green" / "goal")
        mask = (g > 130) & (g - r > 55) & (g - b > 45)
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def _color_centroid(
    img: np.ndarray, kind: str, min_pixels: int = 3
) -> Optional[Tuple[float, float]]:
    res = _color_centroid_with_area(img, kind, min_pixels=min_pixels)
    return (res[0], res[1]) if res is not None else None


class FrankaCameraSource:
    """Dual-camera 3D RGB perception StateSource (``--source pixels``): reads ONLY
    joint/gripper encoders ``(q, qd, gripper)`` and triangulates full 3D
    ``(ee, puck, block, green_pad, purple_pad, obstacle)`` STRICTLY from
    calibrated ``cam_front`` + ``cam_side`` RGB images with single-view ray-plane
    fallback, partial-occlusion area gating, and kinematic belief tracking across
    gripper occlusions (zero ground-truth object, pad, or obstacle simulator reads!)."""

    def __init__(self, online_ref=None):
        self._online_ref = online_ref
        self.reset()

    def reset(self) -> None:
        self._last_ee = np.array([0.42, 0.0, 0.075], dtype=np.float64)
        self._belief_obj = {
            "puck": np.array([0.46, 0.0, 0.032], dtype=np.float64),
            "block": np.array([0.45, -0.10, 0.030], dtype=np.float64),
        }
        self._seen_obj = {"puck": False, "block": False}
        self._peak_area = {"puck": 0, "block": 0}
        self._belief_pad = {
            "green": np.array([0.63, 0.0, 0.032], dtype=np.float64),
            "purple": np.array([0.61, -0.10, 0.032], dtype=np.float64),
        }
        self._seen_pad = {"green": False, "purple": False}
        self._obstacle: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._holding_visual: Optional[str] = None

    def acted(self, action) -> None:
        pass

    def read(self, world: FrankaPandaWorld) -> FrankaState:
        img_f, img_s = world.render_cameras()
        cam_f = world.camera_matrices("cam_front")
        cam_s = world.camera_matrices("cam_side")

        # 1. Exact analytical FK from joint encoders (matches real Franka FCI, zero simulator reads)
        self._last_ee = franka_fk(world.qpos_arm)

        # 2. Visual tabletop barrier detection (requires strong presence in both views)
        obs_f = _color_centroid(img_f, "obstacle", min_pixels=12)
        obs_s = _color_centroid(img_s, "obstacle", min_pixels=12)
        if obs_f is not None and obs_s is not None:
            p_obs = triangulate_two_views(obs_f, cam_f, obs_s, cam_s)
            if 0.30 < float(p_obs[0]) < 0.75 and abs(float(p_obs[1])) < 0.30:
                self._obstacle = (float(p_obs[0]), float(p_obs[1]), 0.048, 1.0)

        # 3. Visual target pads (static on tabletop: update cleanly when unoccluded)
        for pad_name in ("green", "purple"):
            pf = _color_centroid_with_area(img_f, pad_name, min_pixels=8)
            ps = _color_centroid_with_area(img_s, pad_name, min_pixels=8)
            if pf is not None and ps is not None:
                p3 = triangulate_two_views(pf[:2], cam_f, ps[:2], cam_s)
                p3[2] = 0.032
                p3 = np.clip(p3, [0.22, -0.40, 0.032], [0.85, 0.40, 0.032])
                if not self._seen_pad[pad_name]:
                    self._belief_pad[pad_name] = p3
                    self._seen_pad[pad_name] = True
                elif float(np.linalg.norm(p3[:2] - self._belief_pad[pad_name][:2])) < 0.035:
                    self._belief_pad[pad_name] = 0.85 * self._belief_pad[pad_name] + 0.15 * p3
            elif not self._seen_pad[pad_name]:
                if pf is not None:
                    self._belief_pad[pad_name] = np.clip(
                        ray_intersect_plane(pf[:2], cam_f, 0.032),
                        [0.22, -0.40, 0.032],
                        [0.85, 0.40, 0.032],
                    )
                    self._seen_pad[pad_name] = True
                elif ps is not None:
                    self._belief_pad[pad_name] = np.clip(
                        ray_intersect_plane(ps[:2], cam_s, 0.032),
                        [0.22, -0.40, 0.032],
                        [0.85, 0.40, 0.032],
                    )
                    self._seen_pad[pad_name] = True

        # 4. Visual 3D object tracking with Layer-1 partial-occlusion rejection & grasp belief
        grip = float(world.gripper)
        grasp_anchor = self._last_ee - np.array([0.0, 0.0, 0.052], dtype=np.float64)
        active_obj = getattr(world, "active_object", "puck")
        active_pad = getattr(world, "active_pad", "green")
        if grip >= 0.042:
            self._holding_visual = None

        for obj_name in ("puck", "block"):
            of = _color_centroid_with_area(img_f, obj_name, min_pixels=4)
            os_ = _color_centroid_with_area(img_s, obj_name, min_pixels=4)
            prev = self._belief_obj[obj_name]
            area_f = of[2] if of is not None else 0
            area_s = os_[2] if os_ is not None else 0
            tot_area = area_f + area_s
            self._peak_area[obj_name] = max(self._peak_area[obj_name], tot_area)

            # Check whether this object is currently grasped between closed fingers
            if grip < 0.039 and (
                self._holding_visual == obj_name
                or (
                    obj_name == active_obj
                    and self._seen_obj[obj_name]
                    and float(np.linalg.norm(prev - grasp_anchor)) < 0.075
                )
            ):
                self._holding_visual = obj_name
                # Fuse kinematic grasp anchor with clean 2-view stereo; detect missed/slipped grasp!
                est = np.clip(grasp_anchor, [0.22, -0.42, 0.030], [0.85, 0.42, 0.35])
                if of is not None and os_ is not None and area_f >= 10 and area_s >= 10:
                    p3 = triangulate_two_views(of[:2], cam_f, os_[:2], cam_s)
                    p3[2] = float(np.clip(p3[2] - 0.020, 0.030, 0.35))
                    if float(np.linalg.norm(p3 - est)) > 0.085:
                        # Visual grasp verification: object still sitting on table -> missed grasp!
                        self._holding_visual = None
                        self._belief_obj[obj_name] = np.clip(
                            p3, [0.22, -0.42, 0.030], [0.85, 0.42, 0.35]
                        )
                        continue
                    if float(np.linalg.norm(p3 - est)) < 0.055:
                        est = 0.70 * est + 0.30 * p3
                self._belief_obj[obj_name] = est
                continue

            # Not grasped: compute candidate visual pose (2-view stereo or 1-view tabletop plane)
            cand: Optional[np.ndarray] = None
            if of is not None and os_ is not None and min(area_f, area_s) >= 8:
                p3 = triangulate_two_views(of[:2], cam_f, os_[:2], cam_s)
                # Resting object on tabletop: clamp small top-face z offset cleanly
                z_est = 0.032 if p3[2] < 0.078 else float(np.clip(p3[2] - 0.020, 0.030, 0.35))
                cand = np.array([p3[0], p3[1], z_est], dtype=np.float64)
            elif of is not None and area_f >= 12:
                cand = ray_intersect_plane(of[:2], cam_f, 0.032)
            elif os_ is not None and area_s >= 12:
                cand = ray_intersect_plane(os_[:2], cam_s, 0.032)

            if cand is not None:
                cand = np.clip(cand, [0.22, -0.42, 0.030], [0.85, 0.42, 0.35])
                if not self._seen_obj[obj_name]:
                    self._belief_obj[obj_name] = cand
                    self._seen_obj[obj_name] = True
                else:
                    # Reject partial-occlusion spikes when the arm hovers over an untouched object!
                    arm_hovering = (
                        float(np.linalg.norm(self._last_ee[:2] - prev[:2])) < 0.095
                        and float(self._last_ee[2]) > 0.075
                    )
                    occluded_drop = tot_area < 0.55 * self._peak_area[obj_name]
                    jump = float(np.linalg.norm(cand[:2] - prev[:2]))
                    if (arm_hovering or occluded_drop) and jump > 0.022:
                        continue  # hold clean pre-occlusion belief!
                    if float(np.linalg.norm(self._last_ee - prev)) > 0.085 and jump > 0.045:
                        continue  # physically impossible teleport while untouched!
                    self._belief_obj[obj_name] = 0.50 * prev + 0.50 * cand

        obs = np.concatenate(
            [
                world.qpos_arm,
                world.qvel_arm,
                self._last_ee,
                self._belief_obj[active_obj],
                self._belief_pad[active_pad],
            ]
        ).astype(np.float64)
        scales = self._online_ref() if self._online_ref is not None else (1.0,) * ARM_DIM
        return FrankaState(
            obs=obs,
            b_scales=scales,
            obstacle=self._obstacle,
            gripper=grip,
            decidable=True,
        )


class FrankaVisionEdgeSource:
    """Zero-PyTorch Color-Free 3D Visual StateSource (``--source vision_edge``):
    uses ``DualViewVisionEdgeBundle`` (pure-NumPy Sobel+Luminance Spatial-Softmax
    Conv2D, ZERO color thresholds, ZERO PyTorch imports!) + exact analytical FK
    + Layer-1 belief & grasp verification to survive severe ``VisualShift``."""

    TARGET_NAMES = ("puck", "block", "green", "purple", "obstacle")

    def __init__(self, bundle_path="artifacts/franka_panda/vision_edge.npz", online_ref=None):
        from retroagi.framework.vision_edge import DualViewVisionEdgeBundle

        self.bundle = DualViewVisionEdgeBundle.load(bundle_path)
        self._online_ref = online_ref
        self.reset()

    def reset(self) -> None:
        self._last_ee = np.array([0.42, 0.0, 0.075], dtype=np.float64)
        self._belief_obj = {
            "puck": np.array([0.46, 0.0, 0.032], dtype=np.float64),
            "block": np.array([0.45, -0.10, 0.030], dtype=np.float64),
        }
        self._seen_obj = {"puck": False, "block": False}
        self._belief_pad = {
            "green": np.array([0.63, 0.0, 0.032], dtype=np.float64),
            "purple": np.array([0.61, -0.10, 0.032], dtype=np.float64),
        }
        self._seen_pad = {"green": False, "purple": False}
        self._obstacle: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._holding_visual: Optional[str] = None

    def acted(self, action) -> None:
        pass

    def read(self, world: FrankaPandaWorld) -> FrankaState:
        cam_f = world.camera_matrices("cam_front")
        cam_s = world.camera_matrices("cam_side")
        if self.bundle.front.in_channels == 4:
            img_f, dep_f, img_s, dep_s = world.render_cameras_rgbd()
            uv_f, pr_f = self.bundle.front.predict(img_f, dep_f)
            uv_s, pr_s = self.bundle.side.predict(img_s, dep_s)
        else:
            img_f, img_s = world.render_cameras()
            uv_f, pr_f = self.bundle.front.predict(img_f)
            uv_s, pr_s = self.bundle.side.predict(img_s)

        self._last_ee = franka_fk(world.qpos_arm)

        # Barrier (index 4)
        if pr_f[4] > 0.55 and pr_s[4] > 0.55:
            p_obs = triangulate_two_views(tuple(uv_f[4]), cam_f, tuple(uv_s[4]), cam_s)
            if 0.30 < float(p_obs[0]) < 0.75 and abs(float(p_obs[1])) < 0.30:
                self._obstacle = (float(p_obs[0]), float(p_obs[1]), 0.048, 1.0)

        # Static pads: green (2), purple (3)
        for idx, pad_name in ((2, "green"), (3, "purple")):
            if pr_f[idx] > 0.50 and pr_s[idx] > 0.50:
                p3 = triangulate_two_views(tuple(uv_f[idx]), cam_f, tuple(uv_s[idx]), cam_s)
                p3[2] = 0.032
                p3 = np.clip(p3, [0.22, -0.40, 0.032], [0.85, 0.40, 0.032])
                if not self._seen_pad[pad_name]:
                    self._belief_pad[pad_name] = p3
                    self._seen_pad[pad_name] = True
                elif float(np.linalg.norm(p3[:2] - self._belief_pad[pad_name][:2])) < 0.045:
                    self._belief_pad[pad_name] = 0.85 * self._belief_pad[pad_name] + 0.15 * p3

        # Dynamic objects: puck (0), block (1) with grasp belief & visual verification
        grip = float(world.gripper)
        grasp_anchor = self._last_ee - np.array([0.0, 0.0, 0.052], dtype=np.float64)
        active_obj = getattr(world, "active_object", "puck")
        active_pad = getattr(world, "active_pad", "green")
        if grip >= 0.042:
            self._holding_visual = None

        for idx, obj_name in ((0, "puck"), (1, "block")):
            prev = self._belief_obj[obj_name]
            seen_both = pr_f[idx] > 0.50 and pr_s[idx] > 0.50

            if grip < 0.039 and (
                self._holding_visual == obj_name
                or (
                    obj_name == active_obj
                    and self._seen_obj[obj_name]
                    and float(np.linalg.norm(prev - grasp_anchor)) < 0.078
                )
            ):
                self._holding_visual = obj_name
                est = np.clip(grasp_anchor, [0.22, -0.42, 0.030], [0.85, 0.42, 0.35])
                if seen_both:
                    p3 = triangulate_two_views(tuple(uv_f[idx]), cam_f, tuple(uv_s[idx]), cam_s)
                    p3 = np.clip(p3, [0.22, -0.42, 0.030], [0.85, 0.42, 0.35])
                    if float(np.linalg.norm(p3 - est)) > 0.095:
                        self._holding_visual = None
                        self._belief_obj[obj_name] = p3
                        continue
                    if float(np.linalg.norm(p3 - est)) < 0.060:
                        est = 0.72 * est + 0.28 * p3
                self._belief_obj[obj_name] = est
                continue

            if seen_both:
                p3 = triangulate_two_views(tuple(uv_f[idx]), cam_f, tuple(uv_s[idx]), cam_s)
                z_est = 0.032 if p3[2] < 0.078 else float(np.clip(p3[2], 0.030, 0.35))
                cand = np.clip(
                    np.array([p3[0], p3[1], z_est], dtype=np.float64),
                    [0.22, -0.42, 0.030],
                    [0.85, 0.42, 0.35],
                )
                if not self._seen_obj[obj_name]:
                    self._belief_obj[obj_name] = cand
                    self._seen_obj[obj_name] = True
                else:
                    arm_hovering = (
                        float(np.linalg.norm(self._last_ee[:2] - prev[:2])) < 0.095
                        and float(self._last_ee[2]) > 0.075
                    )
                    jump = float(np.linalg.norm(cand[:2] - prev[:2]))
                    if arm_hovering and jump > 0.025:
                        continue
                    if float(np.linalg.norm(self._last_ee - prev)) > 0.085 and jump > 0.050:
                        continue
                    self._belief_obj[obj_name] = 0.55 * prev + 0.45 * cand

        obs = np.concatenate(
            [
                world.qpos_arm,
                world.qvel_arm,
                self._last_ee,
                self._belief_obj[active_obj],
                self._belief_pad[active_pad],
            ]
        ).astype(np.float64)
        scales = self._online_ref() if self._online_ref is not None else (1.0,) * ARM_DIM
        return FrankaState(
            obs=obs,
            b_scales=scales,
            obstacle=self._obstacle,
            gripper=grip,
            decidable=True,
        )


class FrankaKeypointSource:
    """Color-free closed-loop 3D visual StateSource (``--source keypoints``):
    extracts 2D spatial-softmax keypoints from ``cam_front`` and ``cam_side``
    using self-supervised ``SpatialKeypointNet`` encoders (ZERO color thresholds!)
    and maps concatenated keypoints -> 3D ``(ee, obj, goal)`` via a tiny linear
    calibration readout, reading ONLY ``(q, qd)`` from robot encoders."""

    def __init__(self, nets, readout_w: np.ndarray, device: str = "cpu"):
        import torch

        self.nets = list(nets)
        self.readout_w = np.asarray(readout_w, dtype=np.float64)
        self.device = torch.device(device)
        for n in self.nets:
            n.eval()
            n.to(self.device)

    def reset(self) -> None:
        pass

    def acted(self, action) -> None:
        pass

    def read(self, world: FrankaPandaWorld) -> FrankaState:
        import torch

        from retroagi.framework.visual_keypoints import _resize_rgb

        img_f, img_s = world.render_cameras()
        z_parts = []
        with torch.no_grad():
            for net, img in zip(self.nets, (img_f, img_s)):
                xt = torch.from_numpy(_resize_rgb(img, net.img_size)).unsqueeze(0).to(self.device)
                kps, _ = net.detect(xt)
                z_parts.append(kps.reshape(-1).cpu().numpy().astype(np.float64))
        z = np.concatenate([*z_parts, np.array([1.0], dtype=np.float64)])
        pose7 = z @ self.readout_w  # [ee_x, ee_y, ee_z, obj_x, obj_y, goal_x, goal_y]
        ee = np.clip(pose7[:3], [0.15, -0.5, 0.02], [0.90, 0.5, 0.70])
        obj = np.array([np.clip(pose7[3], 0.22, 0.84), np.clip(pose7[4], -0.4, 0.4), 0.032])
        goal = np.array([np.clip(pose7[5], 0.22, 0.84), np.clip(pose7[6], -0.4, 0.4), 0.032])
        obs = np.concatenate([world.qpos_arm, world.qvel_arm, ee, obj, goal]).astype(np.float64)
        return FrankaState(obs=obs, b_scales=(1.0,) * ACT_DIM, decidable=True)
