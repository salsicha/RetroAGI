"""Drop-in physical hardware bridge adapters & Hardware-in-the-Loop (HIL) fault
channel (100% pure Python + NumPy, zero domain imports, zero PyTorch, zero
hard ROS 2 / vendor SDK dependencies).

Provides production message-contract adapters ready for day-1 hardware bring-up
while remaining fully unit-testable offline via loopback transports:

- ``FrankaFCIAdapter``: matches ``libfranka`` / ``franka_ros2`` 7-DOF torque +
  2-finger parallel gripper contracts (normalized ``u in [-1, 1]^8`` <-> N*m
  joint torques & gripper width in meters) gated by ``SafetyShield`` and
  ``RealTimeWatchdog``.
- ``UnitreeGo2SDK2Adapter``: matches ``unitree_sdk2`` / CycloneDDS ``LowState``
  <-> ``LowCmd`` 12-motor PD+torque contract gated by ``SafetyShield`` and
  ``RealTimeWatchdog``.
- ``HILFaultChannel``: deterministic Hardware-in-the-Loop stress injector
  simulating packet loss, variable transport jitter (20-80 ms), frozen sensor
  frames, encoder bias drift, and link-loss watchdog fail-safe latching.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

from .robot_bridge import RealTimeWatchdog, SafetyLimits, SafetyShield


@dataclass
class FrankaFCIState:
    """Normalized representation of a ``libfranka`` / ``franka_ros2`` state packet."""

    q: np.ndarray  # (7,) rad
    dq: np.ndarray  # (7,) rad/s
    tau_j: np.ndarray  # (7,) N*m measured joint torques
    gripper_width: float = 0.054  # m (half-aperture per finger or total/2)
    ee_pos: Optional[np.ndarray] = None  # optional (3,) m from FCI O_T_EE
    timestamp_s: float = 0.0


@dataclass
class FrankaFCICommand:
    """Hardware-safe ``libfranka`` / ``franka_ros2`` torque & gripper command."""

    tau_d: np.ndarray  # (7,) N*m desired joint torques (gravity-compensated)
    gripper_width_m: float  # target finger opening (m)
    gripper_force_n: float = 20.0
    estop_active: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau_d": [round(float(x), 4) for x in self.tau_d],
            "gripper_width_m": round(float(self.gripper_width_m), 5),
            "gripper_force_n": round(float(self.gripper_force_n), 2),
            "estop_active": bool(self.estop_active),
        }


class FrankaFCIAdapter:
    """Drop-in ``libfranka`` / ``franka_ros2`` contract adapter with mandatory
    ``SafetyShield`` torque/slew clamping and ``RealTimeWatchdog`` damping."""

    DEFAULT_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
    DEFAULT_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
    DEFAULT_QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
    DEFAULT_TORQUE_SCALE = np.array([28.0, 28.0, 22.0, 22.0, 9.0, 9.0, 6.0])
    DEFAULT_TAU_RATED_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])

    def __init__(
        self,
        *,
        torque_scale: Optional[Sequence[float]] = None,
        control_hz: float = 50.0,
        max_consecutive_drops: int = 3,
        send_fn: Optional[Callable[[FrankaFCICommand], None]] = None,
    ):
        self.torque_scale = (
            np.asarray(torque_scale, dtype=np.float64).reshape(7)
            if torque_scale is not None
            else self.DEFAULT_TORQUE_SCALE.copy()
        )
        limits = SafetyLimits(
            q_min=self.DEFAULT_Q_MIN,
            q_max=self.DEFAULT_Q_MAX,
            qd_max=self.DEFAULT_QD_MAX,
            u_max=np.ones(7, dtype=np.float64),
            du_max=np.full(7, 0.55, dtype=np.float64),
            q_margin=0.08,
            boundary_kd=3.5,
            z_min=0.02,
            xyz_min=np.array([0.12, -0.55, 0.02]),
            xyz_max=np.array([0.92, 0.55, 0.88]),
        )
        self.shield = SafetyShield(limits)
        self.watchdog = RealTimeWatchdog(
            budget_ms=1000.0 / max(control_hz, 1.0),
            max_consecutive_misses=max_consecutive_drops,
        )
        self.send_fn = send_fn
        self.commands_sent = 0

    def reset(self) -> None:
        self.shield.reset()
        self.watchdog.reset()
        self.commands_sent = 0

    def parse_ros2_joint_state(self, msg: Dict[str, Any]) -> FrankaFCIState:
        """Decode a ``sensor_msgs/JointState`` JSON/dict packet into ``FrankaFCIState``."""
        pos = np.asarray(msg.get("position", [0.0] * 7), dtype=np.float64)
        vel = np.asarray(msg.get("velocity", [0.0] * 7), dtype=np.float64)
        eff = np.asarray(msg.get("effort", [0.0] * 7), dtype=np.float64)
        grip = float(msg.get("gripper_width", 0.054))
        if len(pos) >= 9 and "gripper_width" not in msg:
            grip = float(0.5 * (pos[7] + pos[8]))
        ee = msg.get("ee_pos")
        return FrankaFCIState(
            q=pos[:7],
            dq=vel[:7],
            tau_j=eff[:7],
            gripper_width=grip,
            ee_pos=np.asarray(ee, dtype=np.float64).reshape(3) if ee is not None else None,
            timestamp_s=float(msg.get("timestamp_s", 0.0)),
        )

    def build_command(
        self,
        u_norm: np.ndarray,
        state: FrankaFCIState,
        *,
        comm_ok: bool = True,
    ) -> FrankaFCICommand:
        """Convert normalized 8-DOF agent command ``u_norm`` -> hardware-safe
        ``FrankaFCICommand`` (N*m + gripper meters) with E-stop & watchdog gating."""
        u_arr = np.asarray(u_norm, dtype=np.float64).reshape(-1)
        u_arm = u_arr[:7]
        u_grip = float(u_arr[7]) if len(u_arr) >= 8 else -1.0

        if not comm_ok:
            if self.watchdog.record_drop():
                self.shield.trigger_estop("watchdog_comm_timeout")
        else:
            self.watchdog.record_receive()

        u_safe = self.shield.filter(u_arm, state.q, state.dq, ee_pos=state.ee_pos)
        tau_d = np.clip(
            u_safe.astype(np.float64) * self.torque_scale,
            -self.DEFAULT_TAU_RATED_MAX,
            self.DEFAULT_TAU_RATED_MAX,
        )
        grip_m = float(np.clip(0.054 - 0.026 * (0.5 * (u_grip + 1.0)), 0.028, 0.056))
        cmd = FrankaFCICommand(
            tau_d=tau_d,
            gripper_width_m=grip_m,
            gripper_force_n=22.0 if u_grip > 0.0 else 5.0,
            estop_active=self.shield.stats.estop_latched,
        )
        if self.send_fn is not None:
            self.send_fn(cmd)
        self.commands_sent += 1
        return cmd


@dataclass
class UnitreeLowState:
    """Normalized representation of a ``unitree_sdk2`` ``LowState`` DDS packet."""

    imu_quat: np.ndarray  # (4,) [w, x, y, z]
    imu_gyro: np.ndarray  # (3,) rad/s
    q: np.ndarray  # (12,) rad
    dq: np.ndarray  # (12,) rad/s
    tau_est: np.ndarray  # (12,) N*m
    timestamp_s: float = 0.0


@dataclass
class UnitreeLowCmd:
    """Hardware-safe ``unitree_sdk2`` ``LowCmd`` 12-motor PD+torque packet."""

    q_des: np.ndarray  # (12,) rad
    dq_des: np.ndarray  # (12,) rad/s
    kp: np.ndarray  # (12,) N*m/rad
    kd: np.ndarray  # (12,) N*m*s/rad
    tau_ff: np.ndarray  # (12,) N*m
    mode: int = 0x01  # FOC servo mode
    estop_active: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": int(self.mode),
            "estop_active": bool(self.estop_active),
            "motor_cmd": [
                {
                    "mode": int(self.mode),
                    "q": round(float(self.q_des[i]), 4),
                    "dq": round(float(self.dq_des[i]), 4),
                    "kp": round(float(self.kp[i]), 2),
                    "kd": round(float(self.kd[i]), 2),
                    "tau": round(float(self.tau_ff[i]), 3),
                }
                for i in range(12)
            ],
        }


class UnitreeGo2SDK2Adapter:
    """Drop-in ``unitree_sdk2`` / CycloneDDS contract adapter for 12-DOF Go2 with
    mandatory ``SafetyShield`` clamping and damped-stand ``RealTimeWatchdog``."""

    DEFAULT_Q_STAND = np.array(
        [0.0, 0.80, -1.55, 0.0, 0.80, -1.55, 0.0, 0.80, -1.55, 0.0, 0.80, -1.55],
        dtype=np.float64,
    )
    DEFAULT_Q_MIN = np.array([-0.85, -1.0, -2.65] * 4, dtype=np.float64)
    DEFAULT_Q_MAX = np.array([0.85, 3.0, -0.85] * 4, dtype=np.float64)
    DEFAULT_ACT_SCALE = np.array([0.28, 0.45, 0.50] * 4, dtype=np.float64)

    def __init__(
        self,
        *,
        kp: float = 28.0,
        kd: float = 1.8,
        control_hz: float = 50.0,
        max_consecutive_drops: int = 3,
        send_fn: Optional[Callable[[UnitreeLowCmd], None]] = None,
    ):
        self.kp_nom = float(kp)
        self.kd_nom = float(kd)
        limits = SafetyLimits(
            q_min=self.DEFAULT_Q_MIN,
            q_max=self.DEFAULT_Q_MAX,
            qd_max=np.full(12, 16.0, dtype=np.float64),
            u_max=np.ones(12, dtype=np.float64),
            du_max=np.full(12, 0.65, dtype=np.float64),
            q_margin=0.06,
            boundary_kd=1.5,
        )
        self.shield = SafetyShield(limits)
        self.watchdog = RealTimeWatchdog(
            budget_ms=1000.0 / max(control_hz, 1.0),
            max_consecutive_misses=max_consecutive_drops,
        )
        self.send_fn = send_fn
        self.commands_sent = 0

    def reset(self) -> None:
        self.shield.reset()
        self.watchdog.reset()
        self.commands_sent = 0

    def parse_dds_low_state(self, msg: Dict[str, Any]) -> UnitreeLowState:
        """Decode a ``unitree_sdk2`` ``LowState`` dict into ``UnitreeLowState``."""
        imu = msg.get("imu_state", {})
        quat = np.asarray(imu.get("quaternion", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(4)
        gyro = np.asarray(imu.get("gyroscope", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        motors = msg.get("motor_state", [])
        q = np.array([float(motors[i]["q"]) if i < len(motors) else 0.0 for i in range(12)])
        dq = np.array([float(motors[i]["dq"]) if i < len(motors) else 0.0 for i in range(12)])
        tau = np.array(
            [float(motors[i].get("tau_est", 0.0)) if i < len(motors) else 0.0 for i in range(12)]
        )
        return UnitreeLowState(
            imu_quat=quat,
            imu_gyro=gyro,
            q=q,
            dq=dq,
            tau_est=tau,
            timestamp_s=float(msg.get("timestamp_s", 0.0)),
        )

    def build_command(
        self,
        u_norm: np.ndarray,
        state: UnitreeLowState,
        *,
        comm_ok: bool = True,
    ) -> UnitreeLowCmd:
        """Convert normalized 12-DOF command ``u_norm`` -> hardware-safe
        ``UnitreeLowCmd`` (switches cleanly to zero-kp viscous damping on E-stop)."""
        u_arr = np.asarray(u_norm, dtype=np.float64).reshape(12)
        if not comm_ok:
            if self.watchdog.record_drop():
                self.shield.trigger_estop("watchdog_comm_timeout")
        else:
            self.watchdog.record_receive()

        u_safe = self.shield.filter(u_arr, state.q, state.dq)
        if self.shield.stats.estop_latched:
            # Passive viscous damping stop (kp=0, kd=3.5 -> gentle collapse, zero violent kicks)
            cmd = UnitreeLowCmd(
                q_des=state.q.copy(),
                dq_des=np.zeros(12, dtype=np.float64),
                kp=np.zeros(12, dtype=np.float64),
                kd=np.full(12, 3.5, dtype=np.float64),
                tau_ff=np.zeros(12, dtype=np.float64),
                mode=0x01,
                estop_active=True,
            )
        else:
            q_des = np.clip(
                self.DEFAULT_Q_STAND + u_safe.astype(np.float64) * self.DEFAULT_ACT_SCALE,
                self.DEFAULT_Q_MIN,
                self.DEFAULT_Q_MAX,
            )
            cmd = UnitreeLowCmd(
                q_des=q_des,
                dq_des=np.zeros(12, dtype=np.float64),
                kp=np.full(12, self.kp_nom, dtype=np.float64),
                kd=np.full(12, self.kd_nom, dtype=np.float64),
                tau_ff=np.zeros(12, dtype=np.float64),
                mode=0x01,
                estop_active=False,
            )
        if self.send_fn is not None:
            self.send_fn(cmd)
        self.commands_sent += 1
        return cmd


@dataclass
class HILStressProfile:
    """Configurable Hardware-in-the-Loop transport & sensor fault profile."""

    name: str = "nominal"
    packet_drop_prob: float = 0.0
    delay_min_steps: int = 0
    delay_max_steps: int = 0
    sensor_freeze_prob: float = 0.0
    encoder_bias_std: float = 0.0
    max_consecutive_drops: int = 4


@dataclass
class HILStats:
    packets_sent: int = 0
    packets_dropped: int = 0
    sensor_freezes: int = 0
    watchdog_trips: int = 0
    max_delay_observed: int = 0
    estop_latched: bool = False


class HILFaultChannel:
    """Hardware-in-the-Loop fault-injection channel sitting between an agent and
    any robot simulator / hardware bridge (pure NumPy, deterministic seed).

    Injects packet loss, variable transport latency jitter, frozen sensor frames,
    persistent joint encoder bias, and watchdog fail-safe latching.
    """

    def __init__(
        self,
        act_dim: int,
        obs_dim: int,
        profile: HILStressProfile,
        *,
        q_slice: Tuple[int, int] = (0, 7),
        seed: int = 0,
    ):
        self.act_dim = int(act_dim)
        self.obs_dim = int(obs_dim)
        self.profile = profile
        self.q_slice = q_slice
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.watchdog = RealTimeWatchdog(
            budget_ms=20.0, max_consecutive_misses=profile.max_consecutive_drops
        )
        self._queue: Deque[np.ndarray] = deque()
        self._last_cmd = np.zeros(self.act_dim, dtype=np.float32)
        self._last_obs: Optional[np.ndarray] = None
        self._encoder_bias = np.zeros(q_slice[1] - q_slice[0], dtype=np.float64)
        self.stats = HILStats()
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.watchdog.reset()
        self._queue.clear()
        self._last_cmd = np.zeros(self.act_dim, dtype=np.float32)
        self._last_obs = None
        q_len = self.q_slice[1] - self.q_slice[0]
        self._encoder_bias = (
            self._rng.normal(0.0, self.profile.encoder_bias_std, q_len)
            if self.profile.encoder_bias_std > 0.0
            else np.zeros(q_len, dtype=np.float64)
        )
        self.stats = HILStats()

    def filter_obs(self, obs: np.ndarray) -> np.ndarray:
        """Apply sensor freeze and persistent encoder calibration bias."""
        cur = np.asarray(obs, dtype=np.float64).copy()
        if self.profile.encoder_bias_std > 0.0:
            q0, q1 = self.q_slice
            cur[q0:q1] += self._encoder_bias
        if self._last_obs is not None and self._rng.random() < self.profile.sensor_freeze_prob:
            self.stats.sensor_freezes += 1
            return self._last_obs.copy()
        self._last_obs = cur.copy()
        return cur

    def transmit_action(
        self,
        u: np.ndarray,
        *,
        force_drop: bool = False,
        safe_damping_u: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Pass command through packet-drop, variable-jitter, and watchdog fail-safe."""
        self.stats.packets_sent += 1
        u_arr = np.asarray(u, dtype=np.float32).reshape(self.act_dim)

        dropped = force_drop or (self._rng.random() < self.profile.packet_drop_prob)
        if dropped:
            self.stats.packets_dropped += 1
            if self.watchdog.record_drop():
                self.stats.watchdog_trips += 1
                self.stats.estop_latched = True
            u_in = self._last_cmd.copy()
        else:
            self.watchdog.record_receive()
            self._last_cmd = u_arr.copy()
            u_in = u_arr

        if self.stats.estop_latched:
            return (
                np.asarray(safe_damping_u, dtype=np.float32).reshape(self.act_dim)
                if safe_damping_u is not None
                else np.zeros(self.act_dim, dtype=np.float32)
            )

        # Variable transport jitter (delay_min .. delay_max steps)
        d_lo = max(0, int(self.profile.delay_min_steps))
        d_hi = max(d_lo, int(self.profile.delay_max_steps))
        self._queue.append(u_in)
        target_delay = int(self._rng.integers(d_lo, d_hi + 1)) if d_hi > d_lo else d_lo
        self.stats.max_delay_observed = max(self.stats.max_delay_observed, target_delay)
        if len(self._queue) <= target_delay:
            return self._queue[0].copy()
        while len(self._queue) > target_delay + 1:
            self._queue.popleft()
        return self._queue.popleft().copy()
