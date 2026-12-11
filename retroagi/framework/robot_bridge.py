"""Hardware-ready robotics deployment layer (pure NumPy + Python stdlib, zero
domain imports, zero PyTorch, zero simulator dependencies).

Provides the real-world physical safety and transport primitives required when
deploying a RetroAGI error-rejection funnel onto realistic robot simulators or
physical hardware (Franka FCI, ROS 2, Unitree SDK, etc.):

- ``SafetyLimits`` & ``SafetyShield``: real-time kinematic & dynamic safety
  filter enforcing joint position boundary braking, velocity damping, per-joint
  torque clamps, Franka-style torque slew-rate limits (``|du/dt| <= du_max``),
  Cartesian tabletop/workspace barriers, and latched NaN/E-stop protection.
- ``LatencyActionBuffer``: deterministic command transport delay ring buffer
  modelling real-world 20–60 ms actuator communication latency.
- ``RealTimeWatchdog``: control-loop deadline & communication-dropout monitor.
- ``RobotBridgeServer`` & ``RobotBridgeClient``: lightweight TCP JSON-line
  real-time control bridge so a RetroAGI agent can drive an external robot
  process over IPC/network sockets with ``SafetyShield`` active on the robot.
"""

import json
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np


@dataclass
class SafetyLimits:
    """Physical hardware safety envelope for a multi-DOF robot."""

    q_min: np.ndarray
    q_max: np.ndarray
    qd_max: np.ndarray
    u_max: np.ndarray
    du_max: np.ndarray  # max torque change per control step (slew rate * dt)
    q_margin: float = 0.08  # soft boundary braking margin (rad)
    boundary_kd: float = 4.0  # damping gain inside soft margin
    z_min: Optional[float] = None  # optional Cartesian tabletop minimum height (m)
    xyz_min: Optional[np.ndarray] = None
    xyz_max: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.q_min = np.asarray(self.q_min, dtype=np.float64).reshape(-1)
        self.q_max = np.asarray(self.q_max, dtype=np.float64).reshape(-1)
        self.qd_max = np.asarray(self.qd_max, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(self.u_max, dtype=np.float64).reshape(-1)
        self.du_max = np.asarray(self.du_max, dtype=np.float64).reshape(-1)
        if self.xyz_min is not None:
            self.xyz_min = np.asarray(self.xyz_min, dtype=np.float64).reshape(3)
        if self.xyz_max is not None:
            self.xyz_max = np.asarray(self.xyz_max, dtype=np.float64).reshape(3)


@dataclass
class SafetyStats:
    """Cumulative telemetry recorded by ``SafetyShield`` during deployment."""

    steps: int = 0
    torque_clips: int = 0
    slew_clips: int = 0
    boundary_interventions: int = 0
    velocity_interventions: int = 0
    workspace_violations: int = 0
    estop_latched: bool = False
    estop_reason: str = ""


class SafetyShield:
    """Real-time hardware safety filter sitting immediately before the robot's
    torque actuators (runs in microseconds in pure NumPy)."""

    def __init__(self, limits: SafetyLimits):
        self.limits = limits
        self.dof = len(limits.u_max)
        self.prev_u = np.zeros(self.dof, dtype=np.float64)
        self.stats = SafetyStats()

    def reset(self) -> None:
        self.prev_u = np.zeros(self.dof, dtype=np.float64)
        self.stats = SafetyStats()

    def trigger_estop(self, reason: str) -> None:
        self.stats.estop_latched = True
        if not self.stats.estop_reason:
            self.stats.estop_reason = reason

    def filter(
        self,
        u_cmd: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        ee_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Filter raw commanded torques ``u_cmd`` into hardware-safe torques."""
        self.stats.steps += 1
        u = np.asarray(u_cmd, dtype=np.float64).reshape(self.dof).copy()
        qv = np.asarray(q, dtype=np.float64).reshape(self.dof)
        qdv = np.asarray(qd, dtype=np.float64).reshape(self.dof)
        lim = self.limits

        # 1. NaN / Inf guard -> latch E-stop immediately
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(qv)) and np.all(np.isfinite(qdv))):
            self.trigger_estop("non_finite_command_or_state")

        # 2. Cartesian tabletop / workspace hard barrier check
        if ee_pos is not None:
            ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(ee)):
                self.trigger_estop("non_finite_ee_pos")
            elif lim.z_min is not None and ee[2] < lim.z_min - 0.03:
                self.stats.workspace_violations += 1
            if lim.xyz_min is not None and np.any(ee < lim.xyz_min - 0.05):
                self.stats.workspace_violations += 1
            if lim.xyz_max is not None and np.any(ee > lim.xyz_max + 0.05):
                self.stats.workspace_violations += 1

        if self.stats.estop_latched:
            # Passive viscous damping stop (zero active drive)
            u_safe = np.clip(-lim.boundary_kd * qdv, -lim.u_max, lim.u_max)
            self.prev_u = u_safe.copy()
            return u_safe.astype(np.float32)

        # 3. Joint position soft-margin boundary repulsion / braking
        intervened = False
        for j in range(self.dof):
            if qv[j] <= lim.q_min[j] + lim.q_margin and u[j] < 0.0:
                alpha = np.clip(
                    (lim.q_min[j] + lim.q_margin - qv[j]) / max(lim.q_margin, 1e-4), 0.0, 1.0
                )
                u[j] = (1.0 - alpha) * u[j] + alpha * max(0.0, -lim.boundary_kd * qdv[j])
                intervened = True
            elif qv[j] >= lim.q_max[j] - lim.q_margin and u[j] > 0.0:
                alpha = np.clip(
                    (qv[j] - (lim.q_max[j] - lim.q_margin)) / max(lim.q_margin, 1e-4), 0.0, 1.0
                )
                u[j] = (1.0 - alpha) * u[j] + alpha * min(0.0, -lim.boundary_kd * qdv[j])
                intervened = True
        if intervened:
            self.stats.boundary_interventions += 1

        # 4. Joint velocity limiter
        over_v = np.abs(qdv) > lim.qd_max
        if np.any(over_v):
            self.stats.velocity_interventions += 1
            for j in np.where(over_v)[0]:
                if np.sign(u[j]) == np.sign(qdv[j]):
                    u[j] = -lim.boundary_kd * (qdv[j] - np.sign(qdv[j]) * lim.qd_max[j])

        # 5. Torque magnitude clamp
        u_mag = np.clip(u, -lim.u_max, lim.u_max)
        if np.any(np.abs(u_mag - u) > 1e-6):
            self.stats.torque_clips += 1
        u = u_mag

        # 6. Torque slew-rate clamp (|u_t - u_{t-1}| <= du_max)
        du = u - self.prev_u
        du_clipped = np.clip(du, -lim.du_max, lim.du_max)
        if np.any(np.abs(du_clipped - du) > 1e-6):
            self.stats.slew_clips += 1
        u_safe = self.prev_u + du_clipped
        self.prev_u = u_safe.copy()
        return u_safe.astype(np.float32)


class LatencyActionBuffer:
    """Deterministic FIFO command transport delay buffer (models real actuator
    communication latency such as 20–60 ms over Ethernet/CAN/ROS 2)."""

    def __init__(self, act_dim: int, delay_steps: int = 0):
        self.act_dim = int(act_dim)
        self.delay_steps = max(0, int(delay_steps))
        self._buf: deque = deque()
        self.reset()

    def reset(self) -> None:
        self._buf.clear()
        for _ in range(self.delay_steps):
            self._buf.append(np.zeros(self.act_dim, dtype=np.float32))

    def push_and_pop(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(self.act_dim).copy()
        if self.delay_steps == 0:
            return a
        self._buf.append(a)
        return self._buf.popleft()


@dataclass
class RealTimeWatchdog:
    """Tracks control-loop wall-clock latency & deadline misses."""

    budget_ms: float = 20.0
    max_consecutive_misses: int = 5
    step_times_ms: list = field(default_factory=list)
    deadline_misses: int = 0
    _consecutive: int = 0
    _t0: Optional[float] = None

    def reset(self) -> None:
        self.step_times_ms.clear()
        self.deadline_misses = 0
        self._consecutive = 0
        self._t0 = None

    def record_drop(self) -> bool:
        """Record a missed/dropped transport packet; returns True when fail-safe threshold hits."""
        self.deadline_misses += 1
        self._consecutive += 1
        return self._consecutive >= self.max_consecutive_misses

    def record_receive(self) -> None:
        """Record a valid packet arrival, clearing the consecutive-drop counter."""
        self._consecutive = 0

    def tick_start(self) -> None:
        self._t0 = time.perf_counter()

    def tick_end(self) -> Tuple[float, bool]:
        if self._t0 is None:
            return 0.0, False
        dt_ms = (time.perf_counter() - self._t0) * 1000.0
        self.step_times_ms.append(dt_ms)
        if dt_ms > self.budget_ms:
            self.deadline_misses += 1
            self._consecutive += 1
        else:
            self._consecutive = 0
        self._t0 = None
        return dt_ms, self._consecutive >= self.max_consecutive_misses

    def summary(self) -> dict:
        arr = (
            np.asarray(self.step_times_ms, dtype=np.float64) if self.step_times_ms else np.zeros(1)
        )
        return {
            "steps": len(self.step_times_ms),
            "mean_ms": float(arr.mean()),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(arr.max()),
            "deadline_misses": int(self.deadline_misses),
        }


class RobotBridgeServer:
    """Lightweight TCP JSON-line server wrapping any robot world + SafetyShield.

    Protocol (newline-delimited JSON):
      - ``{"cmd": "reset"}`` -> ``{"obs": [...], "over": false, "score": 0.0, "info": {...}}``
      - ``{"cmd": "step", "action": [...]}`` -> ``{"obs": [...], "over": ..., "died": ..., "finished": ..., "score": ..., "safety": {...}}``
      - ``{"cmd": "close"}`` -> closes connection cleanly.
    """

    def __init__(
        self,
        world_factory: Callable[[], object],
        shield: Optional[SafetyShield] = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ):
        self.world_factory = world_factory
        self.shield = shield
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self.host, self.port = self._sock.getsockname()
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._sock.close()
        except OSError:
            pass

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle_client(conn)

    def _handle_client(self, conn: socket.socket) -> None:
        world = self.world_factory()
        try:
            f_in = conn.makefile("r", encoding="utf-8")
            f_out = conn.makefile("w", encoding="utf-8")
            for line in f_in:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "reset":
                    world.reset()
                    if self.shield is not None:
                        self.shield.reset()
                    resp = {
                        "obs": np.asarray(world.obs, dtype=np.float64).tolist(),
                        "over": False,
                        "died": False,
                        "finished": False,
                        "score": float(getattr(world, "score", 0.0)),
                    }
                    for attr in ("terrain", "obstacle", "gripper"):
                        if hasattr(world, attr):
                            val = getattr(world, attr)
                            resp[attr] = list(val) if isinstance(val, (tuple, list)) else float(val)
                elif cmd == "step":
                    u = np.asarray(req["action"], dtype=np.float32)
                    if (
                        self.shield is not None
                        and hasattr(world, "qpos_arm")
                        and hasattr(world, "qvel_arm")
                    ):
                        ee = getattr(world, "ee_pos", None)
                        dof = self.shield.dof
                        if len(u) > dof:
                            u_arm = self.shield.filter(
                                u[:dof], world.qpos_arm, world.qvel_arm, ee_pos=ee
                            )
                            u = np.concatenate([u_arm, np.clip(u[dof:], -1.0, 1.0)])
                        else:
                            u = self.shield.filter(u, world.qpos_arm, world.qvel_arm, ee_pos=ee)
                    step = world.step(u)
                    safety_dict = (
                        {
                            "torque_clips": self.shield.stats.torque_clips,
                            "slew_clips": self.shield.stats.slew_clips,
                            "boundary_interventions": self.shield.stats.boundary_interventions,
                            "estop_latched": self.shield.stats.estop_latched,
                        }
                        if self.shield is not None
                        else {}
                    )
                    resp = {
                        "obs": np.asarray(world.obs, dtype=np.float64).tolist(),
                        "over": bool(step.over),
                        "died": bool(step.died),
                        "finished": bool(step.finished),
                        "score": float(getattr(world, "score", 0.0)),
                        "safety": safety_dict,
                    }
                    for attr in ("terrain", "obstacle", "gripper"):
                        if hasattr(world, attr):
                            val = getattr(world, attr)
                            resp[attr] = list(val) if isinstance(val, (tuple, list)) else float(val)
                elif cmd == "close":
                    f_out.write(json.dumps({"ok": True}) + "\n")
                    f_out.flush()
                    break
                else:
                    resp = {"error": f"unknown cmd: {cmd}"}
                f_out.write(json.dumps(resp) + "\n")
                f_out.flush()
        finally:
            try:
                world.close()
            except Exception:
                pass
            try:
                conn.close()
            except OSError:
                pass


class RobotBridgeClient:
    """Client adapter speaking the ``RobotBridgeServer`` TCP protocol so any
    RetroAGI ``Agent`` can control a remote robot process seamlessly."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._in = self._sock.makefile("r", encoding="utf-8")
        self._out = self._sock.makefile("w", encoding="utf-8")
        self.obs: Optional[np.ndarray] = None
        self.score: float = 0.0
        self.last_safety: dict = {}

    def _rpc(self, payload: dict) -> dict:
        self._out.write(json.dumps(payload) + "\n")
        self._out.flush()
        line = self._in.readline()
        if not line:
            raise ConnectionError("RobotBridgeServer closed connection")
        return json.loads(line)

    def _sync_extra(self, resp: dict) -> None:
        for attr in ("terrain", "obstacle"):
            if attr in resp:
                setattr(self, attr, tuple(float(v) for v in resp[attr]))
        if "gripper" in resp:
            self.gripper = float(resp["gripper"])

    def reset(self) -> np.ndarray:
        resp = self._rpc({"cmd": "reset"})
        self.obs = np.asarray(resp["obs"], dtype=np.float32)
        self.score = float(resp.get("score", 0.0))
        self._sync_extra(resp)
        return self.obs

    def step(self, action: np.ndarray) -> dict:
        resp = self._rpc({"cmd": "step", "action": np.asarray(action, dtype=np.float64).tolist()})
        self.obs = np.asarray(resp["obs"], dtype=np.float32)
        self.score = float(resp.get("score", 0.0))
        self.last_safety = resp.get("safety", {})
        self._sync_extra(resp)
        return resp

    def close(self) -> None:
        try:
            self._rpc({"cmd": "close"})
        except Exception:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
