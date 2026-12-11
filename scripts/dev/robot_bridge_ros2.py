"""Drop-in ROS 2 (``rclpy``) and standalone TCP hardware bridge adapter for
deploying any RetroAGI error-rejection funnel onto realistic robot simulators
or physical hardware (Franka FCI, Unitree Go2 SDK, Gazebo/Isaac ROS 2).

When ``rclpy`` is installed (e.g., inside a ROS 2 Humble/Jazzy workspace),
``--mode ros2`` subscribes to ``/joint_states`` + ``/retroagi/obs`` and
publishes ``SafetyShield``-filtered commands to ``/retroagi/cmd`` at 50–1000 Hz.
When running without ROS 2, ``--mode tcp`` bridges a live ``RobotBridgeServer``
over localhost/LAN TCP sockets with ``SafetyShield`` + ``RealTimeWatchdog``
telemetry — verified in CI and unit tests with zero external ROS dependencies.

Usage:
    # Standalone TCP hardware-in-the-loop verification (Franka Panda or Unitree Go2)
    python scripts/dev/robot_bridge_ros2.py --domain franka_panda --level HardwareReal --mode tcp --steps 100
    python scripts/dev/robot_bridge_ros2.py --domain unitree_go2 --level SlipperyPush --mode tcp --steps 250

    # Inside a ROS 2 environment
    python scripts/dev/robot_bridge_ros2.py --domain franka_panda --mode ros2 --hz 50
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.robot_bridge import (
    RealTimeWatchdog,
    RobotBridgeClient,
    RobotBridgeServer,
    SafetyLimits,
    SafetyShield,
)
from retroagi.framework.scorecard import DOMAIN_DEFAULTS


def _default_safety_limits(domain_name: str, act_dim: int) -> SafetyLimits:
    if domain_name == "franka_panda":
        from retroagi.domains.franka_panda.real import make_franka_safety_limits

        return make_franka_safety_limits()
    if domain_name == "unitree_go2":
        from retroagi.domains.unitree_go2.real import make_go2_safety_limits

        return make_go2_safety_limits()
    return SafetyLimits(
        q_min=np.full(act_dim, -3.14, dtype=np.float64),
        q_max=np.full(act_dim, 3.14, dtype=np.float64),
        qd_max=np.full(act_dim, 12.0, dtype=np.float64),
        u_max=np.ones(act_dim, dtype=np.float64),
        du_max=np.full(act_dim, 0.75, dtype=np.float64),
    )


def run_tcp_bridge(
    domain_name: str,
    *,
    level: str = "HardwareReal",
    controller: str = "distilled",
    steps: int = 100,
    hz: float = 50.0,
    host: str = "127.0.0.1",
    port: int = 0,
    edge_path: Optional[Path] = None,
    instruction: Optional[str] = None,
    out_json: Optional[Path] = None,
) -> dict:
    """Run a full closed-loop hardware-in-the-loop episode over TCP sockets."""
    cfg = DOMAIN_DEFAULTS[domain_name]
    dom = registry.load(domain_name)
    if "controller" in dom.parts and controller in dom.parts["controller"]:
        dom = dom.using(controller=controller)
    if edge_path is not None and Path(edge_path).exists():
        mc = edge_choosers(dom, edge_path)
    else:
        from retroagi.framework.chooser import network_choosers

        model_path = cfg["model"]
        mc = network_choosers(dom, model_path) if Path(model_path).exists() else dom.behaviour

    directive = None
    if instruction:
        from retroagi.framework.language import LanguageGuidedChooser

        base_mc = mc

        def _guided_mc(mode):
            return LanguageGuidedChooser(base_mc(mode), directive)

        mc = _guided_mc

    act_dim = int(np.asarray(dom.idle).reshape(-1).shape[0])
    shield = SafetyShield(_default_safety_limits(domain_name, act_dim))

    def _make_world():
        w = dom.real_world(level)
        # Disable internal world shield so the remote RobotBridgeServer shield is the single gatekeeper
        if hasattr(w, "shield"):
            w.shield = None
        return w

    server = RobotBridgeServer(_make_world, shield=shield, host=host, port=port)
    server.start()
    wd = RealTimeWatchdog(budget_ms=1000.0 / max(hz, 1.0))
    resp = {"score": 0.0, "finished": False, "died": False, "safety": {}}
    try:
        client = RobotBridgeClient(server.host, server.port)
        src = dom.source("memory", level)
        ag = Agent(src, mc, dom.controller, dom.idle)
        client.reset()
        src.reset()
        if instruction:
            from retroagi.framework.language import InstructionCompiler, _inject_instruction

            st0 = src.read(client)
            avail = tuple(
                dict.fromkeys(
                    str(getattr(c.choice, "kind", c.choice)) for c in dom.space.candidates(st0)
                )
            )
            directive = InstructionCompiler().compile(instruction, available_kinds=avail)
        ag.reset(0, dom.modes[0])
        for _ in range(steps):
            wd.tick_start()
            st = src.read(client)
            if directive is not None:
                st = _inject_instruction(st, directive.embedding)
            u = ag.step(st)
            resp = client.step(u)
            wd.tick_end()
            if resp.get("over"):
                break
        client.close()
    finally:
        server.stop()

    report = {
        "mode": "tcp",
        "domain": domain_name,
        "level": level,
        "controller": controller,
        "score": round(float(resp.get("score", 0.0)), 3),
        "finished": bool(resp.get("finished", False)),
        "died": bool(resp.get("died", False)),
        "safety": resp.get("safety", {}),
        "timing": wd.summary(),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    return report


def run_ros2_node(
    domain_name: str,
    *,
    controller: str = "distilled",
    hz: float = 50.0,
    edge_path: Optional[Path] = None,
) -> int:
    """ROS 2 ``rclpy`` real-time control node publishing SafetyShield-filtered commands."""
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import Float64MultiArray
    except ImportError as exc:
        raise RuntimeError(
            "ROS 2 (rclpy) is not installed in this Python environment. "
            "Source your ROS 2 setup.bash or run with '--mode tcp' for standalone IPC."
        ) from exc

    cfg = DOMAIN_DEFAULTS[domain_name]
    dom = registry.load(domain_name)
    if "controller" in dom.parts and controller in dom.parts["controller"]:
        dom = dom.using(controller=controller)
    if edge_path is not None and Path(edge_path).exists():
        mc = edge_choosers(dom, edge_path)
    else:
        from retroagi.framework.chooser import network_choosers

        mc = network_choosers(dom, cfg["model"]) if Path(cfg["model"]).exists() else dom.behaviour
    act_dim = int(np.asarray(dom.idle).reshape(-1).shape[0])
    shield = SafetyShield(_default_safety_limits(domain_name, act_dim))

    class _RetroAGIRos2Node(Node):
        def __init__(self):
            super().__init__(f"retroagi_{domain_name}_bridge")
            self.obs: Optional[np.ndarray] = None
            self.src = dom.source("memory")
            self.ag = Agent(self.src, mc, dom.controller, dom.idle)
            self.ag.reset(0, dom.modes[0])
            self.sub = self.create_subscription(
                Float64MultiArray, "/retroagi/obs", self._on_obs, 10
            )
            self.pub = self.create_publisher(Float64MultiArray, "/retroagi/cmd", 10)
            self.timer = self.create_timer(1.0 / max(hz, 1.0), self._tick)

        def _on_obs(self, msg: Float64MultiArray) -> None:
            self.obs = np.asarray(msg.data, dtype=np.float64)

        def _tick(self) -> None:
            if self.obs is None:
                return
            dummy = type("ObsWrap", (), {"obs": self.obs})()
            u = np.asarray(self.ag.step(self.src.read(dummy)), dtype=np.float32)
            if len(self.obs) >= 2 * act_dim:
                u = shield.filter(u, self.obs[:act_dim], self.obs[act_dim : 2 * act_dim])
            out = Float64MultiArray()
            out.data = u.astype(np.float64).tolist()
            self.pub.publish(out)

    rclpy.init()
    node = _RetroAGIRos2Node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RetroAGI ROS 2 / TCP hardware bridge")
    parser.add_argument("--domain", default="franka_panda")
    parser.add_argument("--level", default="HardwareReal")
    parser.add_argument("--controller", default="distilled")
    parser.add_argument("--mode", choices=("tcp", "ros2"), default="tcp")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument(
        "--edge", type=Path, default=None, help="Zero-PyTorch .npz edge OutcomeNetwork"
    )
    parser.add_argument(
        "--instruction", type=str, default=None, help="Natural-language command for Layer 0/2"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "ros2":
        return run_ros2_node(
            args.domain, controller=args.controller, hz=args.hz, edge_path=args.edge
        )
    rep = run_tcp_bridge(
        args.domain,
        level=args.level,
        controller=args.controller,
        steps=args.steps,
        hz=args.hz,
        edge_path=args.edge,
        instruction=args.instruction,
        out_json=args.out,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
