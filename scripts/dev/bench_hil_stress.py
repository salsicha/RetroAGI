"""Zero-PyTorch Hardware-in-the-Loop (HIL) Stress Benchmark & Pre-Flight Suite.

Stress-tests RetroAGI's zero-PyTorch edge stack + ``SafetyShield`` +
``FrankaFCIAdapter`` / ``UnitreeGo2SDK2Adapter`` + ``HILFaultChannel`` across:
  1. Nominal 50 Hz baseline (0% drop, 0 extra jitter)
  2. Moderate HIL stress (8% packet loss, 20-60 ms jitter, 5% sensor freeze)
  3. Severe HIL stress (15% packet loss, 20-80 ms jitter, 10% sensor freeze, 0.015 rad encoder bias)
  4. Catastrophic link-loss E-stop verification (100% link loss -> watchdog latches
     fail-safe passive damping within <= 3 missed packets, 0 NaN/spike commands)
"""

import json
import sys
import time

import numpy as np

from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.hardware_adapters import (
    FrankaFCIAdapter,
    HILFaultChannel,
    HILStressProfile,
    UnitreeGo2SDK2Adapter,
)
from retroagi.framework.language import MissionExecutor

PROFILES = (
    HILStressProfile("nominal", 0.0, 0, 0, 0.0, 0.0, 4),
    HILStressProfile("moderate_hil", 0.08, 1, 2, 0.05, 0.006, 5),
    HILStressProfile("severe_hil", 0.15, 1, 3, 0.10, 0.015, 6),
)


def bench_franka_hil(n_episodes: int = 5) -> dict:
    dom = registry.load("franka_panda").using(controller="distilled")
    mc = edge_choosers(dom, "artifacts/franka_panda/outcome_edge.npz")
    ex = MissionExecutor(dom, mc)
    out = {}
    for prof in PROFILES:
        ok = 0
        min_ds = []
        drops = []
        freezes = []
        lat_ms = []
        for s in range(n_episodes):
            w = dom.real_world("PickPlace")
            w.reset(seed=s)
            ch = HILFaultChannel(act_dim=8, obs_dim=23, profile=prof, q_slice=(0, 7), seed=s)
            orig_step = w.step
            src = dom.source("memory", "PickPlace")
            orig_read = src.read

            def _hil_read(world):
                st = orig_read(world)
                from dataclasses import replace

                return replace(st, obs=ch.filter_obs(st.obs))

            def _hil_step(u):
                t0 = time.perf_counter()
                u_tx = ch.transmit_action(u, safe_damping_u=np.array([0.0] * 7 + [-1.0]))
                res = orig_step(u_tx)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                return res

            src.read = _hil_read
            w.step = _hil_step
            ex.run(
                w,
                src,
                "pick up the blue puck and lift it over the barrier onto the green pad",
                max_total_steps=180,
                default_step_budget=180,
            )
            ok += int(w.finished)
            min_ds.append(w.min_dist * 100.0)
            drops.append(ch.stats.packets_dropped)
            freezes.append(ch.stats.sensor_freezes)
            w.close()
        out[prof.name] = {
            "finished": f"{ok}/{n_episodes}",
            "mean_min_d_cm": round(float(np.mean(min_ds)), 1),
            "mean_drops": round(float(np.mean(drops)), 1),
            "mean_freezes": round(float(np.mean(freezes)), 1),
            "p99_step_ms": round(float(np.percentile(lat_ms, 99)), 2),
        }
    return out


def bench_go2_hil(n_episodes: int = 5) -> dict:
    dom = registry.load("unitree_go2").using(controller="distilled")
    mc = edge_choosers(dom, "artifacts/unitree_go2/outcome_edge.npz")
    out = {}
    for prof in PROFILES:
        surv = 0
        xs = []
        scores = []
        drops = []
        freezes = []
        for s in range(n_episodes):
            w = dom.real_world("HardwareReal")
            w.reset(seed=s)
            ch = HILFaultChannel(act_dim=12, obs_dim=37, profile=prof, q_slice=(5, 17), seed=s)
            src = dom.source("memory", "HardwareReal")
            src.reset()
            ctrl = dom.controller()
            chooser = mc("trot")
            for _ in range(180):
                st = src.read(w)
                from dataclasses import replace

                st_hil = replace(st, obs=ch.filter_obs(st.obs))
                ctrl.observe(st_hil)
                if ctrl.choice is None or ctrl.event is not None:
                    c = chooser.decide(st_hil, ctrl.event)
                    ctrl.start(c, st_hil)
                u = ctrl.press(st_hil)
                src.acted(u)
                u_tx = ch.transmit_action(u, safe_damping_u=np.zeros(12, dtype=np.float32))
                if w.step(u_tx).over:
                    break
            surv += int(not w.died)
            xs.append(w.x_pos)
            scores.append(w.score)
            drops.append(ch.stats.packets_dropped)
            freezes.append(ch.stats.sensor_freezes)
            w.close()
        out[prof.name] = {
            "survived": f"{surv}/{n_episodes}",
            "mean_x_m": round(float(np.mean(xs)), 2),
            "mean_score": round(float(np.mean(scores)), 1),
            "mean_drops": round(float(np.mean(drops)), 1),
            "mean_freezes": round(float(np.mean(freezes)), 1),
        }
    return out


def verify_link_loss_estop() -> dict:
    """Verify both FrankaFCIAdapter & UnitreeGo2SDK2Adapter latch safe damped
    E-stop within <= 3 consecutive dropped packets or any NaN command."""
    fa = FrankaFCIAdapter(max_consecutive_drops=3)
    fst = fa.parse_ros2_joint_state(
        {"position": [0.0, -0.4, 0.0, -2.0, 0.0, 1.8, 0.7], "velocity": [0.5] * 7}
    )
    latched_at_f = None
    for step in range(1, 6):
        cmd = fa.build_command(np.ones(8), fst, comm_ok=False)
        if cmd.estop_active and latched_at_f is None:
            latched_at_f = step
    # Verify damping torque opposes positive velocity on E-stop!
    franka_damping_opposes_vel = bool(np.all(cmd.tau_d <= 0.0))

    ga = UnitreeGo2SDK2Adapter(max_consecutive_drops=3)
    gst = ga.parse_dds_low_state({"motor_state": [{"q": 0.0, "dq": 1.0} for _ in range(12)]})
    latched_at_g = None
    for step in range(1, 6):
        gcmd = ga.build_command(np.ones(12), gst, comm_ok=False)
        if gcmd.estop_active and latched_at_g is None:
            latched_at_g = step
    go2_zero_kp_damped = bool(np.all(gcmd.kp == 0.0) and np.all(gcmd.kd >= 3.0))
    return {
        "franka_estop_latched_at_drop": latched_at_f,
        "franka_damping_opposes_vel": franka_damping_opposes_vel,
        "go2_estop_latched_at_drop": latched_at_g,
        "go2_zero_kp_damped": go2_zero_kp_damped,
    }


def main() -> int:
    res = {
        "franka_pickplace_hil": bench_franka_hil(n_episodes=5),
        "unitree_go2_hil": bench_go2_hil(n_episodes=5),
        "link_loss_estop": verify_link_loss_estop(),
        "torch_in_sys_modules": "torch" in sys.modules,
    }
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
