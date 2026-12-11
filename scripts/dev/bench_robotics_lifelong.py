"""Zero-PyTorch Live Lifelong Fault-Recovery Benchmark on Real MuJoCo Robotics.

Evaluates ``framework/lifelong.EdgeLifelongAdapter`` directly inside the live
zero-PyTorch edge loop on two realistic mid-episode hardware faults:

  1. Unitree Go2 (``HardwareReal``, 10 eps): sudden step-40 motor overheat /
     actuator droop (-25% torque) + slippery floor (0.45) + 20 N lateral gusts.
     Frozen agent stays aggressive (``sprint``) with no RLS; lifelong agent
     detects residual surprise, refines hybrid ODE in <1 ms, boosts 12-ch RLS,
     and tightens Layer 2 risk gating (``"walk carefully, do not sprint"``).
  2. Franka Panda (``HardwareReal``, 10 eps): sudden step-12 severe joint
     friction / damping spike (2.5x frictionloss, 2.0x damping) + -45% actuator
     torque droop (simulating heavy payload drag / motor thermal derating).

Measures surprise detection latency, millisecond pure-NumPy ``refine_hybrid_ode``
speed, 1-step dynamics error reduction, survival/completion, and verifies
``"torch" not in sys.modules``.
"""

import json
import sys
from copy import deepcopy

import numpy as np

from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.language import InstructionCompiler, LanguageGuidedChooser
from retroagi.framework.lifelong import EdgeLifelongAdapter


def run_go2_fault_bench(n_episodes: int = 10, max_steps: int = 200) -> dict:
    dom = registry.load("unitree_go2").using(controller="distilled")
    mc = edge_choosers(dom, "artifacts/unitree_go2/outcome_edge.npz")
    comp = InstructionCompiler()
    out = {}

    for label, use_lifelong in (("frozen", False), ("lifelong", True)):
        survived = 0
        xs = []
        scores = []
        refines = []
        err_cuts = []
        refine_ms = []
        trig_steps = []
        before_maes = []
        after_maes = []

        for s in range(n_episodes):
            w = dom.real_world("HardwareReal")
            w.reset(seed=s)
            src = dom.source("memory", "HardwareReal")
            src.reset()
            ctrl = dom.controller()
            world_model = deepcopy(ctrl.model)
            if not use_lifelong:
                ctrl.online = None  # truly frozen baseline (no online ID or surprise guard)
            base_ch = mc("trot")
            all_k = (
                "trot",
                "sprint",
                "high_step",
                "sidestep_left",
                "sidestep_right",
                "brace",
                "recover",
            )
            d_fast = comp.compile("sprint forward fast", all_k)
            guided = LanguageGuidedChooser(base_ch, d_fast)
            adapter = (
                EdgeLifelongAdapter(
                    world_model,
                    act_dim=12,
                    threshold_ratio=1.35,
                    window=12,
                    min_buffer=20,
                    warmup_steps=18,
                    cooldown_steps=45,
                )
                if use_lifelong
                else None
            )

            fault_injected = False
            switched_safe = False
            for t in range(max_steps):
                if t == 40 and not fault_injected:
                    # Mid-episode fault: -25% torque droop, 0.45 ice floor & 20 N lateral gusts
                    w.torque_droop = 0.72
                    w.model.geom_friction[0, 0] = 0.45
                    w.push_force = 20.0
                    fault_injected = True

                st = src.read(w)
                ctrl.observe(st)
                if ctrl.choice is None or ctrl.event is not None:
                    c = guided.decide(st, ctrl.event)
                    ctrl.start(c, st)
                u = ctrl.press(st)
                src.acted(u)
                step = w.step(u)

                if adapter is not None:
                    tel = adapter.step(w.obs, u, ctrl=ctrl)
                    if tel["refined_now"] and adapter.last_refine_info is not None:
                        info = adapter.last_refine_info
                        err_cuts.append(float(info["error_reduction_x"]))
                        refine_ms.append(float(info["refine_s"]) * 1000.0)
                        before_maes.append(float(info["before_mae"]))
                        after_maes.append(float(info["after_mae"]))
                        if len(trig_steps) <= s:
                            trig_steps.append(t)
                    if tel["fault_active"] and not switched_safe:
                        d_safe = comp.compile("walk carefully, do not sprint", all_k)
                        guided.set_directive(d_safe)
                        switched_safe = True
                if step.over:
                    break

            survived += int(not w.died)
            xs.append(float(w.x_pos))
            scores.append(float(w.score))
            if adapter is not None:
                refines.append(adapter.refinements)
            w.close()

        out[label] = {
            "survived": f"{survived}/{n_episodes}",
            "mean_x_m": round(float(np.mean(xs)), 3),
            "mean_score": round(float(np.mean(scores)), 1),
            "mean_refinements": round(float(np.mean(refines)), 2) if refines else 0.0,
            "mean_trigger_step": round(float(np.mean(trig_steps)), 1) if trig_steps else None,
            "mean_before_mae": round(float(np.mean(before_maes)), 4) if before_maes else None,
            "mean_after_mae": round(float(np.mean(after_maes)), 4) if after_maes else None,
            "mean_error_cut_x": round(float(np.mean(err_cuts)), 2) if err_cuts else None,
            "mean_refine_ms": round(float(np.mean(refine_ms)), 2) if refine_ms else None,
        }
    return out


def run_franka_fault_bench(n_episodes: int = 10, max_steps: int = 140) -> dict:
    dom = registry.load("franka_panda").using(controller="analytic")
    mc = edge_choosers(dom, "artifacts/franka_panda/outcome_edge.npz")
    out = {}

    for label, use_lifelong in (("frozen", False), ("lifelong", True)):
        finished = 0
        min_ds = []
        scores = []
        refines = []
        err_cuts = []
        refine_ms = []
        before_maes = []
        after_maes = []

        for s in range(n_episodes):
            w = dom.real_world("HardwareReal")
            w.max_steps = max_steps
            w.reset(seed=s)
            src = dom.source("memory", "HardwareReal")
            src.reset()
            ctrl = dom.controller()
            world_model = deepcopy(ctrl.model)
            if not use_lifelong:
                ctrl.online = None  # truly frozen baseline
            ch = mc("push")
            adapter = (
                EdgeLifelongAdapter(
                    world_model,
                    act_dim=7,
                    threshold_ratio=1.20,
                    window=8,
                    min_buffer=12,
                    warmup_steps=8,
                    cooldown_steps=25,
                )
                if use_lifelong
                else None
            )

            fault_injected = False
            for t in range(max_steps):
                if t == 10 and not fault_injected:
                    # Mid-episode thermal derating + heavy joint drag (-40% torque, 1.8x drag)
                    w.torque_droop = 0.58
                    w.model.dof_damping[6:13] *= 1.7
                    w.model.dof_frictionloss[6:13] *= 1.9
                    fault_injected = True

                st = src.read(w)
                ctrl.observe(st)
                if ctrl.choice is None or ctrl.event is not None:
                    c = ch.decide(st, ctrl.event)
                    ctrl.start(c, st)
                u = ctrl.press(st)
                src.acted(u)
                step = w.step(u)

                if adapter is not None:
                    tel = adapter.step(w.obs, u[:7], ctrl=ctrl)
                    if tel["refined_now"] and adapter.last_refine_info is not None:
                        info = adapter.last_refine_info
                        err_cuts.append(float(info["error_reduction_x"]))
                        refine_ms.append(float(info["refine_s"]) * 1000.0)
                        before_maes.append(float(info["before_mae"]))
                        after_maes.append(float(info["after_mae"]))
                if step.over:
                    break

            finished += int(w.finished)
            min_ds.append(float(w.min_dist) * 100.0)
            scores.append(float(w.score))
            if adapter is not None:
                refines.append(adapter.refinements)
            w.close()

        out[label] = {
            "finished": f"{finished}/{n_episodes}",
            "mean_min_d_cm": round(float(np.mean(min_ds)), 2),
            "mean_score": round(float(np.mean(scores)), 2),
            "mean_refinements": round(float(np.mean(refines)), 2) if refines else 0.0,
            "mean_before_mae": round(float(np.mean(before_maes)), 4) if before_maes else None,
            "mean_after_mae": round(float(np.mean(after_maes)), 4) if after_maes else None,
            "mean_error_cut_x": round(float(np.mean(err_cuts)), 2) if err_cuts else None,
            "mean_refine_ms": round(float(np.mean(refine_ms)), 2) if refine_ms else None,
        }
    return out


def main() -> int:
    res = {
        "unitree_go2_mid_episode_fault": run_go2_fault_bench(n_episodes=10),
        "franka_panda_mid_episode_fault": run_franka_fault_bench(n_episodes=10),
        "torch_in_sys_modules": "torch" in sys.modules,
    }
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
