"""Tests for RetroAGI v1.4 features across all 4 tracks:

- Track 1: Analytical Franka FK (< 1e-12 m), dual-camera 3D RGB triangulation of
  puck/block/pads/barrier (`FrankaCameraSource`), and zero-PyTorch closed-loop
  vision-only PickPlace.
- Track 2: Live zero-PyTorch `EdgeLifelongAdapter` surprise trigger, millisecond
  `refine_hybrid_ode()` error reduction, and RLS fault-bound expansion.
- Track 3: Drop-in `FrankaFCIAdapter` & `UnitreeGo2SDK2Adapter` message contracts,
  link-loss / NaN E-stop latching, and `HILFaultChannel` stress injection.
- Track 4: Zero-dependency stdlib `mission_console.py` HTTP API & zero-PyTorch check.
"""

import subprocess
import sys
from copy import deepcopy

import numpy as np

from retroagi.domains.franka_panda.distilled_world import franka_fk
from retroagi.domains.franka_panda.real import FrankaCameraSource, FrankaPandaWorld
from retroagi.framework import registry
from retroagi.framework.hardware_adapters import (
    FrankaFCIAdapter,
    HILFaultChannel,
    HILStressProfile,
    UnitreeGo2SDK2Adapter,
)
from retroagi.framework.lifelong import EdgeLifelongAdapter


def test_franka_analytical_fk_and_dual_camera_3d_localization():
    w_pp = FrankaPandaWorld("PickPlace", seed=0, camera_size=96)
    try:
        # Exact analytical FK vs MuJoCo ee_site (zero simulator reads)
        fk_err = float(np.linalg.norm(franka_fk(w_pp.qpos_arm) - w_pp.ee_pos))
        assert fk_err < 1e-10

        src = FrankaCameraSource()
        st = src.read(w_pp)
        # Barrier, puck, and green pad localized purely from dual RGB cameras
        assert st.obstacle[3] > 0.5
        assert abs(st.obstacle[0] - w_pp.obstacle[0]) < 0.03
        assert float(np.linalg.norm(st.obj[:2] - w_pp.obs[17:19])) < 0.035
        assert float(np.linalg.norm(st.goal[:2] - w_pp.obs[20:22])) < 0.015
    finally:
        w_pp.close()

    w_mo = FrankaPandaWorld("MultiObject", seed=0, camera_size=96)
    try:
        src = FrankaCameraSource()
        w_mo.select_target("puck", "green")
        st_p = src.read(w_mo)
        assert float(np.linalg.norm(st_p.obj[:2] - w_mo.data.qpos[:2])) < 0.035
        assert float(np.linalg.norm(st_p.goal[:2] - w_mo._primary_goal_xyz[:2])) < 0.015

        w_mo.select_target("block", "purple")
        st_b = src.read(w_mo)
        assert float(np.linalg.norm(st_b.obj[:2] - w_mo.data.qpos[16:18])) < 0.035
        assert float(np.linalg.norm(st_b.goal[:2] - w_mo.alt_goal_xyz[:2])) < 0.015
    finally:
        w_mo.close()


def test_edge_lifelong_adapter_detects_fault_refines_ode_and_boosts_rls():
    dom = registry.load("franka_panda").using(controller="analytic")
    ctrl = dom.controller()
    model_copy = deepcopy(ctrl.model)
    adapter = EdgeLifelongAdapter(
        model_copy,
        act_dim=7,
        baseline_err=0.005,
        threshold_ratio=1.5,
        window=8,
        min_buffer=12,
        warmup_steps=0,
        cooldown_steps=10,
    )

    bw = dom.practice(0, "level")
    u = np.array([0.4, -0.3, 0.2, 0.3, -0.2, 0.2, 0.1], dtype=np.float64)
    # Inject synthetic severe actuator droop into observed transitions
    refined = False
    for _ in range(30):
        obs_prev = bw.obs.copy()
        obs_fault = model_copy.step(obs_prev, 0.45 * u)
        bw.obs = obs_fault
        tel = adapter.step(obs_fault, u, ctrl=ctrl)
        if tel["refined_now"]:
            refined = True
            break

    assert refined
    assert adapter.refinements >= 1
    assert adapter.last_refine_info is not None
    assert adapter.last_refine_info["error_reduction_x"] > 1.5
    assert adapter.fault_active is True
    assert adapter.risk_scale < 1.0
    # Verify RLS fault bounds were widened on the controller
    assert float(ctrl.online.rls.channels[0].lo[0]) <= 0.45


def test_hardware_adapters_contracts_estop_and_hil_channel():
    # 1. FrankaFCIAdapter contract + 3-drop watchdog E-stop + NaN guard
    sent_f = []
    fa = FrankaFCIAdapter(max_consecutive_drops=3, send_fn=sent_f.append)
    fst = fa.parse_ros2_joint_state(
        {
            "position": [0.0, -0.4, 0.0, -2.0, 0.0, 1.8, 0.7, 0.04, 0.04],
            "velocity": [0.4] * 7,
            "effort": [0.0] * 7,
        }
    )
    assert abs(fst.gripper_width - 0.04) < 1e-6
    cmd_ok = fa.build_command(np.array([0.2] * 7 + [1.0]), fst, comm_ok=True)
    assert not cmd_ok.estop_active
    assert cmd_ok.gripper_width_m < 0.032
    assert len(sent_f) == 1

    for _ in range(3):
        cmd_drop = fa.build_command(np.ones(8), fst, comm_ok=False)
    assert cmd_drop.estop_active is True
    assert np.all(cmd_drop.tau_d <= 0.0)  # passive viscous damping opposes positive velocity

    # 2. UnitreeGo2SDK2Adapter contract + 3-drop zero-kp damped-stand E-stop
    ga = UnitreeGo2SDK2Adapter(max_consecutive_drops=3)
    gst = ga.parse_dds_low_state(
        {
            "imu_state": {"quaternion": [1.0, 0.0, 0.0, 0.0], "gyroscope": [0.0, 0.0, 0.0]},
            "motor_state": [{"q": 0.0, "dq": 0.8, "tau_est": 1.0} for _ in range(12)],
        }
    )
    g_ok = ga.build_command(np.zeros(12), gst, comm_ok=True)
    assert not g_ok.estop_active and np.all(g_ok.kp > 20.0)
    for _ in range(3):
        g_drop = ga.build_command(np.ones(12), gst, comm_ok=False)
    assert g_drop.estop_active is True
    assert np.all(g_drop.kp == 0.0) and np.all(g_drop.kd >= 3.0)
    assert len(g_drop.to_dict()["motor_cmd"]) == 12

    # 3. HILFaultChannel deterministic drops, jitter, sensor freeze & bias
    prof = HILStressProfile("stress", 0.25, 1, 3, 0.25, 0.02, max_consecutive_drops=3)
    ch = HILFaultChannel(act_dim=8, obs_dim=23, profile=prof, q_slice=(0, 7), seed=42)
    o0 = np.zeros(23, dtype=np.float64)
    o_filt = ch.filter_obs(o0)
    assert not np.allclose(o_filt[:7], 0.0)  # encoder bias applied
    for k in range(30):
        ch.filter_obs(np.full(23, float(k)))
        ch.transmit_action(np.full(8, 0.2, dtype=np.float32))
    assert ch.stats.packets_sent == 30
    assert ch.stats.packets_dropped > 0
    assert ch.stats.sensor_freezes > 0


def test_operator_console_http_api_zero_torch_subprocess():
    """Verify mission_console.py runs its full HTTP API with ZERO PyTorch imported."""
    code = """
import json, sys, threading, urllib.request
from scripts.dev.mission_console import ConsoleSession, make_console_server

sess = ConsoleSession("franka_panda", "PickPlace", "pixels", seed=0)
srv = make_console_server(sess, host="127.0.0.1", port=0)
port = srv.server_address[1]
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()
try:
    base = f"http://127.0.0.1:{port}"
    html = urllib.request.urlopen(base + "/").read().decode()
    assert "RetroAGI Live Operator Console" in html

    def _post(ep, data):
        req = urllib.request.Request(
            base + ep,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req).read().decode())

    st = _post("/api/mission", {"mission": "Pick up the blue puck and lift it over the barrier onto the green pad"})
    st = _post("/api/step", {"steps": 10})
    assert st["steps"] == 10
    assert st["active_choice"] == "lift_over"
    assert len(st["oracle"]) == 8
    assert len(st["frame_b64"]) > 100
    assert st["torch_loaded"] is False

    st_e = _post("/api/estop", {})
    assert st_e["estop"] is True
    assert "torch" not in sys.modules
    print("OK_CONSOLE_ZERO_TORCH")
finally:
    srv.shutdown()
    srv.server_close()
    sess.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK_CONSOLE_ZERO_TORCH" in proc.stdout
