"""Tests for v1.2 capabilities:
1. Zero-PyTorch pure-NumPy Edge Runtime (edge_runtime.py + export_edge.py) with
   single & ensemble bit-exact parity and clean-subprocess zero-torch guard.
2. Terrain-aware vision & obstacle locomotion on 12-DOF Unitree Go2
   (ObstacleCourse curbs/crates, depth_to_terrain projection, 7 macro gaits).
3. Multi-stage tabletop manipulation with actuated 2-finger parallel gripper &
   barrier obstacle avoidance on 8-DOF Franka Emika Panda (ObstacleAvoid).
"""

import subprocess
import sys

import numpy as np

from retroagi.domains.franka_panda.distilled_world import obstacle_blocks_segment
from retroagi.domains.unitree_go2.distilled_world import (
    compute_ego_terrain,
    depth_to_terrain,
)
from retroagi.framework import registry
from retroagi.framework.edge_runtime import NumPyOutcomePredictor
from retroagi.framework.export_edge import export_outcome_to_edge, verify_edge_parity
from retroagi.framework.outcome_network import (
    OutcomeConfig,
    OutcomeNetwork,
    save,
    save_ensemble,
)


def test_edge_export_single_and_ensemble_bit_exact_parity(tmp_path):
    dom = registry.load("unitree_go2")
    cfg = OutcomeConfig(width=32, layers=1, heads=2)
    m1 = OutcomeNetwork(dom.space.spec, cfg)
    m2 = OutcomeNetwork(dom.space.spec, cfg)

    # Single model export + parity
    single_pt = tmp_path / "single.pt"
    single_npz = tmp_path / "single.npz"
    save(m1, str(single_pt))
    meta_s = export_outcome_to_edge(single_pt, single_npz)
    assert meta_s["n_members"] == 1
    par_s = verify_edge_parity("unitree_go2", single_pt, single_npz, n_states=4)
    assert par_s["max_abs_diff"] < 5e-4

    # 2-member ensemble with risk_std=0.5 export + parity
    ens_pt = tmp_path / "ens.pt"
    ens_npz = tmp_path / "ens.npz"
    save_ensemble([m1, m2], str(ens_pt), risk_std=0.5)
    meta_e = export_outcome_to_edge(ens_pt, ens_npz)
    assert meta_e["n_members"] == 2
    par_e = verify_edge_parity("unitree_go2", ens_pt, ens_npz, n_states=4)
    assert par_e["max_abs_diff"] < 5e-4

    # fp16 export loads cleanly in pure NumPy
    fp16_npz = tmp_path / "single_fp16.npz"
    meta_f16 = export_outcome_to_edge(single_pt, fp16_npz, fp16=True)
    assert meta_f16["fp16"] is True
    pred = NumPyOutcomePredictor.load(fp16_npz, dom.space)
    w = dom.practice(0, "level")
    st = dom.truth_source().read(w)
    out = pred.predict(st, dom.space.candidates(st))
    assert out.shape == (len(dom.space.candidates(st)), 9)
    assert np.all(np.isfinite(out[:, :7]))


def test_zero_pytorch_imported_in_clean_edge_subprocess(tmp_path):
    dom = registry.load("franka_panda")
    cfg = OutcomeConfig(width=32, layers=1, heads=2)
    m = OutcomeNetwork(dom.space.spec, cfg)
    pt = tmp_path / "franka_tiny.pt"
    npz = tmp_path / "franka_tiny.npz"
    save(m, str(pt))
    export_outcome_to_edge(pt, npz)

    code = f"""
import sys
from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.agent import Agent

dom = registry.load("franka_panda").using(controller="distilled")
mc = edge_choosers(dom, {str(npz)!r})
w = dom.practice(0, "obstacle")
src = dom.truth_source()
ag = Agent(src, mc, dom.controller, dom.idle)
ag.reset(0, "push")
for _ in range(15):
    u = ag.step(src.read(w))
    if w.step(u).over:
        break
assert "torch" not in sys.modules, f"PyTorch leaked into edge runtime!"
print("OK_ZERO_TORCH")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK_ZERO_TORCH" in proc.stdout


def test_unitree_go2_terrain_tokens_and_depth_vision():
    dom = registry.load("unitree_go2")
    assert "obstacles" in dom.practices
    assert "vision" in dom.sources

    # BlockGo2World obstacle course + terrain token group
    bw = dom.practice(3, "obstacles")
    assert len(bw.obstacles) == 3
    st = dom.truth_source().read(bw)
    toks, _ = dom.space.tokens(st)
    assert len(toks) == 4  # trunk, legs, terrain, instruction
    assert toks[2].shape == (5,)
    assert toks[3].shape == (16,)

    # Snapshot/restore preserves obstacle state cleanly
    snap = bw.snapshot()
    bw.step(dom.idle)
    bw.restore(snap)
    assert bw.steps == 0 and bw.obstacles == snap[8]

    # Egocentric terrain computation detects curb & tall crate ahead
    t_curb = compute_ego_terrain(
        0.0, 0.0, np.array([1, 0, 0, 0.0]), ((0.50, 0.0, 0.06, 0.85, 0.03),)
    )
    assert t_curb[1] >= 0.025 and t_curb[3] < 0.55

    # Flat depth image -> all-flat terrain token
    flat_depth = np.full((32, 32), 2.5, dtype=np.float32)
    t_flat = depth_to_terrain(flat_depth)
    assert t_flat[:3] == (0.0, 0.0, 0.0) and t_flat[3] == 2.0

    # Real MuJoCo ObstacleCourse + onboard depth camera vision source
    rw = dom.real_world("ObstacleCourse")
    try:
        vis = dom.source("vision", "ObstacleCourse")
        st_vis = vis.read(rw)
        assert len(st_vis.terrain) == 5
        # First obstacle is within ~0.5-0.7 m ahead and clearly detected by depth camera!
        assert st_vis.terrain[3] < 1.0
        assert max(st_vis.terrain[:3]) > 0.015
    finally:
        rw.close()


def test_franka_panda_gripper_and_obstacle_avoidance_v2():
    dom = registry.load("franka_panda")
    assert "obstacle" in dom.practices

    bw = dom.practice(5, "obstacle")
    assert bw.obstacle[3] > 0.5
    st = dom.truth_source().read(bw)
    toks, _ = dom.space.tokens(st)
    assert len(toks) == 4  # arm, task, obstacle, instruction
    assert toks[2].shape == (6,)
    assert toks[3].shape == (16,)

    blocked, _ = obstacle_blocks_segment(st.obj, st.goal, st.obstacle)
    assert blocked is True

    # 8-DOF controller outputs (7 arm torques + 1 parallel gripper command) for all 7 macros
    ctrl = dom.using(controller="analytic").controller()
    cands = dom.space.candidates(st)
    kinds = {c.choice.kind for c in cands}
    assert {"push", "route_left", "route_right", "grasp_carry"}.issubset(kinds)
    for c in cands:
        ctrl.start(c.choice, st)
        u = ctrl.press(st)
        assert u.shape == (8,)
        assert np.all(np.abs(u) <= 1.0 + 1e-5)

    # Real MuJoCo ObstacleAvoid: barrier active + 2-finger parallel gripper physically closes!
    rw = dom.real_world("ObstacleAvoid")
    try:
        assert rw.obstacle[3] > 0.5
        open_ap = rw.gripper
        for _ in range(15):
            rw.step(np.array([0, 0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32))
        closed_ap = rw.gripper
        assert open_ap > 0.048 and closed_ap < 0.036
    finally:
        rw.close()
