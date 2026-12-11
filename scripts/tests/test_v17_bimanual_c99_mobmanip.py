"""v1.7 verification tests:
1. Bimanual Dual-Franka RGB-D VisionEdge (--source vision_edge), language missions,
   and live operator web console integration.
2. Pure-C99 online lifelong ridge-ODE refiner (ragi_lifelong_t / CLifelongAdapter),
   closed-loop C99 across robotics domains, and standalone c99_bimanual_node.c.
3. 21st domain: 100%-offline 11-DOF Mobile Manipulator (mobile_manipulator) whole-body
   fetch-and-deliver (BlockMobileManipWorld + real MuJoCo + zero-PyTorch subprocess).
4. Packaging hygiene: retroagi_edge.h present in package data.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from retroagi.domains.bimanual_franka.real import (
    BimanualFrankaWorld,
    apply_visual_shift_to_bimanual,
)
from retroagi.domains.mobile_manipulator.distilled_world import (
    ACT_DIM as MOB_ACT_DIM,
)
from retroagi.domains.mobile_manipulator.distilled_world import (
    BlockMobileManipWorld,
    DistilledMobileManipModel,
    base_local_to_world,
    world_to_base_local,
)
from retroagi.domains.mobile_manipulator.real import MobileManipulatorWorld
from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.export_c_edge import (
    HEADER_PATH,
    CLifelongAdapter,
    CVisionRunner,
    pack_outcome_binary,
    pack_skill_binary,
    pack_vision_binary,
)
from retroagi.framework.language import InstructionCompiler
from retroagi.framework.play import play
from retroagi.framework.vision_edge import DualViewVisionEdgeBundle

REPO_ROOT = Path(__file__).resolve().parents[2]
BI_VISION = REPO_ROOT / "artifacts" / "bimanual_franka" / "vision_edge.npz"
BI_SKILL = REPO_ROOT / "artifacts" / "bimanual_franka" / "pick_skill.json"
BI_OUTCOME = REPO_ROOT / "artifacts" / "bimanual_franka" / "outcome_edge.npz"


@pytest.mark.skipif(not BI_VISION.exists(), reason="bimanual vision_edge.npz missing")
def test_bimanual_rgbd_vision_source_accuracy_and_c99_parity():
    dom = registry.load("bimanual_franka")
    w = BimanualFrankaWorld("Handover", seed=0, camera_size=64)
    try:
        st_t = dom.truth_source().read(w)
        src_v = dom.source("vision_edge", "Handover")
        st_v = src_v.read(w)
        # Dual-arm analytical FK is exact and RGB-D stereo puck localization < 2 cm
        assert np.max(np.abs(st_t.ee_a - st_v.ee_a)) < 1e-3
        assert np.max(np.abs(st_t.ee_b - st_v.ee_b)) < 1e-3
        assert float(np.linalg.norm(st_t.obj[:2] - st_v.obj[:2])) < 0.025

        # VisualShift still produces valid finite state
        apply_visual_shift_to_bimanual(w)
        st_vs = src_v.read(w)
        assert np.all(np.isfinite(st_vs.obs))

        # C99 CVisionRunner 4-ch RGB-D parity on bimanual bundle
        img1, dep1, _, _ = w.render_cameras_rgbd()
        bundle = DualViewVisionEdgeBundle.load(BI_VISION)
        cf = CVisionRunner(bundle.front)
        try:
            uv_np, pr_np = bundle.front.predict(img1, dep1)
            uv_c, pr_c = cf.predict(img1, dep1)
            assert np.max(np.abs(uv_np - uv_c)) < 1e-4
            assert np.max(np.abs(pr_np - pr_c)) < 1e-5
        finally:
            cf.close()
    finally:
        w.close()


def test_bimanual_and_mobile_language_role_compilation():
    comp = InstructionCompiler()
    d_bi = comp.compile(
        "Carefully lift the puck over the barrier with Arm A to the handover pad",
        available_kinds=("arm_a_handover", "arm_b_deliver", "retract_both", "hold_safe"),
    )
    assert "arm_a_handover" in d_bi.prefer_kinds
    assert d_bi.style[1] > 0.5  # softness boosted by "carefully"

    d_mob = comp.compile(
        "Drive to pickup and pick the payload",
        available_kinds=(
            "drive_pickup",
            "pick_payload",
            "drive_dropoff",
            "place_payload",
            "hold_safe",
        ),
    )
    assert "drive_pickup" in d_mob.prefer_kinds


def test_c99_lifelong_ridge_ode_refiner_bit_exact_parity():
    rng = np.random.default_rng(42)
    obs_d, act_d = 12, 6
    f_d = obs_d + act_d + 1
    w_true = rng.normal(0.0, 0.06, (f_d, obs_d))
    w_prior = rng.normal(0.0, 0.01, (f_d, obs_d))

    ll = CLifelongAdapter(
        obs_d,
        act_d,
        cap=64,
        window=8,
        min_buffer=20,
        baseline_err=0.002,
        threshold_ratio=1.5,
        ridge=1e-3,
        prior_weight=0.05,
        cooldown=15,
        w_prior=w_prior,
    )
    try:
        Xs, Ys = [], []
        for _ in range(32):
            o = rng.normal(0.0, 0.5, obs_d)
            u = rng.normal(0.0, 0.5, act_d)
            xf = np.concatenate([o, u, [1.0]])
            dy = xf @ w_true
            Xs.append(xf)
            Ys.append(dy)
            ll.observe(o, u, o + dy)
        assert ll.refinements >= 1
        assert ll.refit()

        X = np.stack(Xs)
        Y = np.stack(Ys)
        pw = 0.05 * len(X)
        w_np = np.linalg.solve(X.T @ X + (1e-3 + pw) * np.eye(f_d), X.T @ Y + pw * w_prior)
        assert np.max(np.abs(ll.weights() - w_np)) < 1e-10
    finally:
        ll.close()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_compile_and_run_c99_bimanual_node(tmp_path):
    exe = tmp_path / "c99_bimanual_node"
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(HEADER_PATH.parent),
            str(REPO_ROOT / "examples" / "c99_bimanual_node.c"),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )
    if BI_OUTCOME.exists() and BI_SKILL.exists() and BI_VISION.exists():
        ob = tmp_path / "out.bin"
        sb = tmp_path / "sk.bin"
        v1 = tmp_path / "v1.bin"
        v2 = tmp_path / "v2.bin"
        ob.write_bytes(pack_outcome_binary(BI_OUTCOME))
        sb.write_bytes(pack_skill_binary(BI_SKILL))
        b = DualViewVisionEdgeBundle.load(BI_VISION)
        v1.write_bytes(pack_vision_binary(b.front))
        v2.write_bytes(pack_vision_binary(b.side))
        res = subprocess.run(
            [str(exe), str(ob), str(sb), str(v1), str(v2), "300"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "c99_bimanual_node OK" in res.stdout


def test_mobile_manipulator_registry_block_world_and_real_mujoco():
    dom = registry.load("mobile_manipulator")
    assert dom.name == "mobile_manipulator"

    # Coordinate frame round-trip
    pt = np.array([1.45, -0.22, 0.18])
    loc = world_to_base_local(pt, 0.85, 0.12, 0.35)
    assert np.allclose(base_local_to_world(loc, 0.85, 0.12, 0.35), pt, atol=1e-12)

    # Exact snapshot/restore determinism
    bw = BlockMobileManipWorld(DistilledMobileManipModel(), seed=0, noisy=False)
    snap = bw.snapshot()
    u = np.zeros(MOB_ACT_DIM, dtype=np.float32)
    u[0] = 0.5
    for _ in range(10):
        bw.step(u)
    obs1 = bw.obs.copy()
    bw.restore(snap)
    for _ in range(10):
        bw.step(u)
    assert np.allclose(bw.obs, obs1, atol=1e-12)

    # Real 11-DOF MuJoCo whole-body fetch-and-deliver smoke test
    if BI_SKILL.exists():
        w = MobileManipulatorWorld("FetchDeliver", seed=1, max_steps=440)
        try:
            src = dom.truth_source()
            agent = Agent(src, lambda m: dom.behaviour(m), dom.controller, dom.idle)
            agent.reset(1, "fetch")
            play(w, agent, 440)
            assert not w.died
            assert w.picked_up
            assert w.finished
        finally:
            w.close()


def test_mobile_manipulator_zero_torch_clean_subprocess():
    code = (
        "import sys; "
        "from retroagi.framework import registry; "
        "d = registry.load('mobile_manipulator'); "
        "bw = d.practice(0); "
        "c = d.controller(); "
        "st = d.truth_source().read(bw); "
        "c.start(d.space.candidates(st)[0].choice, st); "
        "u = c.press(st); "
        "assert u.shape == (11,); "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
