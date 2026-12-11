"""v1.6 verification tests: 20th domain 16-DOF Bimanual Dual-Franka Handover,
Python-free C99 robot firmware (VisionEdge CNN + FK + Triangulation + Surprise +
standalone Franka/Go2 C99 nodes), and 4-channel RGB-D Cluttered-Tabletop VisionEdge v2."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from retroagi.domains.bimanual_franka.distilled_world import (
    ACT_DIM,
    BlockBimanualWorld,
    DistilledBimanualModel,
    world_to_arm_b_local,
)
from retroagi.domains.bimanual_franka.real import BimanualFrankaWorld
from retroagi.domains.franka_panda.distilled_world import franka_fk
from retroagi.domains.franka_panda.real import (
    FrankaPandaWorld,
    apply_camera_jitter_to_world,
    apply_clutter_to_world,
    apply_visual_shift_to_world,
    triangulate_two_views,
)
from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.export_c_edge import (
    CVisionRunner,
    c_franka_fk,
    c_triangulate_two_views,
    pack_outcome_binary,
    pack_skill_binary,
    pack_vision_binary,
)
from retroagi.framework.play import play
from retroagi.framework.vision_edge import (
    DualViewVisionEdgeBundle,
    NumPyVisionEdgeDetector,
    extract_color_free_features,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRANKA_VISION = REPO_ROOT / "artifacts" / "franka_panda" / "vision_edge.npz"
FRANKA_SKILL = REPO_ROOT / "artifacts" / "franka_panda" / "pick_skill.json"
FRANKA_OUTCOME = REPO_ROOT / "artifacts" / "franka_panda" / "outcome_edge.npz"
GO2_SKILL = REPO_ROOT / "artifacts" / "unitree_go2" / "fast_skill.json"
GO2_OUTCOME = REPO_ROOT / "artifacts" / "unitree_go2" / "outcome_edge.npz"
BIMANUAL_SKILL = REPO_ROOT / "artifacts" / "bimanual_franka" / "pick_skill.json"


def test_bimanual_franka_registry_block_world_and_snapshot():
    dom = registry.load("bimanual_franka")
    assert dom.name == "bimanual_franka"
    bw = BlockBimanualWorld(DistilledBimanualModel(), seed=0, noisy=False)
    snap = bw.snapshot()
    u = np.zeros(ACT_DIM, dtype=np.float32)
    u[0] = 0.4
    for _ in range(10):
        bw.step(u)
    obs_after = bw.obs.copy()
    bw.restore(snap)
    for _ in range(10):
        bw.step(u)
    assert np.allclose(bw.obs, obs_after, atol=1e-12)
    # Arm B 180-deg local frame involution check
    pt = np.array([0.62, 0.05, 0.12])
    assert np.allclose(world_to_arm_b_local(world_to_arm_b_local(pt)), pt, atol=1e-12)


@pytest.mark.skipif(not BIMANUAL_SKILL.exists(), reason="bimanual pick_skill.json missing")
def test_bimanual_franka_real_mujoco_cooperative_handover():
    dom = registry.load("bimanual_franka")
    src = dom.truth_source()
    w = BimanualFrankaWorld(level="Handover", seed=3, max_steps=380)
    try:
        agent = Agent(src, lambda m: dom.behaviour(m), dom.controller, dom.idle)
        agent.reset(3, "handover")
        play(w, agent, 380)
        assert not w.died
        assert w.handover_reached or w.finished
        assert w.finished
    finally:
        w.close()


def test_bimanual_franka_zero_torch_clean_subprocess():
    code = (
        "import sys; "
        "from retroagi.framework import registry; "
        "d = registry.load('bimanual_franka'); "
        "bw = d.practice(0); "
        "c = d.controller(); "
        "st = d.truth_source().read(bw); "
        "c.start(d.space.candidates(st)[0].choice, st); "
        "u = c.press(st); "
        "assert u.shape == (16,); "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_c99_fk_triangulation_and_vision_parity():
    rng = np.random.default_rng(11)
    for _ in range(25):
        q = rng.uniform(-2.0, 2.0, 7)
        assert np.max(np.abs(franka_fk(q) - c_franka_fk(q))) < 1e-12

    w = FrankaPandaWorld("PickPlace", seed=0, camera_size=64)
    try:
        img_f, dep_f, img_s, dep_s = w.render_cameras_rgbd()
        cam_f = w.camera_matrices("cam_front")
        cam_s = w.camera_matrices("cam_side")
    finally:
        w.close()

    p_py = triangulate_two_views((31.2, 28.7), cam_f, (29.4, 34.1), cam_s)
    p_c = c_triangulate_two_views((31.2, 28.7), cam_f, (29.4, 34.1), cam_s)
    assert np.max(np.abs(p_py - p_c)) < 1e-12

    # 3-ch synthetic detector C99 parity
    w3 = {
        "c1_w": rng.normal(0, 0.1, (8, 3, 3, 3)).astype(np.float32),
        "c1_b": rng.normal(0, 0.1, (8,)).astype(np.float32),
        "c2_w": rng.normal(0, 0.1, (12, 8, 3, 3)).astype(np.float32),
        "c2_b": rng.normal(0, 0.1, (12,)).astype(np.float32),
        "c3_w": rng.normal(0, 0.1, (12, 12, 3, 3)).astype(np.float32),
        "c3_b": rng.normal(0, 0.1, (12,)).astype(np.float32),
        "hm_w": rng.normal(0, 0.1, (3, 12, 1, 1)).astype(np.float32),
        "hm_b": rng.normal(0, 0.1, (3,)).astype(np.float32),
        "pr_w": rng.normal(0, 0.1, (3, 24)).astype(np.float32),
        "pr_b": rng.normal(0, 0.1, (3,)).astype(np.float32),
    }
    det3 = NumPyVisionEdgeDetector(
        {"img_size": 32, "in_channels": 3, "n_targets": 3, "target_names": ["a", "b", "c"]}, w3
    )
    c_det3 = CVisionRunner(det3)
    try:
        uv_np, pr_np = det3.predict(img_f)
        uv_c, pr_c = c_det3.predict(img_f)
        assert np.max(np.abs(uv_np - uv_c)) < 1e-4
        assert np.max(np.abs(pr_np - pr_c)) < 1e-5
    finally:
        c_det3.close()

    # Real exported Franka vision_edge.npz (3-ch or 4-ch RGB-D) parity
    if FRANKA_VISION.exists():
        bundle = DualViewVisionEdgeBundle.load(FRANKA_VISION)
        cf = CVisionRunner(bundle.front)
        try:
            d_arg = dep_f if bundle.front.in_channels == 4 else None
            uv_np, pr_np = bundle.front.predict(img_f, d_arg)
            uv_c, pr_c = cf.predict(img_f, d_arg)
            assert np.max(np.abs(uv_np - uv_c)) < 1e-4
            assert np.max(np.abs(pr_np - pr_c)) < 1e-5
        finally:
            cf.close()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_compile_and_run_standalone_c99_robot_firmware_nodes(tmp_path):
    hdr_dir = REPO_ROOT / "retroagi" / "framework" / "c_edge"
    franka_bin = tmp_path / "c99_franka_node"
    go2_bin = tmp_path / "c99_go2_node"

    for src_name, out_bin in (
        ("c99_franka_node.c", franka_bin),
        ("c99_go2_node.c", go2_bin),
    ):
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(hdr_dir),
                str(REPO_ROOT / "examples" / src_name),
                "-o",
                str(out_bin),
                "-lm",
            ],
            check=True,
        )

    if FRANKA_OUTCOME.exists() and FRANKA_SKILL.exists() and FRANKA_VISION.exists():
        f_out = tmp_path / "f_out.bin"
        f_sk = tmp_path / "f_sk.bin"
        f_vf = tmp_path / "f_vf.bin"
        f_vs = tmp_path / "f_vs.bin"
        f_out.write_bytes(pack_outcome_binary(FRANKA_OUTCOME))
        f_sk.write_bytes(pack_skill_binary(FRANKA_SKILL))
        b = DualViewVisionEdgeBundle.load(FRANKA_VISION)
        f_vf.write_bytes(pack_vision_binary(b.front))
        f_vs.write_bytes(pack_vision_binary(b.side))
        res = subprocess.run(
            [str(franka_bin), str(f_out), str(f_sk), str(f_vf), str(f_vs), "400"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "c99_franka_node OK" in res.stdout
        assert "misses_1kHz=0/400" in res.stdout

    if GO2_OUTCOME.exists() and GO2_SKILL.exists():
        g_out = tmp_path / "g_out.bin"
        g_sk = tmp_path / "g_sk.bin"
        g_out.write_bytes(pack_outcome_binary(GO2_OUTCOME))
        g_sk.write_bytes(pack_skill_binary(GO2_SKILL))
        res = subprocess.run(
            [str(go2_bin), str(g_out), str(g_sk), "400"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "c99_go2_node OK" in res.stdout
        assert "misses_1kHz=0/400" in res.stdout


def test_rgbd_features_clutter_and_camera_jitter_reset():
    w = FrankaPandaWorld("PickPlace", seed=1, camera_size=64)
    try:
        nom_pos = w.model.cam_pos.copy()
        img_f, dep_f, img_s, dep_s = w.render_cameras_rgbd()
        assert img_f.shape == (64, 64, 3)
        assert dep_f.shape == (64, 64)
        f3 = extract_color_free_features(img_f, img_size=64)
        f4 = extract_color_free_features(img_f, img_size=64, depth=dep_f)
        assert f3.shape == (3, 64, 64)
        assert f4.shape == (4, 64, 64)
        assert np.all(np.isfinite(f4))

        apply_visual_shift_to_world(w)
        apply_clutter_to_world(w)
        apply_camera_jitter_to_world(w)
        assert not np.allclose(w.model.cam_pos, nom_pos)
        assert any(w.model.geom_pos[gid][2] > 0.0 for gid in w._clutter_geom_ids if gid >= 0)

        # reset() cleanly restores nominal camera extrinsics and parks clutter off-table
        w.reset(seed=1)
        assert np.allclose(w.model.cam_pos, nom_pos)
        assert all(w.model.geom_pos[gid][2] < -1.0 for gid in w._clutter_geom_ids if gid >= 0)
    finally:
        w.close()
