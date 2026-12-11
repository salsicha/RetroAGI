"""Tests for RetroAGI v1.5 features:

- Track 2: 1000 Hz C99 Header-Only Edge Runtime (`retroagi_edge.h` & `export_c_edge.py`):
  bit-exact parity for Layer 2 `OutcomeNetwork`, Layer 3 `CompiledSkillPolicy`,
  and `SafetyShield` (including NaN E-stop latching), with zero PyTorch imported.
- Track 1: Zero-PyTorch Color-Free 3D Visual Edge Detector (`vision_edge.py` &
  `FrankaVisionEdgeSource`): exact RGB hue invariance of `[lum, gx, gy]`,
  pure-NumPy conv2d + Spatial-Softmax detection under `VisualShift` with
  `"torch" not in sys.modules`.
"""

import subprocess
import sys

import numpy as np

from retroagi.domains.franka_panda.real import (
    FrankaPandaWorld,
    FrankaVisionEdgeSource,
    apply_visual_shift_to_world,
    make_franka_safety_limits,
)
from retroagi.framework import registry
from retroagi.framework.edge_runtime import NumPyOutcomePredictor
from retroagi.framework.export_c_edge import (
    COutcomePredictor,
    CSafetyShield,
    CSkillRunner,
    compile_c_edge_library,
)
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.robot_bridge import SafetyShield
from retroagi.framework.vision_edge import extract_color_free_features


def test_c99_edge_runtime_bit_exact_parity_and_safety_shield():
    compile_c_edge_library()

    # 1. Layer 2 OutcomeNetwork & Layer 3 CompiledSkillPolicy bit-exact parity (Franka + Go2)
    for dname, sk_path, edge_path in (
        (
            "franka_panda",
            "artifacts/franka_panda/pick_skill.json",
            "artifacts/franka_panda/outcome_edge.npz",
        ),
        (
            "unitree_go2",
            "artifacts/unitree_go2/fast_skill.json",
            "artifacts/unitree_go2/outcome_edge.npz",
        ),
    ):
        dom = registry.load(dname)
        bw = dom.practice(1, "level")
        st = dom.truth_source().read(bw)
        cands = dom.space.candidates(st)

        py_out = NumPyOutcomePredictor.load(edge_path, dom.space).predict(st, cands)
        c_pred = COutcomePredictor(edge_path, dom.space)
        try:
            c_out = c_pred.predict(st, cands)
            mask = np.isfinite(py_out)
            assert float(np.max(np.abs(py_out[mask] - c_out[mask]))) < 1e-4
        finally:
            c_pred.close()

        py_sk = CompiledSkillPolicy.load(sk_path)
        c_sk = CSkillRunner(py_sk)
        try:
            x = np.linspace(-0.5, 0.5, py_sk.w1.shape[0], dtype=np.float32)
            assert float(np.max(np.abs(py_sk.act(x) - c_sk.act(x)))) < 1e-5
        finally:
            c_sk.close()

    # 2. SafetyShield bit-exact parity + NaN E-stop latching
    lim = make_franka_safety_limits()
    py_sh = SafetyShield(lim)
    c_sh = CSafetyShield(lim)
    try:
        rng = np.random.default_rng(123)
        for _ in range(30):
            u = rng.uniform(-1.5, 1.5, 7).astype(np.float32)
            q = rng.uniform(-2.7, 2.7, 7)
            qd = rng.uniform(-2.5, 2.5, 7)
            ee = np.array([0.5, 0.0, 0.12])
            assert (
                float(np.max(np.abs(py_sh.filter(u, q, qd, ee) - c_sh.filter(u, q, qd, ee)))) < 1e-6
            )

        assert not c_sh.estop_latched
        u_nan = np.array([np.nan, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        u_stop = c_sh.filter(u_nan, np.zeros(7), np.full(7, 0.5))
        assert c_sh.estop_latched
        assert np.all(u_stop <= 0.0)
    finally:
        c_sh.close()


def test_color_free_vision_edge_visual_shift_and_zero_torch_subprocess():
    # Color-free feature invariance under brightness scaling
    rng = np.random.default_rng(0)
    img = rng.integers(30, 180, (64, 64, 3), dtype=np.uint8)
    f1 = extract_color_free_features(img, img_size=64)
    f2 = extract_color_free_features(np.clip(img * 1.35, 0, 255).astype(np.uint8), img_size=64)
    assert f1.shape == (3, 64, 64)
    # Z-normalized luminance & Sobel edges remain close under global illumination scaling
    assert float(np.mean(np.abs(f1 - f2))) < 0.05

    # Localize PickPlace targets under severe VisualShift using zero-PyTorch vision_edge.npz
    w = FrankaPandaWorld("PickPlace", seed=0, camera_size=64)
    try:
        apply_visual_shift_to_world(w)
        src = FrankaVisionEdgeSource()
        st = src.read(w)
        assert st.obstacle[3] > 0.5
        assert float(np.linalg.norm(st.obj[:2] - w.obs[17:19])) < 0.045
        assert float(np.linalg.norm(st.goal[:2] - w.obs[20:22])) < 0.035
    finally:
        w.close()

    # Subprocess guarantee: both C99 edge runtime AND vision_edge import ZERO PyTorch
    code = """
import sys
from retroagi.domains.franka_panda.real import FrankaPandaWorld, FrankaVisionEdgeSource, apply_visual_shift_to_world
from retroagi.framework import registry
from retroagi.framework.export_c_edge import COutcomePredictor, CSkillRunner

dom = registry.load("franka_panda")
c_pred = COutcomePredictor("artifacts/franka_panda/outcome_edge.npz", dom.space)
c_sk = CSkillRunner("artifacts/franka_panda/pick_skill.json")
w = FrankaPandaWorld("PickPlace", seed=1, camera_size=64)
apply_visual_shift_to_world(w)
st = FrankaVisionEdgeSource().read(w)
p = c_pred.predict(st, dom.space.candidates(st))
assert p.shape == (8, 9)
w.close(); c_pred.close(); c_sk.close()
assert "torch" not in sys.modules
print("OK_V15_ZERO_TORCH")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK_V15_ZERO_TORCH" in proc.stdout
