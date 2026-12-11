"""Train & Benchmark Zero-PyTorch 4-ch RGB-D VisionEdge for 16-DOF Bimanual Dual-Franka.

1. Collects 4,000 calibrated stereo RGB-D pairs (``cam_overview`` + ``cam_top``)
   across Arm A pick/lift, center gold handover, Arm B carry, and far green pad
   delivery poses with nominal + ``VisualShift`` color/lighting domain randomization.
2. Trains 4-ch RGB-D Spatial-Softmax detectors and exports them to zero-PyTorch
   ``artifacts/bimanual_franka/vision_edge.npz``.
3. Evaluates in a clean zero-PyTorch subprocess (``"torch" not in sys.modules``)
   on real 16-DOF MuJoCo ``Handover`` (``Nominal``, ``VisualShift``, and
   multi-step language-conditioned ``MissionExecutor``) + C99 parity check.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from retroagi.domains.bimanual_franka.distilled_world import (
    FRANKA_Q_MAX,
    FRANKA_Q_MIN,
    FRANKA_Q_READY,
)
from retroagi.domains.bimanual_franka.real import (
    BimanualFrankaWorld,
    apply_visual_shift_to_bimanual,
)
from retroagi.domains.franka_panda.real import project_3d_to_uv
from retroagi.framework.vision_edge import (
    DualViewVisionEdgeBundle,
    extract_color_free_features,
    train_color_free_vision_edge,
)

OUT_BUNDLE = Path("artifacts/bimanual_franka/vision_edge.npz")
TARGETS = ("puck", "handover", "goal", "obstacle")


def collect_bimanual_rgbd_dataset(n_samples: int = 4000, img_size: int = 64, seed: int = 101):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X1, X2, Y1, Y2, P1, P2 = [], [], [], [], [], []

    w = BimanualFrankaWorld("Handover", seed=seed, camera_size=img_size)
    nom_rgba = w._mat_rgba_nom.copy()
    nom_ld = w._light_diffuse_nom.copy()
    nom_lp = w._light_pos_nom.copy()
    try:
        for i in range(n_samples):
            w.model.mat_rgba[:] = nom_rgba
            w.model.light_diffuse[:] = nom_ld
            w.model.light_pos[:] = nom_lp
            w.reset(seed=int(rng.integers(0, 100_000)))

            # Randomize arm poses across workspace + puck across start/lift/handover/deliver
            w.data.qpos[7:14] = np.clip(
                FRANKA_Q_READY + rng.normal(0.0, 0.30, 7), FRANKA_Q_MIN + 0.08, FRANKA_Q_MAX - 0.08
            )
            w.data.qpos[16:23] = np.clip(
                FRANKA_Q_READY + rng.normal(0.0, 0.30, 7), FRANKA_Q_MIN + 0.08, FRANKA_Q_MAX - 0.08
            )
            phase = i % 4
            if phase == 1:
                # Mid-air carry over barrier
                w.data.qpos[:3] = [
                    float(rng.uniform(0.42, 0.64)),
                    float(rng.uniform(-0.07, 0.07)),
                    float(rng.uniform(0.06, 0.20)),
                ]
            elif phase == 2:
                # On gold handover pad
                w.data.qpos[:3] = [
                    float(w.handover_xyz[0] + rng.uniform(-0.04, 0.04)),
                    float(w.handover_xyz[1] + rng.uniform(-0.04, 0.04)),
                    0.032,
                ]
            elif phase == 3:
                # Carried / delivered by Arm B toward far green pad
                w.data.qpos[:3] = [
                    float(rng.uniform(0.60, 0.84)),
                    float(rng.uniform(-0.07, 0.07)),
                    float(rng.uniform(0.032, 0.20)),
                ]

            if i % 3 != 0:
                apply_visual_shift_to_bimanual(w, rng=rng)
            else:
                mujoco.mj_forward(w.model, w.data)

            img1, dep1, img2, dep2 = w.render_cameras_rgbd()
            cam1 = w.camera_matrices("cam_overview")
            cam2 = w.camera_matrices("cam_top")

            pts3 = [
                w.data.qpos[:3].copy(),
                w.handover_xyz.copy(),
                w.goal_xyz.copy(),
                np.array([w.obstacle[0], w.obstacle[1], 0.042], dtype=np.float64),
            ]
            pres = np.ones(4, dtype=np.float32)
            uv1 = np.zeros((4, 2), dtype=np.float32)
            uv2 = np.zeros((4, 2), dtype=np.float32)
            for k, p3 in enumerate(pts3):
                u1, v1 = project_3d_to_uv(p3, cam1)
                u2, v2 = project_3d_to_uv(p3, cam2)
                uv1[k] = [u1 / img_size, v1 / img_size]
                uv2[k] = [u2 / img_size, v2 / img_size]

            X1.append(extract_color_free_features(img1, img_size=img_size, depth=dep1))
            X2.append(extract_color_free_features(img2, img_size=img_size, depth=dep2))
            Y1.append(uv1)
            Y2.append(uv2)
            P1.append(pres)
            P2.append(pres)
    finally:
        w.close()

    return (
        np.stack(X1),
        np.stack(Y1),
        np.stack(P1),
        np.stack(X2),
        np.stack(Y2),
        np.stack(P2),
        round(time.perf_counter() - t0, 2),
    )


def run_zero_torch_bimanual_eval(bundle_path: Path) -> dict:
    code = f"""
import json, sys, time, numpy as np
from retroagi.domains.bimanual_franka.real import BimanualFrankaWorld, apply_visual_shift_to_bimanual
from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.edge_runtime import NumPyOutcomePredictor, edge_choosers
from retroagi.framework.export_c_edge import CVisionRunner
from retroagi.framework.language import MissionExecutor
from retroagi.framework.play import play
from retroagi.framework.vision_edge import DualViewVisionEdgeBundle

b = DualViewVisionEdgeBundle.load({str(bundle_path)!r})
rng = np.random.default_rng(0)
dummy = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
dummy_d = rng.uniform(0.5, 1.5, (64, 64)).astype(np.float32)
cf = CVisionRunner(b.front)
uv_np, pr_np = b.front.predict(dummy, dummy_d)
uv_c, pr_c = cf.predict(dummy, dummy_d)
c_uv_err = float(np.max(np.abs(uv_np - uv_c)))
cf.close()

dom = registry.load("bimanual_franka")
pred = NumPyOutcomePredictor.load("artifacts/bimanual_franka/outcome_edge.npz", dom.space)
results = {{"c99_uv_max_err": c_uv_err}}

# 1. Vision-only Nominal & VisualShift Handover (5 seeds each)
for tag, shift in (("Nominal_vision_edge", False), ("VisualShift_vision_edge", True)):
    ho = fin = died = 0
    for s in range(5):
        w = BimanualFrankaWorld("Handover", seed=s, max_steps=420, camera_size=64)
        if shift:
            apply_visual_shift_to_bimanual(w)
        src = dom.source("vision_edge", "Handover")
        agent = Agent(src, lambda m: dom.chooser(pred, m), dom.controller, dom.idle)
        agent.reset(s, "handover")
        play(w, agent, 420)
        ho += int(w.handover_reached or w.finished or float(w.obs[34]) > 0.56)
        fin += int(w.finished)
        died += int(w.died)
        w.close()
    results[tag] = {{"handovers": f"{{ho}}/5", "finished": f"{{fin}}/5", "died": f"{{died}}/5"}}

# 2. Multi-step Language-Conditioned Mission (Option 3 + Option 4 motor style, vision_edge)
ex = MissionExecutor(dom, edge_choosers(dom, "artifacts/bimanual_franka/outcome_edge.npz"))
l_ho = l_fin = l_died = 0
for s in range(5):
    w = BimanualFrankaWorld("Handover", seed=s, max_steps=440, camera_size=64)
    src = dom.source("vision_edge", "Handover")
    rep = ex.run(
        w,
        src,
        "First carefully lift the puck over the barrier with Arm A to the handover pad, then gently deliver it to the green pad with Arm B",
        max_total_steps=440,
        default_step_budget=220,
    )
    l_ho += int(w.handover_reached or w.finished or float(w.obs[34]) > 0.56)
    l_fin += int(w.finished)
    l_died += int(w.died)
    w.close()
results["Language_vision_edge"] = {{"handovers": f"{{l_ho}}/5", "finished": f"{{l_fin}}/5", "died": f"{{l_died}}/5"}}
results["torch_in_sys_modules"] = "torch" in sys.modules
print(json.dumps(results, indent=2))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def main() -> int:
    X1, Y1, P1, X2, Y2, P2, col_s = collect_bimanual_rgbd_dataset(
        n_samples=4000, img_size=64, seed=101
    )
    print(f"Collected 4,000 bimanual RGB-D stereo pairs in {col_s}s", flush=True)
    t0 = time.perf_counter()
    d1, s1 = train_color_free_vision_edge(
        X1, Y1, P1, TARGETS, img_size=64, channels=(32, 48, 48), steps=3500, batch_size=96, seed=0
    )
    d2, s2 = train_color_free_vision_edge(
        X2, Y2, P2, TARGETS, img_size=64, channels=(32, 48, 48), steps=3500, batch_size=96, seed=1
    )
    DualViewVisionEdgeBundle(d1, d2).save(OUT_BUNDLE)
    print(
        f"Exported bimanual RGB-D VisionEdge -> {OUT_BUNDLE} "
        f"({OUT_BUNDLE.stat().st_size/1024:.1f} KB, {time.perf_counter()-t0:.2f}s) | ov={s1} | top={s2}",
        flush=True,
    )
    res = run_zero_torch_bimanual_eval(OUT_BUNDLE)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
