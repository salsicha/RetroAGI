"""Train & Benchmark Zero-PyTorch Color-Free 3D Visual Edge Detector on Franka v3.

1. Generates an offline color- & lighting-randomized stereo dataset across
   ``PickPlace`` (including mid-air lifted poses) and ``MultiObject``.
2. Trains front & side color-free ``[luminance, sobel_x, sobel_y]`` Spatial-Softmax
   detectors and exports them to a single zero-PyTorch ``.npz`` bundle
   (``artifacts/franka_panda/vision_edge.npz``).
3. Spawns a clean zero-PyTorch subprocess (``"torch" not in sys.modules``) to
   compare hand-coded RGB ``--source pixels`` vs color-free ``--source vision_edge``
   across Nominal and severe ``VisualShift`` (recolored objects/pads/barrier +
   dimmed shifted lighting) on both ``PickPlace`` (10 eps) and ``MultiObject`` (5 eps).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from retroagi.domains.franka_panda.real import (
    FrankaPandaWorld,
    apply_visual_shift_to_world,
    project_3d_to_uv,
)
from retroagi.framework.vision_edge import (
    DualViewVisionEdgeBundle,
    extract_color_free_features,
    train_color_free_vision_edge,
)

OUT_BUNDLE = Path("artifacts/franka_panda/vision_edge.npz")
TARGETS = ("puck", "block", "green", "purple", "obstacle")


def collect_color_free_dataset(n_samples: int = 1800, img_size: int = 64, seed: int = 42):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Xf, Xs = [], []
    Yf, Ys = [], []
    Pf, Ps = [], []

    w_pp = FrankaPandaWorld("PickPlace", seed=seed, camera_size=img_size)
    w_mo = FrankaPandaWorld("MultiObject", seed=seed + 100, camera_size=img_size)
    try:
        for i in range(n_samples):
            use_mo = (i % 2) == 1
            w = w_mo if use_mo else w_pp
            w.reset(seed=int(rng.integers(0, 100_000)))

            # Randomize arm joint pose + occasional lifted puck/block + random RGB/lighting DR
            w.data.qpos[7:14] = np.clip(
                w._q_ready + rng.normal(0.0, 0.25, 7),
                w.model.jnt_range[1:8, 0] + 0.08,
                w.model.jnt_range[1:8, 1] - 0.08,
            )
            if not use_mo and rng.random() < 0.35:
                # Lifted puck mid-air over barrier or near goal
                w.data.qpos[0] = float(rng.uniform(0.42, 0.70))
                w.data.qpos[1] = float(rng.uniform(-0.08, 0.08))
                w.data.qpos[2] = float(rng.uniform(0.04, 0.21))
            elif use_mo and rng.random() < 0.35:
                # One object already placed or mid-carry
                if rng.random() < 0.5:
                    w.data.qpos[:3] = [
                        float(rng.uniform(0.43, 0.64)),
                        float(rng.uniform(0.05, 0.13)),
                        float(rng.uniform(0.032, 0.18)),
                    ]
                else:
                    w.data.qpos[16:19] = [
                        float(rng.uniform(0.43, 0.64)),
                        float(rng.uniform(-0.13, -0.05)),
                        float(rng.uniform(0.030, 0.18)),
                    ]

            if i % 3 != 0:
                apply_visual_shift_to_world(w, rng=rng)
            mujoco.mj_forward(w.model, w.data)

            img_f, img_s = w.render_cameras()
            cam_f = w.camera_matrices("cam_front")
            cam_s = w.camera_matrices("cam_side")

            p_puck = w.data.qpos[:3].copy()
            p_blk = w.data.qpos[16:19].copy()
            p_green = w._primary_goal_xyz.copy()
            p_purple = w.alt_goal_xyz.copy()
            has_obs = w.obstacle[3] > 0.5
            p_obs = np.array([w.obstacle[0], w.obstacle[1], 0.042], dtype=np.float64)

            pts3 = [p_puck, p_blk, p_green, p_purple, p_obs]
            pres = np.array(
                [1.0, 1.0 if use_mo else 0.0, 1.0, 1.0 if use_mo else 0.0, 1.0 if has_obs else 0.0],
                dtype=np.float32,
            )

            uv_f = np.zeros((5, 2), dtype=np.float32)
            uv_s = np.zeros((5, 2), dtype=np.float32)
            for k, p3 in enumerate(pts3):
                if pres[k] > 0.5:
                    uf, vf = project_3d_to_uv(p3, cam_f)
                    us, vs = project_3d_to_uv(p3, cam_s)
                    uv_f[k] = [uf / img_size, vf / img_size]
                    uv_s[k] = [us / img_size, vs / img_size]

            Xf.append(extract_color_free_features(img_f, img_size=img_size))
            Xs.append(extract_color_free_features(img_s, img_size=img_size))
            Yf.append(uv_f)
            Ys.append(uv_s)
            Pf.append(pres)
            Ps.append(pres)
    finally:
        w_pp.close()
        w_mo.close()

    return (
        np.stack(Xf),
        np.stack(Yf),
        np.stack(Pf),
        np.stack(Xs),
        np.stack(Ys),
        np.stack(Ps),
        round(time.perf_counter() - t0, 2),
    )


def run_zero_torch_eval(bundle_path: Path) -> dict:
    code = f"""
import json, sys, time, numpy as np
from retroagi.domains.franka_panda.real import apply_visual_shift_to_world
from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.language import MissionExecutor
from retroagi.framework.vision_edge import DualViewVisionEdgeBundle

# Timing check for pure-NumPy dual-view inference
b = DualViewVisionEdgeBundle.load({str(bundle_path)!r})
dummy = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
for _ in range(10):
    b.front.predict(dummy); b.side.predict(dummy)
t0 = time.perf_counter()
for _ in range(200):
    b.front.predict(dummy); b.side.predict(dummy)
ms_pair = (time.perf_counter() - t0) * 1000.0 / 200.0

dom = registry.load("franka_panda").using(controller="distilled")
ex = MissionExecutor(dom, edge_choosers(dom, "artifacts/franka_panda/outcome_edge.npz"))
results = {{"ms_per_stereo_pair": round(ms_pair, 3)}}

for shift in (False, True):
    tag = "VisualShift" if shift else "Nominal"
    for src_name in ("pixels", "vision_edge"):
        # PickPlace (10 eps)
        ok_pp = 0; pzs = []; mds = []
        for s in range(10):
            w = dom.real_world("PickPlace")
            w.camera_size = 96 if src_name == "pixels" else 64
            w.reset(seed=s)
            if shift:
                apply_visual_shift_to_world(w)
            pz = [0.0]; orig = w.step
            def _wrap(u):
                r = orig(u); pz[0] = max(pz[0], float(w.obs[19])); return r
            w.step = _wrap
            ex.run(w, dom.source(src_name, "PickPlace"),
                   "pick up the blue puck and lift it over the barrier onto the green pad",
                   max_total_steps=180, default_step_budget=180)
            ok_pp += int(w.finished); pzs.append(pz[0]*100); mds.append(w.min_dist*100)
            w.close()
        # MultiObject (5 eps)
        ok_both = 0; ok_p = 0; ok_b = 0
        for s in range(5):
            w = dom.real_world("MultiObject")
            w.camera_size = 96 if src_name == "pixels" else 64
            w.reset(seed=s)
            if shift:
                apply_visual_shift_to_world(w)
            ex.run(w, dom.source(src_name, "MultiObject"),
                   "First pick up the blue puck and place it on the green pad, then pick up the amber block and place it on the purple pad",
                   max_total_steps=260, default_step_budget=130)
            dp = float(np.linalg.norm(w.data.qpos[:2] - w._primary_goal_xyz[:2])) * 100.0
            db = float(np.linalg.norm(w.data.qpos[16:18] - w.alt_goal_xyz[:2])) * 100.0
            p_ok = dp < 7.5; b_ok = db < 7.5
            ok_p += int(p_ok); ok_b += int(b_ok); ok_both += int(p_ok and b_ok)
            w.close()
        results[f"{{tag}}_{{src_name}}"] = {{
            "pickplace": f"{{ok_pp}}/10",
            "pickplace_peak_z_cm": round(float(np.mean(pzs)), 1),
            "pickplace_min_d_cm": round(float(np.mean(mds)), 1),
            "multiobject_both": f"{{ok_both}}/5",
            "multiobject_puck": f"{{ok_p}}/5",
            "multiobject_block": f"{{ok_b}}/5",
        }}
results["torch_in_sys_modules"] = "torch" in sys.modules
print(json.dumps(results, indent=2))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> int:
    Xf, Yf, Pf, Xs, Ys, Ps, col_s = collect_color_free_dataset(n_samples=3600, img_size=64, seed=42)
    print(f"Collected 3,600 color/lighting-DR stereo pairs in {col_s}s", flush=True)
    t0 = time.perf_counter()
    det_f, st_f = train_color_free_vision_edge(Xf, Yf, Pf, TARGETS, img_size=64, steps=2800, seed=0)
    det_s, st_s = train_color_free_vision_edge(Xs, Ys, Ps, TARGETS, img_size=64, steps=2800, seed=1)
    bundle = DualViewVisionEdgeBundle(det_f, det_s)
    bundle.save(OUT_BUNDLE)
    train_s = round(time.perf_counter() - t0, 2)
    print(
        f"Trained & exported color-free zero-PyTorch vision bundle -> {OUT_BUNDLE} "
        f"({OUT_BUNDLE.stat().st_size/1024:.1f} KB, {train_s}s) | front={st_f} | side={st_s}",
        flush=True,
    )
    eval_res = run_zero_torch_eval(OUT_BUNDLE)
    print(json.dumps(eval_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
