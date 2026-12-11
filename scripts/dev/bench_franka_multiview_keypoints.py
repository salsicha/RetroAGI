"""Benchmark self-supervised 3D multi-view spatial-softmax visual keypoints on
the realistic 7-DOF Franka Emika Panda tabletop robot (cam_front + cam_side
64x64 RGB -> zero state labels, zero color thresholds -> held-out 3D TCP & puck
Cartesian R^2 and mm MAE + compiled >200k fps 3D keypoint hybrid ODE)."""

import argparse
import time

import numpy as np

from retroagi.domains.franka_panda.real import FrankaPandaWorld, franka_teleop_push_action
from retroagi.framework.visual_keypoints import (
    distill_keypoint_world,
    distill_multiview_keypoints,
    probe_multiview_kinematics_r2,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Franka Panda 3D multi-view self-supervised keypoint benchmark"
    )
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--steps-per-ep", type=int, default=35)
    parser.add_argument("--keypoints", type=int, default=8)
    parser.add_argument("--train-steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    ep_front, ep_side, ep_acts, true_3d = [], [], [], []

    w = FrankaPandaWorld("Standard", seed=args.seed, max_steps=args.steps_per_ep, camera_size=64)
    try:
        for ep in range(args.episodes):
            w.reset(seed=args.seed + ep)
            ff, fs, acts = [], [], []
            for _ in range(args.steps_per_ep):
                img_f, img_s = w.render_cameras()
                ff.append(img_f)
                fs.append(img_s)
                # Ground truth recorded ONLY for held-out diagnostic probe (never used in training!)
                true_3d.append(
                    np.concatenate([w.obs[14:17], w.obs[17:19]])
                )  # [ee_x, ee_y, ee_z, obj_x, obj_y]
                u = franka_teleop_push_action(
                    w.model, w.data, w.ee_id, w.goal_xyz, rng=rng, noise_std=0.25
                )
                acts.append(u)
                if w.step(u).over:
                    break
            if len(ff) >= 6:
                ep_front.append(ff)
                ep_side.append(fs)
                ep_acts.append(acts)
    finally:
        w.close()

    print(
        f"Collected {sum(len(e) for e in ep_front)} dual-view RGB frames across {len(ep_front)} Franka episodes "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    nets, stats = distill_multiview_keypoints(
        [ep_front, ep_side],
        n_keypoints=args.keypoints,
        img_size=64,
        steps=args.train_steps,
        batch_size=48,
        seed=args.seed,
    )
    print(f"Trained 2-view SpatialKeypointNet (zero state labels, zero color thresholds): {stats}")

    all_f = [f for ep in ep_front for f in ep]
    all_s = [f for ep in ep_side for f in ep]
    probe = probe_multiview_kinematics_r2(
        nets, [all_f, all_s], np.asarray(true_3d, dtype=np.float64)
    )
    names = ["ee_x", "ee_y", "ee_z", "obj_x", "obj_y"]
    print(
        f"Held-out 3D Cartesian probe: mean_R2={probe['mean_r2']:.4f} | mean_MAE={probe['mean_mae_mm']:.1f} mm"
    )
    for n, r2, mm in zip(names, probe["per_dim_r2"], probe["per_dim_mae_mm"]):
        print(f"  {n:6s}: R2={r2:+.4f}  MAE={mm:5.1f} mm")

    # Compile pure-NumPy keypoint-space hybrid ODE on front view
    hyb, wstats = distill_keypoint_world(nets[0], ep_front, ep_acts, dt=0.02)
    print(f"Compiled keypoint-space HybridODEModel: {wstats} (modes={len(hyb._W)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
