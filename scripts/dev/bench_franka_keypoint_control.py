"""Closed-loop color-free 3D visual keypoint control benchmark on realistic
7-DOF Franka Emika Panda under Standard vs VisualShift (recolored amber puck,
magenta goal, teal TCP, dimmed angled lights — where RGB color thresholds fail!)."""

import time

import numpy as np
import torch

from retroagi.domains.franka_panda.domain import DOMAIN
from retroagi.domains.franka_panda.real import (
    FrankaKeypointSource,
    FrankaPandaWorld,
    franka_teleop_push_action,
)
from retroagi.framework.agent import Agent, play
from retroagi.framework.chooser import network_choosers
from retroagi.framework.visual_keypoints import _resize_rgb, distill_multiview_keypoints


def fit_keypoint_source(level: str, n_episodes: int = 36, steps_per_ep: int = 45, seed: int = 0):
    """Train 2-view self-supervised SpatialKeypointNet strictly on unlabeled RGB
    frames from ``level``, then fit a tiny linear 7-D pose readout (zero color thresholds!)."""
    rng = np.random.default_rng(seed)
    ep_f, ep_s, pose7_list = [], [], []
    w = FrankaPandaWorld(level, seed=seed, max_steps=steps_per_ep, camera_size=64)
    try:
        for ep in range(n_episodes):
            w.reset(seed=seed + ep)
            ff, fs = [], []
            for _ in range(steps_per_ep):
                img_f, img_s = w.render_cameras()
                ff.append(img_f)
                fs.append(img_s)
                pose7_list.append(
                    np.concatenate([w.obs[14:17], w.obs[17:19], w.obs[20:22]])
                )  # [ee3, obj2, goal2]
                u = franka_teleop_push_action(
                    w.model, w.data, w.ee_id, w.goal_xyz, rng=rng, noise_std=0.25
                )
                if w.step(u).over:
                    break
            if len(ff) >= 6:
                ep_f.append(ff)
                ep_s.append(fs)
    finally:
        w.close()

    nets, stats = distill_multiview_keypoints(
        [ep_f, ep_s], n_keypoints=10, img_size=64, steps=550, batch_size=48, seed=seed
    )

    # Fit tiny linear calibration readout from unsupervised 40-D keypoints -> 7-D Cartesian pose
    dev = next(nets[0].parameters()).device
    all_f = [f for ep in ep_f for f in ep]
    all_s = [f for ep in ep_s for f in ep]
    z_parts = []
    with torch.no_grad():
        for net, frames in zip(nets, (all_f, all_s)):
            net.eval()
            xs = torch.from_numpy(np.stack([_resize_rgb(f, net.img_size) for f in frames])).to(dev)
            kps, _ = net.detect(xs)
            z_parts.append(kps.reshape(len(frames), -1).cpu().numpy().astype(np.float64))
    Z = np.concatenate([*z_parts, np.ones((len(all_f), 1), dtype=np.float64)], axis=1)
    Y = np.asarray(pose7_list, dtype=np.float64)
    n_tr = int(0.8 * len(Z))
    W = np.linalg.solve(Z[:n_tr].T @ Z[:n_tr] + 1e-2 * np.eye(Z.shape[1]), Z[:n_tr].T @ Y[:n_tr])
    Y_hat = Z[n_tr:] @ W
    mae_mm = float(np.mean(np.abs(Y_hat - Y[n_tr:])) * 1000.0)
    ee_mae_mm = float(np.mean(np.abs(Y_hat[:, :3] - Y[n_tr:, :3])) * 1000.0)
    obj_mae_mm = float(np.mean(np.abs(Y_hat[:, 3:5] - Y[n_tr:, 3:5])) * 1000.0)
    return FrankaKeypointSource(nets, W, device=str(dev)), {
        **stats,
        "heldout_mae_mm": round(mae_mm, 1),
        "ee_mae_mm": round(ee_mae_mm, 1),
        "obj_mae_mm": round(obj_mae_mm, 1),
    }


def eval_source(dom, mc, level: str, src, label: str, n_runs: int = 10):
    scores, dists, fins, estops = [], [], [], []
    for r in range(n_runs):
        w = dom.real_world(level)
        w.reset(seed=500 + r)
        src.reset()
        ag = Agent(src, mc, dom.controller, dom.idle)
        ag.reset(r, "push")
        play(w, ag, 100, 0)
        scores.append(w.score)
        dists.append(w.min_dist * 100.0)
        fins.append(int(w.finished))
        estops.append(int(w.shield.stats.estop_latched))
        w.close()
    print(
        f"{label:44s}: fin={sum(fins):2d}/{n_runs} score={np.mean(scores):6.1f}±{np.std(scores):4.1f} "
        f"min_dist={np.mean(dists):4.1f}cm estop={sum(estops)}"
    )


def main() -> int:
    t0 = time.perf_counter()
    dom = DOMAIN.using(controller="analytic")
    mc = network_choosers(dom, "artifacts/block_franka_panda/outcome_franka_1_1/outcome.pt")

    for level in ("Standard", "VisualShift"):
        print(f"\n=== Closed-Loop Vision Comparison on FrankaPanda ({level}) ===")
        eval_source(
            dom,
            mc,
            level,
            dom.source("pixels", level),
            f"[{level}] Color-threshold --source pixels",
        )
        kp_src, kp_stats = fit_keypoint_source(level, n_episodes=36, steps_per_ep=45, seed=0)
        print(
            f"  Self-supervised 2-view keypoints ({kp_stats['total_train_s']:.1f}s): "
            f"ee_MAE={kp_stats['ee_mae_mm']}mm obj_MAE={kp_stats['obj_mae_mm']}mm"
        )
        eval_source(dom, mc, level, kp_src, f"[{level}] Self-sup 3D --source keypoints")

    print(f"\nDone in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
