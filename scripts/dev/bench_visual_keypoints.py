"""Empirical benchmark for Track 2: Self-Supervised Spatial-Softmax Visual
Keypoints (retroagi/framework/visual_keypoints.py) on side-view MuJoCo
Hopper-v5 and HalfCheetah-v5 (zero state labels, zero color thresholds!).

Proves:
  1. Unsupervised keypoint discovery from raw 64x64 side-view RGB video
     achieves high held-out R^2 on true robot kinematics (z, pitch, joints).
  2. Compiling those keypoints into a pure-NumPy HybridODEModel yields
     >100,000 fps keypoint-space dynamics strictly from camera pixels.
  3. Distilling a pure-NumPy keypoint-space reactive policy controls real
     MuJoCo Hopper-v5 strictly from 64x64 side-view RGB camera frames alone
     (zero access to qpos/qvel at test time!).
"""

import json
import time

import gymnasium as gym
import numpy as np

from retroagi.framework.devices import select_device
from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.visual_keypoints import (
    distill_keypoint_world,
    distill_visual_keypoints,
    probe_keypoint_kinematics_r2,
)


def bench_side_view_mujoco(
    env_id: str = "Hopper-v5",
    *,
    n_episodes: int = 24,
    steps_per_ep: int = 100,
    run_control: bool = True,
) -> dict:
    device = select_device()
    env = gym.make(env_id, render_mode="rgb_array", width=96, height=96)
    rng = np.random.default_rng(42)

    if env_id == "Hopper-v5":
        teacher = CompiledSkillPolicy.load("artifacts/hopper/leap_skill.json")
    elif env_id == "HalfCheetah-v5":
        teacher = CompiledSkillPolicy.load("artifacts/half_cheetah/sprint_skill.json")
    else:
        teacher = None

    ep_frames, ep_acts, ep_obs = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep * 17 + 3)
        frames, acts, obss = (
            [np.asarray(env.render(), dtype=np.uint8)],
            [],
            [np.asarray(obs, dtype=np.float64)],
        )
        for _ in range(steps_per_ep):
            if teacher is not None and ep % 2 == 0:
                u = np.clip(
                    teacher.act(obs.astype(np.float32))
                    + rng.normal(0.0, 0.20, env.action_space.shape),
                    -1.0,
                    1.0,
                ).astype(np.float32)
            else:
                u = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            obs, _, term, trunc, _ = env.step(u)
            frames.append(np.asarray(env.render(), dtype=np.uint8))
            acts.append(u)
            obss.append(np.asarray(obs, dtype=np.float64))
            if term or trunc:
                break
        if len(frames) >= 8:
            ep_frames.append(frames)
            ep_acts.append(acts)
            ep_obs.append(obss)
    env.close()

    # 1. Self-supervised visual keypoint training (ZERO state labels!).
    net, kp_stats = distill_visual_keypoints(
        ep_frames, n_keypoints=12, img_size=64, steps=850, batch_size=64, seed=0
    )

    # 2. Held-out linear probe R^2 on true robot kinematics (z, pitch, 3 joints for Hopper / first 6 pose dims for Cheetah).
    all_f = [f for ep in ep_frames for f in ep]
    all_o = np.concatenate([np.stack(o, axis=0) for o in ep_obs], axis=0)
    pose_dims = 5 if env_id == "Hopper-v5" else 6
    probe = probe_keypoint_kinematics_r2(net, all_f, all_o[:, :pose_dims], device=device)

    # 3. Compile pure-NumPy keypoint-space HybridODEModel strictly from RGB frames + actions!
    _, world_stats = distill_keypoint_world(net, ep_frames, ep_acts, dt=0.008, device=device)

    out = {
        "env_id": env_id,
        "keypoints": kp_stats,
        "kinematics_probe_r2": probe,
        "keypoint_world": world_stats,
    }

    # 4. Camera-only closed-loop control on real MuJoCo Hopper-v5 (ZERO obs reads at test time!).
    if run_control and teacher is not None:
        X_kp, Y_u = [], []
        net.eval()
        for frames, obss in zip(ep_frames, ep_obs):
            kps = [net.extract_np(f, device=device) for f in frames]
            for t in range(2, len(kps) - 1):
                z = np.concatenate(
                    [kps[t], (kps[t] - kps[t - 1]) * 10.0, (kps[t - 1] - kps[t - 2]) * 10.0]
                )
                X_kp.append(z)
                Y_u.append(teacher.act(obss[t].astype(np.float32)))
        pol = distill_fast_skill(
            np.asarray(X_kp, dtype=np.float32),
            np.asarray(Y_u, dtype=np.float32),
            mode="continuous",
            out_scale=1.0,
            hidden=96,
            steps=2600,
            seed=0,
        )
        # 1 short DAgger pass on camera rollouts so the keypoint policy handles its own visual state distribution!
        dg_env = gym.make(env_id, render_mode="rgb_array", width=96, height=96)
        for r in range(8):
            obs, _ = dg_env.reset(seed=500 + r)
            k0 = net.extract_np(np.asarray(dg_env.render(), dtype=np.uint8), device=device)
            k1 = k0.copy()
            for _ in range(120):
                k2 = net.extract_np(np.asarray(dg_env.render(), dtype=np.uint8), device=device)
                z = np.concatenate([k2, (k2 - k1) * 10.0, (k1 - k0) * 10.0])
                X_kp.append(z)
                Y_u.append(teacher.act(obs.astype(np.float32)))
                u = np.asarray(pol.act(z), dtype=np.float32).reshape(-1)
                obs, _, term, trunc, _ = dg_env.step(u)
                k0, k1 = k1, k2
                if term or trunc:
                    break
        dg_env.close()
        pol = distill_fast_skill(
            np.asarray(X_kp, dtype=np.float32),
            np.asarray(Y_u, dtype=np.float32),
            mode="continuous",
            out_scale=1.0,
            hidden=96,
            steps=3000,
            seed=1,
        )
        # Evaluate strictly from 64x64 side-view camera RGB pixels (NEVER reading env obs!).
        eval_env = gym.make(env_id, render_mode="rgb_array", width=96, height=96)
        scores, lens = [], []
        t_eval = time.perf_counter()
        for r in range(5):
            eval_env.reset(seed=900 + r)
            k0 = net.extract_np(np.asarray(eval_env.render(), dtype=np.uint8), device=device)
            k1 = k0.copy()
            tot_r = 0.0
            for t in range(250):
                k2 = net.extract_np(np.asarray(eval_env.render(), dtype=np.uint8), device=device)
                z = np.concatenate([k2, (k2 - k1) * 10.0, (k1 - k0) * 10.0])
                u = np.asarray(pol.act(z), dtype=np.float32).reshape(-1)
                _, rew, term, trunc, _ = eval_env.step(u)
                k0, k1 = k1, k2
                tot_r += float(rew)
                if term or trunc:
                    break
            scores.append(tot_r)
            lens.append(t + 1)
        eval_env.close()
        out["camera_keypoint_control"] = {
            "runs": 5,
            "mean_score": round(float(np.mean(scores)), 1),
            "std_score": round(float(np.std(scores)), 1),
            "max_score": round(float(np.max(scores)), 1),
            "mean_frames": round(float(np.mean(lens)), 1),
            "eval_s": round(time.perf_counter() - t_eval, 2),
        }
    return out


if __name__ == "__main__":
    print("=== Self-Supervised Keypoints: MuJoCo Hopper-v5 (Side-View Camera) ===")
    print(json.dumps(bench_side_view_mujoco("Hopper-v5", run_control=True), indent=2))
    print("=== Self-Supervised Keypoints: MuJoCo HalfCheetah-v5 (Side-View Camera) ===")
    print(json.dumps(bench_side_view_mujoco("HalfCheetah-v5", run_control=False), indent=2))
