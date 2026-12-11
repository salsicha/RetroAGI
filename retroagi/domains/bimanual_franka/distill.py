"""100% Offline Stage 1 Distillation for 16-DOF Bimanual Dual-Franka Handover
(``online_env_queries = 0`` for all world & bidirectional pick-skill training)."""

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np

from retroagi.domains.franka_panda.real import FrankaPandaWorld, franka_teleop_pick_action
from retroagi.framework.offline_distill import (
    distill_offline_iql_chunked_skill,
    load_offline_dataset,
    save_offline_dataset,
)

from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    BlockBimanualWorld,
    DistilledBimanualModel,
    bimanual_arm_pick_features,
)

DEFAULT_DATASET_PATH = Path("artifacts/bimanual_franka/offline_dataset.npz")
DEFAULT_WORLD_PATH = Path("artifacts/bimanual_franka/distilled_world.json")
DEFAULT_PICK_SKILL_PATH = Path("artifacts/bimanual_franka/pick_skill.json")


def collect_offline_bidirectional_pick_dataset(
    n_episodes: int = 240,
    max_steps: int = 120,
    seed: int = 2000,
    out_path: Path = DEFAULT_DATASET_PATH,
) -> Tuple[dict, dict]:
    """Record fixed offline bidirectional 8-DOF pick-lift-place logs covering BOTH
    outward (+X: Arm A start -> handover) and inward (-X: Arm B handover -> goal)
    carries, persist to ``.npz``, and CLOSE MuJoCo before Stage 1 distillation."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    S, A, R, NS, D = [], [], [], [], []
    successes = 0

    w = FrankaPandaWorld("PickPlace", seed=seed, max_steps=max_steps, use_safety_shield=True)
    try:
        for ep in range(n_episodes):
            w.reset(seed=seed + ep)
            inward = (ep % 2) == 1
            if inward:
                # Arm B local-frame geometry: object at handover (x~0.62) -> goal near base (x~0.42)
                ox = float(rng.uniform(0.58, 0.65))
                oy = float(rng.uniform(-0.06, 0.06))
                gx = float(rng.uniform(0.40, 0.46))
                gy = float(rng.uniform(-0.06, 0.06))
                w.model.geom_pos[w.obs_geom_id] = [0.55, 0.0, -2.0]
                w.obstacle = (0.0, 0.0, 0.0, 0.0)
            else:
                # Arm A local-frame geometry: object at start (x~0.42) -> handover (x~0.62) over barrier
                ox = float(rng.uniform(0.40, 0.45))
                oy = float(rng.uniform(-0.06, 0.06))
                gx = float(rng.uniform(0.59, 0.65))
                gy = float(rng.uniform(-0.06, 0.06))
                mx = 0.5 * (ox + gx)
                my = 0.5 * (oy + gy)
                w.model.geom_pos[w.obs_geom_id] = [mx, my, 0.042]
                w.obstacle = (mx, my, 0.052, 1.0)
            w.data.qpos[:3] = [ox, oy, 0.032]
            w.goal_xyz = np.array([gx, gy, 0.032], dtype=np.float64)
            w._primary_goal_xyz = w.goal_xyz.copy()
            w.model.body_pos[w.goal_body_id] = [gx, gy, 0.003]
            import mujoco

            mujoco.mj_forward(w.model, w.data)
            w.obs = w._read_obs()
            noise = 0.025 if (ep / max(1, n_episodes)) < 0.80 else 0.08

            for _ in range(max_steps):
                feat0 = bimanual_arm_pick_features(
                    w.obs[:7], w.obs[7:14], w.obs[14:17], w.obs[17:20], w.obs[20:23], w.gripper
                )
                prev_obs = w.obs.copy()
                u = franka_teleop_pick_action(
                    w.model,
                    w.data,
                    w.ee_id,
                    w.obs[17:20],
                    w.goal_xyz,
                    grasped=w.is_grasped,
                    rng=rng,
                    noise_std=noise,
                )
                step = w.step(u)
                feat1 = bimanual_arm_pick_features(
                    w.obs[:7], w.obs[7:14], w.obs[14:17], w.obs[17:20], w.obs[20:23], w.gripper
                )
                cur_d = float(np.linalg.norm(w.obs[17:19] - w.obs[20:22]))
                prev_d = float(np.linalg.norm(prev_obs[17:19] - prev_obs[20:22]))
                r = (
                    4.0 * (prev_d - cur_d)
                    - 2.0 * cur_d
                    - 0.04 * float(np.dot(u[:ARM_DIM], u[:ARM_DIM]))
                )
                placed = (
                    cur_d < 0.070
                    and float(w.obs[19]) < 0.072
                    and (not w.is_grasped or step.finished)
                )
                if placed:
                    r += 15.0
                    successes += 1
                S.append(feat0)
                A.append(u)
                R.append(float(r))
                NS.append(feat1)
                D.append(1.0 if (placed or step.died) else 0.0)
                if placed or step.over:
                    break
    finally:
        w.close()

    ds = {
        "obs": np.asarray(S, dtype=np.float32),
        "act": np.asarray(A, dtype=np.float32),
        "rew": np.asarray(R, dtype=np.float32),
        "next_obs": np.asarray(NS, dtype=np.float32),
        "done": np.asarray(D, dtype=np.float32),
    }
    save_offline_dataset(out_path, ds["obs"], ds["act"], ds["rew"], ds["next_obs"], ds["done"])
    return ds, {
        "episodes": n_episodes,
        "transitions": int(len(S)),
        "success_rate": float(successes / max(1, n_episodes)),
        "collect_s": round(time.perf_counter() - t0, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="100% Offline Stage 1 Distillation for Bimanual Franka"
    )
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args(argv)

    if args.skip_collect and DEFAULT_DATASET_PATH.exists():
        ds = load_offline_dataset(DEFAULT_DATASET_PATH)
        print(
            f"Loaded fixed offline dataset: {DEFAULT_DATASET_PATH} ({len(ds['obs'])} transitions)"
        )
    else:
        ds, cstats = collect_offline_bidirectional_pick_dataset(
            n_episodes=args.episodes, seed=args.seed, out_path=DEFAULT_DATASET_PATH
        )
        print("Collected offline bidirectional dataset:", cstats, flush=True)

    # Zero online queries from here onward!
    bw = BlockBimanualWorld(DistilledBimanualModel(), seed=0)
    t_fps = time.perf_counter()
    u0 = np.zeros(ACT_DIM, dtype=np.float32)
    for _ in range(5000):
        if bw.step(u0).over:
            bw.reset()
    fps = 5000.0 / max(time.perf_counter() - t_fps, 1e-9)
    model = DistilledBimanualModel(
        meta={
            "offline_transitions": int(len(ds["obs"])),
            "online_env_queries": 0,
            "compiled_fps": round(fps, 1),
        }
    )
    model.save(DEFAULT_WORLD_PATH)

    pick_skill, pkstats = distill_offline_iql_chunked_skill(
        ds["obs"],
        ds["act"],
        ds["rew"],
        ds["next_obs"],
        ds["done"],
        act_scale=1.0,
        chunk_len=1,
        expectile=0.70,
        beta=0.15,
        ret_temp=0.0,
        top_percentile=0.0,
        actor_hidden=256,
        iql_steps=1500,
        actor_steps=9000,
        obs_noise_std=0.003,
        seed=args.seed + 7,
        verbose=True,
    )
    pick_skill.save(DEFAULT_PICK_SKILL_PATH)
    print(
        f"Distilled Offline Bidirectional Bimanual Skill (online_q={pkstats['online_env_queries']}) "
        f"-> {DEFAULT_PICK_SKILL_PATH} | mse={pkstats['actor_mse']:.5f} | {pkstats['ms_per_step']:.4f} ms/step",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
