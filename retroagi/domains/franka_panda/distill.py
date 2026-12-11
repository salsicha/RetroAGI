"""100% OFFLINE Stage 1 World & Skill Distillation for the 7-DOF Franka Emika
Panda manipulator.

Pipeline (ZERO online RL on the target robot!):
  1. Record (or load) a fixed offline dataset ``offline_dataset.npz`` from safe
     exploratory + teleop pushing trajectories on ``FrankaPandaWorld("Standard")``,
     then CLOSE the simulator completely.
  2. Distill the pure-NumPy 2-regime contact-switched ``BlockFrankaWorld``
     (``distilled_world.json``) strictly from ``offline_dataset.npz`` via
     ``framework/world_distill.distill_hybrid_ode``.
  3. Distill the base 7-DOF pushing motor skill (``push_skill.json``) strictly
     from ``offline_dataset.npz`` via ``framework/offline_distill.distill_offline_mopo_skill``
     (**online_env_queries = 0**!).
  4. Compile the unified 7-DOF pure-NumPy ``fast_skill.json`` (<0.03 ms/step)
     strictly inside ``BlockFrankaWorld`` with synthetic latency & noise DR.
"""

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.offline_distill import (
    distill_offline_iql_chunked_skill,
    load_offline_dataset,
    save_offline_dataset,
)
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import CHOICES, Controller, franka_skill_features
from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    DT,
    BlockFrankaWorld,
    DistilledFrankaModel,
    FrankaState,
    franka_mode,
    franka_pick_features,
    franka_push_features,
    franka_step_reward,
)
from .real import FrankaPandaWorld, franka_teleop_pick_action, franka_teleop_push_action

DEFAULT_DATASET_PATH = Path("artifacts/franka_panda/offline_dataset.npz")
DEFAULT_PICK_DATASET_PATH = Path("artifacts/franka_panda/offline_pick_dataset.npz")
DEFAULT_WORLD_PATH = Path("artifacts/franka_panda/distilled_world.json")
DEFAULT_PUSH_SKILL_PATH = Path("artifacts/franka_panda/push_skill.json")
DEFAULT_PICK_SKILL_PATH = Path("artifacts/franka_panda/pick_skill.json")
DEFAULT_FAST_SKILL_PATH = Path("artifacts/franka_panda/fast_skill.json")


def collect_offline_franka_dataset(
    n_episodes: int = 240,
    max_steps: int = 100,
    seed: int = 0,
    out_path: Path = DEFAULT_DATASET_PATH,
) -> Tuple[dict, dict]:
    """Record a fixed offline robotics dataset (mix of noisy teleop pushes,
    medium-noise exploration, and random safe motions), persist to ``.npz``,
    and close the MuJoCo simulator."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    S, A, R, NS, D = [], [], [], [], []
    init_obs = []
    successes = 0

    w = FrankaPandaWorld("Standard", seed=seed, max_steps=max_steps, use_safety_shield=True)
    try:
        for ep in range(n_episodes):
            obs = w.reset(seed=seed + ep)
            # Mix 55% Standard forward pushes + 45% omnidirectional lateral/diagonal pushes
            # (same 100-step horizon & return scale so IQL-Chunk learns ±90 deg obstacle detours!)
            if ep % 5 in (1, 3):
                ox = float(rng.uniform(0.43, 0.56))
                oy = float(rng.uniform(-0.14, 0.14))
                ang = float(rng.uniform(-0.85 * np.pi, 0.85 * np.pi))
                dist = float(rng.uniform(0.11, 0.19))
                gx = float(np.clip(ox + dist * np.cos(ang), 0.36, 0.72))
                gy = float(np.clip(oy + dist * np.sin(ang), -0.22, 0.22))
                w.data.qpos[:3] = [ox, oy, 0.032]
                w.goal_xyz = np.array([gx, gy, 0.032], dtype=np.float64)
                w.model.body_pos[w.goal_body_id] = [gx, gy, 0.003]
                import mujoco

                mujoco.mj_forward(w.model, w.data)
                w.obs = w._read_obs()
                obs = w.obs.copy()
                w.init_dist = float(np.linalg.norm(obs[17:19] - obs[20:22]))
                w.min_dist = w.init_dist

            init_obs.append(obs.copy())
            p = ep / max(1, n_episodes)
            if p < 0.60:
                mode, noise = "teleop", 0.07
            elif p < 0.85:
                mode, noise = "teleop", 0.30
            else:
                mode, noise = "random", 0.0

            for _ in range(max_steps):
                if mode == "teleop":
                    u_arm = franka_teleop_push_action(
                        w.model, w.data, w.ee_id, w.goal_xyz, rng=rng, noise_std=noise
                    )
                else:
                    u_arm = rng.uniform(-0.7, 0.7, ARM_DIM).astype(np.float32)

                u_full = np.append(u_arm, np.float32(-1.0))
                prev_obs = obs.copy()
                step = w.step(u_full)
                nobs = w.obs.copy()
                r = franka_step_reward(prev_obs, nobs, u_arm.astype(np.float64))
                if step.finished and float(np.linalg.norm(nobs[17:19] - nobs[20:22])) < 0.065:
                    r += 10.0

                S.append(prev_obs)
                A.append(u_arm)
                R.append(float(r))
                NS.append(nobs)
                D.append(1.0 if step.died else 0.0)
                obs = nobs
                if step.over:
                    if step.finished:
                        successes += 1
                    break
    finally:
        w.close()  # Simulator is CLOSED before any learning begins!

    ds = {
        "obs": np.asarray(S, dtype=np.float32),
        "act": np.asarray(A, dtype=np.float32),
        "rew": np.asarray(R, dtype=np.float32),
        "next_obs": np.asarray(NS, dtype=np.float32),
        "done": np.asarray(D, dtype=np.float32),
        "init_obs": np.asarray(init_obs, dtype=np.float32),
    }
    save_offline_dataset(
        out_path,
        ds["obs"],
        ds["act"],
        ds["rew"],
        ds["next_obs"],
        ds["done"],
        init_obs=ds["init_obs"],
    )
    stats = {
        "episodes": n_episodes,
        "transitions": int(len(S)),
        "offline_log_success_rate": float(successes / max(1, n_episodes)),
        "collect_s": float(time.perf_counter() - t0),
        "path": str(out_path),
    }
    return ds, stats


def distill_franka_world_offline(ds: dict) -> Tuple[DistilledFrankaModel, dict]:
    """Distill the pure-NumPy 2-regime contact-switched Block Franka simulator
    STRICTLY from the offline dataset arrays (zero simulator queries)."""
    t0 = time.perf_counter()
    S = np.asarray(ds["obs"], dtype=np.float64)
    A = np.asarray(ds["act"], dtype=np.float64)
    NS = np.asarray(ds["next_obs"], dtype=np.float64)
    init_obs = np.asarray(ds.get("meta_init_obs", ds.get("init_obs", S[:200])), dtype=np.float64)

    modes = np.array([franka_mode(s, 0.11) for s in S], dtype=np.int64)
    Phi = np.hstack([S, A, np.ones((len(S), 1), dtype=np.float64)])
    dY = NS - S
    hybrid = distill_hybrid_ode(Phi, dY, modes, reg=1e-2, threshold=1e-4, iters=4)

    model = DistilledFrankaModel(
        hybrid=hybrid,
        contact_dist=0.11,
        u_max=1.0,
        dt=DT,
        init_obs_mean=init_obs.mean(axis=0),
        init_obs_std=np.maximum(init_obs.std(axis=0), 1e-3),
        meta={
            "offline_transitions": int(len(S)),
            "online_env_queries": 0,
        },
    )

    # Measure compiled pure-NumPy Block Franka throughput
    bw = BlockFrankaWorld(model, seed=0)
    u0 = np.zeros(ACT_DIM, dtype=np.float32)
    t_fps = time.perf_counter()
    n_bench = 5000
    for _ in range(n_bench):
        if bw.step(u0).over:
            bw.reset()
    fps = n_bench / max(time.perf_counter() - t_fps, 1e-9)

    stats = {
        "distill_s": float(time.perf_counter() - t0),
        "modes": sorted(int(m) for m in np.unique(modes)),
        "compiled_fps": float(fps),
        "realtime_factor": float(fps * DT),
        "online_env_queries": 0,
    }
    return model, stats


def collect_offline_franka_pick_dataset(
    n_episodes: int = 320,
    max_steps: int = 150,
    seed: int = 1000,
    out_path: Path = DEFAULT_PICK_DATASET_PATH,
) -> Tuple[dict, dict]:
    """Record fixed offline 8-DOF pick-lift-over-barrier-place logs on
    ``PickPlace`` & full 2-object sequential ``MultiObject``, persist to
    ``.npz``, and CLOSE MuJoCo."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    S, A, R, NS, D = [], [], [], [], []
    successes = 0
    attempts = 0

    def _run_segment(env: FrankaPandaWorld, noise: float, budget: int) -> bool:
        ok = False
        for _ in range(budget):
            feat0 = franka_pick_features(env.obs, env.gripper)
            prev_obs = env.obs.copy()
            u = franka_teleop_pick_action(
                env.model,
                env.data,
                env.ee_id,
                env.active_obj_pos,
                env.goal_xyz,
                grasped=env.is_grasped,
                rng=rng,
                noise_std=noise,
            )
            step = env.step(u)
            feat1 = franka_pick_features(env.obs, env.gripper)
            r = franka_step_reward(prev_obs, env.obs, u[:ARM_DIM].astype(np.float64))
            cur_d = float(np.linalg.norm(env.obs[17:19] - env.obs[20:22]))
            if env.is_grasped:
                if cur_d > 0.052:
                    r += 0.6 + 2.0 * min(max(0.0, float(env.obs[19]) - 0.04), 0.14)
                else:
                    r += 1.2 + 4.0 * (float(prev_obs[19]) - float(env.obs[19]))
            placed = (
                cur_d < 0.072
                and float(env.obs[19]) < 0.075
                and (not env.is_grasped or step.finished)
            )
            if placed:
                r += 15.0
                ok = True
            S.append(feat0)
            A.append(u)
            R.append(float(r))
            NS.append(feat1)
            D.append(1.0 if (placed or step.died) else 0.0)
            if placed or step.over:
                break
        return ok

    w_pp = FrankaPandaWorld("PickPlace", seed=seed, max_steps=max_steps, use_safety_shield=True)
    w_mo = FrankaPandaWorld("MultiObject", seed=seed + 500, max_steps=280, use_safety_shield=True)
    try:
        for ep in range(n_episodes):
            use_mo = ep % 2 == 1
            p = ep / max(1, n_episodes)
            noise = 0.025 if p < 0.80 else 0.09
            if not use_mo:
                w_pp.reset(seed=seed + ep)
                attempts += 1
                successes += int(_run_segment(w_pp, noise, max_steps))
            else:
                w_mo.reset(seed=seed + ep)
                order = (
                    [("puck", "green"), ("block", "purple")]
                    if (ep // 2) % 2 == 0
                    else [("block", "purple"), ("puck", "green")]
                )
                for obj_n, pad_n in order:
                    w_mo.select_target(obj_n, pad_n)
                    attempts += 1
                    successes += int(_run_segment(w_mo, noise, 130))
                    if w_mo.over:
                        break
    finally:
        w_pp.close()
        w_mo.close()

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
        "segments": attempts,
        "transitions": int(len(S)),
        "success_rate": float(successes / max(1, attempts)),
        "collect_s": float(time.perf_counter() - t0),
    }


def distill_franka_fast_skill_offline(
    model: DistilledFrankaModel,
    push_skill: CompiledSkillPolicy,
    *,
    pick_skill: Optional[CompiledSkillPolicy] = None,
    n_samples: int = 44_000,
    seed: int = 42,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Compile all 8 macro manipulation skills + 7-D RLS scales + Option 4 motor
    style + latency/sensor DR into one pure-NumPy 8-DOF MLP inside BlockFrankaWorld."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    ctrl = Controller(model, online_id=False, push_skill=push_skill, pick_skill=pick_skill)

    per_kind = max(1200, n_samples // len(CHOICES))
    for kind, hold in CHOICES:
        bw_kind = (
            "obstacle"
            if kind in ("route_left", "route_right", "lift_over", "grasp_carry")
            else "level"
        )
        bw = BlockFrankaWorld(model, seed=int(rng.integers(0, 10_000)), kind=bw_kind, noisy=True)
        got = 0
        while got < per_kind:
            if bw.over or rng.random() < 0.04:
                bw.seed = int(rng.integers(0, 100_000))
                bw.kind = "obstacle" if rng.random() < 0.55 else "level"
                bw.reset()
            scales = tuple(float(v) for v in rng.uniform(0.70, 1.35, ARM_DIM))
            style = (
                float(rng.uniform(0.72, 1.32)),
                float(rng.uniform(0.0, 0.90)),
                float(rng.uniform(0.0, 0.95)),
            )
            st_clean = FrankaState(
                obs=bw.obs.copy(),
                b_scales=scales,
                obstacle=bw.obstacle,
                gripper=bw.gripper,
                style=style,
            )
            ctrl.start(type("C", (), {"kind": kind, "hold": hold})(), st_clean)
            u_target = ctrl.press(st_clean)

            # Synthetic sensor/camera noise DR on input features for robust real transfer
            obs_noisy = bw.obs.copy()
            obs_noisy[:7] += rng.normal(0.0, 0.015, 7)
            obs_noisy[7:14] += rng.normal(0.0, 0.04, 7)
            obs_noisy[14:20] += rng.normal(0.0, 0.008, 6)  # ~8 mm 3D camera jitter
            st_noisy = FrankaState(
                obs=obs_noisy,
                b_scales=scales,
                obstacle=bw.obstacle,
                gripper=bw.gripper,
                style=style,
            )

            X.append(franka_skill_features(st_noisy, kind))
            Y.append(u_target)
            bw.step(u_target)
            got += 1

    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=np.float32)
    Y_arr = np.asarray(Y, dtype=np.float32)
    pol = distill_fast_skill(
        X_arr,
        Y_arr,
        mode="continuous",
        hidden=128,
        out_scale=1.0,
        steps=3200,
        batch_size=256,
        seed=seed,
    )
    preds = pol.forward(X_arr)
    mae = float(np.mean(np.abs(preds - Y_arr)))
    tb = time.perf_counter()
    x0 = X_arr[0]
    for _ in range(2000):
        pol.act(x0)
    ms_per_step = (time.perf_counter() - tb) * 1000.0 / 2000.0
    return pol, {"train_s": float(time.perf_counter() - t0), "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="100% Offline Stage 1 Distillation for 7-DOF Franka Panda"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--collect-episodes", type=int, default=800)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--chunk-len", type=int, default=4)
    parser.add_argument("--actor-steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.skip_collect and args.dataset.exists():
        ds = load_offline_dataset(args.dataset)
        print(f"Loaded fixed offline dataset: {args.dataset} ({len(ds['obs'])} transitions)")
    else:
        ds, cstats = collect_offline_franka_dataset(
            n_episodes=args.collect_episodes, seed=args.seed, out_path=args.dataset
        )
        print(
            f"Recorded offline Franka dataset ({cstats['collect_s']:.1f}s) -> {args.dataset} | "
            f"{cstats['transitions']} transitions | log_success={cstats['offline_log_success_rate']*100:.1f}%"
        )

    # From here onward: ZERO calls to FrankaPandaWorld / MuJoCo!
    model, wstats = distill_franka_world_offline(ds)
    model.save(DEFAULT_WORLD_PATH)
    print(
        f"Distilled Offline Block Franka ({wstats['distill_s']:.2f}s, online_queries=0) -> {DEFAULT_WORLD_PATH} | "
        f"modes={wstats['modes']} | {wstats['compiled_fps']:,.0f} fps ({wstats['realtime_factor']:,.0f}x)"
    )

    S_aug = np.stack([franka_push_features(o) for o in ds["obs"]], axis=0)
    NS_aug = np.stack([franka_push_features(o) for o in ds["next_obs"]], axis=0)
    push_skill, mstats = distill_offline_iql_chunked_skill(
        S_aug,
        ds["act"],
        ds["rew"],
        NS_aug,
        ds["done"],
        act_scale=1.0,
        chunk_len=args.chunk_len,
        expectile=0.80,
        beta=0.8,
        ret_temp=2.5,
        top_percentile=65.0,
        actor_hidden=192,
        iql_steps=3000,
        actor_steps=args.actor_steps,
        obs_noise_std=0.02,
        seed=args.seed,
        verbose=True,
    )
    push_skill.save(DEFAULT_PUSH_SKILL_PATH)
    print(
        f"Distilled Offline IQL-Chunk Push Skill ({mstats['total_train_s']:.1f}s, online_queries={mstats['online_env_queries']}) "
        f"-> {DEFAULT_PUSH_SKILL_PATH} | K={mstats['chunk_len']} | actor_mse={mstats['actor_mse']:.5f} | {mstats['ms_per_step']:.4f} ms/step"
    )

    pick_ds, pstats = (
        (load_offline_dataset(DEFAULT_PICK_DATASET_PATH), None)
        if args.skip_collect and DEFAULT_PICK_DATASET_PATH.exists()
        else collect_offline_franka_pick_dataset(n_episodes=280, seed=args.seed + 1000)
    )
    if pstats is not None:
        print(
            f"Recorded offline Franka PickPlace dataset ({pstats['collect_s']:.1f}s) -> {DEFAULT_PICK_DATASET_PATH} | "
            f"{pstats['transitions']} transitions | log_success={pstats['success_rate']*100:.1f}%"
        )
    pick_skill, pkstats = distill_offline_iql_chunked_skill(
        pick_ds["obs"],
        pick_ds["act"],
        pick_ds["rew"],
        pick_ds["next_obs"],
        pick_ds["done"],
        act_scale=1.0,
        chunk_len=1,
        expectile=0.70,
        beta=0.15,
        ret_temp=0.0,
        top_percentile=0.0,
        actor_hidden=256,
        iql_steps=1500,
        actor_steps=10000,
        obs_noise_std=0.003,
        seed=args.seed + 7,
        verbose=True,
    )
    pick_skill.save(DEFAULT_PICK_SKILL_PATH)
    print(
        f"Distilled Offline IQL-Chunk Pick-Lift-Place Skill ({pkstats['total_train_s']:.1f}s, online_queries={pkstats['online_env_queries']}) "
        f"-> {DEFAULT_PICK_SKILL_PATH} | K={pkstats['chunk_len']} | actor_mse={pkstats['actor_mse']:.5f} | {pkstats['ms_per_step']:.4f} ms/step"
    )

    fast_skill, fstats = distill_franka_fast_skill_offline(
        model, push_skill, pick_skill=pick_skill, seed=args.seed + 42
    )
    fast_skill.save(DEFAULT_FAST_SKILL_PATH)
    print(
        f"Distilled Offline 8-DOF Franka Fast Skill ({fstats['train_s']:.2f}s, online_queries=0) "
        f"-> {DEFAULT_FAST_SKILL_PATH} | MAE={fstats['mae']:.4f} | {fstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
