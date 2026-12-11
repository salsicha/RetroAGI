"""100% OFFLINE Stage 1 World & IQL-Chunk Skill Distillation for the 12-DOF
Unitree Go2 quadruped (zero online RL queries on the target robot!)."""

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.offline_distill import (
    distill_offline_iql_chunked_skill,
    load_offline_dataset,
    save_offline_dataset,
)
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import CHOICES, Controller, go2_skill_features
from .distilled_world import (
    ACT_DIM,
    DT,
    BlockGo2World,
    DistilledGo2Model,
    Go2State,
    go2_mode,
    go2_step_reward,
)
from .real import UnitreeGo2World, go2_cpg_trot_action

DEFAULT_DATASET_PATH = Path("artifacts/unitree_go2/offline_dataset.npz")
DEFAULT_WORLD_PATH = Path("artifacts/unitree_go2/distilled_world.json")
DEFAULT_TROT_SKILL_PATH = Path("artifacts/unitree_go2/trot_skill.json")
DEFAULT_FAST_SKILL_PATH = Path("artifacts/unitree_go2/fast_skill.json")


def collect_offline_go2_dataset(
    n_episodes: int = 160,
    max_steps: int = 200,
    seed: int = 0,
    out_path: Path = DEFAULT_DATASET_PATH,
) -> Tuple[dict, dict]:
    """Record a fixed mixed-quality offline Unitree Go2 dataset (noisy fast/medium
    trots + random safe perturbations), persist to ``.npz``, and close MuJoCo."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    S, A, R, NS, D = [], [], [], [], []
    init_obs = []
    finished = 0

    w = UnitreeGo2World("Standard", seed=seed, max_steps=max_steps, use_safety_shield=True)
    try:
        for ep in range(n_episodes):
            obs = w.reset(seed=seed + ep)
            init_obs.append(obs.copy())
            p = ep / max(1, n_episodes)
            if p < 0.55:
                mode, amp, noise = "trot", float(rng.uniform(0.28, 0.36)), 0.06
            elif p < 0.85:
                mode, amp, noise = "trot", float(rng.uniform(0.18, 0.34)), 0.25
            else:
                mode, amp, noise = "random", 0.0, 0.0

            for _ in range(max_steps):
                if mode == "trot":
                    u = go2_cpg_trot_action(obs, stride_amp=amp, rng=rng, noise_std=noise)
                else:
                    u = rng.uniform(-0.6, 0.6, ACT_DIM).astype(np.float32)

                prev_obs = obs.copy()
                step = w.step(u)
                nobs = w.obs.copy()
                r = go2_step_reward(nobs, u.astype(np.float64))
                S.append(prev_obs)
                A.append(u)
                R.append(float(r))
                NS.append(nobs)
                D.append(1.0 if step.died else 0.0)
                obs = nobs
                if step.over:
                    if step.finished:
                        finished += 1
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
        "log_finish_rate": float(finished / max(1, n_episodes)),
        "collect_s": float(time.perf_counter() - t0),
    }
    return ds, stats


def distill_go2_world_offline(ds: dict) -> Tuple[DistilledGo2Model, dict]:
    """Distill pure-NumPy 2-regime Block Go2 strictly from offline arrays."""
    t0 = time.perf_counter()
    S = np.asarray(ds["obs"], dtype=np.float64)
    A = np.asarray(ds["act"], dtype=np.float64)
    NS = np.asarray(ds["next_obs"], dtype=np.float64)
    init_obs = np.asarray(ds.get("meta_init_obs", ds.get("init_obs", S[:200])), dtype=np.float64)

    modes = np.array([go2_mode(s) for s in S], dtype=np.int64)
    Phi = np.hstack([S, A, np.ones((len(S), 1), dtype=np.float64)])
    dY = NS - S
    hybrid = distill_hybrid_ode(Phi, dY, modes, reg=1e-2, threshold=1e-4, iters=4)

    model = DistilledGo2Model(
        hybrid=hybrid,
        u_max=1.0,
        dt=DT,
        init_obs_mean=init_obs.mean(axis=0),
        init_obs_std=np.maximum(init_obs.std(axis=0), 1e-3),
        meta={"offline_transitions": int(len(S)), "online_env_queries": 0},
    )

    bw = BlockGo2World(model, seed=0)
    u0 = np.zeros(ACT_DIM, dtype=np.float32)
    t_fps = time.perf_counter()
    for _ in range(5000):
        if bw.step(u0).over:
            bw.reset()
    fps = 5000 / max(time.perf_counter() - t_fps, 1e-9)

    return model, {
        "distill_s": float(time.perf_counter() - t0),
        "modes": sorted(int(m) for m in np.unique(modes)),
        "compiled_fps": float(fps),
        "realtime_factor": float(fps * DT),
        "online_env_queries": 0,
    }


def distill_go2_fast_skill_offline(
    model: DistilledGo2Model,
    trot_skill: CompiledSkillPolicy,
    *,
    n_samples: int = 36_000,
    seed: int = 42,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Compile all 4 macro gaits + 12-D RLS scales + IMU/latency noise DR into
    one pure-NumPy 12-DOF MLP purely inside BlockGo2World."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    ctrl = Controller(model, online_id=False, trot_skill=trot_skill)
    per_kind = max(1000, n_samples // len(CHOICES))

    for kind, hold in CHOICES:
        bw = BlockGo2World(model, seed=int(rng.integers(0, 10_000)), noisy=True)
        got = 0
        while got < per_kind:
            if bw.over or rng.random() < 0.03:
                bw.seed = int(rng.integers(0, 100_000))
                bw.reset()
            scales = tuple(float(v) for v in rng.uniform(0.80, 1.25, ACT_DIM))
            # Sample continuous Option 4 motor style (speed_gain, softness, clearance)
            style = (
                float(rng.uniform(0.72, 1.32)),
                float(rng.uniform(0.0, 0.92)),
                float(rng.uniform(0.0, 0.95)),
            )
            st_clean = Go2State(obs=bw.obs.copy(), b_scales=scales, style=style)
            ctrl.start(type("C", (), {"kind": kind, "hold": hold})(), st_clean)
            u_tgt = ctrl.press(st_clean)

            obs_n = bw.obs.copy()
            obs_n[1:5] += rng.normal(0.0, 0.015, 4)
            obs_n[5:17] += rng.normal(0.0, 0.02, 12)
            obs_n[17:23] += rng.normal(0.0, 0.04, 6)
            X.append(go2_skill_features(Go2State(obs=obs_n, b_scales=scales, style=style), kind))
            Y.append(u_tgt)
            bw.step(u_tgt)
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
        steps=2800,
        batch_size=256,
        seed=seed,
    )
    mae = float(np.mean(np.abs(pol.forward(X_arr) - Y_arr)))
    tb = time.perf_counter()
    x0 = X_arr[0]
    for _ in range(2000):
        pol.act(x0)
    ms_per_step = (time.perf_counter() - tb) * 1000.0 / 2000.0
    return pol, {"train_s": float(time.perf_counter() - t0), "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="100% Offline Stage 1 Distillation for 12-DOF Unitree Go2"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--collect-episodes", type=int, default=160)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--chunk-len", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.skip_collect and args.dataset.exists():
        ds = load_offline_dataset(args.dataset)
        print(f"Loaded fixed offline Go2 dataset: {args.dataset} ({len(ds['obs'])} transitions)")
    else:
        ds, cstats = collect_offline_go2_dataset(
            n_episodes=args.collect_episodes, seed=args.seed, out_path=args.dataset
        )
        print(
            f"Recorded offline Go2 dataset ({cstats['collect_s']:.1f}s) -> {args.dataset} | "
            f"{cstats['transitions']} transitions | log_finish={cstats['log_finish_rate']*100:.1f}%"
        )

    # From here onward: ZERO calls to UnitreeGo2World / MuJoCo!
    model, wstats = distill_go2_world_offline(ds)
    model.save(DEFAULT_WORLD_PATH)
    print(
        f"Distilled Offline Block Go2 ({wstats['distill_s']:.2f}s, online_queries=0) -> {DEFAULT_WORLD_PATH} | "
        f"modes={wstats['modes']} | {wstats['compiled_fps']:,.0f} fps ({wstats['realtime_factor']:,.0f}x)"
    )

    trot_skill, mstats = distill_offline_iql_chunked_skill(
        ds["obs"],
        ds["act"],
        ds["rew"],
        ds["next_obs"],
        ds["done"],
        act_scale=1.0,
        chunk_len=args.chunk_len,
        expectile=0.80,
        beta=1.0,
        ret_temp=2.5,
        top_percentile=55.0,
        actor_hidden=192,
        iql_steps=2500,
        actor_steps=5000,
        obs_noise_std=0.02,
        jump_thresh=0.12,
        seed=args.seed,
        verbose=True,
    )
    trot_skill.save(DEFAULT_TROT_SKILL_PATH)
    print(
        f"Distilled Offline IQL-Chunk Go2 Trot Skill ({mstats['total_train_s']:.1f}s, online_queries={mstats['online_env_queries']}) "
        f"-> {DEFAULT_TROT_SKILL_PATH} | K={mstats['chunk_len']} | actor_mse={mstats['actor_mse']:.5f} | {mstats['ms_per_step']:.4f} ms/step"
    )

    fast_skill, fstats = distill_go2_fast_skill_offline(model, trot_skill, seed=args.seed + 42)
    fast_skill.save(DEFAULT_FAST_SKILL_PATH)
    print(
        f"Distilled Offline 12-DOF Go2 Fast Skill ({fstats['train_s']:.2f}s, online_queries=0) "
        f"-> {DEFAULT_FAST_SKILL_PATH} | MAE={fstats['mae']:.4f} | {fstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
