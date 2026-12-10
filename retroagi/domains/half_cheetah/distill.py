"""Stage 1 Hybrid World Distiller + MBPO 6-DOF Sprint Skill + Unified 6-DOF
Compiled Fast Skill for real MuJoCo ``HalfCheetah-v5``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.skill_distill import distill_mbpo_skill
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import KINDS, Choice, Controller, cheetah_skill_features
from .distilled_world import ACT_DIM, OBS_DIM, DistilledCheetahModel, _phi


def distill_cheetah_world(
    episodes: int = 60,
    steps_per_ep: int = 100,
    seed: int = 42,
    sprint_skill: CompiledSkillPolicy | None = None,
) -> DistilledCheetahModel:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("HalfCheetah-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    phi_rows, dy_rows, modes, nom_list = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        nom_list.append(obs.copy())
        use_sprint = sprint_skill is not None and (ep % 2 == 0)
        for _ in range(steps_per_ep):
            if use_sprint:
                u = np.clip(sprint_skill.act(obs) + rng.normal(0.0, 0.20, ACT_DIM), -1.0, 1.0).astype(np.float32)
            else:
                u = rng.uniform(-0.9, 0.9, size=(ACT_DIM,)).astype(np.float32)
            nobs, _, term, trunc, _ = env.step(u)
            mode = 1 if (abs(float(obs[1])) < 0.35 and float(obs[0]) < 0.15) else 0
            phi_rows.append(_phi(obs, u))
            dy_rows.append(nobs - obs)
            modes.append(mode)
            obs = nobs
            if term or trunc:
                break
    env.close()

    hybrid = distill_hybrid_ode(
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(dy_rows, dtype=np.float64),
        np.asarray(modes, dtype=np.int64),
        reg=1e-2,
        threshold=1e-4,
    )
    return DistilledCheetahModel(
        hybrid=hybrid,
        dt=dt,
        u_max=u_max,
        nominal_obs=np.mean(np.asarray(nom_list), axis=0).tolist(),
    )


def distill_cheetah_sprint_skill(rounds: int = 18, seed: int = 42) -> Tuple[CompiledSkillPolicy, dict]:
    import gymnasium as gym

    return distill_mbpo_skill(
        lambda: gym.make("HalfCheetah-v5"),
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        act_scale=1.0,
        done_fn=None,
        init_steps=4000,
        rounds=rounds,
        steps_per_round=1000,
        episode_len=250,
        world_hidden=200,
        n_models=5,
        actor_hidden=64,
        critic_hidden=256,
        max_horizon=5,
        seed=seed,
    )


def distill_cheetah_fast_skill(
    model: DistilledCheetahModel,
    sprint_skill: CompiledSkillPolicy,
    n_samples: int = 36000,
    hidden: int = 96,
    steps: int = 3500,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Compile all 4 HalfCheetah 6-DOF gaits + 6-channel RLS scales into one
    unified pure-NumPy ``CompiledSkillPolicy`` (<0.015 ms/step, zero PyTorch)
    trained on on-policy running trajectories + recovery poses."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False, sprint_skill=sprint_skill)

    # 1. On-policy running trajectories in DistilledCheetahWorld (covers exact running velocity manifold!).
    n_traj = int(n_samples * 0.70)
    ep = 0
    while len(X_rows) < n_traj:
        st = model.random_situation(ep, "recover" if (ep % 4 == 0) else "level")
        ep += 1
        scales = tuple(float(rng.uniform(0.70, 1.38)) for _ in range(ACT_DIM))
        for _ in range(180):
            if len(X_rows) >= n_traj:
                break
            kind = "sprint" if (rng.random() < 0.60) else KINDS[int(rng.integers(0, len(KINDS)))]
            st.b_scales = scales
            ctrl.start(Choice(kind=kind, hold=16), st)
            for _ in range(16):
                if len(X_rows) >= n_traj:
                    break
                st.b_scales = scales
                u = ctrl.press(st)
                X_rows.append(cheetah_skill_features(st, kind))
                Y_rows.append(u)
                flipped, _ = model.step(st, u)
                if flipped or ctrl.event is not None:
                    break
            if abs(float(st.obs[1])) > 1.4:
                break

    # 2. Broad randomized recovery/standing poses.
    for i in range(n_samples - len(X_rows)):
        kind = KINDS[i % len(KINDS)]
        st = model.random_situation(100_000 + i, "recover" if (i % 2 == 0) else "level")
        st.b_scales = tuple(float(rng.uniform(0.68, 1.42)) for _ in range(ACT_DIM))
        ctrl.start(Choice(kind=kind, hold=16), st)
        u = ctrl.press(st)
        X_rows.append(cheetah_skill_features(st, kind))
        Y_rows.append(u)

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.float32)
    t0 = time.perf_counter()
    pol = distill_fast_skill(
        X, Y, mode="continuous", hidden=hidden, steps=steps, batch_size=256, lr=3e-3, out_scale=model.u_max, seed=seed
    )
    train_s = time.perf_counter() - t0
    mae = float(np.mean(np.abs(pol.forward(X) - Y)))
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        pol.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return pol, {"train_s": train_s, "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill MuJoCo HalfCheetah-v5 6-DOF world + sprint/fast skills")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--output", default="artifacts/half_cheetah/distilled_world.json")
    parser.add_argument("--sprint-output", default="artifacts/half_cheetah/sprint_skill.json")
    parser.add_argument("--fast-skill-output", default="artifacts/half_cheetah/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    sprint, sp_stats = distill_cheetah_sprint_skill(rounds=args.rounds, seed=args.seed)
    sprint.save(args.sprint_output)
    print(
        f"Distilled 6-DOF Sprint Skill ({sp_stats['train_s']:.1f}s, {sp_stats['transitions']} trans) -> "
        f"{args.sprint_output} | eval_score={sp_stats['best_eval_score']:.1f} | {sp_stats['ms_per_step']:.4f} ms/step"
    )

    t0 = time.perf_counter()
    model = distill_cheetah_world(episodes=args.episodes, seed=args.seed, sprint_skill=sprint)
    model.save(args.output)
    dt = time.perf_counter() - t0

    # Benchmark compiled Block HalfCheetah speed.
    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    n_bench = 30_000
    u_z = np.zeros(ACT_DIM, dtype=np.float32)
    for _ in range(n_bench):
        if model.step(st, u_z)[0]:
            st = model.random_situation(0, "level")
    fps = n_bench / max(time.perf_counter() - t1, 1e-9)
    print(f"Distilled Block HalfCheetah ({dt:.2f}s) -> {args.output} | {fps:,.0f} fps ({fps / 20.0:,.0f}x real-time)")

    fast, f_stats = distill_cheetah_fast_skill(model, sprint, seed=args.seed)
    fast.save(args.fast_skill_output)
    print(
        f"Distilled 6-DOF Fast Skill ({f_stats['train_s']:.2f}s) -> {args.fast_skill_output} "
        f"| MAE={f_stats['mae']:.4f} | {f_stats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
