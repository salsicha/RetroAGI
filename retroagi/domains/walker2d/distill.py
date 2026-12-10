"""Stage 1 Hybrid World Distiller + SAC-MBPO 6-DOF Stride Skill + Unified
6-DOF Compiled Fast Skill for real MuJoCo ``Walker2d-v5``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.skill_distill import distill_mbpo_skill
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import KINDS, Choice, Controller, walker_skill_features
from .distilled_world import ACT_DIM, OBS_DIM, DistilledWalkerModel, _phi


def distill_walker_stride_skill(rounds: int = 45, seed: int = 42) -> Tuple[CompiledSkillPolicy, dict]:
    import gymnasium as gym

    def walker_done(obs):
        return ((obs[:, 0] < 0.80) | (obs[:, 0] > 2.0) | (obs[:, 1].abs() > 1.0)).float().unsqueeze(-1)

    return distill_mbpo_skill(
        lambda: gym.make("Walker2d-v5"),
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        act_scale=1.0,
        done_fn=walker_done,
        init_steps=4000,
        rounds=rounds,
        steps_per_round=1000,
        episode_len=300,
        world_hidden=200,
        n_models=7,
        n_elites=5,
        actor_hidden=64,
        critic_hidden=256,
        max_horizon=8,
        sac_updates=700,
        seed=seed,
    )


def distill_walker_world(
    episodes: int = 80,
    steps_per_ep: int = 80,
    seed: int = 42,
    stride_skill: CompiledSkillPolicy | None = None,
) -> DistilledWalkerModel:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Walker2d-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    phi_rows, dy_rows, modes = [], [], []
    contact_zs, flight_zs, term_zs, term_pitches, nom_list = [], [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        nom_list.append(obs.copy())
        use_skill = stride_skill is not None and (ep % 2 == 0)
        for _ in range(steps_per_ep):
            ncon = int(env.unwrapped.data.ncon)
            if ncon > 0:
                contact_zs.append(float(obs[0]))
            else:
                flight_zs.append(float(obs[0]))
            if use_skill:
                u = np.clip(stride_skill.act(obs) + rng.normal(0.0, 0.18, ACT_DIM), -1.0, 1.0).astype(np.float32)
            else:
                u = rng.uniform(-0.85, 0.85, size=(ACT_DIM,)).astype(np.float32)
            nobs, _, term, trunc, _ = env.step(u)
            if term:
                term_zs.append(float(nobs[0]))
                term_pitches.append(abs(float(nobs[1])))
                break
            phi_rows.append(_phi(obs, u))
            dy_rows.append(nobs - obs)
            modes.append(1 if ncon > 0 else 0)
            obs = nobs
            if trunc:
                break
    env.close()

    c_max = float(np.percentile(contact_zs, 95)) if contact_zs else 1.24
    f_min = float(np.percentile(flight_zs, 10)) if flight_zs else 1.26
    contact_z = 0.5 * (c_max + f_min) if c_max < f_min else c_max + 0.005
    low_z = [z for z in term_zs if z < 0.90]
    hi_p = [p for p in term_pitches if p > 0.85]
    z_min = float(np.max(low_z)) if low_z else 0.80
    pitch_max = float(np.min(hi_p)) if hi_p else 1.00

    hybrid = distill_hybrid_ode(
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(dy_rows, dtype=np.float64),
        np.asarray(modes, dtype=np.int64),
        reg=1e-2,
        threshold=1e-4,
    )
    return DistilledWalkerModel(
        hybrid=hybrid,
        contact_z=contact_z,
        z_min=z_min,
        pitch_max=pitch_max,
        dt=dt,
        u_max=u_max,
        nominal_obs=np.mean(np.asarray(nom_list), axis=0).tolist(),
    )


def distill_walker_fast_skill(
    model: DistilledWalkerModel,
    stride_skill: CompiledSkillPolicy,
    n_samples: int = 36000,
    hidden: int = 96,
    steps: int = 3500,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Compile all 4 Walker2d 6-DOF gaits + 6-channel RLS scales into one
    unified pure-NumPy ``CompiledSkillPolicy`` (<0.025 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False, stride_skill=stride_skill)

    n_traj = int(n_samples * 0.70)
    ep = 0
    while len(X_rows) < n_traj:
        st = model.random_situation(ep, "recover" if (ep % 4 == 0) else "level")
        ep += 1
        scales = tuple(float(rng.uniform(0.70, 1.38)) for _ in range(ACT_DIM))
        for _ in range(180):
            if len(X_rows) >= n_traj:
                break
            kind = "stride" if (rng.random() < 0.55) else KINDS[int(rng.integers(0, len(KINDS)))]
            st.b_scales = scales
            ctrl.start(Choice(kind=kind, hold=16), st)
            for _ in range(16):
                if len(X_rows) >= n_traj:
                    break
                st.b_scales = scales
                u = ctrl.press(st)
                X_rows.append(walker_skill_features(st, kind))
                Y_rows.append(u)
                died, _ = model.step(st, u)
                if died or ctrl.event is not None:
                    break
            if model.fallen(st.obs):
                break

    for i in range(n_samples - len(X_rows)):
        kind = KINDS[i % len(KINDS)]
        st = model.random_situation(100_000 + i, "recover" if (i % 2 == 0) else "level")
        st.b_scales = tuple(float(rng.uniform(0.68, 1.40)) for _ in range(ACT_DIM))
        ctrl.start(Choice(kind=kind, hold=16), st)
        u = ctrl.press(st)
        X_rows.append(walker_skill_features(st, kind))
        Y_rows.append(u)

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.float32)
    t0 = time.perf_counter()
    policy = distill_fast_skill(
        X,
        Y,
        mode="continuous",
        hidden=hidden,
        steps=steps,
        batch_size=256,
        lr=4e-3,
        out_scale=model.u_max,
        seed=seed,
    )
    train_s = time.perf_counter() - t0
    mae = float(np.mean(np.abs(policy.forward(X) - Y)))
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return policy, {"train_s": train_s, "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Distill MuJoCo Walker2d-v5 SAC-MBPO stride skill, hybrid world & fast skill")
    parser.add_argument("--rounds", type=int, default=45)
    parser.add_argument("--skip-mbpo", action="store_true")
    parser.add_argument("--output", default="artifacts/walker2d/distilled_world.json")
    parser.add_argument("--stride-output", default="artifacts/walker2d/stride_skill.json")
    parser.add_argument("--fast-skill-output", default="artifacts/walker2d/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.skip_mbpo and Path(args.stride_output).exists():
        stride_skill = CompiledSkillPolicy.load(args.stride_output)
        print(f"Loaded existing stride skill <- {args.stride_output}")
    else:
        stride_skill, mstats = distill_walker_stride_skill(rounds=args.rounds, seed=args.seed)
        stride_skill.save(args.stride_output)
        print(
            f"Distilled 6-DOF Walker2d SAC-MBPO Stride Skill ({mstats['train_s']:.1f}s) -> {args.stride_output} | "
            f"best_eval={mstats['best_eval_score']:.1f} | {mstats['ms_per_step']:.4f} ms/step"
        )

    t0 = time.perf_counter()
    model = distill_walker_world(episodes=80, steps_per_ep=80, seed=args.seed, stride_skill=stride_skill)
    model.save(args.output)
    dt = time.perf_counter() - t0
    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    u0 = np.zeros(ACT_DIM, dtype=np.float32)
    for i in range(40_000):
        died, _ = model.step(st, u0)
        if died:
            st = model.random_situation(i + 1, "level")
    fps = 40_000 / max(time.perf_counter() - t1, 1e-9)
    print(f"Distilled Block Walker2d ({dt:.2f}s) -> {args.output} | modes={sorted(model.hybrid._W)} contact_z={model.contact_z:.3f} | {fps:,.0f} fps ({fps / 125.0:,.0f}x)")

    fast_skill, sstats = distill_walker_fast_skill(model, stride_skill, seed=args.seed)
    fast_skill.save(args.fast_skill_output)
    print(f"Distilled 6-DOF Walker2d Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | MAE={sstats['mae']:.4f} | {sstats['ms_per_step']:.4f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
