"""Stage 1 Hybrid 3D World Distiller + SAC-MBPO 17-DOF Stride Skill + Unified
17-DOF Compiled Fast Skill for real 3D MuJoCo ``Humanoid-v5``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.skill_distill import distill_mbpo_skill
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import KINDS, Choice, Controller, humanoid_skill_features
from .distilled_world import ACT_DIM, OBS_DIM, DistilledHumanoidModel, _phi


class _Humanoid45Wrapper:
    """Thin wrapper slicing standard ``Humanoid-v5`` observations to the 45-D 3D
    kinematic state (z, quat[4], joints[17], body_vel[6], joint_vels[17])."""

    def __init__(self):
        import gymnasium as gym

        self.env = gym.make("Humanoid-v5")

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return np.asarray(obs[:OBS_DIM], dtype=np.float32), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return np.asarray(obs[:OBS_DIM], dtype=np.float32), r, term, trunc, info

    def close(self):
        self.env.close()


def distill_humanoid_stride_skill(
    rounds: int = 80, seed: int = 42
) -> Tuple[CompiledSkillPolicy, dict]:
    def humanoid_done(obs):
        return ((obs[:, 0] < 1.00) | (obs[:, 0] > 2.00)).float().unsqueeze(-1)

    return distill_mbpo_skill(
        _Humanoid45Wrapper,
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        act_scale=0.4,
        done_fn=humanoid_done,
        init_steps=4000,
        rounds=rounds,
        steps_per_round=1000,
        episode_len=1000,
        world_hidden=256,
        n_models=7,
        n_elites=5,
        actor_hidden=128,
        critic_hidden=384,
        max_horizon=3,
        sac_updates=1200,
        real_ratio=0.35,
        seed=seed,
    )


def distill_humanoid_world(
    episodes: int = 80,
    steps_per_ep: int = 80,
    seed: int = 42,
    stride_skill: CompiledSkillPolicy | None = None,
) -> DistilledHumanoidModel:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Humanoid-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    phi_rows, dy_rows, modes, nom_list = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        obs = np.asarray(obs[:OBS_DIM], dtype=np.float64)
        nom_list.append(obs.copy())
        use_skill = stride_skill is not None and (ep % 2 == 0)
        for _ in range(steps_per_ep):
            if use_skill:
                u = np.clip(
                    stride_skill.act(obs.astype(np.float32)) + rng.normal(0.0, 0.08, ACT_DIM),
                    -u_max,
                    u_max,
                ).astype(np.float32)
            else:
                u = rng.uniform(-u_max * 0.8, u_max * 0.8, size=(ACT_DIM,)).astype(np.float32)
            nobs_full, _, term, trunc, _ = env.step(u)
            nobs = np.asarray(nobs_full[:OBS_DIM], dtype=np.float64)
            if term:
                break
            mode = 1 if (1.15 <= float(obs[0]) <= 1.65 and abs(float(obs[1])) >= 0.80) else 0
            phi_rows.append(_phi(obs, u))
            dy_rows.append(nobs - obs)
            modes.append(mode)
            obs = nobs
            if trunc:
                break
    env.close()

    hybrid = distill_hybrid_ode(
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(dy_rows, dtype=np.float64),
        np.asarray(modes, dtype=np.int64),
        reg=2e-2,
        threshold=1e-4,
    )
    return DistilledHumanoidModel(
        hybrid=hybrid,
        dt=dt,
        u_max=u_max,
        nominal_obs=np.mean(np.asarray(nom_list), axis=0).tolist(),
    )


def distill_humanoid_fast_skill(
    model: DistilledHumanoidModel,
    stride_skill: CompiledSkillPolicy,
    n_samples: int = 36000,
    hidden: int = 128,
    steps: int = 3500,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Compile all 4 17-DOF Humanoid gaits + 17-channel RLS scales into one
    unified pure-NumPy ``CompiledSkillPolicy`` (<0.04 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False, stride_skill=stride_skill)

    n_traj = int(n_samples * 0.70)
    ep = 0
    while len(X_rows) < n_traj:
        st = model.random_situation(ep, "recover" if (ep % 4 == 0) else "level")
        ep += 1
        scales = tuple(float(rng.uniform(0.72, 1.35)) for _ in range(ACT_DIM))
        for _ in range(140):
            if len(X_rows) >= n_traj:
                break
            kind = "stride" if (rng.random() < 0.55) else KINDS[int(rng.integers(0, len(KINDS)))]
            st.b_scales = scales
            ctrl.start(Choice(kind=kind, hold=14), st)
            for _ in range(14):
                if len(X_rows) >= n_traj:
                    break
                st.b_scales = scales
                u = ctrl.press(st)
                X_rows.append(humanoid_skill_features(st, kind))
                Y_rows.append(u)
                died, _ = model.step(st, u)
                if died or ctrl.event is not None:
                    break
            if model.fallen(st.obs):
                break

    for i in range(n_samples - len(X_rows)):
        kind = KINDS[i % len(KINDS)]
        st = model.random_situation(100_000 + i, "recover" if (i % 2 == 0) else "level")
        st.b_scales = tuple(float(rng.uniform(0.70, 1.38)) for _ in range(ACT_DIM))
        ctrl.start(Choice(kind=kind, hold=14), st)
        u = ctrl.press(st)
        X_rows.append(humanoid_skill_features(st, kind))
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
    for _ in range(20_000):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / 20_000
    return policy, {"train_s": train_s, "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Distill 17-DOF 3D MuJoCo Humanoid-v5 SAC-MBPO skill, hybrid world & fast skill"
    )
    parser.add_argument("--rounds", type=int, default=45)
    parser.add_argument("--skip-mbpo", action="store_true")
    parser.add_argument("--output", default="artifacts/humanoid/distilled_world.json")
    parser.add_argument("--stride-output", default="artifacts/humanoid/stride_skill.json")
    parser.add_argument("--fast-skill-output", default="artifacts/humanoid/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.skip_mbpo and Path(args.stride_output).exists():
        stride_skill = CompiledSkillPolicy.load(args.stride_output)
        print(f"Loaded existing stride skill <- {args.stride_output}")
    else:
        stride_skill, mstats = distill_humanoid_stride_skill(rounds=args.rounds, seed=args.seed)
        stride_skill.save(args.stride_output)
        print(
            f"Distilled 17-DOF 3D Humanoid SAC-MBPO Skill ({mstats['train_s']:.1f}s) -> {args.stride_output} | "
            f"best_eval={mstats['best_eval_score']:.1f} | {mstats['ms_per_step']:.4f} ms/step"
        )

    t0 = time.perf_counter()
    model = distill_humanoid_world(
        episodes=80, steps_per_ep=80, seed=args.seed, stride_skill=stride_skill
    )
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
    print(
        f"Distilled 17-DOF Block Humanoid ({dt:.2f}s) -> {args.output} | modes={sorted(model.hybrid._W)} | {fps:,.0f} fps ({fps / 66.7:,.0f}x)"
    )

    fast_skill, sstats = distill_humanoid_fast_skill(model, stride_skill, seed=args.seed)
    fast_skill.save(args.fast_skill_output)
    print(
        f"Distilled 17-DOF Humanoid Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | MAE={sstats['mae']:.4f} | {sstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
