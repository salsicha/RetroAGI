"""Stage 1 Hybrid World Distiller + Compiled 3-DOF Fast-Skill Distiller for
real MuJoCo ``Hopper-v5``.

Uses ``framework/world_distill.distill_hybrid_ode`` to discover separate
flight-mode and ground-stance-mode 3-DOF dynamics matrices, contact height
threshold, and fall termination thresholds purely from bounded exploratory
interaction, derives the stance LQR feedback gain ``K`` from the distilled
``(A_stance, B_stance)``, and compiles a pure-NumPy 3-DOF ``CompiledSkillPolicy``
(<0.015 ms/step, zero PyTorch)."""

import time
from typing import Tuple

import numpy as np
from scipy.linalg import solve_discrete_are

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import KINDS, Choice, Controller, hopper_skill_features
from .distilled_world import ACT_DIM, OBS_DIM, DistilledHopperModel, HopperState, _phi


def collect_exploratory_transitions(
    episodes: int = 90,
    seed: int = 42,
    leap_skill: CompiledSkillPolicy | None = None,
):
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Hopper-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    phi_rows, dy_rows, modes = [], [], []
    contact_zs, flight_zs = [], []
    term_zs, term_pitches = [], []
    nom_obs_list = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        nom_obs_list.append(obs.copy())
        use_leap = leap_skill is not None and (ep % 2 == 0)
        for _ in range(90 if use_leap else 40):
            ncon = int(env.unwrapped.data.ncon)
            if ncon > 0:
                contact_zs.append(float(obs[0]))
            else:
                flight_zs.append(float(obs[0]))
            if use_leap:
                u = np.clip(leap_skill.act(obs) + rng.normal(0.0, 0.18, ACT_DIM), -u_max, u_max).astype(np.float32)
            else:
                u = rng.uniform(-0.9, 0.9, size=(ACT_DIM,)).astype(np.float32)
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

    # Discover contact threshold directly from observed stance vs flight height distributions.
    c_max = float(np.percentile(contact_zs, 95)) if contact_zs else 1.21
    f_min = float(np.percentile(flight_zs, 10)) if flight_zs else 1.22
    contact_z = 0.5 * (c_max + f_min) if c_max < f_min else c_max + 0.005
    # Discover fall thresholds from observed terminal frames.
    low_z = [z for z in term_zs if z < 0.85]
    hi_p = [p for p in term_pitches if p > 0.15]
    z_min = float(np.max(low_z)) if low_z else 0.70
    pitch_max = float(np.min(hi_p)) if hi_p else 0.20
    nom_obs = np.mean(np.asarray(nom_obs_list), axis=0).tolist()

    return (
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(dy_rows, dtype=np.float64),
        np.asarray(modes, dtype=np.int64),
        contact_z,
        z_min,
        pitch_max,
        dt,
        u_max,
        nom_obs,
    )


def distill_hopper_world(
    episodes: int = 90,
    seed: int = 42,
    leap_skill: CompiledSkillPolicy | None = None,
) -> DistilledHopperModel:
    Phi, dY, modes, contact_z, z_min, pitch_max, dt, u_max, nom_obs = collect_exploratory_transitions(
        episodes=episodes, seed=seed, leap_skill=leap_skill
    )
    hybrid = distill_hybrid_ode(Phi, dY, modes, reg=1e-3, threshold=1e-4)

    # Derive the 3x11 stance LQR gain directly from the distilled stance (A, B) matrices!
    W_st = hybrid._W[1].T  # [11, 15] for delta_obs = W_st @ [obs, u, 1]
    A = np.eye(OBS_DIM) + W_st[:, :OBS_DIM]
    B = W_st[:, OBS_DIM : OBS_DIM + ACT_DIM]
    Q = np.diag([25.0, 90.0, 4.0, 4.0, 4.0, 8.0, 2.0, 6.0, 1.0, 1.0, 1.0])
    R = np.eye(ACT_DIM) * 0.4
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)

    return DistilledHopperModel(
        hybrid=hybrid,
        lqr_K=K.tolist(),
        contact_z=contact_z,
        z_min=z_min,
        pitch_max=pitch_max,
        dt=dt,
        u_max=u_max,
        nominal_obs=nom_obs,
    )


def verify_against_real_hopper(model: DistilledHopperModel, episodes: int = 12, seed: int = 999) -> dict:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Hopper-v5")
    err1, err10 = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        p_obs = obs.copy()
        for _ in range(10):
            u = rng.uniform(-0.5, 0.5, size=(ACT_DIM,)).astype(np.float32)
            one = model.step_obs(obs, u)
            p_obs = model.step_obs(p_obs, u)
            nobs, _, term, trunc, _ = env.step(u)
            err1.append(float(np.mean(np.abs(one[:5] - nobs[:5]))))
            obs = nobs
            if term or trunc:
                break
        err10.append(float(np.mean(np.abs(p_obs[:5] - obs[:5]))))
    env.close()

    st = model.random_situation(0, "level")
    t0 = time.perf_counter()
    n_bench = 50_000
    u_t = np.zeros(ACT_DIM, dtype=np.float32)
    for _ in range(n_bench):
        died, _ = model.step(st, u_t)
        if died:
            st = model.random_situation(0, "level")
    fps = n_bench / max(time.perf_counter() - t0, 1e-9)
    return {
        "err1_pos": float(np.mean(err1)),
        "err10_pos": float(np.mean(err10)),
        "fps": fps,
        "realtime_x": fps / 125.0,  # Hopper-v5 runs at 125 Hz (dt=0.008)
    }


def distill_hopper_fast_skill(
    model: DistilledHopperModel,
    n_samples: int = 36000,
    hidden: int = 64,
    steps: int = 3500,
    seed: int = 7,
    leap_skill: CompiledSkillPolicy | None = None,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Hopper's 3-DOF distilled-LQR + SAC-MBPO leap controller across
    on-policy trajectories and randomized poses/RLS gain scales into a tiny
    pure-NumPy ``CompiledSkillPolicy`` (<0.02 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False, leap_skill=leap_skill)

    # 1. On-policy trajectory rollouts in DistilledHopperWorld (exact operating manifold!).
    n_traj = n_samples // 2
    ep = 0
    while len(X_rows) < n_traj:
        st = model.random_situation(ep, "recover" if (ep % 3 == 0) else "level")
        ep += 1
        scales = (
            float(rng.uniform(0.68, 1.42)),
            float(rng.uniform(0.68, 1.42)),
            float(rng.uniform(0.68, 1.42)),
        )
        for _ in range(180):
            if len(X_rows) >= n_traj:
                break
            kind = KINDS[int(rng.integers(0, len(KINDS)))]
            st.b_scales = scales
            ctrl.start(Choice(kind=kind, hold=16), st)
            for _ in range(16):
                if len(X_rows) >= n_traj:
                    break
                st.b_scales = scales
                u = ctrl.press(st)
                X_rows.append(hopper_skill_features(st, kind))
                Y_rows.append(u)
                died, _ = model.step(st, u)
                if died or ctrl.event is not None:
                    break
            if model.fallen(st.obs):
                break

    # 2. Broad randomized recovery/level coverage.
    for i in range(n_samples - len(X_rows)):
        kind = KINDS[i % len(KINDS)]
        st = model.random_situation(100_000 + i, "recover" if (i % 2 == 0) else "level")
        st.b_scales = (
            float(rng.uniform(0.65, 1.45)),
            float(rng.uniform(0.65, 1.45)),
            float(rng.uniform(0.65, 1.45)),
        )
        ctrl.start(Choice(kind=kind, hold=16), st)
        u = ctrl.press(st)
        X_rows.append(hopper_skill_features(st, kind))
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

    parser = argparse.ArgumentParser(description="Distill MuJoCo Hopper-v5 hybrid dynamics + 3-DOF fast skill")
    parser.add_argument("--episodes", type=int, default=90)
    parser.add_argument("--output", default="artifacts/hopper/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/hopper/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from pathlib import Path

    leap_path = Path("artifacts/hopper/leap_skill.json")
    leap_skill = CompiledSkillPolicy.load(leap_path) if leap_path.exists() else None
    t0 = time.perf_counter()
    # Identify upright stance linearization strictly around equilibrium so DARE LQR stays crisp!
    model = distill_hopper_world(episodes=args.episodes, seed=args.seed, leap_skill=None)
    model.save(args.output)
    dt = time.perf_counter() - t0
    print(f"Distilled Block Hopper ({dt:.2f}s) -> {args.output}")
    print(f"  Hybrid modes: {sorted(model.hybrid._W)} | contact_z={model.contact_z:.3f} z_min={model.z_min:.3f} pitch_max={model.pitch_max:.3f}")
    stats = verify_against_real_hopper(model)
    print(f"  Held-out real MuJoCo Hopper-v5 pose error: 1-step={stats['err1_pos']:.4f}, 10-step={stats['err10_pos']:.4f}")
    print(f"  Compiled Block Hopper speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)")

    policy, sstats = distill_hopper_fast_skill(model, seed=args.seed, leap_skill=leap_skill)
    policy.save(args.fast_skill_output)
    print(f"Distilled 3-DOF Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | MAE={sstats['mae']:.4f} | {sstats['ms_per_step']:.4f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
