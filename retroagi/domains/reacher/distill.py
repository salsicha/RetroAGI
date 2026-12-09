"""Stage 1 AI World Distiller + Compiled Fast-Skill Distiller for real MuJoCo
``Reacher-v5`` (2-DOF articulated robot arm, 2D continuous joint torques).

Discovers link lengths ``(l1, l2)`` and coupled 2-DOF manipulator dynamics
purely from bounded random-torque interaction (~20 episodes, <0.2s), compiles
``DistilledReacherModel`` into pure NumPy (>300k fps), and distills a tiny
pure-NumPy 2-DOF ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""

import math
import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill

from .controller import KINDS, Choice, Controller, reacher_skill_features
from .distilled_world import DistilledReacherModel, ReacherState, _basis, _wrap_angle


def collect_exploratory_transitions(episodes: int = 24, seed: int = 42):
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Reacher-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    fk_rows, fk_tgts = [], []
    phi_rows, ddq_rows = [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        for _ in range(50):
            c1, c2, s1, s2 = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
            q1 = math.atan2(s1, c1)
            q2 = math.atan2(s2, c2)
            dq1, dq2 = float(obs[6]), float(obs[7])
            tx, ty = float(obs[4]), float(obs[5])
            tip_x = float(obs[8]) + tx
            tip_y = float(obs[9]) + ty

            fk_rows.append([math.cos(q1), math.cos(q1 + q2)])
            fk_tgts.append(tip_x)
            fk_rows.append([math.sin(q1), math.sin(q1 + q2)])
            fk_tgts.append(tip_y)

            u = rng.uniform(-u_max, u_max, size=(2,)).astype(np.float32)
            nobs, _, term, trunc, _ = env.step(u)
            ndq1, ndq2 = float(nobs[6]), float(nobs[7])
            phi_rows.append(_basis(q2, dq1, dq2, float(u[0]), float(u[1])))
            ddq_rows.append([ndq1 - dq1, ndq2 - dq2])
            obs = nobs
            if term or trunc:
                break
    env.close()
    return (
        np.asarray(fk_rows, dtype=np.float64),
        np.asarray(fk_tgts, dtype=np.float64),
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(ddq_rows, dtype=np.float64),
        dt,
        u_max,
    )


def distill_reacher_world(episodes: int = 24, seed: int = 42) -> DistilledReacherModel:
    """Identify link lengths ``(l1, l2)`` and coupled 2-DOF manipulator
    dynamics via sparse/ridge regression on bounded real MuJoCo interaction."""
    A_fk, y_fk, Phi, dQ, dt, u_max = collect_exploratory_transitions(episodes=episodes, seed=seed)
    lengths, *_ = np.linalg.lstsq(A_fk, y_fk, rcond=None)
    l1, l2 = float(lengths[0]), float(lengths[1])

    # Ridge-stabilized STLSQ over the 10-term manipulator basis (drops spurious noise terms).
    lam = 1e-4 * np.eye(Phi.shape[1])
    W = np.linalg.solve(Phi.T @ Phi + lam, Phi.T @ dQ)
    for _ in range(4):
        small = np.abs(W) < 1e-3
        W[small] = 0.0
        for col in range(2):
            active = ~small[:, col]
            if active.any():
                Pa = Phi[:, active]
                W[active, col] = np.linalg.solve(Pa.T @ Pa + 1e-4 * np.eye(Pa.shape[1]), Pa.T @ dQ[:, col])

    return DistilledReacherModel(
        l1=l1,
        l2=l2,
        dt=dt,
        u_max=u_max,
        coef=W.tolist(),
        b1_nom=max(0.5, float(W[2, 0])),
        b2_nom=max(0.5, float(W[3, 1])),
        d1_nom=max(0.05, float(-W[0, 0])),
        d2_nom=max(0.05, float(-W[1, 1])),
    )


def verify_against_real_reacher(model: DistilledReacherModel, episodes: int = 12, seed: int = 999) -> dict:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Reacher-v5")
    err1_tip, err10_tip = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        rq1 = math.atan2(float(obs[2]), float(obs[0]))
        rq2 = math.atan2(float(obs[3]), float(obs[1]))
        rdq1, rdq2 = float(obs[6]), float(obs[7])
        pq1, pq2, pdq1, pdq2 = rq1, rq2, rdq1, rdq2
        for _ in range(10):
            u = rng.uniform(-0.6, 0.6, size=(2,)).astype(np.float32)
            o1, o2, _, _ = model.step_values(rq1, rq2, rdq1, rdq2, float(u[0]), float(u[1]))
            pq1, pq2, pdq1, pdq2 = model.step_values(pq1, pq2, pdq1, pdq2, float(u[0]), float(u[1]))
            nobs, _, term, trunc, _ = env.step(u)
            rq1 = math.atan2(float(nobs[2]), float(nobs[0]))
            rq2 = math.atan2(float(nobs[3]), float(nobs[1]))
            rdq1, rdq2 = float(nobs[6]), float(nobs[7])
            rt = model.fk(rq1, rq2)
            ot = model.fk(o1, o2)
            err1_tip.append(math.hypot(ot[0] - rt[0], ot[1] - rt[1]))
            if term or trunc:
                break
        pt = model.fk(pq1, pq2)
        rt = model.fk(rq1, rq2)
        err10_tip.append(math.hypot(pt[0] - rt[0], pt[1] - rt[1]))
    env.close()

    st = model.random_situation(0, "level")
    t0 = time.perf_counter()
    n_bench = 50_000
    u_test = np.array([0.5, -0.5], dtype=np.float32)
    for _ in range(n_bench):
        model.step(st, u_test)
    fps = n_bench / max(time.perf_counter() - t0, 1e-9)
    return {
        "err1_tip_m": float(np.mean(err1_tip)),
        "err10_tip_m": float(np.mean(err10_tip)),
        "fps": fps,
        "realtime_x": fps / 50.0,  # Reacher-v5 runs at 50 Hz (dt=0.02)
    }


def distill_reacher_fast_skill(
    model: DistilledReacherModel,
    n_samples: int = 24000,
    hidden: int = 32,
    steps: int = 1800,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Reacher's 2-DOF IK+PD controller across randomized states AND
    perturbed link masses/damping scales into a tiny compiled pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False)

    for i in range(n_samples):
        kind = KINDS[i % len(KINDS)]
        st = model.random_situation(i, "hold" if (kind == "fine_hold" and i % 3 != 0) else "level")
        st.b1_scale = float(rng.uniform(0.55, 1.45))
        st.b2_scale = float(rng.uniform(0.55, 1.45))
        st.d1_scale = float(rng.uniform(0.65, 1.55))
        st.d2_scale = float(rng.uniform(0.65, 1.55))
        ctrl.start(Choice(kind=kind, hold=20), st)
        u = ctrl.press(st)
        X_rows.append(reacher_skill_features(st, kind, model))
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
        lr=5e-3,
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

    parser = argparse.ArgumentParser(description="Distill MuJoCo Reacher-v5 into a fast block arm + pure-NumPy fast skill")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--output", default="artifacts/reacher/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/reacher/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model = distill_reacher_world(episodes=args.episodes, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0
    print(f"Distilled Block Reacher ({dt:.2f}s) -> {args.output}")
    print(f"  Lengths: l1={model.l1:.5f} l2={model.l2:.5f} dt={model.dt:.4f} | gains b=({model.b1_nom:.2f}, {model.b2_nom:.2f}) d=({model.d1_nom:.2f}, {model.d2_nom:.2f})")
    stats = verify_against_real_reacher(model)
    print(f"  Held-out real MuJoCo Reacher-v5 tip error: 1-step={stats['err1_tip_m']:.4f} m, 10-step={stats['err10_tip_m']:.4f} m")
    print(f"  Compiled Block Reacher speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)")

    policy, sstats = distill_reacher_fast_skill(model, seed=args.seed)
    policy.save(args.fast_skill_output)
    print(f"Distilled 2-DOF Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | MAE={sstats['mae']:.4f} | {sstats['ms_per_step']:.4f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
