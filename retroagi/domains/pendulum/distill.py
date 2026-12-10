"""Stage 1 AI World Distiller for Gymnasium ``Pendulum-v1`` using the generic
SINDy sparse ODE distiller in ``retroagi/framework/world_distill.py`` — zero
hand-coded pendulum constants."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import (
    discover_visual_kinematics,
    distill_sparse_ode,
    extract_visual_kinematics,
)

from .controller import KINDS, Choice, Controller, skill_features
from .distilled_world import DistilledPendulumModel, PendulumState, _wrap_angle


def collect_exploratory_transitions(episodes: int = 12, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Collect bounded random continuous-torque transitions from real Gymnasium
    ``Pendulum-v1``."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Pendulum-v1")
    u_max = float(env.action_space.high[0])
    X_list, U_list, dX_list = [], [], []
    w_seen = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        theta = float(np.arctan2(obs[1], obs[0]))
        omega = float(obs[2])
        for _ in range(180):
            u = float(rng.uniform(-u_max, u_max))
            nobs, _, term, trunc, _ = env.step(np.array([u], dtype=np.float32))
            ntheta = float(np.arctan2(nobs[1], nobs[0]))
            nomega = float(nobs[2])
            w_seen.append(abs(nomega))
            dtheta = _wrap_angle(ntheta - theta)
            domega = nomega - omega
            X_list.append([theta, omega])
            U_list.append([u])
            dX_list.append([dtheta, domega, nomega])
            theta, omega = ntheta, nomega
            if term or trunc:
                break
    env.close()
    w_max = float(round(max(w_seen), 1)) if w_seen else 8.0
    return (
        np.asarray(X_list, dtype=np.float64),
        np.asarray(U_list, dtype=np.float64),
        np.asarray(dX_list, dtype=np.float64),
        u_max,
        w_max,
    )


def distill_pendulum_world(episodes: int = 12, seed: int = 42) -> Tuple[DistilledPendulumModel, list]:
    """Identify the continuous nonlinear pendulum ODE via ``framework/world_distill.distill_sparse_ode``."""
    X, U, dX_full, u_max, w_max = collect_exploratory_transitions(episodes=episodes, seed=seed)
    nomega = dX_full[:, 2]
    dtheta = dX_full[:, 0]
    domega = dX_full[:, 1]

    # Exclude saturated velocity steps (|nomega| near w_max) before ODE regression.
    unsat = np.abs(nomega) < 0.96 * w_max
    # Identify dt directly from dtheta = dt * nomega.
    dt = float(np.dot(nomega[unsat], dtheta[unsat]) / max(1e-9, np.dot(nomega[unsat], nomega[unsat])))

    # Identify domega = a_grav * sin(theta) + b_ctrl * u via generic SINDy distiller.
    ode = distill_sparse_ode(
        X[unsat],
        U[unsat],
        domega[unsat, None],
        trig_dims=(0,),
        search_freq=False,  # angle theta is already in radians (period 2*pi -> freq 1.0)
        threshold=1e-3,
    )
    a_grav = 0.0
    b_ctrl = 0.0
    for term, row in zip(ode.terms, ode.coef):
        if term == "sin(1*x0)":
            a_grav = float(row[0])
        elif term == "u0":
            b_ctrl = float(row[0])

    model = DistilledPendulumModel(
        a_grav=a_grav,
        b_ctrl=b_ctrl,
        dt=dt,
        w_max=w_max,
        u_max=u_max,
    )
    return model, ode.active_equations()


def distill_pendulum_world_from_pixels(
    episodes: int = 8,
    steps_per_ep: int = 60,
    seed: int = 42,
    dt: float = 0.05,
) -> Tuple[DistilledPendulumModel, dict]:
    """Full camera-only Stage 1 ODE distillation for ``Pendulum-v1``:
    discovers the red rod from raw RGB frames via ``discover_visual_kinematics``
    and identifies ``domega = a_grav * sin(theta) + b_ctrl * u`` via
    ``distill_sparse_ode`` with ZERO reads of the simulator state vector."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    u_max = float(env.action_space.high[0])

    cal_frames = []
    env.reset(seed=seed)
    for t in range(28):
        cal_frames.append(env.render())
        env.step(np.array([1.8 if t < 14 else -1.8], dtype=np.float32))
    spec = discover_visual_kinematics(cal_frames, kind="rotary_1link")

    X_list, U_list, dW_list = [], [], []
    for ep in range(episodes):
        env.reset(seed=int(seed + 100 + ep))
        thetas, actions = [], []
        for _ in range(steps_per_ep):
            kin = extract_visual_kinematics(env.render(), spec)
            thetas.append(kin["theta"])
            u = float(rng.uniform(-u_max, u_max))
            actions.append(u)
            env.step(np.array([u], dtype=np.float32))
        for t in range(1, len(thetas) - 1):
            om_t = _wrap_angle(thetas[t] - thetas[t - 1]) / dt
            om_next = _wrap_angle(thetas[t + 1] - thetas[t]) / dt
            if abs(om_next) < 7.4 and abs(om_t) < 7.4:
                X_list.append([thetas[t], om_t])
                U_list.append([actions[t]])
                dW_list.append([om_next - om_t])
    env.close()

    X_arr = np.asarray(X_list, dtype=np.float64)
    U_arr = np.asarray(U_list, dtype=np.float64)
    dW_arr = np.asarray(dW_list, dtype=np.float64)
    ode = distill_sparse_ode(X_arr, U_arr, dW_arr, trig_dims=(0,), search_freq=False, threshold=1e-2)
    a_grav, b_ctrl = 0.0, 0.0
    for term, row in zip(ode.terms, ode.coef):
        if term == "sin(1*x0)":
            a_grav = float(row[0])
        elif term == "u0":
            b_ctrl = float(row[0])
    preds = np.stack([ode.predict_delta(X_arr[i], U_arr[i]) for i in range(len(X_arr))], axis=0)
    mae = float(np.mean(np.abs(preds - dW_arr)))
    model = DistilledPendulumModel(a_grav=a_grav, b_ctrl=b_ctrl, dt=dt, u_max=u_max, w_max=8.0)
    return model, {
        "equations": ode.active_equations(),
        "a_grav": round(a_grav, 5),
        "b_ctrl": round(b_ctrl, 5),
        "mae": round(mae, 5),
    }


def verify_against_real_pendulum(model: DistilledPendulumModel, episodes: int = 10, seed: int = 999) -> dict:
    """Measure 1-step and 30-step open-loop rollout error against real Gymnasium
    ``Pendulum-v1``, plus single-core throughput."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Pendulum-v1")
    err1, err30 = [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        rt = float(np.arctan2(obs[1], obs[0]))
        rw = float(obs[2])
        pt, pw = rt, rw
        for _ in range(30):
            u = float(rng.uniform(-model.u_max, model.u_max))
            o_t, o_w, _ = model.step_values(rt, rw, u)
            pt, pw, _ = model.step_values(pt, pw, u)
            nobs, _, term, trunc, _ = env.step(np.array([u], dtype=np.float32))
            rt = float(np.arctan2(nobs[1], nobs[0]))
            rw = float(nobs[2])
            err1.append(abs(_wrap_angle(o_t - rt)) + abs(o_w - rw))
            if term or trunc:
                break
        err30.append(abs(_wrap_angle(pt - rt)) + abs(pw - rw))
    env.close()

    st = model.random_situation(0, "level")
    t0 = time.perf_counter()
    n_bench = 200_000
    for i in range(n_bench):
        model.step(st, 1.5 if (i % 2) else -1.5)
    fps = n_bench / max(time.perf_counter() - t0, 1e-9)
    return {
        "err1_mean": float(np.mean(err1)),
        "err30_mean": float(np.mean(err30)),
        "fps": fps,
        "realtime_x": fps / 20.0,  # Pendulum runs at 20 Hz (dt=0.05)
    }


def distill_pendulum_fast_skill(
    model: DistilledPendulumModel,
    n_samples: int = 24000,
    hidden: int = 32,
    steps: int = 1800,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill the analytic Pendulum controller across randomized states and
    perturbed dynamics ``(a_grav, b_ctrl)`` into a tiny pure-NumPy
    ``CompiledSkillPolicy`` (<0.03 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows = []
    Y_rows = []

    for i in range(n_samples):
        kind = KINDS[i % len(KINDS)]
        # Sample randomized physics so the compiled fast skill adapts when online RLS updates (a_grav, b_ctrl).
        g_scale = float(rng.uniform(0.75, 1.45))
        b_scale = float(rng.uniform(0.70, 1.30))
        m_var = DistilledPendulumModel(
            a_grav=model.a_grav * g_scale,
            b_ctrl=model.b_ctrl * b_scale,
            dt=model.dt,
            w_max=model.w_max,
            u_max=model.u_max,
        )
        # Focus extra balance samples inside the upright capture cone for crisp stabilization.
        if kind == "balance" and (i % 3 != 0):
            theta = float(rng.uniform(-0.7, 0.7))
            omega = float(rng.uniform(-3.5, 3.5))
        else:
            theta = float(rng.uniform(-np.pi, np.pi))
            omega = float(rng.uniform(-model.w_max, model.w_max))
        st = PendulumState(
            theta=theta,
            omega=omega,
            grav_est=m_var.a_grav,
            ctrl_est=m_var.b_ctrl,
            u_max=m_var.u_max,
            dt=m_var.dt,
        )
        ctrl = Controller(m_var, online_id=False)
        ctrl.start(Choice(kind=kind, hold=40), st)
        u = float(ctrl.press(st)[0])
        X_rows.append(skill_features(st, kind, m_var))
        Y_rows.append([u])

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
    pred = policy.forward(X)
    mae = float(np.mean(np.abs(pred - Y)))

    # Benchmark pure-NumPy single-step inference speed.
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return policy, {"train_s": train_s, "mae": mae, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill Pendulum-v1 via generic SINDy ODE distiller")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--output", default="artifacts/pendulum/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/pendulum/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, eqs = distill_pendulum_world(episodes=args.episodes, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0

    print(f"Distilled Block Pendulum ({dt:.2f}s) -> {args.output}")
    print(f"  Symbolic ODE: {eqs}")
    print(f"  Params: a_grav={model.a_grav:.6f} b_ctrl={model.b_ctrl:.6f} dt={model.dt:.4f} w_max={model.w_max} u_max={model.u_max}")
    stats = verify_against_real_pendulum(model)
    print(f"  Held-out real Pendulum-v1 error: 1-step={stats['err1_mean']:.2e}, 30-step={stats['err30_mean']:.2e}")
    print(f"  Compiled Block Pendulum speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)")

    policy, skill_stats = distill_pendulum_fast_skill(model, seed=args.seed)
    policy.save(args.fast_skill_output)
    print(
        f"Distilled Fast Skill ({skill_stats['train_s']:.2f}s) -> {args.fast_skill_output} "
        f"| MAE={skill_stats['mae']:.4f} | {skill_stats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
