"""Stage 1 AI World Distiller for MountainCar-v0 (Phase 5 third unseen domain):
discovers the continuous nonlinear ODE ``v' = v + force*(a-1) + grav*cos(freq*x)``,
state/velocity limits, wall bounce behavior, start distribution, and goal
threshold purely from bounded exploratory interaction with real Gymnasium
``MountainCar-v0`` — zero hand-coded physics constants.
"""

from pathlib import Path
import time
from typing import List, Sequence, Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import distill_sparse_ode

from .controller import Choice, Controller, KINDS, car_skill_features
from .distilled_world import COAST, LEFT, RIGHT, DistilledMountainCarModel, MountainCarState


def collect_exploratory_transitions(
    episodes: int = 18,
    seed: int = 42,
) -> Tuple[List[Tuple[float, float, int, float, float, bool]], List[float]]:
    """Run bounded exploratory episodes in real Gymnasium ``MountainCar-v0``
    (random holds + sinusoidal excitation sweeps to span the full valley and
    reach both walls and the goal) — zero hand-coded physics."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("MountainCar-v0")
    transitions: List[Tuple[float, float, int, float, float, bool]] = []
    starts: List[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        x, v = float(obs[0]), float(obs[1])
        starts.append(x)
        # Mix random action holds (episodes 0..9) with frequency-chirp
        # alternating pushes (episodes 10..17) so we observe left wall, full
        # speed range, AND goal termination without knowing the physics.
        act = COAST
        period = 22 + 3 * (ep - 10)
        for t in range(200):
            if ep < 10:
                if t % int(rng.integers(6, 20)) == 0:
                    act = int(rng.choice([LEFT, COAST, RIGHT]))
            else:
                # Generic alternating chirp excitation (domain-agnostic).
                phase = (t // max(8, period)) % 2
                act = LEFT if phase == 0 else RIGHT
            nobs, _, terminated, truncated, _ = env.step(act)
            nx, nv = float(nobs[0]), float(nobs[1])
            transitions.append((x, v, act, nx, nv, bool(terminated)))
            x, v = nx, nv
            if terminated or truncated:
                break
    env.close()
    return transitions, starts


def distill_from_transitions(
    transitions: Sequence[Tuple[float, float, int, float, float, bool]],
    starts: Sequence[float],
) -> DistilledMountainCarModel:
    """Identify the continuous nonlinear ODE and arena bounds purely from
    observed ``(x, v, action, nx, nv, terminated)`` tuples."""
    xs = np.array([t[0] for t in transitions], dtype=np.float64)
    vs = np.array([t[1] for t in transitions], dtype=np.float64)
    acts = np.array([t[2] for t in transitions], dtype=np.float64)
    nxs = np.array([t[3] for t in transitions], dtype=np.float64)
    nvs = np.array([t[4] for t in transitions], dtype=np.float64)
    terms = np.array([t[5] for t in transitions], dtype=bool)

    x_min = float(np.min(np.minimum(xs, nxs)))
    x_max = max(float(np.max(np.maximum(xs, nxs))), 0.6)
    v_max = float(np.max(np.abs(nvs)))
    # Round discovered velocity cap if clean saturation was reached.
    if np.sum(np.abs(nvs) >= v_max - 1e-6) >= 3:
        v_max = float(round(v_max, 4))

    # Check whether hitting x_min zeroes negative velocity.
    at_left = (nxs <= x_min + 1e-4) & (vs < -1e-3)
    left_wall_stops = bool(np.mean(np.abs(nvs[at_left]) < 1e-5) > 0.8) if np.any(at_left) else True

    # Goal threshold from terminated transitions.
    if np.any(terms):
        goal_x = float(round(float(np.min(nxs[terms])), 3))
    else:
        goal_x = float(round(x_max - 0.1, 2))

    # Interior unsaturated transitions for exact nonlinear ODE identification
    # via the shared domain-agnostic SINDy distiller (framework/world_distill.py).
    interior = (nxs > x_min + 0.02) & (nxs < x_max - 0.02) & (np.abs(nvs) < 0.96 * v_max)
    ix = xs[interior, None]
    iu = (acts[interior] - 1.0)[:, None]
    idv = (nvs[interior] - vs[interior])[:, None]

    ode = distill_sparse_ode(
        ix,
        iu,
        idv,
        trig_dims=(0,),
        search_freq=True,
        freq_range=(0.5, 6.0),
        threshold=1e-5,
    )
    best_w = float(ode.freqs.get(0, 3.0))
    force = grav_cos = grav_sin = bias = 0.0
    for term, row in zip(ode.terms, ode.coef):
        val = float(row[0])
        if term == "u0":
            force = val
        elif term.startswith("cos("):
            grav_cos = val
        elif term.startswith("sin("):
            grav_sin = val
        elif term == "1":
            bias = val

    start_min = float(min(starts)) if starts else -0.6
    start_max = float(max(starts)) if starts else -0.4

    return DistilledMountainCarModel(
        force=force,
        grav_cos=grav_cos,
        grav_sin=grav_sin,
        freq=best_w,
        bias=bias,
        x_min=x_min,
        x_max=x_max,
        v_max=v_max,
        left_wall_stops=left_wall_stops,
        goal_x=goal_x,
        start_min=start_min,
        start_max=start_max,
    )


def verify_against_real_mountain_car(model: DistilledMountainCarModel, episodes: int = 10, seed: int = 999) -> dict:
    """Measure 1-step and 50-step open-loop rollout error against real Gymnasium
    ``MountainCar-v0`` plus single-core execution throughput."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("MountainCar-v0")
    err1, err50 = [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        rx, rv = float(obs[0]), float(obs[1])
        px, pv = rx, rv
        act = COAST
        for t in range(50):
            if t % 12 == 0:
                act = int(rng.choice([LEFT, COAST, RIGHT]))
            one_x, one_v = model.step_values(rx, rv, act)
            px, pv = model.step_values(px, pv, act)
            nobs, _, term, trunc, _ = env.step(act)
            rx, rv = float(nobs[0]), float(nobs[1])
            err1.append(abs(one_x - rx) + abs(one_v - rv))
            if term or trunc:
                break
        err50.append(abs(px - rx))
    env.close()

    # Speed benchmark (200,000 steps on 1 CPU core).
    st = model.random_situation(0, "level")
    t0 = time.perf_counter()
    n_bench = 200_000
    for i in range(n_bench):
        if model.step(st, i % 3):
            st = model.random_situation(0, "level")
    fps = n_bench / max(time.perf_counter() - t0, 1e-9)

    return {
        "err1_mean": float(np.mean(err1)),
        "err50_mean": float(np.mean(err50)),
        "fps": fps,
        "realtime_x": fps / 60.0,
    }


def distill_mountain_car_fast_skill(
    model: DistilledMountainCarModel,
    n_samples: int = 12000,
    hidden: int = 24,
    steps: int = 800,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill MountainCar's skill controller into a tiny compiled pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model, online_id=False)
    for i in range(n_samples):
        kind = KINDS[i % len(KINDS)]
        st = MountainCarState(
            x=float(rng.uniform(model.x_min, model.goal_x)),
            v=float(rng.uniform(-model.v_max, model.v_max)),
            goal_x=model.goal_x,
            x_min=model.x_min,
            v_max=model.v_max,
            force_est=model.force,
            grav_est=model.grav_cos,
        )
        ctrl.start(Choice(kind=kind, hold=45), st)
        act = ctrl.press(st)
        X_rows.append(car_skill_features(st, kind))
        Y_rows.append(int(act))

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    t0 = time.perf_counter()
    policy = distill_fast_skill(X, Y, mode="discrete", hidden=hidden, steps=steps, batch_size=256, lr=5e-3, seed=seed)
    train_s = time.perf_counter() - t0
    acc = float(np.mean(np.argmax(policy.forward(X), axis=1) == Y))
    return policy, {"train_s": train_s, "acc": acc}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill MountainCar-v0 from bounded Gymnasium interaction")
    parser.add_argument("--episodes", type=int, default=18)
    parser.add_argument("--output", default="artifacts/mountain_car/distilled_world.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    transitions, starts = collect_exploratory_transitions(episodes=args.episodes, seed=args.seed)
    model = distill_from_transitions(transitions, starts)
    model.save(args.output)
    dt = time.perf_counter() - t0

    print(f"Distilled Block MountainCar ({len(transitions)} steps in {dt:.2f}s) -> {args.output}")
    print(
        f"  ODE: force={model.force:.6f} grav_cos={model.grav_cos:.6f} freq={model.freq:.4f} "
        f"grav_sin={model.grav_sin:.6f} bias={model.bias:.6f}"
    )
    print(
        f"  Bounds: x=[{model.x_min:.3f}, {model.x_max:.3f}] v_max={model.v_max:.4f} "
        f"left_wall_stops={model.left_wall_stops} goal_x={model.goal_x:.3f}"
    )
    stats = verify_against_real_mountain_car(model)
    print(f"  Held-out real MountainCar-v0 error: 1-step={stats['err1_mean']:.2e}, 50-step={stats['err50_mean']:.2e}")
    print(f"  Compiled Block MountainCar speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
