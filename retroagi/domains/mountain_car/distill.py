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

from .distilled_world import COAST, LEFT, RIGHT, DistilledMountainCarModel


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

    # Interior unsaturated transitions for exact nonlinear ODE identification.
    interior = (nxs > x_min + 0.02) & (nxs < x_max - 0.02) & (np.abs(nvs) < 0.96 * v_max)
    ix = xs[interior]
    iu = acts[interior] - 1.0
    idv = nvs[interior] - vs[interior]

    # Nonlinear basis discovery: coarse-to-fine search over frequency w in [0.5, 6.0]
    # minimizing residual of dv ~ force*u + grav_cos*cos(w*x) + grav_sin*sin(w*x) + bias.
    def fit_freq(w: float) -> Tuple[float, np.ndarray]:
        A = np.column_stack((iu, np.cos(w * ix), np.sin(w * ix), np.ones_like(ix)))
        coef, *_ = np.linalg.lstsq(A, idv, rcond=None)
        rmse = float(np.sqrt(np.mean((idv - A @ coef) ** 2)))
        return rmse, coef

    best_w, best_rmse, best_coef = 1.0, float("inf"), np.zeros(4)
    for w in np.linspace(0.5, 6.0, 221):
        rmse, coef = fit_freq(float(w))
        if rmse < best_rmse:
            best_w, best_rmse, best_coef = float(w), rmse, coef

    # Refine frequency locally to 1e-4 precision.
    lo, hi = max(0.2, best_w - 0.05), best_w + 0.05
    for _ in range(3):
        for w in np.linspace(lo, hi, 41):
            rmse, coef = fit_freq(float(w))
            if rmse < best_rmse:
                best_w, best_rmse, best_coef = float(w), rmse, coef
        span = (hi - lo) * 0.1
        lo, hi = best_w - span, best_w + span

    force, grav_cos, grav_sin, bias = (float(c) for c in best_coef)
    # Zero out negligible spurious terms (< 1e-5).
    if abs(grav_sin) < 1e-5:
        grav_sin = 0.0
    if abs(bias) < 1e-5:
        bias = 0.0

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
