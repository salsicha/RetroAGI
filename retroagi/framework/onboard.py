"""Turnkey domain-agnostic Stage 1 auto-onboarding CLI (zero domain imports).

Given any Gymnasium, MuJoCo, or ALE Atari environment ID, automatically:
  1. Inspects the observation and action spaces.
  2. Runs bounded exploratory interaction (zero policy trial-and-error).
  3. Dispatches to the matching Stage 1 distiller in ``world_distill.py`` (and
     optionally ``skill_distill.py`` for high-DOF continuous robotics):
       - Raw RGB images -> ``discover_scrolling_world`` /
         ``discover_pixel_interactions`` / ``discover_pixel_world``
       - Low-D vector physics (<= 6-D) -> sparse SINDy ``distill_sparse_ode``
       - High-D continuous robotics (> 6-D) -> 2-regime ``distill_hybrid_ode``
         (+ optional SAC-MBPO pure-NumPy motor skill)
  4. Benchmarks the compiled pure-NumPy block world throughput (FPS) and saves
     a portable JSON report + distilled specification.

Usage:
    python -m retroagi.framework.onboard --env MountainCar-v0
    python -m retroagi.framework.onboard --env ALE/Asterix-v5
    python -m retroagi.framework.onboard --env ALE/Riverraid-v5
    python -m retroagi.framework.onboard --env Ant-v5 --steps 600
"""

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from .world_distill import (
    CompiledInteractionWorld,
    CompiledScrollingWorld,
    discover_pixel_interactions,
    discover_pixel_world,
    discover_scrolling_world,
    distill_hybrid_ode,
    distill_sparse_ode,
)


def _slug(env_id: str) -> str:
    return env_id.lower().replace("/", "_").replace("-", "_")


def _action_axes_from_meanings(meanings: List[str]) -> Dict[str, List[int]]:
    axes: Dict[str, List[int]] = {"up": [], "down": [], "left": [], "right": [], "fire": []}
    for i, m in enumerate(meanings):
        u = m.upper()
        if "UP" in u:
            axes["up"].append(i)
        if "DOWN" in u:
            axes["down"].append(i)
        if "LEFT" in u:
            axes["left"].append(i)
        if "RIGHT" in u:
            axes["right"].append(i)
        if "FIRE" in u:
            axes["fire"].append(i)
    return {k: v for k, v in axes.items() if v}


def onboard_env(
    env_id: str,
    *,
    steps: int = 400,
    seed: int = 0,
    out_path: Path | None = None,
    distill_skill: bool = False,
    skill_rounds: int = 12,
) -> dict:
    """Automatically inspect ``env_id``, run the appropriate Stage 1 distiller,
    benchmark compiled pure-NumPy speed, and return a structured report."""
    import gymnasium as gym

    if env_id.startswith("ALE/"):
        import ale_py

        gym.register_envs(ale_py)
        env = gym.make(env_id, obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    else:
        env = gym.make(env_id)

    obs_space = env.observation_space
    act_space = env.action_space
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Branch 1: Raw RGB Visual Environment (Atari / pixel environments).
    if len(obs_space.shape) == 3 and obs_space.shape[2] == 3:
        meanings = list(env.unwrapped.get_action_meanings()) if hasattr(env.unwrapped, "get_action_meanings") else []
        axes = _action_axes_from_meanings(meanings)
        obs, info = env.reset(seed=seed)
        screens, actions, rewards, deaths = [obs], [], [], []
        prev_lives = int(info.get("lives", 0)) if isinstance(info, dict) else 0
        valid_acts = sorted({a for vals in axes.values() for a in vals}) or list(range(act_space.n))
        a = valid_acts[0]
        for t in range(steps):
            if t % 4 == 0:
                a = int(rng.choice(valid_acts))
            obs, r, term, trunc, info = env.step(a)
            cur_lives = int(info.get("lives", prev_lives)) if isinstance(info, dict) else prev_lives
            screens.append(obs)
            actions.append(a)
            rewards.append(float(r))
            deaths.append(bool(term or (cur_lives < prev_lives)))
            prev_lives = cur_lives
            if term or trunc:
                obs, info = env.reset(seed=seed + t + 1)
                prev_lives = int(info.get("lives", 0)) if isinstance(info, dict) else 0
        env.close()

        # Auto-select visual distiller: scrolling shooter vs multi-lane interactions vs unified pixel world.
        arr_sample = np.stack(screens[:: max(1, len(screens) // 40)], axis=0)
        bg_var = float(np.abs(arr_sample[1:].astype(np.int16) - arr_sample[:-1].astype(np.int16)).mean())
        has_fire = "fire" in axes
        has_x = "left" in axes and "right" in axes
        has_y = "up" in axes and "down" in axes

        if has_fire and has_x and bg_var > 4.0:
            spec = discover_scrolling_world(
                screens,
                actions,
                rewards,
                right_actions=axes.get("right", (3,)),
                left_actions=axes.get("left", (4,)),
            )
            eng = CompiledScrollingWorld(spec)
            st = eng.random_situation(0, "level")
            tb = time.perf_counter()
            for i in range(10_000):
                died, _ = eng.step(st, (1, 11, 12, 3, 4)[i % 5])
                if died:
                    st = eng.random_situation(i + 1, "level")
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_scrolling_world",
                "distill_s": round(time.perf_counter() - t0, 2),
                "compiled_fps": round(fps, 1),
                "spec": spec.to_dict(),
            }
        elif has_x and has_y and sum(r > 0 for r in rewards) >= 2:
            spec = discover_pixel_interactions(
                screens,
                actions,
                rewards,
                deaths,
                up_actions=axes.get("up", (1,)),
                right_actions=axes.get("right", (2,)),
                left_actions=axes.get("left", (3,)),
                down_actions=axes.get("down", (4,)),
            )
            eng = CompiledInteractionWorld(spec)
            st = eng.random_situation(0, "level")
            tb = time.perf_counter()
            for i in range(10_000):
                died, _ = eng.step(st, i % 5)
                if died:
                    st = eng.random_situation(i + 1, "level")
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_pixel_interactions",
                "distill_s": round(time.perf_counter() - t0, 2),
                "compiled_fps": round(fps, 1),
                "spec": spec.to_dict(),
            }
        else:
            pw = discover_pixel_world(screens, actions, action_axes=axes)
            report = {
                "env_id": env_id,
                "modality": "rgb_pixels",
                "distiller": "discover_pixel_world",
                "topology": pw.topology,
                "agent_dof": pw.agent_dof,
                "distill_s": round(time.perf_counter() - t0, 2),
            }
    else:
        # Branch 2 & 3: Vector Physics / MuJoCo Robotics.
        obs_dim = int(np.prod(obs_space.shape))
        eff_obs_dim = min(obs_dim, 27)  # slice high-D contact vectors (e.g., Ant-v5) to core kinematics
        is_cont = hasattr(act_space, "low")
        act_dim = int(np.prod(act_space.shape)) if is_cont else 1
        obs, _ = env.reset(seed=seed)
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
        X_obs, U_act, dY, modes = [], [], [], []
        for t in range(steps):
            if is_cont:
                u = rng.uniform(act_space.low, act_space.high).astype(np.float32)
                u_vec = u.reshape(-1).astype(np.float64)
            else:
                u = int(rng.integers(0, act_space.n))
                u_vec = np.array([float(u)], dtype=np.float64)
            nobs, _, term, trunc, _ = env.step(u)
            nobs = np.asarray(nobs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
            X_obs.append(obs)
            U_act.append(u_vec)
            dY.append(nobs - obs)
            modes.append(1 if float(obs[0]) >= 0.0 else 0)
            obs = nobs
            if term or trunc:
                obs, _ = env.reset(seed=seed + t + 1)
                obs = np.asarray(obs, dtype=np.float64).reshape(-1)[:eff_obs_dim]
        env.close()

        X_arr = np.asarray(X_obs, dtype=np.float64)
        U_arr = np.asarray(U_act, dtype=np.float64)
        dY_arr = np.asarray(dY, dtype=np.float64)
        if eff_obs_dim <= 6:
            ode = distill_sparse_ode(X_arr, U_arr, dY_arr, trig_dims=(0,), search_freq=True, threshold=1e-4)
            preds = np.stack([ode.predict_delta(X_arr[i], U_arr[i]) for i in range(len(X_arr))], axis=0)
            err1 = float(np.mean(np.abs(preds - dY_arr)))
            tb = time.perf_counter()
            x0, u0 = X_arr[0].copy(), U_arr[0].copy()
            for _ in range(10_000):
                ode.predict_delta(x0, u0)
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "vector_ode",
                "obs_dim": eff_obs_dim,
                "act_dim": act_dim,
                "distiller": "distill_sparse_ode",
                "err1_mae": err1,
                "compiled_fps": round(fps, 1),
                "distill_s": round(time.perf_counter() - t0, 2),
                "spec": ode.to_dict(),
            }
        else:
            Phi = np.concatenate([X_arr, U_arr, np.ones((len(X_arr), 1), dtype=np.float64)], axis=1)
            hybrid = distill_hybrid_ode(Phi, dY_arr, np.asarray(modes, dtype=np.int64), reg=1e-2, threshold=1e-4)
            preds = np.stack([hybrid.predict_delta(Phi[i], int(modes[i])) for i in range(len(Phi))], axis=0)
            err1 = float(np.mean(np.abs(preds - dY_arr)))
            tb = time.perf_counter()
            p0 = Phi[0].copy()
            for _ in range(10_000):
                hybrid.predict_delta(p0, int(modes[0]))
            fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
            report = {
                "env_id": env_id,
                "modality": "high_dof_robotics",
                "obs_dim": eff_obs_dim,
                "act_dim": act_dim,
                "distiller": "distill_hybrid_ode",
                "modes": sorted(int(k) for k in hybrid._W),
                "err1_mae": err1,
                "compiled_fps": round(fps, 1),
                "distill_s": round(time.perf_counter() - t0, 2),
            }
            if distill_skill and is_cont:
                from .skill_distill import distill_mbpo_skill

                def _factory():
                    e = gym.make(env_id)
                    return e

                pol, sstats = distill_mbpo_skill(
                    _factory,
                    obs_dim=obs_dim,
                    act_dim=act_dim,
                    act_scale=float(np.max(np.abs(act_space.high))),
                    rounds=skill_rounds,
                    seed=seed,
                )
                report["skill_distill"] = sstats
                if out_path is not None:
                    pol.save(out_path.with_suffix(".skill.json"))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Turnkey Stage 1 auto-onboarding for any Gymnasium/MuJoCo/ALE env")
    parser.add_argument("--env", required=True, help="Gymnasium / MuJoCo / ALE environment ID")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--distill-skill", action="store_true")
    parser.add_argument("--skill-rounds", type=int, default=12)
    args = parser.parse_args(argv)

    out = args.out or Path(f"artifacts/onboard/{_slug(args.env)}.json")
    rep = onboard_env(
        args.env,
        steps=args.steps,
        seed=args.seed,
        out_path=out,
        distill_skill=args.distill_skill,
        skill_rounds=args.skill_rounds,
    )
    summary = {k: v for k, v in rep.items() if k != "spec"}
    print(f"Onboarded {args.env} -> {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
