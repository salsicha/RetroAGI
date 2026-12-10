"""Stage 1 Zero-RAM Raw-Pixel Multi-Entity World Distiller + Compiled Fast-Skill
Distiller for real Atari Freeway (``ALE/Freeway-v5``).

Reads ZERO RAM and uses ZERO trained vision CNN: discovers all 10 horizontal
traffic lanes, each lane's exact signed speed & car width (via 1-D horizontal
cross-correlation), and the vertical agent column/RGB/speed strictly from raw
RGB frames via ``retroagi/framework/world_distill.discover_lane_layout``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import LanePixelLayout, discover_lane_layout

from .controller import CHOICES, Choice, Controller, freeway_skill_features
from .distilled_world import DOWN, NOOP, UP, DistilledFreewayModel


def distill_freeway_world(frames: int = 360, seed: int = 42) -> Tuple[DistilledFreewayModel, LanePixelLayout]:
    """Discover Freeway's 10-lane traffic rules & agent dynamics purely from
    raw RGB frames + exploratory actions (zero RAM reads)."""
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Freeway-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    screens, actions = [obs], [NOOP]
    for t in range(frames):
        a = UP if (t % 50 < 35) else DOWN
        obs, _, term, trunc, _ = env.step(a)
        screens.append(obs)
        actions.append(a)
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    env.close()

    layout = discover_lane_layout(screens, actions, up_action=UP, down_action=DOWN, corr_dt=6)
    ax0, ax1 = layout.agent_x_band
    model = DistilledFreewayModel(
        lanes=layout.lanes,
        lane_speeds=layout.lane_speeds,
        lane_widths=layout.lane_widths,
        agent_x=0.5 * (ax0 + ax1),
        agent_w=float(ax1 - ax0 + 1),
        agent_h=7.0,
        agent_y_min=layout.agent_y_min,
        agent_y_max=layout.agent_y_max,
        agent_speed=layout.agent_speed,
        screen_w=float(layout.screen_w),
    )
    return model, layout


def distill_freeway_fast_skill(
    model: DistilledFreewayModel,
    n_samples: int = 12000,
    hidden: int = 24,
    steps: int = 1200,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Freeway's macro-skill controller into a tiny pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model)
    for i in range(n_samples):
        st = model.random_situation(i, "cross" if (i % 2 == 0) else "level")
        st.agent_y = float(rng.uniform(model.agent_y_min, model.agent_y_max))
        if i % 15 == 0:
            st.stun_frames = int(rng.integers(1, 10))
        k, s = CHOICES[i % len(CHOICES)]
        ctrl.start(Choice(k, s), st)
        # Perturb goal_y across the full approach envelope so every distance is covered!
        if k != "wait":
            ctrl.goal_y = float(rng.uniform(model.agent_y_min, model.agent_y_max))
        act = ctrl.press(st)
        X_rows.append(freeway_skill_features(st, ctrl.goal_y, k, model))
        Y_rows.append(int(act))

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    t0 = time.perf_counter()
    policy = distill_fast_skill(X, Y, mode="discrete", hidden=hidden, steps=steps, batch_size=256, lr=5e-3, seed=seed)
    train_s = time.perf_counter() - t0
    acc = float(np.mean(np.argmax(policy.forward(X), axis=1) == Y))
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return policy, {"train_s": train_s, "acc": acc, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill Atari Freeway 10-lane world from raw RGB pixels (zero RAM)")
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--output", default="artifacts/freeway/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/freeway/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, _ = distill_freeway_world(frames=args.frames, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0

    # Benchmark compiled pure-NumPy Block Freeway throughput.
    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    n_bench = 100_000
    for i in range(n_bench):
        hit, crossed = model.step(st, UP if (i % 3 != 0) else NOOP)
        if hit or crossed:
            st = model.random_situation(i + 1, "level")
    fps = n_bench / max(time.perf_counter() - t1, 1e-9)

    print(f"Distilled Block Freeway from raw pixels ({dt:.2f}s) -> {args.output}")
    print(f"  Lanes: {model.n_lanes} | Speeds: {[round(v, 2) for v in model.lane_speeds]}")
    print(f"  Agent: x={model.agent_x:.1f} y=[{model.agent_y_min:.0f},{model.agent_y_max:.0f}] spd={model.agent_speed:.2f}")
    print(f"  Compiled Block Freeway speed: {fps:,.0f} fps ({fps / 30.0:,.0f}x real-time)")

    policy, sstats = distill_freeway_fast_skill(model, seed=args.seed)
    policy.save(args.fast_skill_output)
    print(f"Distilled Freeway Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | acc={sstats['acc'] * 100:.2f}% | {sstats['ms_per_step']:.4f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
