"""Stage 1 Zero-RAM Raw-Pixel World Distiller + Compiled Fast-Skill Distiller
for real Atari Breakout (``ALE/Breakout-v5``).

Reads ZERO RAM and uses ZERO trained vision CNN: discovers side/top walls,
horizontal agent paddle (by action-motion correlation), destructible 6x18
brick grid, paddle speed, and ball velocity strictly from raw RGB frames via
``retroagi/framework/world_distill.discover_grid_layout``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import GridPixelLayout, discover_grid_layout, extract_grid_entities

from .controller import Choice, Controller, breakout_skill_features
from .distilled_world import FIRE, LEFT, NOOP, RIGHT, DistilledBreakoutModel, DistilledBreakoutWorld


def distill_breakout_world(frames: int = 360, seed: int = 42) -> Tuple[DistilledBreakoutModel, GridPixelLayout]:
    """Discover Breakout's complete block-world geometry and dynamics purely
    from raw RGB screens + exploratory actions (zero RAM reads)."""
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Breakout-v5", obs_type="rgb", frameskip=2, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    screens, actions = [obs], [NOOP]
    for t in range(frames):
        if t < 3 or t % 55 == 0:
            a = FIRE
        else:
            a = RIGHT if (t // 18) % 2 == 0 else LEFT
        obs, _, term, trunc, _ = env.step(a)
        screens.append(obs)
        actions.append(a)
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    env.close()

    layout = discover_grid_layout(screens, actions, right_action=RIGHT, left_action=LEFT)

    # Measure paddle speed, paddle width, and ball speed strictly from extracted raw-pixel tracks.
    p_xs, p_ws, p_dxs = [], [], []
    b_vxs, b_vys = [], []
    prev_p = None
    prev_b = None
    for t, scr in enumerate(screens):
        bx, by, px, pw, _ = extract_grid_entities(scr, layout)
        p_ws.append(pw)
        if prev_p is not None and t > 0 and actions[t - 1] in (RIGHT, LEFT):
            dp = abs(px - prev_p)
            if 0.5 <= dp <= 12.0:
                p_dxs.append(dp)
        prev_p = px
        if by > 0.0 and prev_b is not None and prev_b[1] > 0.0:
            vx = abs(bx - prev_b[0])
            vy = abs(by - prev_b[1])
            if 0.4 <= vx <= 8.0 and 0.4 <= vy <= 8.0:
                b_vxs.append(vx)
                b_vys.append(vy)
        prev_b = (bx, by)

    model = DistilledBreakoutModel(
        x_min=float(layout.play_x_min),
        x_max=float(layout.play_x_max),
        y_min=float(layout.play_y_min),
        paddle_y=float(layout.agent_y_band[0]),
        paddle_w=float(np.median(p_ws)) if p_ws else 16.0,
        paddle_speed=float(np.median(p_dxs)) if p_dxs else 4.0,
        grid_y_min=float(layout.grid_y_min),
        grid_y_max=float(layout.grid_y_max),
        grid_rows=layout.grid_rows,
        grid_cols=layout.grid_cols,
        ball_vx_mag=float(np.median(b_vxs)) if b_vxs else 2.0,
        ball_vy_mag=float(np.median(b_vys)) if b_vys else 2.0,
    )
    return model, layout


def distill_breakout_fast_skill(
    model: DistilledBreakoutModel,
    n_samples: int = 16000,
    hidden: int = 32,
    steps: int = 1400,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Breakout's paddle controller into a tiny pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows, Y_rows = [], []
    ctrl = Controller(model)
    for i in range(n_samples):
        st = model.random_situation(i, "return")
        if i % 10 == 0:
            st.ball_active = False
        part = int(rng.integers(5))
        ctrl.start(Choice("return", part), st)
        frames_left, ix = model.predict_intercept_x(st)
        half_w = 0.5 * st.paddle_w
        from .controller import AIMS

        goal_x = max(model.x_min + half_w, min(model.x_max - half_w, ix - AIMS[part] * half_w))
        act = ctrl.press(st)
        X_rows.append(breakout_skill_features(st, goal_x, frames_left, model))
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

    parser = argparse.ArgumentParser(description="Distill Atari Breakout from raw RGB pixels (zero RAM)")
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--output", default="artifacts/breakout/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/breakout/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, layout = distill_breakout_world(frames=args.frames, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0
    print(f"Distilled Block Breakout from raw pixels ({dt:.2f}s) -> {args.output}")
    print(
        f"  Walls: x=[{model.x_min:.0f},{model.x_max:.0f}] top={model.y_min:.0f} | "
        f"Paddle: y={model.paddle_y:.0f} w={model.paddle_w:.0f} spd={model.paddle_speed:.1f} | "
        f"Bricks: y=[{model.grid_y_min:.0f},{model.grid_y_max:.0f}] ({model.grid_rows}x{model.grid_cols}) | "
        f"Ball v=({model.ball_vx_mag:.2f},{model.ball_vy_mag:.2f})"
    )

    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    n_bench = 100_000
    for i in range(n_bench):
        died, clr, _ = model.step(st, RIGHT if (i % 6 < 3) else LEFT)
        if died or clr:
            st = model.random_situation(i + 1, "level")
    fps = n_bench / max(time.perf_counter() - t1, 1e-9)
    print(f"  Compiled Block Breakout speed: {fps:,.0f} fps ({fps/30.0:,.0f}x real-time)")

    pol, sstats = distill_breakout_fast_skill(model, seed=args.seed)
    pol.save(args.fast_skill_output)
    print(f"Distilled Breakout Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | acc={sstats['acc']*100:.2f}% | {sstats['ms_per_step']:.4f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
