"""Stage 1 Zero-RAM Raw-Pixel Combat World Distiller + Compiled Fast-Skill
Distiller for real Atari Space Invaders (``ALE/SpaceInvaders-v5``)."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import CombatPixelLayout, discover_combat_layout

from .controller import CHOICES, Choice, Controller, space_invaders_skill_features
from .distilled_world import LEFTFIRE, NOOP, RIGHTFIRE, DistilledSpaceInvadersModel


def distill_space_invaders_world(frames: int = 260, seed: int = 42) -> Tuple[DistilledSpaceInvadersModel, CombatPixelLayout]:
    """Discover Space Invaders' playfield, marching formation RGB, shields, and
    player ship speed strictly from raw RGB frames + actions (zero RAM)."""
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/SpaceInvaders-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    screens, actions = [obs], [NOOP]
    for t in range(frames):
        # Sweep full horizontal playfield width (45 steps left/right) to discover exact [x_min, x_max]!
        a = RIGHTFIRE if (t // 45) % 2 == 0 else LEFTFIRE
        obs, _, term, trunc, _ = env.step(a)
        screens.append(obs)
        actions.append(a)
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    env.close()

    layout = discover_combat_layout(screens, actions)
    model = DistilledSpaceInvadersModel(
        x_min=float(layout.play_x_min),
        x_max=float(layout.play_x_max),
        alien_y_min=float(layout.alien_y_min),
        shield_y=float(0.5 * (layout.shield_y_band[0] + layout.shield_y_band[1])),
        player_y=float(0.5 * (layout.player_y_band[0] + layout.player_y_band[1])),
        player_speed=float(layout.player_speed),
    )
    return model, layout


def distill_space_invaders_fast_skill(
    model: DistilledSpaceInvadersModel,
    n_samples: int = 16000,
    hidden: int = 32,
    steps: int = 1400,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Space Invaders' combat/dodge controller into a tiny pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    X_rows, Y_rows = [], []
    ctrl = Controller(model)
    for i in range(n_samples):
        st = model.random_situation(i, "dodge" if (i % 3 == 0) else "level")
        if i % 4 == 0:
            st.player_bullet = (st.player_x, 120.0)
        k, h = CHOICES[i % len(CHOICES)]
        ctrl.start(Choice(k, h), st)
        act = ctrl.press(st)
        X_rows.append(space_invaders_skill_features(st, k, model))
        Y_rows.append(int(act))

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    t0 = time.perf_counter()
    pol = distill_fast_skill(X, Y, mode="discrete", hidden=hidden, steps=steps, batch_size=256, lr=5e-3, seed=seed)
    train_s = time.perf_counter() - t0
    acc = float(np.mean(np.argmax(pol.forward(X), axis=1) == Y))
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        pol.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return pol, {"train_s": train_s, "acc": acc, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill Atari Space Invaders from raw RGB pixels (zero RAM)")
    parser.add_argument("--frames", type=int, default=220)
    parser.add_argument("--output", default="artifacts/space_invaders/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/space_invaders/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, layout = distill_space_invaders_world(frames=args.frames, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0

    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    n_bench = 50_000
    for i in range(n_bench):
        died, cleared = model.step(st, RIGHTFIRE if (i % 2 == 0) else LEFTFIRE)
        if died or cleared:
            st = model.random_situation(i + 1, "level")
    fps = n_bench / max(time.perf_counter() - t1, 1e-9)

    print(f"Distilled Block Space Invaders from raw pixels ({dt:.2f}s) -> {args.output}")
    print(
        f"  Play x=[{model.x_min:.0f},{model.x_max:.0f}] player_y={model.player_y:.0f} "
        f"spd={model.player_speed:.1f} shield_y={model.shield_y:.0f} "
        f"alien_rgb={[round(c) for c in layout.alien_rgb]}"
    )
    print(f"  Compiled Block Space Invaders speed: {fps:,.0f} fps ({fps / 15.0:,.0f}x real-time)")

    pol, sstats = distill_space_invaders_fast_skill(model, seed=args.seed)
    pol.save(args.fast_skill_output)
    print(
        f"Distilled Space Invaders Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} "
        f"| acc={sstats['acc'] * 100:.2f}% | {sstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
