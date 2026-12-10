"""Stage 1 Zero-RAM Raw-Pixel 2D Maze World Distiller + Compiled Fast-Skill
Distiller for real Atari Ms. Pac-Man (``ALE/MsPacman-v5``), powered directly
by unified ``framework/world_distill.discover_pixel_world``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import PixelWorldSpec, discover_pixel_world

from .controller import CHOICES, Choice, Controller, mspacman_skill_features
from .distilled_world import DOWN, LEFT, NOOP, RIGHT, UP, DistilledMsPacmanModel


def distill_mspacman_world(frames: int = 260, seed: int = 42) -> Tuple[DistilledMsPacmanModel, PixelWorldSpec]:
    """Discover Ms. Pac-Man's 2D maze, 4-way agent, and 4 ghost clusters
    purely from raw RGB frames + actions via ``discover_pixel_world`` (zero RAM)."""
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/MsPacman-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    screens, actions = [obs], [NOOP]
    seq = [LEFT, UP, RIGHT, DOWN, RIGHT, UP, LEFT, DOWN]
    for t in range(frames):
        a = seq[(t // 14) % len(seq)]
        obs, _, term, trunc, _ = env.step(a)
        screens.append(obs)
        actions.append(a)
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    env.close()

    axes = {"up": (UP, 5, 6), "right": (RIGHT, 5, 7), "left": (LEFT, 6, 8), "down": (DOWN, 7, 8)}
    spec = discover_pixel_world(screens, actions, axes)
    layout = spec.layout
    model = DistilledMsPacmanModel(
        walkable_grid=layout.walkable_grid.tolist(),
        play_x_min=float(layout.play_x_min),
        play_x_max=float(layout.play_x_max),
        play_y_min=float(layout.play_y_min),
        play_y_max=float(layout.play_y_max),
        agent_speed=max(2.0, float(layout.agent_speed)),
        ghost_speed=max(1.5, float(layout.agent_speed) * 0.75),
    )
    return model, spec


def distill_mspacman_fast_skill(
    model: DistilledMsPacmanModel,
    n_samples: int = 16000,
    hidden: int = 32,
    steps: int = 1400,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Ms. Pac-Man's 2D 4-way corridor controller into a tiny pure-NumPy
    ``CompiledSkillPolicy`` (<0.01 ms/step, zero PyTorch)."""
    X_rows, Y_rows = [], []
    ctrl = Controller(model)
    for i in range(n_samples):
        st = model.random_situation(i, "evade" if (i % 3 == 0) else "level")
        k, h = CHOICES[i % len(CHOICES)]
        ctrl.start(Choice(k, h), st)
        act = ctrl.press(st)
        X_rows.append(mspacman_skill_features(st, k, model))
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

    parser = argparse.ArgumentParser(description="Distill 2D Atari Ms. Pac-Man from raw RGB pixels (zero RAM)")
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--output", default="artifacts/ms_pacman/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/ms_pacman/fast_skill.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, spec = distill_mspacman_world(frames=args.frames, seed=args.seed)
    model.save(args.output)
    dt = time.perf_counter() - t0

    st = model.random_situation(0, "level")
    t1 = time.perf_counter()
    n_bench = 50_000
    for i in range(n_bench):
        died, cleared = model.step(st, [UP, RIGHT, LEFT, DOWN][i % 4])
        if died or cleared:
            st = model.random_situation(i + 1, "level")
    fps = n_bench / max(time.perf_counter() - t1, 1e-9)

    print(f"Distilled Block Ms. Pac-Man from raw pixels ({dt:.2f}s) -> {args.output}")
    print(
        f"  Topology={spec.topology} dof={spec.agent_dof} | agent_rgb={[round(c) for c in spec.layout.agent_rgb]} "
        f"| ghost_colors={len(spec.layout.enemy_rgbs)} | walkable_cells={int(model._walk.sum())}"
    )
    print(f"  Compiled Block Ms. Pac-Man speed: {fps:,.0f} fps ({fps / 15.0:,.0f}x real-time)")

    pol, sstats = distill_mspacman_fast_skill(model, seed=args.seed)
    pol.save(args.fast_skill_output)
    print(
        f"Distilled Ms. Pac-Man Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} "
        f"| acc={sstats['acc'] * 100:.2f}% | {sstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
