"""Stage 1 Scrolling Corridor + Projectile Distiller & Compiled Fast Skill for
real Atari 2600 Riverraid (``ALE/Riverraid-v5``, zero RAM reads, zero hand-coded
terrain/shooting physics)."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import (
    CompiledScrollingWorld,
    ScrollingRuleSpec,
    discover_scrolling_world,
)

from .controller import _ACT_TO_IDX, CHOICES, Choice, Controller, riverraid_skill_features
from .distilled_world import save_scrolling_spec


def distill_riverraid_world(frames: int = 360, seed: int = 0) -> ScrollingRuleSpec:
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Riverraid-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    screens, actions, rewards = [obs], [], []
    rng = np.random.default_rng(seed)
    for t in range(frames):
        a = int(rng.choice([1, 3, 4, 11, 12]))
        obs, r, term, trunc, _ = env.step(a)
        screens.append(obs)
        actions.append(a)
        rewards.append(float(r))
        if term or trunc:
            obs, _ = env.reset(seed=seed + t + 1)
    env.close()
    return discover_scrolling_world(screens, actions, rewards)


def distill_riverraid_fast_skill(
    spec: ScrollingRuleSpec,
    n_samples: int = 24000,
    hidden: int = 64,
    steps: int = 2800,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    rng = np.random.default_rng(seed)
    eng = CompiledScrollingWorld(spec)
    ctrl = Controller(spec)
    X_rows, Y_rows = [], []
    for i in range(n_samples):
        st = eng.random_situation(i, "dodge" if (i % 3 == 0) else "level")
        st.step_count = i % 2
        k, h = CHOICES[int(rng.integers(0, len(CHOICES)))]
        ctrl.start(Choice(k, h), st)
        if i % 2 == 1:
            ctrl.frame = 1
        act = ctrl.press(st)
        X_rows.append(riverraid_skill_features(st, k, spec))
        Y_rows.append(_ACT_TO_IDX.get(act, 0))
    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    t0 = time.perf_counter()
    policy = distill_fast_skill(
        X, Y, mode="discrete", hidden=hidden, steps=steps, batch_size=256, lr=5e-3, seed=seed
    )
    train_s = time.perf_counter() - t0
    acc = float(np.mean(np.argmax(policy.forward(X), axis=1) == Y))
    sample = X[0]
    t1 = time.perf_counter()
    for _ in range(20_000):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / 20_000
    return policy, {"train_s": train_s, "acc": acc, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill Atari Riverraid scrolling corridor & fast skill from raw pixels")
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--output", default="artifacts/riverraid/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/riverraid/fast_skill.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    spec = distill_riverraid_world(frames=args.frames, seed=args.seed)
    save_scrolling_spec(spec, args.output)
    dt = time.perf_counter() - t0
    eng = CompiledScrollingWorld(spec)
    st = eng.random_situation(0, "level")
    t1 = time.perf_counter()
    for i in range(40_000):
        died, _ = eng.step(st, (1, 11, 12, 3, 4)[i % 5])
        if died:
            st = eng.random_situation(i + 1, "level")
    fps = 40_000 / max(time.perf_counter() - t1, 1e-9)
    print(f"Distilled Block Riverraid via discover_scrolling_world ({dt:.2f}s) -> {args.output}")
    print(
        f"  play_y=[{spec.play_y_min}, {spec.play_y_max}] | wall_rgb={[round(c, 1) for c in spec.wall_rgb]} | "
        f"agent_rgb={[round(c, 1) for c in spec.agent_rgb]} | scroll_vy={spec.scroll_vy:.1f}"
    )
    print(f"  CompiledScrollingWorld speed: {fps:,.0f} fps ({fps / 15.0:,.0f}x real-time)")

    pol, sstats = distill_riverraid_fast_skill(spec, seed=args.seed)
    pol.save(args.fast_skill_output)
    print(
        f"Distilled Riverraid Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | "
        f"acc={sstats['acc']*100:.2f}% | {sstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
