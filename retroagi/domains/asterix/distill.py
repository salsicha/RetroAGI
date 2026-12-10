"""Stage 1 Factored Pixel Interaction-Rule Distiller + Compiled 2D Fast Skill
for real Atari 2600 Asterix (``ALE/Asterix-v5``, zero RAM reads, zero hand-coded
object colors or collision physics)."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.world_distill import (
    CompiledInteractionWorld,
    InteractionRuleSpec,
    discover_pixel_interactions,
)

from .controller import CHOICES, Choice, Controller, asterix_skill_features
from .distilled_world import save_interaction_spec


def distill_asterix_world(frames: int = 900, seed: int = 0) -> InteractionRuleSpec:
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Asterix-v5", obs_type="rgb", frameskip=4, repeat_action_probability=0.0)
    obs, info = env.reset(seed=seed)
    screens, actions, rewards, deaths = [obs], [], [], []
    prev_lives = int(info.get("lives", 3))
    rng = np.random.default_rng(seed)
    a = 1
    for t in range(frames):
        if t % 5 == 0:
            a = int(rng.choice([1, 2, 3, 4]))
        obs, r, term, trunc, info = env.step(a)
        cur_lives = int(info.get("lives", prev_lives))
        screens.append(obs)
        actions.append(a)
        rewards.append(float(r))
        deaths.append(cur_lives < prev_lives or term)
        prev_lives = cur_lives
        if term or trunc:
            obs, info = env.reset(seed=seed + t + 1)
            prev_lives = int(info.get("lives", 3))
    env.close()
    return discover_pixel_interactions(screens, actions, rewards, deaths)


def distill_asterix_fast_skill(
    spec: InteractionRuleSpec,
    n_samples: int = 24000,
    hidden: int = 48,
    steps: int = 2500,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    rng = np.random.default_rng(seed)
    eng = CompiledInteractionWorld(spec)
    ctrl = Controller(spec)
    X_rows, Y_rows = [], []
    for i in range(n_samples):
        st = eng.random_situation(i, "dodge" if (i % 3 == 0) else "level")
        k, h = CHOICES[int(rng.integers(0, len(CHOICES)))]
        ctrl.start(Choice(k, h), st)
        act = ctrl.press(st)
        X_rows.append(asterix_skill_features(st, k, spec))
        Y_rows.append(act)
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

    parser = argparse.ArgumentParser(description="Distill Atari Asterix interaction rules & compiled 2D fast skill from raw pixels")
    parser.add_argument("--frames", type=int, default=900)
    parser.add_argument("--output", default="artifacts/asterix/distilled_world.json")
    parser.add_argument("--fast-skill-output", default="artifacts/asterix/fast_skill.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    spec = distill_asterix_world(frames=args.frames, seed=args.seed)
    save_interaction_spec(spec, args.output)
    dt = time.perf_counter() - t0
    eng = CompiledInteractionWorld(spec)
    st = eng.random_situation(0, "level")
    t1 = time.perf_counter()
    for i in range(40_000):
        died, _ = eng.step(st, i % 5)
        if died:
            st = eng.random_situation(i + 1, "level")
    fps = 40_000 / max(time.perf_counter() - t1, 1e-9)
    print(f"Distilled Block Asterix via discover_pixel_interactions ({dt:.2f}s) -> {args.output}")
    print(
        f"  Lanes={len(spec.lane_bands)} | agent_rgb={[round(c, 1) for c in spec.agent_rgb]} | "
        f"hazards={len(spec.hazard_rgbs)} collectibles={len(spec.collectible_rgbs)} | reward={spec.reward_value:.0f}"
    )
    print(f"  CompiledInteractionWorld speed: {fps:,.0f} fps ({fps / 15.0:,.0f}x real-time)")

    pol, sstats = distill_asterix_fast_skill(spec, seed=args.seed)
    pol.save(args.fast_skill_output)
    print(
        f"Distilled Asterix Fast Skill ({sstats['train_s']:.2f}s) -> {args.fast_skill_output} | "
        f"acc={sstats['acc']*100:.2f}% | {sstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
