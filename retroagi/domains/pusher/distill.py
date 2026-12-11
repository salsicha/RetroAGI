"""Stage 1 Contact-Switched 3D World Distiller + SAC-MBPO 7-DOF Pushing Skill
+ Unified 7-DOF Compiled Fast Skill for MuJoCo ``Pusher-v5``."""

import time
from typing import Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill
from retroagi.framework.skill_distill import distill_mbpo_skill
from retroagi.framework.world_distill import distill_hybrid_ode

from .controller import KINDS, Controller, pusher_skill_features
from .distilled_world import ACT_DIM, CONTACT_RADIUS, OBS_DIM, DistilledPusherModel, _phi


class _PusherWrapper:
    def __init__(self):
        import gymnasium as gym

        self.env = gym.make("Pusher-v5")

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return np.asarray(obs, dtype=np.float32), r, term, trunc, info

    def close(self):
        self.env.close()


def distill_pusher_push_skill(rounds: int = 32, seed: int = 42) -> Tuple[CompiledSkillPolicy, dict]:
    return distill_mbpo_skill(
        _PusherWrapper,
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        act_scale=2.0,
        done_fn=None,
        init_steps=3000,
        rounds=rounds,
        steps_per_round=800,
        episode_len=100,
        world_hidden=200,
        n_models=7,
        n_elites=5,
        actor_hidden=96,
        critic_hidden=256,
        max_horizon=5,
        sac_updates=800,
        real_ratio=0.25,
        seed=seed,
    )


def distill_pusher_world(
    episodes: int = 70,
    steps_per_ep: int = 100,
    seed: int = 42,
    push_skill: CompiledSkillPolicy | None = None,
) -> DistilledPusherModel:
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Pusher-v5")
    dt = float(env.unwrapped.dt)
    u_max = float(env.action_space.high[0])

    phi_rows, dy_rows, modes, nom_list = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        obs = np.asarray(obs, dtype=np.float64)
        nom_list.append(obs.copy())
        use_skill = push_skill is not None and (ep % 2 == 0)
        for _ in range(steps_per_ep):
            if use_skill:
                u = np.clip(
                    push_skill.act(obs.astype(np.float32)) + rng.normal(0.0, 0.25, ACT_DIM),
                    -u_max,
                    u_max,
                ).astype(np.float32)
            else:
                u = rng.uniform(-u_max * 0.85, u_max * 0.85, size=(ACT_DIM,)).astype(np.float32)
            nobs, _, term, trunc, _ = env.step(u)
            nobs = np.asarray(nobs, dtype=np.float64)
            d = obs[14:17] - obs[17:20]
            mode = 1 if float(np.dot(d, d)) <= CONTACT_RADIUS * CONTACT_RADIUS else 0
            phi_rows.append(_phi(obs, u))
            dy_rows.append(nobs - obs)
            modes.append(mode)
            obs = nobs
            if term or trunc:
                break
    env.close()

    hybrid = distill_hybrid_ode(
        np.asarray(phi_rows, dtype=np.float64),
        np.asarray(dy_rows, dtype=np.float64),
        np.asarray(modes, dtype=np.int64),
        reg=1e-2,
        threshold=1e-4,
    )
    return DistilledPusherModel(
        hybrid=hybrid,
        dt=dt,
        u_max=u_max,
        nominal_obs=np.mean(np.asarray(nom_list), axis=0).tolist(),
    )


def distill_pusher_fast_skill(
    model: DistilledPusherModel,
    push_skill: CompiledSkillPolicy,
    n_samples: int = 28_000,
    hidden: int = 96,
    steps: int = 2800,
    seed: int = 42,
) -> Tuple[CompiledSkillPolicy, dict]:
    rng = np.random.default_rng(seed)
    ctrl = Controller(model, push_skill, online_id=False, fast_skill=None)
    X, Y = [], []
    ep = 0
    while len(X) < n_samples:
        st = model.random_situation(ep, "push" if ep % 2 == 0 else "level")
        ep += 1
        b_scales = rng.uniform(0.65, 1.40, size=ACT_DIM) if ep % 2 == 0 else np.ones(ACT_DIM)
        for _ in range(70):
            kind = KINDS[int(rng.integers(0, len(KINDS)))]
            obs_in = st.obs.copy()
            if ep % 2 == 1:
                obs_in[:7] += rng.normal(0.0, 0.02, size=7)
                obs_in[7:14] += rng.normal(0.0, 0.06, size=7)
                obs_in[14:20] += rng.normal(0.0, 0.005, size=6)
            u = ctrl.analytic_action(st.obs, kind, b_scales)
            X.append(pusher_skill_features(obs_in, kind, b_scales))
            Y.append(u)
            st.obs = model.step_obs(st.obs, u)
            if len(X) >= n_samples:
                break
    X_arr = np.asarray(X, dtype=np.float32)
    Y_arr = np.asarray(Y, dtype=np.float32)
    pol = distill_fast_skill(
        X_arr,
        Y_arr,
        mode="continuous",
        out_scale=model.u_max,
        hidden=hidden,
        steps=steps,
        seed=seed,
    )
    preds = np.stack([pol.act(x) for x in X_arr[:2000]], axis=0)
    mae = float(np.mean(np.abs(preds - Y_arr[:2000])))
    t0 = time.perf_counter()
    for i in range(2000):
        pol.act(X_arr[i])
    ms_step = (time.perf_counter() - t0) * 1000.0 / 2000.0
    return pol, {"samples": len(X_arr), "mae": round(mae, 4), "ms_per_step": round(ms_step, 4)}


def main() -> int:
    t0 = time.perf_counter()
    skill, sstats = distill_pusher_push_skill(rounds=32, seed=42)
    skill.save("artifacts/pusher/push_skill.json")
    print(
        f"Distilled 7-DOF Pusher SAC-MBPO Skill ({time.perf_counter() - t0:.1f}s) -> "
        f"artifacts/pusher/push_skill.json | best_eval={sstats.get('best_eval_score', sstats.get('best_eval', 0.0)):.1f} | "
        f"{sstats.get('ms_per_step', 0.0):.4f} ms/step"
    )

    t1 = time.perf_counter()
    model = distill_pusher_world(episodes=70, steps_per_ep=100, seed=42, push_skill=skill)
    model.save("artifacts/pusher/distilled_world.json")
    st = model.random_situation(0, "level")
    tb = time.perf_counter()
    u0 = np.zeros(ACT_DIM, dtype=np.float64)
    for _ in range(10_000):
        st.obs = model.step_obs(st.obs, u0)
    fps = 10_000 / max(time.perf_counter() - tb, 1e-9)
    print(
        f"Distilled 7-DOF Block Pusher ({time.perf_counter() - t1:.2f}s) -> "
        f"artifacts/pusher/distilled_world.json | modes={sorted(model.hybrid._W)} | {fps:,.0f} fps ({fps / 20.0:,.0f}x)"
    )

    t2 = time.perf_counter()
    fast, fstats = distill_pusher_fast_skill(model, skill, seed=42)
    fast.save("artifacts/pusher/fast_skill.json")
    print(
        f"Distilled 7-DOF Pusher Fast Skill ({time.perf_counter() - t2:.2f}s) -> "
        f"artifacts/pusher/fast_skill.json | MAE={fstats['mae']:.4f} | {fstats['ms_per_step']:.4f} ms/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
