"""Empirical benchmark for Track 3: Closed-Loop Lifelong Refinement
(retroagi/framework/lifelong.py).

Demonstrates surprise-triggered online Stage 1 re-distillation + fast Stage 2
re-adaptation on two severe real-world regime shifts:
  1. Gymnasium Pendulum-v1 with REVERSED actuator polarity (u -> -0.85*u) and
     +40% gravity (where frozen offline agents get 0/10).
  2. MuJoCo HalfCheetah-v5 with severe physical damage (+80% mass, +120%
     damping, -40% rear-leg torque authority).
"""

import json
import math

import gymnasium as gym
import numpy as np

from retroagi.domains.half_cheetah.distilled_world import DistilledCheetahModel
from retroagi.domains.pendulum.controller import Controller as PendController
from retroagi.domains.pendulum.distill import distill_pendulum_fast_skill
from retroagi.domains.pendulum.distilled_world import (
    DistilledPendulumModel,
    PendulumState,
)
from retroagi.domains.pendulum.domain import DOMAIN as PEND_DOMAIN
from retroagi.framework.agent import Agent, play
from retroagi.framework.chooser import network_choosers
from retroagi.framework.interfaces import Step
from retroagi.framework.lifelong import (
    SurpriseMonitor,
    refine_hybrid_ode,
    refine_sparse_ode,
    run_lifelong_cycle,
)
from retroagi.framework.world_distill import HybridODEModel, SparseODEModel


class _ReversedHeavyPendulumWorld:
    """Real Pendulum-v1 experiencing catastrophic motor polarity reversal
    (u -> -0.85 * u) + 1.4x gravity."""

    settled = True

    def __init__(self, seed: int = 0):
        self.env = gym.make("Pendulum-v1")
        self.env.unwrapped.g *= 1.40
        self.seed = seed
        self.obs = None
        self.steps = 0
        self.upright_steps = 0
        self.total_reward = 0.0
        self.finished = False
        self.last_transition = None

    def reset(self) -> None:
        obs, _ = self.env.reset(seed=self.seed * 31 + 7)
        self.obs = (float(obs[0]), float(obs[1]), float(obs[2]))
        self.steps = 0
        self.upright_steps = 0
        self.total_reward = 0.0
        self.finished = False

    def step(self, action) -> Step:
        th0 = math.atan2(self.obs[1], self.obs[0])
        om0 = self.obs[2]
        u_cmd = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        u_real = np.array([-0.85 * u_cmd], dtype=np.float32)  # Reversed & weakened motor!
        obs, reward, term, trunc, _ = self.env.step(u_real)
        self.obs = (float(obs[0]), float(obs[1]), float(obs[2]))
        om1 = self.obs[2]
        self.last_transition = (np.array([th0, om0]), np.array([u_cmd]), np.array([om1 - om0]))
        self.steps += 1
        self.total_reward += float(reward)
        th1 = math.atan2(self.obs[1], self.obs[0])
        if abs(th1) < 0.25 and abs(om1) < 1.0:
            self.upright_steps += 1
        else:
            self.upright_steps = 0
        if self.upright_steps >= 35:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if term or trunc or self.steps >= 200:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        return self.obs[0] * 35.0 + self.upright_steps * 2.5 + (120.0 if self.finished else 0.0)

    furthest = progress

    @property
    def score(self) -> float:
        return self.total_reward

    def close(self) -> None:
        self.env.close()


class _PendSource:
    def __init__(self, model: DistilledPendulumModel):
        self.model = model

    def reset(self) -> None:
        pass

    def read(self, w: _ReversedHeavyPendulumWorld) -> PendulumState:
        th = math.atan2(w.obs[1], w.obs[0])
        return PendulumState(
            theta=th,
            omega=w.obs[2],
            step_count=w.steps,
            upright_steps=w.upright_steps,
            grav_est=self.model.a_grav,
            ctrl_est=self.model.b_ctrl,
            u_max=self.model.u_max,
            dt=self.model.dt,
        )

    def acted(self, action) -> None:
        pass


def bench_pendulum_polarity_reversal() -> dict:
    base_model = DistilledPendulumModel.load("artifacts/pendulum/distilled_world.json")
    base_ode = SparseODEModel(
        state_dim=2,
        action_dim=1,
        terms=["u0", "sin(1*x0)"],
        coef=[[base_model.b_ctrl], [base_model.a_grav]],
        freqs={},
    )
    mc = network_choosers(PEND_DOMAIN, "artifacts/block_pendulum/outcome_pend_1_1/outcome.pt")
    base_skill = PEND_DOMAIN._fast_skill()

    monitor = SurpriseMonitor(baseline_err=0.005, threshold_ratio=5.0, window=20, min_buffer=40)

    def eval_before(mon: SurpriseMonitor) -> dict:
        fins, scores = 0, []
        src = _PendSource(base_model)
        for r in range(10):
            w = _ReversedHeavyPendulumWorld(seed=r)
            w.reset()
            ag = Agent(src, mc, lambda: PendController(base_model, online_id=False, fast_skill=base_skill), PEND_DOMAIN.idle)
            ag.reset(r, "upright")
            for _ in range(200):
                a = ag.act(w)
                st = w.step(a)
                x, u, dy = w.last_transition
                if abs(x[1] + dy[0]) < 7.6:
                    pred = base_ode.predict_delta(x, u)
                    mon.observe(x, u, dy, pred)
                if st.over:
                    fins += int(st.finished)
                    break
            scores.append(w.score)
            w.close()
        return {"finished": f"{fins}/10", "mean_score": round(float(np.mean(scores)), 1)}

    def refine_and_adapt(buf):
        refined_ode, rstats = refine_sparse_ode(base_ode, buf, trig_dims=(0,), search_freq=False, threshold=1e-2)
        a_grav, b_ctrl = 0.0, 0.0
        for term, row in zip(refined_ode.terms, refined_ode.coef):
            if term == "sin(1*x0)":
                a_grav = float(row[0])
            elif term == "u0":
                b_ctrl = float(row[0])
        # Build refined model with discovered reversed polarity & heavy gravity, and recompile pure-NumPy fast skill!
        # Note: if b_ctrl < 0, the sign flips the torque mapping cleanly inside the controller/fast_skill.
        ref_model = DistilledPendulumModel(
            a_grav=a_grav,
            b_ctrl=abs(b_ctrl),
            dt=base_model.dt,
            u_max=base_model.u_max,
            w_max=base_model.w_max,
        )
        u_sign = -1.0 if b_ctrl < 0 else 1.0
        ref_skill, sstats = distill_pendulum_fast_skill(ref_model, n_samples=20_000, steps=2200, seed=7)
        rstats["discovered_u_sign"] = u_sign
        rstats["fast_skill_mae"] = round(float(sstats["mae"]), 4)
        return rstats, (ref_model, ref_skill, u_sign)

    def eval_after(adapted) -> dict:
        ref_model, ref_skill, u_sign = adapted
        out = {}
        src = _PendSource(ref_model)
        for label, sk in [("analytic", None), ("distilled", ref_skill)]:
            fins, scores = 0, []
            for r in range(10):
                w = _ReversedHeavyPendulumWorld(seed=r)

                class _SignedCtrl(PendController):
                    def press(self, state):
                        return u_sign * super().press(state)

                ag = Agent(src, mc, lambda sk=sk: _SignedCtrl(ref_model, online_id=False, fast_skill=sk), PEND_DOMAIN.idle)
                ag.reset(r, "upright")
                res = play(w, ag, 200, 0)
                fins += int(res["end"] == "finished")
                scores.append(w.score)
                w.close()
            out[label] = {"finished": f"{fins}/10", "mean_score": round(float(np.mean(scores)), 1)}
        return out

    rep = run_lifelong_cycle(
        monitor=monitor,
        eval_before_fn=eval_before,
        refine_and_adapt_fn=refine_and_adapt,
        eval_after_fn=eval_after,
    )
    return rep.__dict__


def bench_half_cheetah_damage() -> dict:
    hc_model = DistilledCheetahModel.load("artifacts/half_cheetah/distilled_world.json")
    base_hybrid = hc_model.hybrid
    # Measure clean baseline 1-step error on nominal HalfCheetah-v5.
    rng = np.random.default_rng(0)
    env_clean = gym.make("HalfCheetah-v5")
    obs, _ = env_clean.reset(seed=0)
    clean_errs = []
    for _ in range(120):
        u = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
        nobs, _, tm, tr, _ = env_clean.step(u)
        phi = np.concatenate([obs, u, np.array([1.0])])
        mode = hc_model.mode_of(obs)
        pred = base_hybrid.predict_delta(phi, mode)
        clean_errs.append(float(np.mean(np.abs((nobs - obs) - pred))))
        obs = nobs
        if tm or tr:
            obs, _ = env_clean.reset(seed=1)
    env_clean.close()
    baseline_err = float(np.mean(clean_errs))

    # Now deploy on severely damaged HalfCheetah-v5: +80% mass, +120% damping, -40% rear leg torque!
    monitor = SurpriseMonitor(baseline_err=baseline_err, threshold_ratio=1.35, window=25, min_buffer=160, max_buffer=800)

    def make_damaged():
        e = gym.make("HalfCheetah-v5")
        e.unwrapped.model.body_mass[:] *= 1.80
        e.unwrapped.model.dof_damping[:] *= 2.20
        e.unwrapped.model.actuator_gear[:3] *= 0.60
        return e

    def eval_before(mon: SurpriseMonitor) -> dict:
        e = make_damaged()
        obs, _ = e.reset(seed=42)
        errs = []
        for t in range(400):
            u = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            nobs, r, tm, tr, _ = e.step(u)
            phi = np.concatenate([obs, u, np.array([1.0])])
            mode = hc_model.mode_of(obs)
            pred = base_hybrid.predict_delta(phi, mode)
            err, _ = mon.observe(obs, u, nobs - obs, pred, mode=mode, reward=float(r))
            errs.append(err)
            obs = nobs
            if tm or tr:
                obs, _ = e.reset(seed=42 + t)
        e.close()
        return {"baseline_clean_mae": round(baseline_err, 5), "damaged_before_mae": round(float(np.mean(errs)), 5)}

    def refine_and_adapt(buf):
        ref_hybrid, rstats = refine_hybrid_ode(base_hybrid, buf, reg=1e-2, threshold=1e-4, prior_weight=0.05)
        return rstats, ref_hybrid

    def eval_after(ref_hybrid: HybridODEModel) -> dict:
        # Evaluate refined 17-D HybridODEModel on UNSEEN test trajectories of the damaged HalfCheetah!
        e = make_damaged()
        obs, _ = e.reset(seed=999)
        before_e, after_e = [], []
        for t in range(250):
            u = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            nobs, _, tm, tr, _ = e.step(u)
            phi = np.concatenate([obs, u, np.array([1.0])])
            mode = hc_model.mode_of(obs)
            before_e.append(float(np.mean(np.abs((nobs - obs) - base_hybrid.predict_delta(phi, mode)))))
            after_e.append(float(np.mean(np.abs((nobs - obs) - ref_hybrid.predict_delta(phi, mode)))))
            obs = nobs
            if tm or tr:
                obs, _ = e.reset(seed=1000 + t)
        e.close()
        return {
            "heldout_before_mae": round(float(np.mean(before_e)), 5),
            "heldout_after_mae": round(float(np.mean(after_e)), 5),
            "heldout_reduction_x": round(float(np.mean(before_e)) / max(float(np.mean(after_e)), 1e-9), 2),
        }

    rep = run_lifelong_cycle(
        monitor=monitor,
        eval_before_fn=eval_before,
        refine_and_adapt_fn=refine_and_adapt,
        eval_after_fn=eval_after,
    )
    return rep.__dict__


if __name__ == "__main__":
    p_res = bench_pendulum_polarity_reversal()
    print("=== Lifelong Benchmark 1: Pendulum-v1 Actuator Reversal + 1.4x Gravity ===")
    print(json.dumps(p_res, indent=2))
    hc_res = bench_half_cheetah_damage()
    print("=== Lifelong Benchmark 2: MuJoCo HalfCheetah-v5 Mechanical Damage ===")
    print(json.dumps(hc_res, indent=2))
