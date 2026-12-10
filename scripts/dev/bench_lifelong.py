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

from retroagi.domains.asterix.controller import Controller as AsterixController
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
    VisualSurpriseMonitor,
    refine_hybrid_ode,
    refine_interaction_world,
    refine_sparse_ode,
    run_lifelong_cycle,
)
from retroagi.framework.world_distill import (
    CompiledInteractionWorld,
    HybridODEModel,
    InteractionRuleSpec,
    SparseODEModel,
    extract_interaction_entities,
)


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


def bench_visual_rule_flip() -> dict:
    """Benchmark 3: Raw-RGB multi-lane pixel world undergoing a mid-game
    hazard/collectible color polarity flip PLUS a brand-new unseen hazard RGB."""
    base_spec = InteractionRuleSpec(
        background=np.zeros((210, 160, 3), dtype=np.uint8),
        lane_bands=[(24 + i * 20, 40 + i * 20) for i in range(8)],
        lane_speeds=[2.0 if i % 2 == 0 else -2.0 for i in range(8)],
        play_x_min=10,
        play_x_max=150,
        agent_rgb=(182.0, 182.0, 42.0),
        agent_speed_x=4.0,
        hazard_rgbs=[(210.0, 60.0, 60.0)],  # originally RED = hazard
        collectible_rgbs=[(60.0, 200.0, 60.0)],  # originally GREEN = collectible
        reward_value=50.0,
        object_width=10.0,
    )
    # Shifted real RGB world: RED becomes collectible, GREEN becomes lethal hazard, + novel CYAN hazard!
    shifted_spec = InteractionRuleSpec(
        background=base_spec.background.copy(),
        lane_bands=base_spec.lane_bands,
        lane_speeds=base_spec.lane_speeds,
        play_x_min=base_spec.play_x_min,
        play_x_max=base_spec.play_x_max,
        agent_rgb=base_spec.agent_rgb,
        agent_speed_x=base_spec.agent_speed_x,
        hazard_rgbs=[(60.0, 200.0, 60.0), (40.0, 210.0, 220.0)],
        collectible_rgbs=[(210.0, 60.0, 60.0)],
        reward_value=50.0,
        object_width=10.0,
    )

    def render_rgb(st, spec: InteractionRuleSpec) -> np.ndarray:
        img = np.zeros((210, 160, 3), dtype=np.uint8)
        y0, y1 = spec.lane_bands[st.agent_lane]
        ax = int(np.clip(round(st.agent_x), 8, 151))
        img[y0 + 2 : y1 - 2, max(0, ax - 4) : min(160, ax + 5)] = np.array(spec.agent_rgb, dtype=np.uint8)
        for li, objs in enumerate(st.lane_objs):
            ly0, ly1 = spec.lane_bands[li]
            for ox, ok in objs:
                cx = int(np.clip(round(ox), 6, 153))
                if ok < 0:
                    rgb = spec.hazard_rgbs[li % len(spec.hazard_rgbs)]
                else:
                    rgb = spec.collectible_rgbs[0]
                img[ly0 + 3 : ly1 - 3, max(0, cx - 4) : min(160, cx + 5)] = np.array(rgb, dtype=np.uint8)
        return img

    def rollout_on_shifted(perceived_spec: InteractionRuleSpec, mon: VisualSurpriseMonitor | None, n_eps: int = 10) -> dict:
        real_eng = CompiledInteractionWorld(shifted_spec)
        ctrl = AsterixController(perceived_spec, fast_skill=None)
        from retroagi.domains.asterix.controller import Choice

        scores, lens = [], []
        for ep in range(n_eps):
            st = real_eng.random_situation(ep * 13 + 5, "level")
            ctrl.start(Choice("seek", 5), st)
            for t in range(200):
                frame = render_rgb(st, shifted_spec)
                agent_pos, perc_objs = extract_interaction_entities(frame, perceived_spec)
                # Build perceived state strictly from raw RGB frame using perceived_spec!
                perc_st = st.copy()
                if agent_pos is not None:
                    perc_st.agent_x, perc_st.agent_lane = agent_pos
                perc_st.lane_objs = tuple(tuple(row) for row in perc_objs)
                if ctrl.event is not None:
                    ctrl.start(Choice("seek", 5), perc_st)
                act = ctrl.press(perc_st)
                # Identify any real contact RGB for VisualSurpriseMonitor if contact happens on this step.
                near_rgb, near_pred = None, 0
                for ox, ok in st.lane_objs[st.agent_lane]:
                    if abs(ox - st.agent_x) <= 13.0:
                        near_rgb = (
                            shifted_spec.hazard_rgbs[st.agent_lane % len(shifted_spec.hazard_rgbs)]
                            if ok < 0
                            else shifted_spec.collectible_rgbs[0]
                        )
                        # What did perceived_spec predict for this RGB?
                        near_pred = 0
                        for h_rgb in perceived_spec.hazard_rgbs:
                            if np.abs(np.array(near_rgb) - np.array(h_rgb)).mean() < 36.0:
                                near_pred = -1
                        for c_rgb in perceived_spec.collectible_rgbs:
                            if np.abs(np.array(near_rgb) - np.array(c_rgb)).mean() < 36.0:
                                near_pred = 1
                        break
                died, gained = real_eng.step(st, act)
                if mon is not None and near_rgb is not None and (died or gained > 0.0):
                    mon.observe_contact(near_rgb, near_pred, reward=gained, died=died)
                if died:
                    break
            scores.append(float(st.score))
            lens.append(int(st.step_count))
        return {
            "mean_score": round(float(np.mean(scores)), 1),
            "mean_frames": round(float(np.mean(lens)), 1),
        }

    mon = VisualSurpriseMonitor(min_contradictions=3)
    before = rollout_on_shifted(base_spec, mon, n_eps=10)
    refined_spec, rstats = refine_interaction_world(base_spec, list(mon.events))
    after = rollout_on_shifted(refined_spec, None, n_eps=10)
    return {
        "triggered": mon.triggered_contact is not None,
        "triggered_contact": mon.triggered_contact,
        "contradictions": mon.contradictions,
        "before_metrics": before,
        "refine_metrics": rstats,
        "after_metrics": after,
    }


if __name__ == "__main__":
    p_res = bench_pendulum_polarity_reversal()
    print("=== Lifelong Benchmark 1: Pendulum-v1 Actuator Reversal + 1.4x Gravity ===")
    print(json.dumps(p_res, indent=2))
    hc_res = bench_half_cheetah_damage()
    print("=== Lifelong Benchmark 2: MuJoCo HalfCheetah-v5 Mechanical Damage ===")
    print(json.dumps(hc_res, indent=2))
    vis_res = bench_visual_rule_flip()
    print("=== Lifelong Benchmark 3: Raw-RGB Visual Rule Polarity Flip + Novel Hazard ===")
    print(json.dumps(vis_res, indent=2))
