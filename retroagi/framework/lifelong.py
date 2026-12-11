"""Closed-loop lifelong Stage 1 refinement (domain-agnostic, zero domain imports).

Turns RetroAGI's one-shot distillation funnel into a self-correcting lifelong
loop when the deployed agent encounters an unmodeled real-world regime shift
(e.g., actuator polarity reversal, severe mass/gravity/damping shift, or new
dynamics regime):

  1. ``SurpriseMonitor`` tracks real-vs-platonic 1-step prediction residuals
     in O(1) pure NumPy and triggers when the rolling residual exceeds
     ``threshold_ratio * baseline_err``.
  2. ``refine_sparse_ode`` / ``refine_hybrid_ode`` incrementally re-distill the
     fast compiled Stage 1 world model from the buffered surprising transitions
     in milliseconds (zero PyTorch required).
  3. ``run_lifelong_adaptation`` orchestrates:
        deploy (frozen) -> detect surprise -> refine Stage 1 world ->
        fast Stage 2 adaptation inside the updated block world -> re-deploy.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .world_distill import HybridODEModel, InteractionRuleSpec, SparseODEModel, distill_sparse_ode


@dataclass
class SurpriseTransition:
    """One buffered real-world transition recorded during surprise monitoring."""

    x: np.ndarray
    u: np.ndarray
    dy: np.ndarray
    mode: int = 0
    reward: float = 0.0


class SurpriseMonitor:
    """Online real-vs-platonic residual tracker that detects regime shifts and
    buffers surprising transitions for incremental Stage 1 re-distillation."""

    def __init__(
        self,
        *,
        baseline_err: float = 0.05,
        threshold_ratio: float = 3.0,
        window: int = 25,
        min_buffer: int = 40,
        max_buffer: int = 2000,
    ):
        self.baseline_err = float(max(baseline_err, 1e-4))
        self.threshold_ratio = float(threshold_ratio)
        self.window = int(max(1, window))
        self.min_buffer = int(max(1, min_buffer))
        self.max_buffer = int(max(min_buffer, max_buffer))
        self._recent: Deque[float] = deque(maxlen=self.window)
        self._buffer: Deque[SurpriseTransition] = deque(maxlen=self.max_buffer)
        self.total_steps: int = 0
        self.triggered_step: Optional[int] = None
        self.peak_window_err: float = 0.0

    def observe(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dy_true: np.ndarray,
        dy_pred: np.ndarray,
        *,
        mode: int = 0,
        reward: float = 0.0,
    ) -> Tuple[float, bool]:
        """Record one real transition and return ``(step_err, is_surprised)``."""
        x_a = np.asarray(x, dtype=np.float64).reshape(-1)
        u_a = np.asarray(u, dtype=np.float64).reshape(-1)
        dy_t = np.asarray(dy_true, dtype=np.float64).reshape(-1)
        dy_p = np.asarray(dy_pred, dtype=np.float64).reshape(-1)
        err = float(np.mean(np.abs(dy_t - dy_p)))
        self.total_steps += 1
        self._recent.append(err)
        self._buffer.append(
            SurpriseTransition(x=x_a, u=u_a, dy=dy_t, mode=int(mode), reward=float(reward))
        )

        win_err = float(np.mean(self._recent))
        if win_err > self.peak_window_err:
            self.peak_window_err = win_err
        surprised = (
            len(self._buffer) >= self.min_buffer
            and len(self._recent) >= min(self.window, self.min_buffer)
            and win_err > self.threshold_ratio * self.baseline_err
        )
        if surprised and self.triggered_step is None:
            self.triggered_step = self.total_steps
        return err, surprised

    @property
    def window_err(self) -> float:
        return float(np.mean(self._recent)) if self._recent else 0.0

    @property
    def buffer(self) -> List[SurpriseTransition]:
        return list(self._buffer)

    def clear_trigger(self, new_baseline: Optional[float] = None) -> None:
        if new_baseline is not None:
            self.baseline_err = float(max(new_baseline, 1e-4))
        self._recent.clear()
        self.triggered_step = None


def refine_sparse_ode(
    base_ode: SparseODEModel,
    transitions: List[SurpriseTransition],
    *,
    trig_dims: Tuple[int, ...] = (0,),
    search_freq: bool = False,
    threshold: float = 1e-3,
) -> Tuple[SparseODEModel, dict]:
    """Incrementally re-distill a ``SparseODEModel`` from buffered real-world
    surprising transitions (pure NumPy, milliseconds)."""
    t0 = time.perf_counter()
    X = np.stack([tr.x for tr in transitions], axis=0)
    U = np.stack([tr.u for tr in transitions], axis=0)
    dY = np.stack([tr.dy for tr in transitions], axis=0)

    before_preds = np.stack([base_ode.predict_delta(X[i], U[i]) for i in range(len(X))], axis=0)
    before_mae = float(np.mean(np.abs(before_preds - dY)))

    refined = distill_sparse_ode(
        X, U, dY, trig_dims=trig_dims, search_freq=search_freq, threshold=threshold
    )
    after_preds = np.stack([refined.predict_delta(X[i], U[i]) for i in range(len(X))], axis=0)
    after_mae = float(np.mean(np.abs(after_preds - dY)))

    return refined, {
        "n_transitions": len(transitions),
        "before_mae": round(before_mae, 6),
        "after_mae": round(after_mae, 6),
        "error_reduction_x": round(before_mae / max(after_mae, 1e-9), 2),
        "refine_s": round(time.perf_counter() - t0, 4),
        "equations": refined.active_equations(),
    }


def refine_hybrid_ode(
    base_model: HybridODEModel,
    transitions: List[SurpriseTransition],
    *,
    reg: float = 1e-2,
    threshold: float = 1e-4,
    prior_weight: float = 0.05,
) -> Tuple[HybridODEModel, dict]:
    """Incrementally re-distill a multi-regime ``HybridODEModel`` from buffered
    surprising transitions, preserving unvisited modes from ``base_model`` and
    using gentle ridge anchoring toward the prior weights for numerical stability."""
    t0 = time.perf_counter()
    Phi = np.stack(
        [np.concatenate([tr.x, tr.u, np.array([1.0], dtype=np.float64)]) for tr in transitions],
        axis=0,
    )
    dY = np.stack([tr.dy for tr in transitions], axis=0)
    modes = np.array([tr.mode for tr in transitions], dtype=np.int64)

    before_preds = np.stack(
        [
            base_model.predict_delta(
                Phi[i],
                int(modes[i]) if int(modes[i]) in base_model._W else next(iter(base_model._W)),
            )
            for i in range(len(Phi))
        ],
        axis=0,
    )
    before_mae = float(np.mean(np.abs(before_preds - dY)))

    # Fit per-mode updates anchored gently to base_model._W so rare features never blow up.
    new_W: Dict[int, np.ndarray] = {m: w.copy() for m, w in base_model._W.items()}
    feat_dim = Phi.shape[1]
    eye = np.eye(feat_dim, dtype=np.float64)
    for m in sorted(set(int(v) for v in modes)):
        mask = modes == m
        if int(mask.sum()) < max(4, feat_dim // 4):
            continue
        Pm = Phi[mask]
        Ym = dY[mask]
        W_prior = base_model._W.get(m, np.zeros((feat_dim, dY.shape[1]), dtype=np.float64))
        # Solve (Pm^T Pm + (reg + prior_weight) I) W = Pm^T Ym + prior_weight W_prior
        lhs = Pm.T @ Pm + (reg + prior_weight) * eye
        rhs = Pm.T @ Ym + prior_weight * W_prior
        Wm = np.linalg.solve(lhs, rhs)
        Wm[np.abs(Wm) < threshold] = 0.0
        new_W[m] = Wm

    refined = HybridODEModel(
        mode_coefs={m: w.tolist() for m, w in new_W.items()},
        default_mode=base_model.default_mode,
    )
    after_preds = np.stack(
        [
            refined.predict_delta(
                Phi[i], int(modes[i]) if int(modes[i]) in refined._W else next(iter(refined._W))
            )
            for i in range(len(Phi))
        ],
        axis=0,
    )
    after_mae = float(np.mean(np.abs(after_preds - dY)))
    return refined, {
        "n_transitions": len(transitions),
        "modes_updated": sorted(set(int(v) for v in modes)),
        "before_mae": round(before_mae, 6),
        "after_mae": round(after_mae, 6),
        "error_reduction_x": round(before_mae / max(after_mae, 1e-9), 2),
        "refine_s": round(time.perf_counter() - t0, 4),
    }


@dataclass
class LifelongReport:
    """Audit report from one closed-loop surprise-triggered adaptation cycle."""

    triggered: bool
    triggered_step: Optional[int]
    baseline_err: float
    peak_window_err: float
    before_metrics: dict = field(default_factory=dict)
    refine_metrics: dict = field(default_factory=dict)
    adapt_s: float = 0.0
    after_metrics: dict = field(default_factory=dict)


def run_lifelong_cycle(
    *,
    monitor: SurpriseMonitor,
    eval_before_fn: Callable[[SurpriseMonitor], dict],
    refine_and_adapt_fn: Callable[[List[SurpriseTransition]], Tuple[dict, object]],
    eval_after_fn: Callable[[object], dict],
) -> LifelongReport:
    """Execute one complete closed-loop lifelong refinement cycle:
    1. Deploy frozen agent while ``monitor`` measures real-vs-platonic surprise.
    2. If surprise triggers, refine Stage 1 world model & adapt Stage 2 inside it.
    3. Re-deploy the adapted agent and report before/after performance.
    """
    before = eval_before_fn(monitor)
    triggered = monitor.triggered_step is not None
    if not triggered:
        return LifelongReport(
            triggered=False,
            triggered_step=None,
            baseline_err=monitor.baseline_err,
            peak_window_err=round(monitor.peak_window_err, 6),
            before_metrics=before,
        )

    t0 = time.perf_counter()
    refine_metrics, adapted_artifacts = refine_and_adapt_fn(monitor.buffer)
    adapt_s = time.perf_counter() - t0
    after = eval_after_fn(adapted_artifacts)
    return LifelongReport(
        triggered=True,
        triggered_step=monitor.triggered_step,
        baseline_err=monitor.baseline_err,
        peak_window_err=round(monitor.peak_window_err, 6),
        before_metrics=before,
        refine_metrics=refine_metrics,
        adapt_s=round(adapt_s, 2),
        after_metrics=after,
    )


# ---------------------------------------------------------------------------
# Lifelong Visual Rule Refinement (Pixel-World Surprise & Online Rule Update)
# ---------------------------------------------------------------------------


@dataclass
class VisualContactEvent:
    """One real-world object-contact observation in a raw-RGB pixel world."""

    rgb: Tuple[float, float, float]
    predicted_kind: int  # -1=hazard, +1=collectible, 0=unknown
    reward: float
    died: bool


class VisualSurpriseMonitor:
    """Detects contact-rule contradictions in raw-RGB pixel worlds — e.g., an
    unseen enemy color causing death, or a mid-game wave/power-up polarity flip
    where hazards and collectibles swap roles."""

    def __init__(self, *, min_contradictions: int = 3, max_events: int = 500):
        self.min_contradictions = int(max(1, min_contradictions))
        self.max_events = int(max(min_contradictions, max_events))
        self.events: Deque[VisualContactEvent] = deque(maxlen=self.max_events)
        self.contradictions: int = 0
        self.total_contacts: int = 0
        self.triggered_contact: Optional[int] = None

    @staticmethod
    def _is_contradiction(predicted_kind: int, reward: float, died: bool) -> bool:
        if died and predicted_kind != -1:
            return True
        if (reward > 0.0 and not died) and predicted_kind != 1:
            return True
        return False

    def observe_contact(
        self,
        rgb: Tuple[float, float, float],
        predicted_kind: int,
        *,
        reward: float = 0.0,
        died: bool = False,
    ) -> bool:
        """Record one contact outcome and return whether lifelong visual
        rule refinement should trigger."""
        self.total_contacts += 1
        ev = VisualContactEvent(
            rgb=(float(rgb[0]), float(rgb[1]), float(rgb[2])),
            predicted_kind=int(predicted_kind),
            reward=float(reward),
            died=bool(died),
        )
        self.events.append(ev)
        if self._is_contradiction(ev.predicted_kind, ev.reward, ev.died):
            self.contradictions += 1
            if self.contradictions >= self.min_contradictions and self.triggered_contact is None:
                self.triggered_contact = self.total_contacts
        return self.triggered_contact is not None


def _rgb_dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return float((abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])) / 3.0)


def refine_interaction_world(
    base_spec: InteractionRuleSpec,
    events: List[VisualContactEvent],
    *,
    rgb_tol: float = 36.0,
) -> Tuple[InteractionRuleSpec, dict]:
    """Incrementally refine an ``InteractionRuleSpec`` from buffered real-world
    visual contact events: registers newly discovered hazard/collectible colors
    and flips polarity for colors whose observed outcomes reversed (pure NumPy,
    sub-millisecond)."""
    t0 = time.perf_counter()
    # Cluster observed contact RGBs greedily within rgb_tol.
    clusters: List[dict] = []
    for ev in events:
        if not ev.died and ev.reward <= 0.0:
            continue
        matched = None
        for cl in clusters:
            if _rgb_dist(ev.rgb, cl["rgb"]) < rgb_tol:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "rgbs": [ev.rgb],
                    "rgb": ev.rgb,
                    "deaths": int(ev.died),
                    "rewards": int(ev.reward > 0 and not ev.died),
                }
            )
        else:
            matched["rgbs"].append(ev.rgb)
            arr = np.asarray(matched["rgbs"], dtype=np.float64)
            matched["rgb"] = (
                float(arr[:, 0].mean()),
                float(arr[:, 1].mean()),
                float(arr[:, 2].mean()),
            )
            matched["deaths"] += int(ev.died)
            matched["rewards"] += int(ev.reward > 0 and not ev.died)

    hazards = list(base_spec.hazard_rgbs)
    collectibles = list(base_spec.collectible_rgbs)
    flipped_to_hazard = 0
    flipped_to_collectible = 0
    added_novel = 0

    for cl in clusters:
        rgb = cl["rgb"]
        is_haz = cl["deaths"] >= cl["rewards"]
        in_haz = [i for i, h in enumerate(hazards) if _rgb_dist(h, rgb) < rgb_tol]
        in_col = [i for i, c in enumerate(collectibles) if _rgb_dist(c, rgb) < rgb_tol]
        if is_haz:
            if in_col:
                collectibles = [c for i, c in enumerate(collectibles) if i not in in_col]
                flipped_to_hazard += 1
            if not in_haz:
                hazards.append(rgb)
                if not in_col:
                    added_novel += 1
        else:
            if in_haz:
                hazards = [h for i, h in enumerate(hazards) if i not in in_haz]
                flipped_to_collectible += 1
            if not in_col:
                collectibles.append(rgb)
                if not in_haz:
                    added_novel += 1

    refined = InteractionRuleSpec(
        background=base_spec.background.copy(),
        lane_bands=list(base_spec.lane_bands),
        lane_speeds=list(base_spec.lane_speeds),
        play_x_min=base_spec.play_x_min,
        play_x_max=base_spec.play_x_max,
        agent_rgb=base_spec.agent_rgb,
        agent_speed_x=base_spec.agent_speed_x,
        hazard_rgbs=hazards,
        collectible_rgbs=collectibles,
        reward_value=base_spec.reward_value,
        object_width=base_spec.object_width,
    )
    return refined, {
        "events_processed": len(events),
        "clusters": len(clusters),
        "flipped_to_hazard": flipped_to_hazard,
        "flipped_to_collectible": flipped_to_collectible,
        "added_novel": added_novel,
        "n_hazards": len(hazards),
        "n_collectibles": len(collectibles),
        "refine_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


class EdgeLifelongAdapter:
    """Zero-PyTorch real-time surprise monitor & millisecond online dynamics
    refiner for deployed hybrid-ODE robot controllers (``unitree_go2``,
    ``franka_panda``, or any domain exposing ``model.hybrid`` & ``online.rls``).

    Runs strictly in pure NumPy at every control step:
      1. Computes 1-step dynamics prediction residual against ``ctrl.model``.
      2. When a physical fault / regime shift triggers ``SurpriseMonitor``
         (e.g., broken leg actuator, sudden heavy payload, torque droop):
           - Refines ``ctrl.model.hybrid`` in milliseconds via ``refine_hybrid_ode``.
           - Widens passive RLS bounds & boosts covariance for rapid gain recovery.
           - Returns a tightened Layer-2 ``risk_scale`` (< 1.0) during recovery.
    """

    def __init__(
        self,
        model,
        *,
        act_dim: int,
        baseline_err: Optional[float] = None,
        threshold_ratio: float = 1.65,
        window: int = 16,
        min_buffer: int = 24,
        warmup_steps: int = 20,
        rls_fault_bounds: Tuple[float, float] = (0.42, 1.48),
        prior_weight: float = 0.08,
        cooldown_steps: int = 35,
    ):
        self.model = model
        self.act_dim = int(act_dim)
        self.auto_baseline = baseline_err is None
        self.warmup_steps = int(warmup_steps)
        self.rls_fault_bounds = (float(rls_fault_bounds[0]), float(rls_fault_bounds[1]))
        self.prior_weight = float(prior_weight)
        self.cooldown_steps = int(cooldown_steps)
        self.monitor = SurpriseMonitor(
            baseline_err=float(baseline_err) if baseline_err is not None else 0.05,
            threshold_ratio=threshold_ratio,
            window=window,
            min_buffer=min_buffer,
        )
        self._warmup_errs: List[float] = []
        self._prev_obs: Optional[np.ndarray] = None
        self._prev_u: Optional[np.ndarray] = None
        self._last_refine_step: int = -10_000
        self.refinements: int = 0
        self.last_refine_info: Optional[dict] = None
        self.risk_scale: float = 1.0
        self.fault_active: bool = False

    def reset(self) -> None:
        self._prev_obs = None
        self._prev_u = None
        self._warmup_errs.clear()
        self.monitor._recent.clear()
        self.monitor._buffer.clear()
        self.monitor.total_steps = 0
        self.monitor.triggered_step = None
        self.monitor.peak_window_err = 0.0
        self._last_refine_step = -10_000
        self.refinements = 0
        self.last_refine_info = None
        self.risk_scale = 1.0
        self.fault_active = False

    def _boost_controller_rls(
        self, ctrl, recent_trs: Optional[List[SurpriseTransition]] = None
    ) -> None:
        online = getattr(ctrl, "online", None)
        rls = getattr(online, "rls", None) if online is not None else None
        if rls is None or not hasattr(rls, "channels"):
            return
        lo, hi = self.rls_fault_bounds
        # Delay-invariant per-joint efficiency ratio from recent surprising transitions
        n_ch = len(rls.channels)
        gain_est = np.ones(n_ch, dtype=np.float64)
        if recent_trs and len(recent_trs) >= 8:
            # Estimate observed vs nominal velocity-change energy (invariant to 20-40ms lag)
            dy_t = np.stack([tr.dy for tr in recent_trs], axis=0)
            dy_p = np.stack([self.model.step(tr.x, tr.u) - tr.x for tr in recent_trs], axis=0)
            # Match actuator-velocity block if obs has [q(d), qd(d), ...] (e.g. Franka d=7)
            if dy_t.shape[1] >= 2 * n_ch:
                vt = np.mean(np.abs(dy_t[:, n_ch : 2 * n_ch]), axis=0)
                vp = np.mean(np.abs(dy_p[:, n_ch : 2 * n_ch]), axis=0)
                ratio = np.where(vp > 1e-3, vt / np.maximum(vp, 1e-4), 1.0)
                gain_est = np.clip(ratio, lo, hi)
        for j, ch in enumerate(rls.channels):
            if hasattr(ch, "lo") and ch.lo is not None:
                ch.lo = np.full_like(ch.lo, lo, dtype=np.float64)
            if hasattr(ch, "hi") and ch.hi is not None:
                ch.hi = np.full_like(ch.hi, hi, dtype=np.float64)
            if hasattr(ch, "P"):
                ch.P = np.maximum(ch.P, 0.25 * np.eye(ch.P.shape[0], dtype=np.float64))
            if hasattr(ch, "theta") and gain_est[j] < 0.85:
                ch.theta[0] = float(np.clip(min(float(ch.theta[0]), float(gain_est[j])), lo, hi))

    def step(self, obs: np.ndarray, u: np.ndarray, ctrl=None) -> dict:
        """Observe current ``obs`` and action ``u`` (call right after reading obs
        and before/after applying action). Triggers live pure-NumPy refinement
        when residual surprise exceeds threshold."""
        obs_a = np.asarray(obs, dtype=np.float64).ravel()
        u_a = np.asarray(u, dtype=np.float64).ravel()[: self.act_dim]
        refined_now = False
        step_err = 0.0

        if self._prev_obs is not None and self._prev_u is not None:
            pred_next = self.model.step(self._prev_obs, self._prev_u)
            dy_true = obs_a - self._prev_obs
            dy_pred = pred_next - self._prev_obs
            mode = int(self.model.mode(self._prev_obs)) if hasattr(self.model, "mode") else 0

            if self.auto_baseline and len(self._warmup_errs) < self.warmup_steps:
                step_err = float(np.mean(np.abs(dy_true - dy_pred)))
                self._warmup_errs.append(step_err)
                if len(self._warmup_errs) == self.warmup_steps:
                    # Set robust baseline from nominal initial operation
                    self.monitor.baseline_err = float(
                        max(1e-3, np.median(self._warmup_errs) * 1.15)
                    )
            else:
                step_err, surprised = self.monitor.observe(
                    self._prev_obs,
                    self._prev_u,
                    dy_true,
                    dy_pred,
                    mode=mode,
                )
                if surprised:
                    self.fault_active = True
                    self.risk_scale = 0.50
                    if self.monitor.total_steps - self._last_refine_step >= self.cooldown_steps:
                        recent_trs = self.monitor.buffer[-max(32, self.monitor.min_buffer) :]
                        new_hybrid, info = refine_hybrid_ode(
                            self.model.hybrid,
                            recent_trs,
                            prior_weight=self.prior_weight,
                        )
                        if ctrl is not None:
                            # Keep ctrl.online anchored to nominal dynamics so RLS measures
                            # true torque droop (b_scales < 1) and actively compensates it!
                            self._boost_controller_rls(ctrl, recent_trs)
                        self.model.hybrid = new_hybrid
                        self.refinements += 1
                        self._last_refine_step = self.monitor.total_steps
                        self.last_refine_info = info
                        self.monitor.clear_trigger(
                            new_baseline=max(
                                self.monitor.baseline_err, float(info["after_mae"]) * 1.25
                            )
                        )
                        refined_now = True
                elif self.fault_active:
                    # Relax conservative risk scale smoothly once residuals settle
                    self.risk_scale = min(1.0, self.risk_scale + 0.02)

        self._prev_obs = obs_a.copy()
        self._prev_u = u_a.copy()
        return {
            "step_err": round(step_err, 5),
            "window_err": round(self.monitor.window_err, 5),
            "baseline_err": round(self.monitor.baseline_err, 5),
            "fault_active": self.fault_active,
            "refined_now": refined_now,
            "refinements": self.refinements,
            "risk_scale": round(self.risk_scale, 3),
        }
