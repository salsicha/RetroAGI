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

from .world_distill import HybridODEModel, SparseODEModel, distill_sparse_ode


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
        self._buffer.append(SurpriseTransition(x=x_a, u=u_a, dy=dy_t, mode=int(mode), reward=float(reward)))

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

    refined = distill_sparse_ode(X, U, dY, trig_dims=trig_dims, search_freq=search_freq, threshold=threshold)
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
            base_model.predict_delta(Phi[i], int(modes[i]) if int(modes[i]) in base_model._W else next(iter(base_model._W)))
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
            refined.predict_delta(Phi[i], int(modes[i]) if int(modes[i]) in refined._W else next(iter(refined._W)))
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
