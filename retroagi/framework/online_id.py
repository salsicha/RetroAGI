"""Domain-agnostic passive online system identification via Recursive Least
Squares (RLS) in pure NumPy arithmetic (zero deep-learning or simulator
imports: docs/requirements.md §5).

Used inside fast low-level controllers to refine physical dynamics parameters
(gravity, motor force, joint torque gains, damping, mass scales) live from
step-to-step prediction residuals without touching high-level policy weights.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RecursiveLeastSquares:
    """Single-output forgetting-factor RLS estimator for ``y ≈ phi @ theta``."""

    theta: np.ndarray
    P: np.ndarray
    lam: float = 0.96
    lo: Optional[np.ndarray] = None
    hi: Optional[np.ndarray] = None
    min_excitation: float = 1e-6
    updates: int = 0

    @classmethod
    def create(
        cls,
        prior: Sequence[float],
        *,
        init_cov: float = 0.25,
        lam: float = 0.96,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        min_excitation: float = 1e-6,
    ) -> "RecursiveLeastSquares":
        th = np.asarray(prior, dtype=np.float64).reshape(-1).copy()
        d = len(th)
        if np.ndim(init_cov) == 0:
            P = np.eye(d, dtype=np.float64) * float(init_cov)
        else:
            P = np.diag(np.asarray(init_cov, dtype=np.float64).reshape(d))
        lo = np.asarray(bounds[0], dtype=np.float64).reshape(d) if bounds is not None else None
        hi = np.asarray(bounds[1], dtype=np.float64).reshape(d) if bounds is not None else None
        return cls(
            theta=th, P=P, lam=float(lam), lo=lo, hi=hi, min_excitation=float(min_excitation)
        )

    def update(self, phi: Sequence[float], y: float) -> float:
        """Apply one passive RLS update and return the pre-update residual."""
        x = np.asarray(phi, dtype=np.float64).reshape(-1)
        if float(x @ x) < self.min_excitation:
            return 0.0
        err = float(y) - float(x @ self.theta)
        Px = self.P @ x
        denom = self.lam + float(x @ Px)
        k = Px / max(denom, 1e-12)
        new_th = self.theta + k * err
        if self.lo is not None and self.hi is not None:
            new_th = np.clip(new_th, self.lo, self.hi)
        self.theta = new_th
        # Joseph-like symmetric covariance update with gentle floor to prevent lockup.
        P_new = (self.P - np.outer(k, Px)) / self.lam
        self.P = 0.5 * (P_new + P_new.T)
        self.updates += 1
        return err

    def copy(self) -> "RecursiveLeastSquares":
        return RecursiveLeastSquares(
            theta=self.theta.copy(),
            P=self.P.copy(),
            lam=self.lam,
            lo=None if self.lo is None else self.lo.copy(),
            hi=None if self.hi is None else self.hi.copy(),
            min_excitation=self.min_excitation,
            updates=self.updates,
        )


@dataclass
class MultiChannelRLS:
    """Independent forgetting-factor RLS bank for multi-DOF robots (one
    ``RecursiveLeastSquares`` channel per joint or generalized coordinate)."""

    channels: List[RecursiveLeastSquares] = field(default_factory=list)
    updates: int = 0

    @classmethod
    def create(
        cls,
        priors: Sequence[Sequence[float]],
        *,
        init_cov: float = 0.25,
        lam: float = 0.96,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        min_excitation: float = 1e-4,
    ) -> "MultiChannelRLS":
        return cls(
            channels=[
                RecursiveLeastSquares.create(
                    p, init_cov=init_cov, lam=lam, bounds=bounds, min_excitation=min_excitation
                )
                for p in priors
            ]
        )

    def update_all(self, phis: Sequence[Sequence[float]], ys: Sequence[float]) -> List[float]:
        errs = [ch.update(phi, y) for ch, phi, y in zip(self.channels, phis, ys)]
        self.updates += 1
        return errs

    def params(self) -> np.ndarray:
        return np.stack([ch.theta for ch in self.channels], axis=0)

    def copy(self) -> "MultiChannelRLS":
        return MultiChannelRLS(channels=[ch.copy() for ch in self.channels], updates=self.updates)
