"""Generic Stage 1 AI World Distillation primitives (retroagi/framework):

1. ``SparseODEModel`` + ``distill_sparse_ode``: SINDy-style sparse symbolic
   system identification (Sequentially Thresholded Least Squares over
   polynomial, trigonometric, and control basis functions with automatic
   frequency search) for continuous-physics domains.
2. ``PixelLayout`` + ``discover_pixel_layout`` + ``extract_pixel_entities``:
   unsupervised raw-RGB-screen background/playfield/entity discovery and
   action-correlated agent identification for 2D visual environments with
   zero game-memory reads.

Pure Python and NumPy only — zero deep-learning libraries and zero domain
imports.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ── 1. Sparse symbolic ODE identification (SINDy / STLSQ) ────────────────────


@dataclass
class SparseODEModel:
    """Identified discrete-time continuous dynamics ``dX = Phi(x, u) @ coef``
    where ``terms`` names each active symbolic basis function."""

    state_dim: int
    action_dim: int
    terms: List[str]  # e.g. ["1", "x0", "x1", "u0", "cos(3.0*x0)", "sin(1.0*x0)"]
    coef: List[List[float]]  # shape [len(terms), state_dim]
    freqs: Dict[int, float] = field(default_factory=dict)  # dim -> frequency w

    def __post_init__(self) -> None:
        self.freqs = {int(k): float(v) for k, v in self.freqs.items()}
        self._coef_arr = np.asarray(self.coef, dtype=np.float64)

    def eval_basis(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Evaluate every basis term in ``self.terms`` at ``(x, u)``."""
        out = np.empty(len(self.terms), dtype=np.float64)
        for i, name in enumerate(self.terms):
            if name == "1":
                out[i] = 1.0
            elif name.startswith("x") and "*" not in name:
                out[i] = float(x[int(name[1:])])
            elif name.startswith("u") and "*" not in name:
                out[i] = float(u[int(name[1:])])
            elif name.startswith("cos("):
                inside = name[4:-1]
                w_s, x_s = inside.split("*x")
                out[i] = math.cos(float(w_s) * float(x[int(x_s)]))
            elif name.startswith("sin("):
                inside = name[4:-1]
                w_s, x_s = inside.split("*x")
                out[i] = math.sin(float(w_s) * float(x[int(x_s)]))
            elif "*" in name:
                parts = name.split("*")
                val = 1.0
                for p in parts:
                    if p.startswith("x"):
                        val *= float(x[int(p[1:])])
                    elif p.startswith("u"):
                        val *= float(u[int(p[1:])])
                    else:
                        val *= float(p)
                out[i] = val
            else:
                raise ValueError(f"Unknown ODE basis term: {name!r}")
        return out

    def predict_delta(self, x: Sequence[float], u: Sequence[float]) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).reshape(self.state_dim)
        uv = np.asarray(u, dtype=np.float64).reshape(self.action_dim)
        return self.eval_basis(xv, uv) @ self._coef_arr

    def step(self, x: Sequence[float], u: Sequence[float]) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).reshape(self.state_dim)
        return xv + self.predict_delta(xv, u)

    def active_equations(self, tol: float = 1e-6) -> List[str]:
        """Human-readable discovered symbolic equations for each output dim."""
        eqs = []
        for d in range(self._coef_arr.shape[1]):
            parts = []
            for t, c in zip(self.terms, self._coef_arr[:, d]):
                if abs(c) >= tol:
                    parts.append(f"{c:+.6g}*{t}" if t != "1" else f"{c:+.6g}")
            eqs.append(f"dy{d} = " + (" ".join(parts) if parts else "0"))
        return eqs

    def to_dict(self) -> dict:
        return {
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "terms": list(self.terms),
            "coef": [[float(v) for v in row] for row in self._coef_arr.tolist()],
            "freqs": {str(k): float(v) for k, v in self.freqs.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SparseODEModel":
        return cls(
            state_dim=int(d["state_dim"]),
            action_dim=int(d["action_dim"]),
            terms=list(d["terms"]),
            coef=d["coef"],
            freqs={int(k): float(v) for k, v in d.get("freqs", {}).items()},
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "SparseODEModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _build_design(
    X: np.ndarray,
    U: np.ndarray,
    freqs: Dict[int, float],
    include_quad: bool = False,
) -> Tuple[List[str], np.ndarray]:
    n, d = X.shape
    m = U.shape[1]
    terms: List[str] = ["1"]
    cols: List[np.ndarray] = [np.ones(n, dtype=np.float64)]

    for i in range(d):
        terms.append(f"x{i}")
        cols.append(X[:, i])
    for j in range(m):
        terms.append(f"u{j}")
        cols.append(U[:, j])
    for dim, w in sorted(freqs.items()):
        w_label = f"{w:.6g}"
        terms.append(f"cos({w_label}*x{dim})")
        cols.append(np.cos(w * X[:, dim]))
        terms.append(f"sin({w_label}*x{dim})")
        cols.append(np.sin(w * X[:, dim]))
    if include_quad:
        for i in range(d):
            for k in range(i, d):
                terms.append(f"x{i}*x{k}")
                cols.append(X[:, i] * X[:, k])

    return terms, np.column_stack(cols)


def _stlsq(Phi: np.ndarray, Y: np.ndarray, threshold: float = 1e-4, iters: int = 8) -> np.ndarray:
    """Sequentially Thresholded Least Squares (SINDy) per output column."""
    n_terms = Phi.shape[1]
    out_dim = Y.shape[1]
    W, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    for _ in range(iters):
        small = np.abs(W) < threshold
        W[small] = 0.0
        for d in range(out_dim):
            active = ~small[:, d]
            if np.any(active):
                W[active, d], *_ = np.linalg.lstsq(Phi[:, active], Y[:, d], rcond=None)
    return W


def distill_sparse_ode(
    X: np.ndarray,
    U: np.ndarray,
    dX: np.ndarray,
    *,
    trig_dims: Sequence[int] = (0,),
    search_freq: bool = True,
    freq_range: Tuple[float, float] = (0.5, 5.0),
    fixed_freqs: Optional[Dict[int, float]] = None,
    include_quad: bool = False,
    threshold: float = 1e-4,
) -> SparseODEModel:
    """Identify a sparse symbolic discrete-time ODE ``dX = Phi(X, U) @ W``
    from observed ``(X, U, dX)`` transitions."""
    X = np.asarray(X, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    dX = np.asarray(dX, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if U.ndim == 1:
        U = U[:, None]
    if dX.ndim == 1:
        dX = dX[:, None]

    freqs: Dict[int, float] = dict(fixed_freqs or {})
    if search_freq and trig_dims and not freqs:
        # Coarse-to-fine search for the primary trigonometric frequency on each dim.
        for dim in trig_dims:
            best_w, best_err = 1.0, float("inf")
            for w in np.linspace(freq_range[0], freq_range[1], 181):
                cand = {**freqs, int(dim): float(w)}
                _, Phi = _build_design(X, U, cand, include_quad=include_quad)
                W, *_ = np.linalg.lstsq(Phi, dX, rcond=None)
                err = float(np.mean((dX - Phi @ W) ** 2))
                if err < best_err:
                    best_err, best_w = err, float(w)
            lo, hi = max(0.1, best_w - 0.05), best_w + 0.05
            for _ in range(3):
                for w in np.linspace(lo, hi, 41):
                    cand = {**freqs, int(dim): float(w)}
                    _, Phi = _build_design(X, U, cand, include_quad=include_quad)
                    W, *_ = np.linalg.lstsq(Phi, dX, rcond=None)
                    err = float(np.mean((dX - Phi @ W) ** 2))
                    if err < best_err:
                        best_err, best_w = err, float(w)
                span = (hi - lo) * 0.1
                lo, hi = best_w - span, best_w + span
            freqs[int(dim)] = best_w
    elif trig_dims and not freqs:
        for dim in trig_dims:
            freqs[int(dim)] = 1.0

    terms, Phi = _build_design(X, U, freqs, include_quad=include_quad)
    W = _stlsq(Phi, dX, threshold=threshold)

    # Prune terms that are identically zero across all output dimensions.
    keep = [i for i in range(len(terms)) if np.any(np.abs(W[i]) >= threshold)]
    if not keep:
        keep = [0]
    terms_pruned = [terms[i] for i in keep]
    W_pruned = W[keep]
    return SparseODEModel(
        state_dim=X.shape[1],
        action_dim=U.shape[1],
        terms=terms_pruned,
        coef=W_pruned.tolist(),
        freqs=freqs,
    )


# ── 2. Unsupervised raw-RGB-screen entity discovery ──────────────────────────


@dataclass
class PixelLayout:
    """Unsupervised 2D playfield layout & entity roles discovered from raw
    RGB screens and actions (zero game-memory reads)."""

    background: np.ndarray  # [H, W, 3] uint8 temporal median
    play_y_min: int
    play_y_max: int
    agent_x_band: Tuple[int, int]
    other_x_bands: List[Tuple[int, int]]
    mover_area_max: int = 24


def discover_pixel_layout(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    *,
    up_action: int = 1,
    down_action: int = 2,
    lag_frames: int = 2,
) -> PixelLayout:
    """Discover static background, horizontal playfield walls, fixed-x moving
    bars (e.g. paddles), and which bar is controlled by the agent via
    action-displacement correlation — purely from raw RGB frames."""
    step = max(1, len(screens) // 120)
    bg = np.median(np.stack(screens[::step], axis=0), axis=0).astype(np.uint8)
    h, w, _ = bg.shape

    mid_color = np.median(bg[h // 3 : 2 * h // 3], axis=(0, 1))
    row_std = bg.std(axis=1).mean(axis=1)
    row_diff = np.abs(bg.mean(axis=1) - mid_color).mean(axis=1)
    wall_rows = np.where((row_std < 3.0) & (row_diff > 15.0))[0]

    upper = wall_rows[wall_rows < h // 3]
    lower = wall_rows[wall_rows > 2 * h // 3]
    play_y_min = int(upper.max() + 1) if len(upper) else int(h * 0.16)
    play_y_max = int(lower.min()) if len(lower) else int(h * 0.92)

    col_hits = np.zeros(w, dtype=np.int64)
    bg_play = bg[play_y_min:play_y_max].astype(np.int16)
    for scr in screens:
        diff = np.any(np.abs(scr[play_y_min:play_y_max].astype(np.int16) - bg_play) > 10, axis=2)
        if not diff.any():
            continue
        tall = np.where(diff.sum(axis=0) >= 8)[0]
        if len(tall):
            col_hits[tall] += 1

    active_cols = np.where(col_hits > max(5, len(screens) // 50))[0]
    splits = np.where(np.diff(active_cols) > 4)[0] + 1
    clusters = [c for c in np.split(active_cols, splits) if len(c) >= 2]
    clusters.sort(key=lambda c: -int(col_hits[c].sum()))
    bands = [(int(c.min()) - 2, int(c.max()) + 2) for c in clusters]
    if not bands:
        raise ValueError("No fixed-x moving entity bands discovered in screens")

    def action_corr(band: Tuple[int, int]) -> float:
        x0, x1 = max(0, band[0]), min(w, band[1] + 1)
        prev_y = None
        score, n = 0.0, 0
        for t, scr in enumerate(screens):
            diff = np.any(np.abs(scr[play_y_min:play_y_max, x0:x1].astype(np.int16) - bg_play[:, x0:x1]) > 10, axis=2)
            ys = np.where(diff.any(axis=1))[0]
            if len(ys) < 6:
                prev_y = None
                continue
            y_now = float(ys.min() + play_y_min)
            if prev_y is not None and t >= lag_frames:
                dy = y_now - prev_y
                act = actions[t - lag_frames]
                if act == up_action and dy != 0:
                    score += -dy
                    n += 1
                elif act == down_action and dy != 0:
                    score += dy
                    n += 1
            prev_y = y_now
        return score / max(1, n)

    scored = sorted(bands, key=lambda b: -action_corr(b))
    return PixelLayout(
        background=bg,
        play_y_min=play_y_min,
        play_y_max=play_y_max,
        agent_x_band=scored[0],
        other_x_bands=scored[1:],
    )


def extract_pixel_entities(
    screen: np.ndarray,
    layout: PixelLayout,
) -> Tuple[int, int, Optional[int], List[Optional[int]]]:
    """Extract ``(mover_x, mover_y, agent_y, [other_y, ...])`` in raw screen
    coordinates from one RGB frame using ``layout`` (zero RAM)."""
    y0, y1 = layout.play_y_min, layout.play_y_max
    play_rgb = screen[y0:y1].astype(np.int16)
    diff = np.any(
        np.abs(play_rgb - layout.background[y0:y1].astype(np.int16)) > 10,
        axis=2,
    )
    h_play, w = diff.shape

    def bar_info(band: Tuple[int, int]):
        x0, x1 = max(0, band[0]), min(w, band[1] + 1)
        patch_mask = diff[:, x0:x1]
        ys, xs = np.where(patch_mask)
        if len(ys) < 4:
            return None, None
        # Unsupervised bar color: median RGB of foreground pixels in the band.
        bar_rgb = np.median(play_rgb[ys, xs + x0], axis=0)
        is_bar = patch_mask & (np.abs(play_rgb[:, x0:x1] - bar_rgb).mean(axis=2) < 35.0)
        bys_b = np.where(is_bar.any(axis=1))[0]
        if len(bys_b) < 4:
            return int(ys.min() + y0), bar_rgb
        return int(bys_b.min() + y0), bar_rgb

    agent_y, agent_rgb = bar_info(layout.agent_x_band)
    other_infos = [bar_info(b) for b in layout.other_x_bands]
    other_ys = [p for p, _ in other_infos]

    mover_mask = diff.copy()
    for band, (py, brgb) in [(layout.agent_x_band, (agent_y, agent_rgb)), *zip(layout.other_x_bands, other_infos)]:
        if py is not None and brgb is not None:
            x0, x1 = max(0, band[0]), min(w, band[1] + 1)
            ry0 = max(0, py - y0 - 1)
            ry1 = min(h_play, py - y0 + 18)
            same_color = np.abs(play_rgb[ry0:ry1, x0:x1] - brgb).mean(axis=2) < 35.0
            mover_mask[ry0:ry1, x0:x1] &= ~same_color

    bys, bxs = np.where(mover_mask)
    if (
        1 <= len(bys) <= layout.mover_area_max
        and int(bxs.max() - bxs.min()) <= 4
        and int(bys.max() - bys.min()) <= 6
    ):
        return int(bxs.min()), int(bys.min() + y0), agent_y, other_ys
    return 0, 0, agent_y, other_ys
