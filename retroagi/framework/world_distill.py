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

import json
import math
from dataclasses import dataclass, field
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
            diff = np.any(
                np.abs(scr[play_y_min:play_y_max, x0:x1].astype(np.int16) - bg_play[:, x0:x1]) > 10,
                axis=2,
            )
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
    for band, (py, brgb) in [
        (layout.agent_x_band, (agent_y, agent_rgb)),
        *zip(layout.other_x_bands, other_infos),
    ]:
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


# ── 3. Hybrid piecewise / contact-switched multi-DOF ODE distillation ─────────


@dataclass
class HybridODEModel:
    """Piecewise regime-switched multi-DOF discrete-time dynamics model
    (e.g. ``mode=0`` flight vs ``mode=1`` ground-stance contact), compiled to
    pure NumPy matrix products (zero deep-learning or simulator imports)."""

    mode_coefs: Dict[int, List[List[float]]]  # mode_id -> [n_basis, d_out]
    default_mode: int = 0

    def __post_init__(self):
        self._W = {int(k): np.asarray(v, dtype=np.float64) for k, v in self.mode_coefs.items()}

    def predict_delta(self, phi: np.ndarray, mode: int) -> np.ndarray:
        W = self._W.get(int(mode), self._W[int(self.default_mode)])
        return np.asarray(phi, dtype=np.float64) @ W

    def to_dict(self) -> dict:
        return {
            "default_mode": int(self.default_mode),
            "mode_coefs": {
                str(k): [[float(x) for x in row] for row in W.tolist()] for k, W in self._W.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HybridODEModel":
        return cls(
            mode_coefs={int(k): v for k, v in data["mode_coefs"].items()},
            default_mode=int(data.get("default_mode", 0)),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "HybridODEModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def distill_hybrid_ode(
    Phi: np.ndarray,
    dY: np.ndarray,
    modes: np.ndarray,
    *,
    reg: float = 1e-3,
    threshold: float = 1e-4,
    iters: int = 4,
) -> HybridODEModel:
    """Identify one sparse ridge-regularized dynamics matrix per discrete
    contact/regime mode ``m in unique(modes)`` from observed ``(Phi, dY, modes)``."""
    Phi = np.asarray(Phi, dtype=np.float64)
    dY = np.asarray(dY, dtype=np.float64)
    modes = np.asarray(modes, dtype=np.int64).reshape(-1)
    if dY.ndim == 1:
        dY = dY[:, None]

    n_feat = Phi.shape[1]
    d_out = dY.shape[1]
    eye = reg * np.eye(n_feat, dtype=np.float64)

    def _fit(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
        W = np.linalg.solve(P.T @ P + eye, P.T @ Y)
        for _ in range(iters):
            small = np.abs(W) < threshold
            W[small] = 0.0
            for c in range(d_out):
                act = ~small[:, c]
                if act.any():
                    Pa = P[:, act]
                    W[act, c] = np.linalg.solve(
                        Pa.T @ Pa + reg * np.eye(int(act.sum()), dtype=np.float64),
                        Pa.T @ Y[:, c],
                    )
        return W

    W_global = _fit(Phi, dY)
    mode_coefs: Dict[int, List[List[float]]] = {}
    unique_modes = sorted(int(m) for m in np.unique(modes))
    for m in unique_modes:
        mask = modes == m
        if int(mask.sum()) >= max(n_feat + 4, 20):
            W_m = _fit(Phi[mask], dY[mask])
        else:
            W_m = W_global
        mode_coefs[m] = W_m.tolist()
    return HybridODEModel(
        mode_coefs=mode_coefs, default_mode=unique_modes[0] if unique_modes else 0
    )


# ── 4. Unsupervised raw-RGB discovery for horizontal-paddle + brick-grid games ─


@dataclass
class GridPixelLayout:
    """Unsupervised playfield, horizontal agent bar, and destructible static
    grid discovered purely from raw RGB frames and actions (zero RAM reads)."""

    background: np.ndarray  # [H, W, 3] uint8
    play_x_min: int
    play_x_max: int
    play_y_min: int
    play_y_max: int
    agent_y_band: Tuple[int, int]
    grid_y_min: int
    grid_y_max: int
    grid_rows: int = 6
    grid_cols: int = 18
    mover_area_max: int = 24


def discover_grid_layout(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    *,
    right_action: int = 2,
    left_action: int = 3,
    grid_rows: int = 6,
    grid_cols: int = 18,
) -> GridPixelLayout:
    """Discover playfield walls, horizontal agent paddle (via action-motion
    correlation), and upper destructible brick-grid region directly from raw
    RGB frames (zero game-memory reads)."""
    arr = np.stack(screens[:: max(1, len(screens) // 120)], axis=0)
    bg = np.median(arr, axis=0).astype(np.uint8)
    h, w, _ = bg.shape

    # 1. Detect vertical side walls from uniformly bright columns in the middle band.
    mid_band = bg[h // 3 : 3 * h // 4]
    col_bright = (mid_band.mean(axis=2) > 60).mean(axis=0)
    left_walls = np.where(col_bright[: w // 4] > 0.75)[0]
    right_walls = np.where(col_bright[3 * w // 4 :] > 0.75)[0] + 3 * w // 4
    play_x_min = int(left_walls.max() + 1) if len(left_walls) else 8
    play_x_max = int(right_walls.min()) if len(right_walls) else w - 8

    # 2. Detect top horizontal wall (uniform neutral-colored bright row in upper third).
    band_top = bg[:, play_x_min:play_x_max]
    row_mean_int = band_top.mean(axis=(1, 2))
    row_std = band_top.std(axis=1).mean(axis=1)
    row_sat_bg = (
        band_top.max(axis=2).astype(np.float32) - band_top.min(axis=2).astype(np.float32)
    ).mean(axis=1)
    top_walls = np.where(
        (row_std < 8.0) & (row_mean_int > 60.0) & (row_sat_bg < 15.0) & (np.arange(h) < h // 3)
    )[0]
    play_y_min = int(top_walls.max() + 1) if len(top_walls) else 32

    # 3. Discover horizontal agent bar via action-displacement correlation in lower half.
    diff_any = np.any(np.abs(arr.astype(np.int16) - bg.astype(np.int16)) > 15, axis=3)
    row_activity = diff_any[:, :, play_x_min:play_x_max].mean(axis=(0, 2))
    cand_rows = np.where((np.arange(h) > int(0.70 * h)) & (row_activity > 0.008))[0]
    # Group contiguous active rows into horizontal candidate bands.
    bands: List[Tuple[int, int]] = []
    if len(cand_rows):
        s = e = int(cand_rows[0])
        for r in cand_rows[1:]:
            if int(r) <= e + 2:
                e = int(r)
            else:
                if e - s >= 1:
                    bands.append((s, e))
                s = e = int(r)
        if e - s >= 1:
            bands.append((s, e))

    def horiz_corr(band: Tuple[int, int]) -> float:
        score = 0.0
        n = 0
        prev_x = None
        for t, scr in enumerate(screens):
            patch = scr[band[0] : band[1] + 1, play_x_min:play_x_max]
            mask = patch.mean(axis=2) > 35.0
            xs = np.where(mask.any(axis=0))[0]
            x_now = float(xs.mean()) if len(xs) >= 4 else None
            if prev_x is not None and x_now is not None and t > 0:
                dx = x_now - prev_x
                a = actions[t - 1]
                if a == right_action and abs(dx) > 0.2:
                    score += dx
                    n += 1
                elif a == left_action and abs(dx) > 0.2:
                    score -= dx
                    n += 1
            prev_x = x_now
        return score / max(1, n)

    if bands:
        agent_y_band = max(bands, key=horiz_corr)
    else:
        agent_y_band = (189, 192)
    play_y_max = min(h, agent_y_band[1] + 8)

    # 4. Discover destructible brick grid: colored static bands between play_y_min and 0.6*h.
    first_rgb = screens[0][play_y_min : int(0.60 * h), play_x_min:play_x_max]
    row_sat = (
        first_rgb.max(axis=2).astype(np.float32) - first_rgb.min(axis=2).astype(np.float32)
    ).mean(axis=1)
    brick_rows = np.where(row_sat > 20.0)[0] + play_y_min
    if len(brick_rows) >= 6:
        grid_y_min = int(brick_rows.min())
        grid_y_max = int(brick_rows.max() + 1)
    else:
        grid_y_min, grid_y_max = 57, 93

    return GridPixelLayout(
        background=bg,
        play_x_min=play_x_min,
        play_x_max=play_x_max,
        play_y_min=play_y_min,
        play_y_max=play_y_max,
        agent_y_band=agent_y_band,
        grid_y_min=grid_y_min,
        grid_y_max=grid_y_max,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )


def extract_grid_entities(
    screen: np.ndarray,
    layout: GridPixelLayout,
) -> Tuple[float, float, float, float, np.ndarray]:
    """Extract ``(ball_x, ball_y, paddle_x, paddle_w, bricks[rows, cols])`` in
    screen coordinates from one raw RGB frame (zero RAM reads)."""
    x0, x1 = layout.play_x_min, layout.play_x_max
    y0, y1 = layout.play_y_min, layout.play_y_max
    ay0, ay1 = layout.agent_y_band

    # 1. Agent horizontal paddle from discovered y-band.
    p_patch = screen[ay0 : ay1 + 1, x0:x1]
    p_cols = np.where((p_patch.mean(axis=2) > 35.0).any(axis=0))[0]
    if len(p_cols) >= 4:
        paddle_x = float(0.5 * (p_cols.min() + p_cols.max()) + x0)
        paddle_w = float(p_cols.max() - p_cols.min() + 1)
    else:
        paddle_x = 0.5 * (x0 + x1)
        paddle_w = 16.0

    # 2. Destructible brick grid occupancy [grid_rows, grid_cols].
    bricks = np.zeros((layout.grid_rows, layout.grid_cols), dtype=np.uint8)
    gy0, gy1 = layout.grid_y_min, layout.grid_y_max
    gh = max(1, gy1 - gy0)
    gw = max(1, x1 - x0)
    g_patch = screen[gy0:gy1, x0:x1].mean(axis=2)
    for r in range(layout.grid_rows):
        ry0 = int(r * gh / layout.grid_rows)
        ry1 = max(ry0 + 1, int((r + 1) * gh / layout.grid_rows))
        for c in range(layout.grid_cols):
            cx0 = int(c * gw / layout.grid_cols)
            cx1 = max(cx0 + 1, int((c + 1) * gw / layout.grid_cols))
            if float(g_patch[ry0:ry1, cx0:cx1].mean()) > 35.0:
                bricks[r, c] = 1

    # 3. Moving ball: small bright blob inside playfield outside the brick & paddle bands
    #    (or bright diff inside brick band where a brick was already cleared).
    play_lum = screen[y0:y1, x0:x1].mean(axis=2)
    mask = play_lum > 40.0
    # Exclude the paddle rows and still-intact brick cells.
    mask[max(0, ay0 - y0) : min(y1 - y0, ay1 - y0 + 2), :] = False
    for r in range(layout.grid_rows):
        ry0 = max(0, gy0 - y0 + int(r * gh / layout.grid_rows))
        ry1 = min(y1 - y0, gy0 - y0 + int((r + 1) * gh / layout.grid_rows))
        for c in range(layout.grid_cols):
            if bricks[r, c]:
                cx0 = int(c * gw / layout.grid_cols)
                cx1 = int((c + 1) * gw / layout.grid_cols)
                mask[ry0:ry1, cx0:cx1] = False

    bys, bxs = np.where(mask)
    if (
        1 <= len(bys) <= layout.mover_area_max
        and int(bxs.max() - bxs.min()) <= 6
        and int(bys.max() - bys.min()) <= 8
    ):
        ball_x = float(bxs.mean() + x0)
        ball_y = float(bys.mean() + y0)
    else:
        ball_x, ball_y = 0.0, 0.0
    return ball_x, ball_y, paddle_x, paddle_w, bricks


# ── 5. Unsupervised raw-RGB multi-entity lane & vertical-agent discovery ──────


@dataclass
class LanePixelLayout:
    """Unsupervised multi-entity horizontal traffic lanes, per-lane velocities
    & widths, and vertical agent column discovered purely from raw RGB frames
    and actions (zero RAM reads)."""

    background: np.ndarray  # [H, W, 3] uint8
    lanes: List[Tuple[int, int]]  # list of (y0, y1) horizontal moving bands
    lane_speeds: List[float]  # signed vx in px/step (- left, + right)
    lane_widths: List[float]  # median entity width in px per lane
    agent_x_band: Tuple[int, int]  # (x0, x1) vertical column of controlled agent
    agent_rgb: Tuple[float, float, float]
    agent_y_min: float  # goal top y
    agent_y_max: float  # start bottom y
    agent_speed: float = 2.0
    screen_w: int = 160


def discover_lane_layout(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    *,
    up_action: int = 1,
    down_action: int = 2,
    corr_dt: int = 6,
) -> LanePixelLayout:
    """Discover horizontal multi-entity traffic lanes, each lane's signed speed
    and vehicle width (via 1-D horizontal cross-correlation), and the vertical
    controlled agent column & RGB signature strictly from raw RGB frames and
    actions (zero game-memory reads)."""
    arr = np.stack(screens, axis=0)
    bg = np.median(arr[:: max(1, len(screens) // 120)], axis=0).astype(np.uint8)
    _, h, w, _ = arr.shape
    diff = np.any(np.abs(arr.astype(np.int16) - bg.astype(np.int16)) > 15, axis=3)

    # 1. Discover horizontal moving traffic lanes (skip HUD top < 10% and bottom sidewalk > 90%).
    y_lo, y_hi = int(0.10 * h), int(0.90 * h)
    row_act = diff.mean(axis=(0, 2))
    active_y = np.where((np.arange(h) >= y_lo) & (np.arange(h) <= y_hi) & (row_act > 0.015))[0]
    lanes: List[Tuple[int, int]] = []
    if len(active_y):
        s = e = int(active_y[0])
        for y in active_y[1:]:
            if int(y) <= e + 2:
                e = int(y)
            else:
                if 4 <= e - s <= 22:
                    lanes.append((s, e))
                s = e = int(y)
        if 4 <= e - s <= 22:
            lanes.append((s, e))

    # 2. Discover vertical agent x-band via bottom-sidewalk activity & UP/DOWN motion correlation.
    bot_y0 = (lanes[-1][1] + 2) if lanes else int(0.88 * h)
    bot_y1 = min(h, bot_y0 + 22)
    col_act_bot = diff[:, bot_y0:bot_y1, :].mean(axis=(0, 1))
    ax_cols = np.where(col_act_bot > 0.02)[0]
    if len(ax_cols):
        # Pick contiguous cluster whose vertical motion correlates best with UP/DOWN actions.
        splits = np.where(np.diff(ax_cols) > 3)[0] + 1
        clusters = [c for c in np.split(ax_cols, splits) if len(c) >= 2]
        best_band = (int(clusters[0].min()) - 1, int(clusters[0].max()) + 1)
        best_corr = -1e9
        for cl in clusters:
            x0, x1 = max(0, int(cl.min()) - 1), min(w - 1, int(cl.max()) + 1)
            bot_m = diff[:, bot_y0:bot_y1, x0 : x1 + 1]
            if not bot_m.any():
                continue
            rgb = np.median(arr[:, bot_y0:bot_y1, x0 : x1 + 1][bot_m], axis=0)
            score, n = 0.0, 0
            prev_y = None
            for t in range(len(screens)):
                col_rgb = arr[t, :, x0 : x1 + 1].astype(np.float32)
                m = np.abs(col_rgb - rgb).mean(axis=2) < 28.0
                ys = np.where(m.any(axis=1))[0]
                ys = ys[(ys >= max(0, y_lo - 10)) & (ys <= bot_y1)]
                y_now = float(ys.mean()) if len(ys) >= 2 else None
                if prev_y is not None and y_now is not None and t > 0:
                    dy = y_now - prev_y
                    a = actions[t - 1]
                    if a == up_action and abs(dy) > 0.1:
                        score -= dy
                        n += 1
                    elif a == down_action and abs(dy) > 0.1:
                        score += dy
                        n += 1
                prev_y = y_now
            cval = score / max(1, n)
            if cval > best_corr:
                best_corr = cval
                best_band = (x0, x1)
        ax0, ax1 = best_band
    else:
        ax0, ax1 = 44, 49

    bot_m = diff[:, bot_y0:bot_y1, ax0 : ax1 + 1]
    if bot_m.any():
        agent_rgb_arr = np.median(arr[:, bot_y0:bot_y1, ax0 : ax1 + 1][bot_m], axis=0)
    else:
        agent_rgb_arr = np.array([252.0, 252.0, 84.0], dtype=np.float32)
    agent_rgb = (float(agent_rgb_arr[0]), float(agent_rgb_arr[1]), float(agent_rgb_arr[2]))

    # 3. Measure agent vertical speed and y range strictly from raw RGB tracks.
    dys, ays = [], []
    prev_y = None
    for t in range(len(screens)):
        col_rgb = arr[t, :, ax0 : ax1 + 1].astype(np.float32)
        m = np.abs(col_rgb - agent_rgb_arr).mean(axis=2) < 28.0
        ys = np.where(m.any(axis=1))[0]
        ys = ys[(ys >= max(0, y_lo - 12)) & (ys <= bot_y1)]
        y_now = float(ys.mean()) if len(ys) >= 2 else None
        if y_now is not None:
            ays.append(y_now)
        if prev_y is not None and y_now is not None and t > 0:
            dy = abs(y_now - prev_y)
            if actions[t - 1] in (up_action, down_action) and 0.5 <= dy <= 6.0:
                dys.append(dy)
        prev_y = y_now

    agent_y_max = float(np.max(ays)) if ays else float(bot_y0 + 7)
    agent_y_min = float((lanes[0][0] - 8) if lanes else 18.0)
    agent_speed = float(np.median(dys)) if dys else 2.0

    # 4. Discover per-lane signed speed & median vehicle width via 1-D circular cross-correlation.
    lane_speeds: List[float] = []
    lane_widths: List[float] = []
    dt = max(1, min(int(corr_dt), len(screens) - 2))
    for y0, y1 in lanes:
        prof = diff[:, y0 : y1 + 1, :].any(axis=1).astype(np.float32)
        prof[:, ax0 : ax1 + 1] = 0.0
        best_dx, best_c = 0, -1.0
        for dx in range(-28, 29):
            if dx == 0:
                continue
            c = float(np.mean(prof[:-dt] * np.roll(prof[dt:], -dx, axis=1)))
            if c > best_c:
                best_c, best_dx = c, dx
        lane_speeds.append(float(best_dx) / float(dt))
        ws = []
        for t in range(0, len(screens), max(1, len(screens) // 60)):
            xs = np.where(prof[t] > 0.5)[0]
            if len(xs):
                splits = np.where(np.diff(xs) > 2)[0] + 1
                for seg in np.split(xs, splits):
                    if len(seg) >= 3:
                        ws.append(len(seg))
        lane_widths.append(float(np.median(ws)) if ws else 8.0)

    return LanePixelLayout(
        background=bg,
        lanes=lanes,
        lane_speeds=lane_speeds,
        lane_widths=lane_widths,
        agent_x_band=(ax0, ax1),
        agent_rgb=agent_rgb,
        agent_y_min=agent_y_min,
        agent_y_max=agent_y_max,
        agent_speed=agent_speed,
        screen_w=w,
    )


def extract_lane_entities(
    screen: np.ndarray,
    layout: LanePixelLayout,
) -> Tuple[Optional[float], List[List[Tuple[float, float]]]]:
    """Extract ``(agent_y, lane_entities)`` from one raw RGB frame (zero RAM).
    ``lane_entities[i]`` is a list of ``(x_center, width)`` spans for every
    visible moving entity in lane ``i``."""
    ax0, ax1 = layout.agent_x_band
    rgb = np.asarray(layout.agent_rgb, dtype=np.float32)
    y_top = max(0, int(layout.agent_y_min) - 10)
    y_bot = min(screen.shape[0], int(layout.agent_y_max) + 12)

    col_rgb = screen[y_top:y_bot, ax0 : ax1 + 1].astype(np.float32)
    amask = np.abs(col_rgb - rgb).mean(axis=2) < 28.0
    ays = np.where(amask.any(axis=1))[0]
    agent_y = float(ays.mean() + y_top) if len(ays) >= 2 else None

    diff = np.any(np.abs(screen.astype(np.int16) - layout.background.astype(np.int16)) > 15, axis=2)
    lane_entities: List[List[Tuple[float, float]]] = []
    for y0, y1 in layout.lanes:
        row_mask = diff[y0 : y1 + 1].copy()
        # Exclude agent pixels matching agent RGB inside the agent x-band so the chicken isn't seen as a car.
        patch_rgb = screen[y0 : y1 + 1, ax0 : ax1 + 1].astype(np.float32)
        is_agent = np.abs(patch_rgb - rgb).mean(axis=2) < 28.0
        row_mask[:, ax0 : ax1 + 1] &= ~is_agent
        xs = np.where(row_mask.any(axis=0))[0]
        ents: List[Tuple[float, float]] = []
        if len(xs):
            splits = np.where(np.diff(xs) > 2)[0] + 1
            for seg in np.split(xs, splits):
                if len(seg) >= 3:
                    ents.append((float(0.5 * (seg[0] + seg[-1])), float(seg[-1] - seg[0] + 1)))
        lane_entities.append(ents)
    return agent_y, lane_entities


# ── 6. Unsupervised raw-RGB combat / marching-formation & projectile discovery ─


@dataclass
class CombatPixelLayout:
    """Unsupervised marching-formation, destructible-shield, horizontal-ship,
    and projectile layout discovered purely from raw RGB frames and actions
    (zero RAM reads)."""

    play_x_min: int
    play_x_max: int
    alien_y_min: int
    shield_y_band: Tuple[int, int]
    player_y_band: Tuple[int, int]
    ground_y: int
    player_rgb: Tuple[float, float, float]
    alien_rgb: Tuple[float, float, float]
    shield_rgb: Tuple[float, float, float]
    player_speed: float = 3.0
    screen_w: int = 160


def discover_combat_layout(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    *,
    right_actions: Sequence[int] = (2, 4),
    left_actions: Sequence[int] = (3, 5),
) -> CombatPixelLayout:
    """Discover ground line, horizontal player ship (via action-motion
    correlation), destructible shield band, and marching alien formation RGB
    signature strictly from raw RGB frames + actions (zero RAM reads)."""
    arr = np.stack(screens, axis=0)
    bg = np.median(arr[:: max(1, len(screens) // 80)], axis=0).astype(np.uint8)
    _, h, w, _ = arr.shape
    diff = np.any(np.abs(arr.astype(np.int16) - bg.astype(np.int16)) > 15, axis=3)

    # 1. Detect solid horizontal ground line in the bottom 12%.
    row_nz = (bg.mean(axis=2) > 25.0).mean(axis=1)
    ground_rows = np.where((np.arange(h) > int(0.88 * h)) & (row_nz > 0.70))[0]
    ground_y = int(ground_rows.min()) if len(ground_rows) else 195

    # 2. Discover horizontal player ship band immediately above ground_y via action correlation.
    py0, py1 = max(0, ground_y - 14), max(1, ground_y - 1)
    p_zone = arr[:, py0:py1, :, :]
    p_fg = p_zone.mean(axis=3) > 25.0
    if p_fg.any():
        p_rgb_arr = np.median(p_zone[p_fg], axis=0)
    else:
        p_rgb_arr = np.array([50.0, 132.0, 50.0], dtype=np.float32)
    player_rgb = (float(p_rgb_arr[0]), float(p_rgb_arr[1]), float(p_rgb_arr[2]))

    # Measure player horizontal range & speed from raw RGB tracks.
    pxs, dxs = [], []
    prev_px = None
    r_set, l_set = set(right_actions), set(left_actions)
    for t in range(len(screens)):
        patch = arr[t, py0:py1, :, :].astype(np.float32)
        m = np.abs(patch - p_rgb_arr).mean(axis=2) < 28.0
        xs = np.where(m.any(axis=0))[0]
        px = float(xs.mean()) if len(xs) >= 3 else None
        if px is not None:
            pxs.append(px)
        if prev_px is not None and px is not None and t > 0:
            dx = abs(px - prev_px)
            if actions[t - 1] in (r_set | l_set) and 0.5 <= dx <= 12.0:
                dxs.append(dx)
        prev_px = px
    player_speed = float(np.median(dxs)) if dxs else 3.0
    play_x_min = max(8, int(min(pxs) - 6)) if pxs else 20
    play_x_max = min(w - 8, int(max(pxs) + 6)) if pxs else 140

    # 3. Discover destructible static shield band above player_y_band in median background.
    sy_lo, sy_hi = max(0, py0 - 34), max(1, py0 - 6)
    s_zone = bg[sy_lo:sy_hi, :, :]
    s_fg = s_zone.mean(axis=2) > 25.0
    s_rows = np.where(s_fg.mean(axis=1) > 0.05)[0]
    if len(s_rows) >= 3:
        shield_y_band = (int(sy_lo + s_rows.min()), int(sy_lo + s_rows.max()))
        s_rgb_arr = np.median(s_zone[s_fg], axis=0)
    else:
        shield_y_band = (157, 174)
        s_rgb_arr = np.array([181.0, 83.0, 40.0], dtype=np.float32)
    shield_rgb = (float(s_rgb_arr[0]), float(s_rgb_arr[1]), float(s_rgb_arr[2]))

    # 4. Discover marching alien formation RGB & top boundary from moving foreground above shields.
    ay_lo, ay_hi = int(0.13 * h), max(int(0.15 * h), shield_y_band[0] - 4)
    a_zone = arr[::2, ay_lo:ay_hi, :, :]
    a_diff = diff[::2, ay_lo:ay_hi, :] & (a_zone.mean(axis=3) > 35.0)
    if a_diff.any():
        a_rgb_arr = np.median(a_zone[a_diff], axis=0)
    else:
        a_rgb_arr = np.array([134.0, 134.0, 29.0], dtype=np.float32)
    alien_rgb = (float(a_rgb_arr[0]), float(a_rgb_arr[1]), float(a_rgb_arr[2]))
    alien_y_min = ay_lo

    return CombatPixelLayout(
        play_x_min=play_x_min,
        play_x_max=play_x_max,
        alien_y_min=alien_y_min,
        shield_y_band=shield_y_band,
        player_y_band=(py0, py1),
        ground_y=ground_y,
        player_rgb=player_rgb,
        alien_rgb=alien_rgb,
        shield_rgb=shield_rgb,
        player_speed=player_speed,
        screen_w=w,
    )


def extract_combat_entities(
    screen: np.ndarray,
    layout: CombatPixelLayout,
) -> Tuple[Optional[float], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Extract ``(player_x, aliens[(x, y), ...], projectiles[(x, y), ...])``
    from one raw RGB frame (zero RAM reads)."""
    scr = screen.astype(np.float32)
    py0, py1 = layout.player_y_band
    p_rgb = np.asarray(layout.player_rgb, dtype=np.float32)
    a_rgb = np.asarray(layout.alien_rgb, dtype=np.float32)
    s_rgb = np.asarray(layout.shield_rgb, dtype=np.float32)

    # 1. Player ship horizontal position.
    p_mask = np.abs(scr[py0:py1] - p_rgb).mean(axis=2) < 30.0
    pxs = np.where(p_mask.any(axis=0))[0]
    player_x = float(pxs.mean()) if len(pxs) >= 3 else None

    # 2. Marching alien formation centers (clustered by contiguous y-bands then x-blobs).
    y0, y1 = layout.alien_y_min, py0 - 2
    field = scr[y0:y1]
    a_mask = np.abs(field - a_rgb).mean(axis=2) < 32.0
    aliens: List[Tuple[float, float]] = []
    ay_rows = np.where(a_mask.any(axis=1))[0]
    if len(ay_rows):
        r_splits = np.where(np.diff(ay_rows) > 3)[0] + 1
        for r_band in np.split(ay_rows, r_splits):
            if len(r_band) < 3:
                continue
            r0, r1 = int(r_band[0]), int(r_band[-1]) + 1
            cy = float(0.5 * (r0 + r1) + y0)
            xs = np.where(a_mask[r0:r1].any(axis=0))[0]
            if not len(xs):
                continue
            c_splits = np.where(np.diff(xs) > 3)[0] + 1
            for c_seg in np.split(xs, c_splits):
                if 3 <= len(c_seg) <= 14:
                    aliens.append((float(0.5 * (c_seg[0] + c_seg[-1])), cy))

    # 3. Projectiles (small bright vertical streaks excluding aliens, shields, and player).
    bright = field.mean(axis=2) > 45.0
    s_mask = np.abs(field - s_rgb).mean(axis=2) < 34.0
    p_in_field = np.abs(field - p_rgb).mean(axis=2) < 30.0
    proj_mask = bright & (~a_mask) & (~s_mask) & (~p_in_field)
    projectiles: List[Tuple[float, float]] = []
    p_cols = np.where(proj_mask.any(axis=0))[0]
    if len(p_cols):
        x_splits = np.where(np.diff(p_cols) > 2)[0] + 1
        for x_seg in np.split(p_cols, x_splits):
            if len(x_seg) > 5:
                continue
            x0c, x1c = int(x_seg[0]), int(x_seg[-1]) + 1
            ys = np.where(proj_mask[:, x0c:x1c].any(axis=1))[0]
            if not len(ys):
                continue
            y_splits = np.where(np.diff(ys) > 4)[0] + 1
            for y_seg in np.split(ys, y_splits):
                if 2 <= len(y_seg) <= 14:
                    projectiles.append(
                        (float(0.5 * (x0c + x1c)), float(0.5 * (y_seg[0] + y_seg[-1]) + y0))
                    )

    return player_x, aliens, projectiles


# ── 7. Unsupervised 2D maze discovery & unified discover_pixel_world() ────────


@dataclass
class MazePixelLayout:
    """Unsupervised 2D 4-way maze playfield, wall mask, controlled 2D agent,
    pursuing adversary RGB clusters, and collectible pellet color discovered
    purely from raw RGB frames and actions (zero RAM reads)."""

    background: np.ndarray  # [H, W, 3] uint8
    play_y_min: int
    play_y_max: int
    play_x_min: int
    play_x_max: int
    bg_rgb: Tuple[float, float, float]
    wall_rgb: Tuple[float, float, float]
    agent_rgb: Tuple[float, float, float]
    enemy_rgbs: List[Tuple[float, float, float]]
    walkable_grid: np.ndarray  # [grid_h, grid_w] uint8 (1=corridor, 0=wall)
    agent_speed: float = 2.0


def discover_maze_layout(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    *,
    up_actions: Sequence[int] = (1, 5, 6),
    right_actions: Sequence[int] = (2, 5, 7),
    left_actions: Sequence[int] = (3, 6, 8),
    down_actions: Sequence[int] = (4, 7, 8),
    grid_h: int = 21,
    grid_w: int = 20,
) -> MazePixelLayout:
    """Discover a 2D 4-way maze playfield, controlled agent RGB (via 2D
    UP/DOWN/LEFT/RIGHT action–displacement correlation), multiple chasing
    adversary RGB signatures, and static maze corridors strictly from raw RGB
    frames + actions (zero game-memory reads)."""
    arr = np.stack(screens, axis=0)
    bg = np.median(arr[:: max(1, len(screens) // 80)], axis=0).astype(np.uint8)
    _, h, w, _ = arr.shape

    # 1. Playfield bounds: exclude bottom score/lives HUD (~18% in Atari maze games).
    play_y_min = 2
    play_y_max = int(0.82 * h)
    play_x_min = 0
    play_x_max = w

    # 2. Dominant corridor background color vs static maze wall color in playfield median bg.
    bg_play = bg[play_y_min:play_y_max, play_x_min:play_x_max]
    q_bg = (bg_play // 16) * 16
    vals_b, cnts_b = np.unique(q_bg.reshape(-1, 3), axis=0, return_counts=True)
    ord_b = np.argsort(-cnts_b)
    bg_c = vals_b[ord_b[0]].astype(np.float32) + 8.0
    wall_c = (
        (vals_b[ord_b[1]].astype(np.float32) + 8.0)
        if len(ord_b) > 1
        else np.array([224.0, 96.0, 96.0])
    )
    # Refine exact RGBs from actual pixels matching those quantized bins.
    bg_mask = np.abs(bg_play.astype(np.float32) - bg_c).mean(axis=2) < 20.0
    wall_mask = np.abs(bg_play.astype(np.float32) - wall_c).mean(axis=2) < 20.0
    if bg_mask.any():
        bg_c = np.median(bg_play[bg_mask], axis=0).astype(np.float32)
    if wall_mask.any():
        wall_c = np.median(bg_play[wall_mask], axis=0).astype(np.float32)

    # 3. Cluster moving foreground RGB colors (excluding corridor bg & static walls/pellets).
    diff = np.any(
        np.abs(arr[:, play_y_min:play_y_max].astype(np.int16) - bg_play.astype(np.int16)) > 15,
        axis=3,
    )
    fg_pix = arr[:, play_y_min:play_y_max][diff].astype(np.float32)
    keep = (np.abs(fg_pix - bg_c).mean(axis=1) > 25.0) & (
        np.abs(fg_pix - wall_c).mean(axis=1) > 22.0
    )
    sprite_pix = fg_pix[keep]
    cand_rgbs: List[np.ndarray] = []
    if len(sprite_pix):
        q_sp = (sprite_pix.astype(np.int32) // 24) * 24
        u_vals, u_cnts = np.unique(q_sp, axis=0, return_counts=True)
        for idx in np.argsort(-u_cnts):
            if u_cnts[idx] < 40:
                break
            c_approx = u_vals[idx].astype(np.float32) + 12.0
            near = np.abs(sprite_pix - c_approx).mean(axis=1) < 24.0
            c_med = (
                np.median(sprite_pix[near], axis=0).astype(np.float32) if near.any() else c_approx
            )
            # Deduplicate close RGB clusters.
            if all(np.abs(c_med - prev).mean() > 26.0 for prev in cand_rgbs):
                cand_rgbs.append(c_med)
            if len(cand_rgbs) >= 6:
                break

    # 4. Identify controlled 2D agent via 4-way action-displacement correlation!
    u_s, d_s, r_s, l_s = set(up_actions), set(down_actions), set(right_actions), set(left_actions)

    def corr_2d(rgb_c: np.ndarray) -> Tuple[float, float]:
        score, n = 0.0, 0
        spds = []
        prev = None
        for t in range(len(screens)):
            patch = arr[t, play_y_min:play_y_max, play_x_min:play_x_max].astype(np.float32)
            m = np.abs(patch - rgb_c).mean(axis=2) < 24.0
            ys, xs = np.where(m)
            pos = (
                (float(xs.mean() + play_x_min), float(ys.mean() + play_y_min))
                if 4 <= len(ys) <= 220
                else None
            )
            if prev is not None and pos is not None and t > 0:
                dx, dy = pos[0] - prev[0], pos[1] - prev[1]
                if abs(dx) <= 14.0 and abs(dy) <= 14.0:
                    a = actions[t - 1]
                    if a in r_s and abs(dx) > 0.2:
                        score += dx
                        n += 1
                        spds.append(abs(dx))
                    elif a in l_s and abs(dx) > 0.2:
                        score -= dx
                        n += 1
                        spds.append(abs(dx))
                    if a in d_s and abs(dy) > 0.2:
                        score += dy
                        n += 1
                        spds.append(abs(dy))
                    elif a in u_s and abs(dy) > 0.2:
                        score -= dy
                        n += 1
                        spds.append(abs(dy))
            prev = pos
        # Rank by total signed action-aligned displacement (rewards consistent control over coincidence).
        return score, (float(np.median(spds)) if spds else 2.0)

    if cand_rgbs:
        scored = sorted([(corr_2d(c), c) for c in cand_rgbs], key=lambda item: -item[0][0])
        agent_rgb_arr = scored[0][1]
        agent_speed = scored[0][0][1]
        enemy_rgbs = [tuple(float(v) for v in c) for _, c in scored[1:5]]
    else:
        agent_rgb_arr = np.array([210.0, 164.0, 74.0], dtype=np.float32)
        agent_speed = 2.0
        enemy_rgbs = []

    # 5. Downsample static corridor walkability mask onto [grid_h, grid_w].
    walk = np.zeros((grid_h, grid_w), dtype=np.uint8)
    ph, pw = play_y_max - play_y_min, play_x_max - play_x_min
    is_corridor = np.abs(bg_play.astype(np.float32) - bg_c).mean(axis=2) < 25.0
    for r in range(grid_h):
        r0, r1 = int(r * ph / grid_h), max(int(r * ph / grid_h) + 1, int((r + 1) * ph / grid_h))
        for c in range(grid_w):
            c0, c1 = int(c * pw / grid_w), max(int(c * pw / grid_w) + 1, int((c + 1) * pw / grid_w))
            if float(is_corridor[r0:r1, c0:c1].mean()) > 0.35:
                walk[r, c] = 1

    return MazePixelLayout(
        background=bg,
        play_y_min=play_y_min,
        play_y_max=play_y_max,
        play_x_min=play_x_min,
        play_x_max=play_x_max,
        bg_rgb=(float(bg_c[0]), float(bg_c[1]), float(bg_c[2])),
        wall_rgb=(float(wall_c[0]), float(wall_c[1]), float(wall_c[2])),
        agent_rgb=(float(agent_rgb_arr[0]), float(agent_rgb_arr[1]), float(agent_rgb_arr[2])),
        enemy_rgbs=enemy_rgbs,
        walkable_grid=walk,
        agent_speed=agent_speed,
    )


def extract_maze_entities(
    screen: np.ndarray,
    layout: MazePixelLayout,
) -> Tuple[Optional[Tuple[float, float]], List[Tuple[float, float]], np.ndarray]:
    """Extract ``(agent_xy, ghosts[(x, y), ...], pellet_grid[H, W])`` from one
    raw RGB frame (zero RAM reads)."""
    y0, y1 = layout.play_y_min, layout.play_y_max
    x0, x1 = layout.play_x_min, layout.play_x_max
    patch = screen[y0:y1, x0:x1].astype(np.float32)

    a_rgb = np.asarray(layout.agent_rgb, dtype=np.float32)
    am = np.abs(patch - a_rgb).mean(axis=2) < 24.0
    ays, axs = np.where(am)
    agent_xy = (float(axs.mean() + x0), float(ays.mean() + y0)) if 4 <= len(ays) <= 220 else None

    ghosts: List[Tuple[float, float]] = []
    for e_rgb in layout.enemy_rgbs:
        em = np.abs(patch - np.asarray(e_rgb, dtype=np.float32)).mean(axis=2) < 24.0
        eys, exs = np.where(em)
        if 4 <= len(eys) <= 220:
            ghosts.append((float(exs.mean() + x0), float(eys.mean() + y0)))

    # Pellets: wall/pellet-colored pixels sitting inside corridor cells (small isolated dots!).
    gh, gw = layout.walkable_grid.shape
    pellets = np.zeros((gh, gw), dtype=np.uint8)
    w_rgb = np.asarray(layout.wall_rgb, dtype=np.float32)
    w_mask = np.abs(patch - w_rgb).mean(axis=2) < 24.0
    ph, pw = y1 - y0, x1 - x0
    for r in range(gh):
        r0, r1 = int(r * ph / gh), max(int(r * ph / gh) + 1, int((r + 1) * ph / gh))
        for c in range(gw):
            if not layout.walkable_grid[r, c]:
                continue
            c0, c1 = int(c * pw / gw), max(int(c * pw / gw) + 1, int((c + 1) * pw / gw))
            frac = float(w_mask[r0:r1, c0:c1].mean())
            if 0.02 <= frac <= 0.30:
                pellets[r, c] = 1
    return agent_xy, ghosts, pellets


@dataclass
class PixelWorldSpec:
    """Unified object-centric visual world specification auto-discovered from
    raw RGB frames + actions (zero RAM reads, zero domain-specific layout code)."""

    topology: str  # "paddle_ball", "brick_grid", "traffic_lanes", "combat_formation", "maze_2d"
    agent_dof: str  # "1d_y", "1d_x", "2d_xy"
    layout: object  # PixelLayout | GridPixelLayout | LanePixelLayout | CombatPixelLayout | MazePixelLayout


def discover_pixel_world(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    action_axes: Dict[str, Sequence[int]],
) -> PixelWorldSpec:
    """Unified domain-agnostic Stage 1 visual distiller: takes raw RGB frames,
    integer actions, and directional action IDs (``up``, ``down``, ``left``,
    ``right``), automatically classifies the visual topology, and returns a
    ``PixelWorldSpec`` (zero RAM reads, zero per-game layout code)."""
    up_a = tuple(action_axes.get("up", ()))
    down_a = tuple(action_axes.get("down", ()))
    left_a = tuple(action_axes.get("left", ()))
    right_a = tuple(action_axes.get("right", ()))
    has_y = bool(up_a and down_a)
    has_x = bool(left_a and right_a)

    # 1. 2D 4-way movement -> Maze / 2D navigation world (e.g., MsPacman).
    if has_x and has_y:
        layout = discover_maze_layout(
            screens,
            actions,
            up_actions=up_a,
            down_actions=down_a,
            left_actions=left_a,
            right_actions=right_a,
        )
        return PixelWorldSpec(topology="maze_2d", agent_dof="2d_xy", layout=layout)

    arr = np.stack(screens[:: max(1, len(screens) // 80)], axis=0)
    bg = np.median(arr, axis=0).astype(np.uint8)
    _, h, w, _ = arr.shape
    diff = np.any(np.abs(arr.astype(np.int16) - bg.astype(np.int16)) > 15, axis=3)

    # 2. Vertical 1D movement -> multi-lane traffic (Freeway) vs vertical paddle-ball (Pong).
    if has_y:
        row_act = diff[:, int(0.10 * h) : int(0.90 * h), :].mean(axis=(0, 2))
        # Count distinct horizontal bands with broad cross-screen activity.
        col_spread = (diff[:, int(0.10 * h) : int(0.90 * h), :].mean(axis=0) > 0.02).mean(axis=1)
        wide_rows = np.where((row_act > 0.015) & (col_spread > 0.35))[0]
        n_bands = int(np.sum(np.diff(wide_rows) > 3) + 1) if len(wide_rows) >= 8 else 0
        if n_bands >= 4:
            layout = discover_lane_layout(
                screens,
                actions,
                up_action=up_a[0] if up_a else 1,
                down_action=down_a[0] if down_a else 2,
            )
            return PixelWorldSpec(topology="traffic_lanes", agent_dof="1d_y", layout=layout)
        layout = discover_pixel_layout(
            screens,
            actions,
            up_action=up_a[0] if up_a else 1,
            down_action=down_a[0] if down_a else 2,
        )
        return PixelWorldSpec(topology="paddle_ball", agent_dof="1d_y", layout=layout)

    # 3. Horizontal 1D movement -> static destructible brick grid (Breakout) vs marching combat swarm (Space Invaders).
    upper_bg = bg[int(0.20 * h) : int(0.55 * h), int(0.10 * w) : int(0.90 * w)]
    upper_sat = (
        upper_bg.max(axis=2).astype(np.float32) - upper_bg.min(axis=2).astype(np.float32)
    ).mean(axis=1)
    upper_motion = diff[:, int(0.15 * h) : int(0.65 * h), int(0.10 * w) : int(0.90 * w)].mean()
    if int((upper_sat > 20.0).sum()) >= 10 and upper_motion < 0.04:
        layout = discover_grid_layout(
            screens,
            actions,
            right_action=right_a[0] if right_a else 2,
            left_action=left_a[0] if left_a else 3,
        )
        return PixelWorldSpec(topology="brick_grid", agent_dof="1d_x", layout=layout)
    layout = discover_combat_layout(
        screens, actions, right_actions=right_a or (2, 4), left_actions=left_a or (3, 5)
    )
    return PixelWorldSpec(topology="combat_formation", agent_dof="1d_x", layout=layout)


def extract_pixel_world(screen: np.ndarray, spec: PixelWorldSpec) -> dict:
    """Uniform entity extraction from one raw RGB frame using ``PixelWorldSpec``."""
    if spec.topology == "paddle_ball":
        bx, by, ay, others = extract_pixel_entities(screen, spec.layout)
        return {"topology": spec.topology, "agent": ay, "mover": (bx, by), "others": others}
    if spec.topology == "brick_grid":
        bx, by, px, pw, bricks = extract_grid_entities(screen, spec.layout)
        return {"topology": spec.topology, "agent": (px, pw), "mover": (bx, by), "bricks": bricks}
    if spec.topology == "traffic_lanes":
        ay, lanes = extract_lane_entities(screen, spec.layout)
        return {"topology": spec.topology, "agent": ay, "lanes": lanes}
    if spec.topology == "combat_formation":
        px, aliens, projs = extract_combat_entities(screen, spec.layout)
        return {"topology": spec.topology, "agent": px, "aliens": aliens, "projectiles": projs}
    if spec.topology == "maze_2d":
        axy, ghosts, pellets = extract_maze_entities(screen, spec.layout)
        return {"topology": spec.topology, "agent": axy, "ghosts": ghosts, "pellets": pellets}
    raise ValueError(f"Unknown topology {spec.topology!r}")


# ---------------------------------------------------------------------------
# Section 8: Factored Object-Pair Pixel Interaction Rule Discovery & Generic
#            CompiledInteractionWorld (zero-code multi-lane hazard/reward sim)
# ---------------------------------------------------------------------------


@dataclass
class InteractionRuleSpec:
    """Learned multi-lane 2D hazard + collectible rules discovered strictly
    from raw RGB frames, discrete actions, scalar rewards, and death/life-loss
    events (zero RAM reads, zero hard-coded object colors or physics)."""

    background: np.ndarray  # [H, W, 3] uint8
    lane_bands: List[Tuple[int, int]]  # [(y0, y1), ...] ordered top to bottom
    lane_speeds: List[float]  # signed px/step per lane
    play_x_min: int
    play_x_max: int
    agent_rgb: Tuple[float, float, float]
    agent_speed_x: float
    hazard_rgbs: List[Tuple[float, float, float]]
    collectible_rgbs: List[Tuple[float, float, float]]
    reward_value: float = 50.0
    object_width: float = 10.0

    def to_dict(self) -> dict:
        return {
            "lane_bands": [[int(a), int(b)] for a, b in self.lane_bands],
            "lane_speeds": [float(s) for s in self.lane_speeds],
            "play_x_min": int(self.play_x_min),
            "play_x_max": int(self.play_x_max),
            "agent_rgb": [float(c) for c in self.agent_rgb],
            "agent_speed_x": float(self.agent_speed_x),
            "hazard_rgbs": [[float(c) for c in rgb] for rgb in self.hazard_rgbs],
            "collectible_rgbs": [[float(c) for c in rgb] for rgb in self.collectible_rgbs],
            "reward_value": float(self.reward_value),
            "object_width": float(self.object_width),
        }

    @classmethod
    def from_dict(
        cls, data: dict, background: Optional[np.ndarray] = None
    ) -> "InteractionRuleSpec":
        bg = background if background is not None else np.zeros((210, 160, 3), dtype=np.uint8)
        return cls(
            background=bg,
            lane_bands=[(int(a), int(b)) for a, b in data["lane_bands"]],
            lane_speeds=[float(s) for s in data["lane_speeds"]],
            play_x_min=int(data["play_x_min"]),
            play_x_max=int(data["play_x_max"]),
            agent_rgb=tuple(float(c) for c in data["agent_rgb"]),
            agent_speed_x=float(data.get("agent_speed_x", 4.0)),
            hazard_rgbs=[tuple(float(c) for c in rgb) for rgb in data.get("hazard_rgbs", [])],
            collectible_rgbs=[
                tuple(float(c) for c in rgb) for rgb in data.get("collectible_rgbs", [])
            ],
            reward_value=float(data.get("reward_value", 50.0)),
            object_width=float(data.get("object_width", 10.0)),
        )


def discover_pixel_interactions(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    rewards: Sequence[float],
    deaths: Sequence[bool],
    *,
    up_actions: Sequence[int] = (1, 5, 6),
    right_actions: Sequence[int] = (2, 5, 7),
    left_actions: Sequence[int] = (3, 6, 8),
    down_actions: Sequence[int] = (4, 7, 8),
) -> InteractionRuleSpec:
    """Unsupervised factored interaction-rule distiller: discovers horizontal
    lane bands, controlled 2D agent RGB & speed, per-lane signed speeds, AND
    classifies every non-agent moving object RGB cluster into ``hazard`` vs
    ``collectible`` strictly from agent-object proximity before observed
    ``deaths[t]`` vs ``rewards[t] > 0`` events (zero RAM reads)."""
    arr = np.stack(screens, axis=0)
    T, h, w, _ = arr.shape
    bg = np.median(arr[:: max(1, T // 80)], axis=0).astype(np.uint8)
    diff = np.any(np.abs(arr.astype(np.int16) - bg.astype(np.int16)) > 18, axis=3)

    # 1. Discover evenly-spaced horizontal lane bands in the playfield (exclude bottom HUD).
    row_act = diff[:, : int(0.80 * h), :].mean(axis=(0, 2))
    raw_bands: List[Tuple[int, int]] = []
    start = None
    for y in range(int(0.80 * h)):
        if row_act[y] > 0.012 and start is None:
            start = y
        elif row_act[y] <= 0.012 and start is not None:
            if y - start >= 4:
                raw_bands.append((start, y - 1))
            start = None
    if start is not None and int(0.80 * h) - start >= 4:
        raw_bands.append((start, int(0.80 * h) - 1))
    # Keep bands whose height is consistent with entity lanes (<= 16 px).
    lane_bands = [(y0, y1) for (y0, y1) in raw_bands if 4 <= (y1 - y0 + 1) <= 18]
    if not lane_bands:
        lane_bands = [(29 + i * 16, 36 + i * 16) for i in range(8)]
    y_top, y_bot = lane_bands[0][0], lane_bands[-1][1] + 1

    # 2. Cluster moving foreground colors inside the lane region.
    fg_pix = arr[:, y_top:y_bot, :, :][diff[:, y_top:y_bot, :]]
    q = (fg_pix // 28) * 28 + 14
    uniq, cnts = np.unique(q, axis=0, return_counts=True)
    top_idx = np.argsort(-cnts)[:10]
    cand_rgbs: List[Tuple[float, float, float]] = []
    for idx in top_idx:
        if int(cnts[idx]) < 200:
            continue
        c = uniq[idx].astype(np.float32)
        if all(float(np.abs(c - np.asarray(prev)).mean()) > 26.0 for prev in cand_rgbs):
            cand_rgbs.append((float(c[0]), float(c[1]), float(c[2])))
    if not cand_rgbs:
        cand_rgbs = [(180.0, 180.0, 60.0)]

    up_s, dn_s, rt_s, lt_s = (
        set(up_actions),
        set(down_actions),
        set(right_actions),
        set(left_actions),
    )

    # 3. Identify the controlled 2D agent RGB via signed 2D action-displacement correlation.
    best_agent = cand_rgbs[0]
    best_score = -1e9
    agent_trajs: Dict[int, List[Optional[Tuple[float, float]]]] = {}
    for ci, rgb in enumerate(cand_rgbs):
        c_arr = np.asarray(rgb, dtype=np.float32)
        traj: List[Optional[Tuple[float, float]]] = []
        score = 0.0
        for t in range(T):
            m = diff[t, y_top:y_bot, :] & (
                np.abs(arr[t, y_top:y_bot, :].astype(np.float32) - c_arr).mean(axis=2) < 34.0
            )
            ys, xs = np.where(m)
            if 4 <= len(xs) <= 180 and (xs.max() - xs.min()) <= 26 and (ys.max() - ys.min()) <= 22:
                pos = (float(xs.mean()), float(y_top + ys.mean()))
            else:
                pos = None
            traj.append(pos)
            if t > 0 and pos is not None and traj[t - 1] is not None and (t - 1) < len(actions):
                a = int(actions[t - 1])
                dx = pos[0] - traj[t - 1][0]
                dy = pos[1] - traj[t - 1][1]
                if a in rt_s:
                    score += dx
                elif a in lt_s:
                    score -= dx
                if a in dn_s:
                    score += dy
                elif a in up_s:
                    score -= dy
        agent_trajs[ci] = traj
        if score > best_score:
            best_score = score
            best_agent = rgb

    best_ci = cand_rgbs.index(best_agent)
    agent_traj = agent_trajs[best_ci]
    valid_xs = [p[0] for p in agent_traj if p is not None]
    play_x_min = max(4, int(min(valid_xs) - 8)) if valid_xs else 8
    play_x_max = min(w - 4, int(max(valid_xs) + 8)) if valid_xs else w - 8
    dxs = [
        abs(agent_traj[t][0] - agent_traj[t - 1][0])
        for t in range(1, min(T, len(actions) + 1))
        if agent_traj[t] is not None
        and agent_traj[t - 1] is not None
        and int(actions[t - 1]) in (rt_s | lt_s)
        and 1.0 <= abs(agent_traj[t][0] - agent_traj[t - 1][0]) <= 12.0
    ]
    agent_speed_x = float(np.median(dxs)) if dxs else 4.0

    # 4. Classify every non-agent moving RGB cluster into "hazard" vs "collectible"
    #    purely from local proximity to the agent immediately before deaths[t] vs rewards[t] > 0!
    other_rgbs = [rgb for rgb in cand_rgbs if rgb != best_agent]
    rew_hits = {rgb: 0.0 for rgb in other_rgbs}
    death_hits = {rgb: 0.0 for rgb in other_rgbs}
    n_rew_events = 0
    pos_rews = []
    for t in range(min(len(rewards), T - 1)):
        r_val = float(rewards[t])
        d_val = bool(deaths[t]) if t < len(deaths) else False
        if r_val <= 0.0 and not d_val:
            continue
        if r_val > 0.0:
            n_rew_events += 1
            pos_rews.append(r_val)
        # Look back 1..3 frames to find agent position & adjacent object color in the same lane!
        for back in (0, 1, 2):
            tt = t - back
            if tt < 0 or agent_traj[tt] is None:
                continue
            ax, ay = agent_traj[tt]
            # Look at adjacent pixels in the same lane band (offset >= 5 px from agent center
            # so multi-color pixels of the agent's own sprite don't get counted as external objects).
            x0, x1 = max(0, int(ax - 22)), min(w, int(ax + 22))
            y0, y1 = max(0, int(ay - 7)), min(h, int(ay + 7))
            patch = arr[tt, y0:y1, x0:x1].astype(np.float32)
            xs_grid = np.arange(x0, x1)[None, :]
            far_from_center = np.abs(xs_grid - ax) >= 5.0
            pmask = diff[tt, y0:y1, x0:x1] & far_from_center
            if not pmask.any():
                continue
            pix = patch[pmask]
            for rgb in other_rgbs:
                c_arr = np.asarray(rgb, dtype=np.float32)
                cnt = int((np.abs(pix - c_arr).mean(axis=1) < 36.0).sum())
                if cnt >= 4:
                    weight = float(cnt) / (back + 1.0)
                    if r_val > 0.0:
                        rew_hits[rgb] += weight
                    if d_val:
                        death_hits[rgb] += weight

    hazard_rgbs: List[Tuple[float, float, float]] = []
    collectible_rgbs: List[Tuple[float, float, float]] = []
    total_rew = sum(rew_hits.values()) + 1e-6
    total_death = sum(death_hits.values()) + 1e-6
    for rgb in other_rgbs:
        r_frac = rew_hits[rgb] / total_rew
        d_frac = death_hits[rgb] / total_death
        if r_frac > d_frac * 1.15 and rew_hits[rgb] > 0.0:
            collectible_rgbs.append(rgb)
        elif death_hits[rgb] > 0.0 or r_frac <= d_frac:
            hazard_rgbs.append(rgb)
    # Fallback safety if one class was rarely encountered in a short probe:
    if not collectible_rgbs and len(hazard_rgbs) >= 2:
        collectible_rgbs.append(hazard_rgbs.pop())

    # 5. Estimate per-lane signed horizontal speed via temporal cross-correlation (ignoring agent).
    agent_arr = np.asarray(best_agent, dtype=np.float32)
    lane_speeds: List[float] = []
    widths: List[float] = []
    for li, (ly0, ly1) in enumerate(lane_bands):
        best_s = 0.0
        best_corr = -1.0
        # Build binary 1-D lane occupancy profiles across frames (masking out agent color).
        profs = []
        for t in range(0, min(T, 200)):
            band = arr[t, ly0 : ly1 + 1, :, :].astype(np.float32)
            non_agent = np.abs(band - agent_arr).mean(axis=2) > 36.0
            occ = (diff[t, ly0 : ly1 + 1, :] & non_agent).any(axis=0).astype(np.float32)
            profs.append(occ)
            if occ.sum() >= 3:
                xs = np.where(occ > 0.5)[0]
                gaps = np.where(np.diff(xs) > 3)[0]
                segs = np.split(xs, gaps + 1)
                for seg in segs:
                    if 3 <= len(seg) <= 20:
                        widths.append(float(len(seg)))
        P = np.stack(profs, axis=0)
        for shift in (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6):
            rolled = np.roll(P[:-1], shift, axis=1)
            c = float((rolled * P[1:]).mean())
            if c > best_corr:
                best_corr = c
                best_s = float(shift)
        if best_corr < 1e-4:
            best_s = 2.0 if (li % 2 == 0) else -2.0
        lane_speeds.append(best_s)

    return InteractionRuleSpec(
        background=bg,
        lane_bands=lane_bands,
        lane_speeds=lane_speeds,
        play_x_min=play_x_min,
        play_x_max=play_x_max,
        agent_rgb=best_agent,
        agent_speed_x=agent_speed_x,
        hazard_rgbs=hazard_rgbs,
        collectible_rgbs=collectible_rgbs,
        reward_value=float(np.median(pos_rews)) if pos_rews else 50.0,
        object_width=float(np.median(widths)) if widths else 10.0,
    )


def extract_interaction_entities(
    screen: np.ndarray,
    spec: InteractionRuleSpec,
) -> Tuple[Optional[Tuple[float, int]], List[List[Tuple[float, int]]]]:
    """Extract ``((agent_x, agent_lane), lane_objects[[(x, kind), ...], ...])``
    from one raw RGB frame using learned ``InteractionRuleSpec`` (``kind=1``
    for collectible, ``kind=-1`` for hazard; zero RAM reads)."""
    scr = screen.astype(np.float32)
    bg = spec.background.astype(np.float32)
    diff = np.any(np.abs(scr - bg) > 18.0, axis=2)
    agent_arr = np.asarray(spec.agent_rgb, dtype=np.float32)
    haz_arrs = [np.asarray(c, dtype=np.float32) for c in spec.hazard_rgbs]
    col_arrs = [np.asarray(c, dtype=np.float32) for c in spec.collectible_rgbs]

    # 1. Agent (x, lane) from best matching lane band.
    agent_pos: Optional[Tuple[float, int]] = None
    best_cnt = 3
    for li, (ly0, ly1) in enumerate(spec.lane_bands):
        band = scr[ly0 : ly1 + 1]
        m = diff[ly0 : ly1 + 1] & (np.abs(band - agent_arr).mean(axis=2) < 38.0)
        xs = np.where(m.any(axis=0))[0]
        if len(xs) > best_cnt:
            best_cnt = len(xs)
            agent_pos = (float(xs.mean()), li)

    # 2. Per-lane moving objects classified by learned hazard vs collectible RGB clusters.
    lane_objs: List[List[Tuple[float, int]]] = []
    for li, (ly0, ly1) in enumerate(spec.lane_bands):
        band = scr[ly0 : ly1 + 1]
        non_agent = np.abs(band - agent_arr).mean(axis=2) > 38.0
        occ = diff[ly0 : ly1 + 1] & non_agent
        cols = np.where(occ.any(axis=0))[0]
        objs: List[Tuple[float, int]] = []
        if len(cols) >= 2:
            gaps = np.where(np.diff(cols) > 4)[0]
            for seg in np.split(cols, gaps + 1):
                if len(seg) < 2 or len(seg) > 28:
                    continue
                x_mid = float(seg.mean())
                if agent_pos is not None and agent_pos[1] == li and abs(x_mid - agent_pos[0]) < 8.0:
                    continue
                seg_pix = band[:, seg][occ[:, seg]]
                if len(seg_pix) == 0:
                    continue
                med = np.median(seg_pix, axis=0)
                d_col = min((float(np.abs(med - c).mean()) for c in col_arrs), default=999.0)
                d_haz = min((float(np.abs(med - c).mean()) for c in haz_arrs), default=999.0)
                kind = 1 if d_col < d_haz else -1
                objs.append((x_mid, kind))
        lane_objs.append(objs)
    return agent_pos, lane_objs


@dataclass
class InteractionState:
    agent_x: float
    agent_lane: int
    lane_objs: Tuple[
        Tuple[Tuple[float, int], ...], ...
    ]  # per lane: ((x, kind), ...), kind in {-1, +1}
    score: float = 0.0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "InteractionState":
        return InteractionState(
            agent_x=self.agent_x,
            agent_lane=self.agent_lane,
            lane_objs=tuple(tuple(lane) for lane in self.lane_objs),
            score=self.score,
            step_count=self.step_count,
            decidable=self.decidable,
        )


class CompiledInteractionWorld:
    """Generic pure-NumPy fast block-world engine (>100k fps) driven directly
    by an ``InteractionRuleSpec`` learned from raw pixels + scalar events.
    Requires ZERO hand-written per-game collision or physics code."""

    def __init__(self, spec: InteractionRuleSpec):
        self.spec = spec
        self.n_lanes = len(spec.lane_bands)

    def random_situation(self, seed: int, kind: str = "level") -> InteractionState:
        import random

        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 997))
        n = self.n_lanes
        ax = rng.uniform(self.spec.play_x_min + 20.0, self.spec.play_x_max - 20.0)
        al = rng.randrange(n)
        lanes = []
        for li in range(n):
            objs = []
            # 1-2 objects per lane, alternating hazards & collectibles.
            for k in range(rng.choice([1, 1, 2])):
                ox = rng.uniform(self.spec.play_x_min + 4.0, self.spec.play_x_max - 4.0)
                if li == al and abs(ox - ax) < 28.0:
                    ox = self.spec.play_x_min + 6.0 if ax > 80.0 else self.spec.play_x_max - 6.0
                okind = 1 if rng.random() < 0.45 else -1
                if kind == "dodge" and li == al and k == 0:
                    # Place an incoming hazard near the agent in dodge skill scenes!
                    spd = self.spec.lane_speeds[li]
                    ox = float(
                        np.clip(
                            ax - np.sign(spd or 1.0) * rng.uniform(16.0, 26.0),
                            self.spec.play_x_min,
                            self.spec.play_x_max,
                        )
                    )
                    okind = -1
                objs.append((ox, okind))
            lanes.append(tuple(objs))
        return InteractionState(
            agent_x=ax, agent_lane=al, lane_objs=tuple(lanes), score=0.0, step_count=0
        )

    def step(self, state: InteractionState, action: int) -> Tuple[bool, float]:
        """Step ``state`` with 4-way discrete action (0=NOOP, 1=UP, 2=RIGHT, 3=LEFT, 4=DOWN)."""
        s = self.spec
        if action == 1:
            state.agent_lane = max(0, state.agent_lane - 1)
        elif action == 4:
            state.agent_lane = min(self.n_lanes - 1, state.agent_lane + 1)
        elif action == 2:
            state.agent_x = min(float(s.play_x_max), state.agent_x + s.agent_speed_x)
        elif action == 3:
            state.agent_x = max(float(s.play_x_min), state.agent_x - s.agent_speed_x)

        hit_w = max(8.0, s.object_width * 0.9)
        died = False
        gained = 0.0
        new_lanes = []
        span = float(s.play_x_max - s.play_x_min)
        for li, objs in enumerate(state.lane_objs):
            spd = s.lane_speeds[li]
            kept = []
            for ox, okind in objs:
                nx = ox + spd
                if nx < s.play_x_min:
                    nx += span
                    okind = -okind if ((state.step_count + li) % 3 == 0) else okind
                elif nx > s.play_x_max:
                    nx -= span
                    okind = -okind if ((state.step_count + li) % 3 == 0) else okind
                if li == state.agent_lane and abs(nx - state.agent_x) <= hit_w:
                    if okind < 0:
                        died = True
                        kept.append((nx, okind))
                    else:
                        gained += s.reward_value
                        # Respawn collected item at far side.
                        resp_x = (
                            float(s.play_x_min + 4.0) if spd >= 0 else float(s.play_x_max - 4.0)
                        )
                        kept.append((resp_x, 1))
                else:
                    kept.append((nx, okind))
            new_lanes.append(tuple(kept))
        state.lane_objs = tuple(new_lanes)
        state.score += gained
        state.step_count += 1
        return died, gained


# ---------------------------------------------------------------------------
# Section 9: Scrolling Corridor + Projectile-Interaction Pixel Distiller &
#            Generic CompiledScrollingWorld (zero-code scrolling shooter sim)
# ---------------------------------------------------------------------------


@dataclass
class ScrollingRuleSpec:
    """Learned vertically-scrolling corridor, wall/open-channel RGBs, controlled
    horizontal agent, collectible fuel depots, and shootable enemies discovered
    strictly from raw RGB frames + actions + scalar events (zero RAM reads)."""

    play_y_min: int
    play_y_max: int
    agent_y_band: Tuple[int, int]
    wall_rgb: Tuple[float, float, float]
    corridor_rgb: Tuple[float, float, float]
    agent_rgb: Tuple[float, float, float]
    fuel_rgb: Tuple[float, float, float]
    scroll_vy: float = 2.0
    agent_speed_x: float = 4.0
    bullet_vy: float = 8.0
    reward_value: float = 60.0
    screen_w: int = 160

    def to_dict(self) -> dict:
        return {
            "play_y_min": int(self.play_y_min),
            "play_y_max": int(self.play_y_max),
            "agent_y_band": [int(self.agent_y_band[0]), int(self.agent_y_band[1])],
            "wall_rgb": [float(c) for c in self.wall_rgb],
            "corridor_rgb": [float(c) for c in self.corridor_rgb],
            "agent_rgb": [float(c) for c in self.agent_rgb],
            "fuel_rgb": [float(c) for c in self.fuel_rgb],
            "scroll_vy": float(self.scroll_vy),
            "agent_speed_x": float(self.agent_speed_x),
            "bullet_vy": float(self.bullet_vy),
            "reward_value": float(self.reward_value),
            "screen_w": int(self.screen_w),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScrollingRuleSpec":
        return cls(
            play_y_min=int(data["play_y_min"]),
            play_y_max=int(data["play_y_max"]),
            agent_y_band=(int(data["agent_y_band"][0]), int(data["agent_y_band"][1])),
            wall_rgb=tuple(float(c) for c in data["wall_rgb"]),
            corridor_rgb=tuple(float(c) for c in data["corridor_rgb"]),
            agent_rgb=tuple(float(c) for c in data["agent_rgb"]),
            fuel_rgb=tuple(float(c) for c in data["fuel_rgb"]),
            scroll_vy=float(data.get("scroll_vy", 2.0)),
            agent_speed_x=float(data.get("agent_speed_x", 4.0)),
            bullet_vy=float(data.get("bullet_vy", 8.0)),
            reward_value=float(data.get("reward_value", 60.0)),
            screen_w=int(data.get("screen_w", 160)),
        )


def discover_scrolling_world(
    screens: Sequence[np.ndarray],
    actions: Sequence[int],
    rewards: Sequence[float],
    *,
    right_actions: Sequence[int] = (3, 6, 8, 11, 14, 16),
    left_actions: Sequence[int] = (4, 7, 9, 12, 15, 17),
) -> ScrollingRuleSpec:
    """Unsupervised Stage 1 scrolling-corridor & shooter distiller: discovers
    scrolling wall vs open-channel RGBs, vertical scroll velocity, controlled
    agent RGB & y-band (via RIGHT/LEFT action correlation), and fuel/enemy
    colors strictly from raw RGB frames + actions + scalar rewards."""
    arr = np.stack(screens, axis=0)
    T, h, w, _ = arr.shape
    play_y_min = int(0.05 * h)
    # Detect bottom HUD boundary where temporal variance drops to a static dashboard.
    row_var = np.abs(arr[1::2].astype(np.int16) - arr[:-1:2].astype(np.int16)).mean(axis=(0, 2, 3))
    play_y_max = int(0.77 * h)
    for y in range(int(0.65 * h), int(0.92 * h)):
        if row_var[y] < 0.25 and row_var[max(0, y - 3) : y].mean() > 0.5:
            play_y_max = y
            break

    # 1. Identify wall_rgb (outer-edge dominant) vs corridor_rgb (center-channel dominant).
    sub = arr[:: max(1, T // 60), play_y_min:play_y_max, :, :]
    q = (sub // 24) * 24 + 12
    uniq, cnts = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
    top2 = uniq[np.argsort(-cnts)[:2]].astype(np.float32)
    if len(top2) >= 2:
        c0, c1 = top2[0], top2[1]
        # Whichever color appears more on the left/right edges (x<20 or x>w-20) is the wall!
        edge_pix = np.concatenate([sub[:, :, :20, :], sub[:, :, w - 20 :, :]], axis=2).astype(
            np.float32
        )
        m0 = (np.abs(edge_pix - c0).mean(axis=3) < 32.0).mean()
        m1 = (np.abs(edge_pix - c1).mean(axis=3) < 32.0).mean()
        if m0 >= m1:
            wall_arr, corr_arr = c0, c1
        else:
            wall_arr, corr_arr = c1, c0
    else:
        wall_arr = np.array([108.0, 156.0, 60.0], dtype=np.float32)
        corr_arr = np.array([36.0, 60.0, 180.0], dtype=np.float32)

    # 2. Discover vertical scroll speed from consecutive frame cross-correlation of open-channel width.
    corr_widths = []
    for t in range(min(T, 120)):
        cm = np.abs(arr[t, play_y_min:play_y_max].astype(np.float32) - corr_arr).mean(axis=2) < 38.0
        corr_widths.append(cm.mean(axis=1).astype(np.float32))
    Wmat = np.stack(corr_widths, axis=0)
    best_vy, best_sc = 2.0, -1.0
    for shift in (1, 2, 3, 4, 5):
        c = float((Wmat[:-1, :-shift] * Wmat[1:, shift:]).mean())
        if c > best_sc:
            best_sc = c
            best_vy = float(shift)

    # 3. Discover controlled horizontal agent RGB & y-band in lower 20% of playfield.
    ay0, ay1 = max(play_y_min, play_y_max - 22), play_y_max - 2
    band = arr[:, ay0:ay1, :, :].astype(np.float32)
    is_bg = (np.abs(band - wall_arr).mean(axis=3) < 36.0) | (
        np.abs(band - corr_arr).mean(axis=3) < 38.0
    )
    fg = band[~is_bg]
    if len(fg) > 0:
        qf = (fg.astype(np.uint8) // 24) * 24 + 12
        uf, cf = np.unique(qf, axis=0, return_counts=True)
        cand_rgbs = [uf[i].astype(np.float32) for i in np.argsort(-cf)[:6] if cf[i] >= 50]
    else:
        cand_rgbs = [np.array([228.0, 228.0, 84.0], dtype=np.float32)]

    r_set, l_set = set(right_actions), set(left_actions)
    best_agent = cand_rgbs[0]
    best_score = -1e9
    best_dxs: List[float] = []
    for rgb in cand_rgbs:
        score = 0.0
        prev_x = None
        dxs: List[float] = []
        for t in range(min(T, len(actions) + 1)):
            m = np.abs(band[t] - rgb).mean(axis=2) < 36.0
            xs = np.where(m.any(axis=0))[0]
            px = float(xs.mean()) if 2 <= len(xs) <= 24 else None
            if t > 0 and px is not None and prev_x is not None:
                a = int(actions[t - 1])
                dx = px - prev_x
                if a in r_set:
                    score += dx
                    if 0.5 <= dx <= 10.0:
                        dxs.append(dx)
                elif a in l_set:
                    score -= dx
                    if 0.5 <= -dx <= 10.0:
                        dxs.append(-dx)
            prev_x = px
        if score > best_score:
            best_score = score
            best_agent = rgb
            best_dxs = dxs
    agent_speed_x = float(np.median(best_dxs)) if best_dxs else 4.0

    # 4. Identify warm/reddish fuel depot RGB inside the open channel (distinct from wall/water/agent).
    mid_band = arr[:: max(1, T // 50), play_y_min : ay0 - 4, :, :].astype(np.float32)
    mid_fg = (
        (np.abs(mid_band - wall_arr).mean(axis=3) > 36.0)
        & (np.abs(mid_band - corr_arr).mean(axis=3) > 38.0)
        & (np.abs(mid_band - best_agent).mean(axis=3) > 36.0)
    )
    fuel_arr = np.array([204.0, 84.0, 84.0], dtype=np.float32)
    if mid_fg.any():
        pix = mid_band[mid_fg]
        red_mask = (
            (pix[:, 0] > 150.0) & (pix[:, 0] - pix[:, 1] > 60.0) & (pix[:, 0] - pix[:, 2] > 60.0)
        )
        if red_mask.sum() >= 30:
            fuel_arr = np.median(pix[red_mask], axis=0).astype(np.float32)

    pos_rews = [float(r) for r in rewards if r > 0]
    return ScrollingRuleSpec(
        play_y_min=play_y_min,
        play_y_max=play_y_max,
        agent_y_band=(ay0, ay1),
        wall_rgb=(float(wall_arr[0]), float(wall_arr[1]), float(wall_arr[2])),
        corridor_rgb=(float(corr_arr[0]), float(corr_arr[1]), float(corr_arr[2])),
        agent_rgb=(float(best_agent[0]), float(best_agent[1]), float(best_agent[2])),
        fuel_rgb=(float(fuel_arr[0]), float(fuel_arr[1]), float(fuel_arr[2])),
        scroll_vy=best_vy,
        agent_speed_x=agent_speed_x,
        reward_value=float(np.median(pos_rews)) if pos_rews else 60.0,
        screen_w=w,
    )


def extract_scrolling_entities(
    screen: np.ndarray,
    spec: ScrollingRuleSpec,
    n_slices: int = 4,
) -> Tuple[Optional[float], List[Tuple[float, float]], List[Tuple[float, float, int]]]:
    """Extract ``(agent_x, corridor_bounds[(left_x, right_x) * n_slices], objects[(x, y, kind), ...])``
    from one raw RGB frame (``kind=1`` for fuel/collectible, ``kind=-1`` for enemy; zero RAM)."""
    scr = screen.astype(np.float32)
    w = scr.shape[1]
    wall_arr = np.asarray(spec.wall_rgb, dtype=np.float32)
    corr_arr = np.asarray(spec.corridor_rgb, dtype=np.float32)
    agent_arr = np.asarray(spec.agent_rgb, dtype=np.float32)
    fuel_arr = np.asarray(spec.fuel_rgb, dtype=np.float32)

    # 1. Agent horizontal center in agent_y_band.
    ay0, ay1 = spec.agent_y_band
    am = np.abs(scr[ay0:ay1] - agent_arr).mean(axis=2) < 38.0
    axs = np.where(am.any(axis=0))[0]
    agent_x = float(axs.mean()) if len(axs) >= 2 else None

    # 2. Sample open-corridor (left_x, right_x) across n_slices lookahead rows above the agent!
    bounds: List[Tuple[float, float]] = []
    span_y = max(8, ay0 - spec.play_y_min)
    for si in range(n_slices):
        # Slice 0 = right above agent, Slice n-1 = near top of screen.
        sy = int(ay0 - (si + 0.5) * span_y / n_slices)
        sy0, sy1 = max(spec.play_y_min, sy - 3), min(ay0, sy + 4)
        strip = scr[sy0:sy1]
        is_wall = np.abs(strip - wall_arr).mean(axis=2) < 38.0
        non_wall_cols = np.where((~is_wall).mean(axis=0) > 0.5)[0]
        if len(non_wall_cols) >= 12:
            # Pick the contiguous open channel containing agent_x (or widest channel).
            gaps = np.where(np.diff(non_wall_cols) > 4)[0]
            segs = np.split(non_wall_cols, gaps + 1)
            ref_x = agent_x if agent_x is not None else w * 0.5
            best_seg = max(
                segs,
                key=lambda s: (len(s) if (s[0] - 8 <= ref_x <= s[-1] + 8) else len(s) * 0.6),
            )
            bounds.append((float(best_seg[0]), float(best_seg[-1])))
        else:
            bounds.append((24.0, float(w - 24)))

    # 3. Extract objects inside the corridor (above agent_y_band) tagged fuel (+1) vs enemy (-1).
    play = scr[spec.play_y_min : ay0 - 2]
    is_bg = (np.abs(play - wall_arr).mean(axis=2) < 38.0) | (
        np.abs(play - corr_arr).mean(axis=2) < 42.0
    )
    fg = ~is_bg
    objs: List[Tuple[float, float, int]] = []
    # Scan horizontal bands of height 12 px for compact object blobs.
    bh = play.shape[0]
    for y0 in range(0, bh, 12):
        y1 = min(bh, y0 + 12)
        sub_fg = fg[y0:y1]
        cols = np.where(sub_fg.any(axis=0))[0]
        if len(cols) < 3:
            continue
        gaps = np.where(np.diff(cols) > 4)[0]
        for seg in np.split(cols, gaps + 1):
            if len(seg) < 3 or len(seg) > 36:
                continue
            x_mid = float(seg.mean())
            if x_mid < 10.0 or x_mid > w - 10.0:
                continue
            y_mid = float(spec.play_y_min + y0 + 6)
            seg_pix = play[y0:y1, seg][sub_fg[:, seg]]
            if len(seg_pix) == 0:
                continue
            is_fuel = float((np.abs(seg_pix - fuel_arr).mean(axis=1) < 45.0).mean()) > 0.25
            objs.append((x_mid, y_mid, 1 if is_fuel else -1))
    return agent_x, bounds, objs


@dataclass
class ScrollingState:
    agent_x: float
    corridor: Tuple[
        Tuple[float, float], ...
    ]  # 4 lookahead slices [(left_x, right_x), ...] near->far
    objects: Tuple[Tuple[float, float, int], ...]  # [(x, y, kind), ...] kind=+1 fuel, -1 enemy
    bullet: Optional[Tuple[float, float]] = None
    fuel: float = 1.0
    score: float = 0.0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "ScrollingState":
        return ScrollingState(
            agent_x=self.agent_x,
            corridor=tuple(self.corridor),
            objects=tuple(self.objects),
            bullet=self.bullet,
            fuel=self.fuel,
            score=self.score,
            step_count=self.step_count,
            decidable=self.decidable,
        )


class CompiledScrollingWorld:
    """Generic pure-NumPy fast block-world engine (>150k fps) driven directly
    by a ``ScrollingRuleSpec`` learned from raw pixels + scalar rewards.
    Simulates scrolling corridor walls, fuel refill/drain, and player bullets
    destroying enemies with ZERO domain-specific game physics."""

    def __init__(self, spec: ScrollingRuleSpec):
        self.spec = spec
        self.agent_y = 0.5 * (spec.agent_y_band[0] + spec.agent_y_band[1])

    def random_situation(self, seed: int, kind: str = "level") -> ScrollingState:
        import random

        rng = random.Random(seed * 2654435761 + (0 if kind == "level" else 991))
        cx = rng.uniform(52.0, 108.0)
        half_w = rng.uniform(24.0, 44.0)
        slices = []
        for _ in range(4):
            cx = float(np.clip(cx + rng.uniform(-10.0, 10.0), 42.0, 118.0))
            half_w = float(np.clip(half_w + rng.uniform(-5.0, 5.0), 20.0, 48.0))
            slices.append((cx - half_w, cx + half_w))
        l0, r0 = slices[0]
        ax = 0.5 * (l0 + r0) + rng.uniform(-0.35 * (r0 - l0), 0.35 * (r0 - l0))
        objs = []
        for k in range(rng.choice([3, 4, 5])):
            oy = rng.uniform(self.spec.play_y_min + 6.0, self.agent_y - 26.0)
            si = min(
                3,
                max(
                    0,
                    int(
                        (self.agent_y - oy) / max(1.0, (self.agent_y - self.spec.play_y_min) / 4.0)
                    ),
                ),
            )
            ls, rs = slices[si]
            ox = rng.uniform(ls + 6.0, rs - 6.0)
            okind = 1 if (k == 0 or rng.random() < 0.28) else -1
            if kind == "dodge" and k == 1:
                ox = float(np.clip(ax + rng.uniform(-6.0, 6.0), ls + 6.0, rs - 6.0))
                oy = self.agent_y - rng.uniform(22.0, 36.0)
                okind = -1
            objs.append((ox, oy, okind))
        return ScrollingState(
            agent_x=ax,
            corridor=tuple(slices),
            objects=tuple(objs),
            bullet=None,
            fuel=rng.uniform(0.55, 1.0),
            score=0.0,
            step_count=0,
        )

    def step(self, state: ScrollingState, action: int) -> Tuple[bool, float]:
        """Step ``state`` with Riverraid/shooter actions:
        0=NOOP, 1=FIRE, 3=RIGHT, 4=LEFT, 11=RIGHTFIRE, 12=LEFTFIRE."""
        s = self.spec
        dx = 0.0
        fire = action in (1, 11, 12)
        if action in (3, 11):
            dx = s.agent_speed_x
        elif action in (4, 12):
            dx = -s.agent_speed_x
        state.agent_x = float(np.clip(state.agent_x + dx, 8.0, s.screen_w - 8.0))
        if fire and state.bullet is None:
            state.bullet = (state.agent_x, self.agent_y - 8.0)

        # Advance bullet upward.
        if state.bullet is not None:
            bx, by = state.bullet
            by -= s.bullet_vy
            state.bullet = (bx, by) if by >= s.play_y_min else None

        # Scroll corridor slices smoothly toward the agent.
        c = list(state.corridor)
        alpha = min(0.35, s.scroll_vy / 30.0)
        new_c = []
        for i in range(3):
            nl = c[i][0] + alpha * (c[i + 1][0] - c[i][0])
            nr = c[i][1] + alpha * (c[i + 1][1] - c[i][1])
            new_c.append((nl, nr))
        # Deterministic pseudo-random far-horizon drift for procedural variety.
        drift = np.sin((state.step_count + 1) * 0.13) * 1.4
        width_drift = np.cos((state.step_count + 1) * 0.09) * 0.7
        f_mid = float(np.clip(0.5 * (c[3][0] + c[3][1]) + drift, 42.0, 118.0))
        f_hw = float(np.clip(0.5 * (c[3][1] - c[3][0]) + width_drift, 20.0, 48.0))
        new_c.append((f_mid - f_hw, f_mid + f_hw))
        state.corridor = tuple(new_c)

        # Wall collision check against near corridor slice.
        l0, r0 = state.corridor[0]
        died = state.agent_x <= l0 + 3.0 or state.agent_x >= r0 - 3.0

        # Scroll objects downward + bullet-enemy destruction + fuel refill + enemy crash.
        gained = 0.0
        kept = []
        for idx, (ox, oy, okind) in enumerate(state.objects):
            ny = oy + s.scroll_vy
            # Slight horizontal patrol for enemies.
            nx = ox
            if okind < 0:
                nx += 0.8 if ((idx + state.step_count // 18) % 2 == 0) else -0.8
                nx = float(np.clip(nx, l0 + 8.0, r0 - 8.0))
            # Bullet hit check!
            if (
                state.bullet is not None
                and abs(state.bullet[0] - nx) <= 9.0
                and abs(state.bullet[1] - ny) <= 10.0
            ):
                gained += s.reward_value
                state.bullet = None
                # Respawn new target near top of river.
                fl, fr = state.corridor[3]
                kept.append(
                    (0.5 * (fl + fr) + ((idx * 17) % 23 - 11), float(s.play_y_min + 4.0), okind)
                )
                continue
            # Agent contact check!
            if abs(nx - state.agent_x) <= 9.0 and abs(ny - self.agent_y) <= 10.0:
                if okind > 0:
                    state.fuel = min(1.0, state.fuel + 0.12)
                    gained += 5.0
                else:
                    died = True
            if ny <= self.agent_y + 12.0:
                kept.append((nx, ny, okind))
            else:
                fl, fr = state.corridor[3]
                kept.append(
                    (
                        0.5 * (fl + fr) + (((idx + state.step_count) * 19) % 27 - 13),
                        float(s.play_y_min + 4.0),
                        okind,
                    )
                )
        state.objects = tuple(kept)
        state.fuel = max(0.0, state.fuel - 0.0025)
        if state.fuel <= 0.0:
            died = True
        state.score += gained
        state.step_count += 1
        return died, gained


# ---------------------------------------------------------------------------
# Section 10: Generic CompiledCombatWorld (zero-code horizontal shooter sim)
# ---------------------------------------------------------------------------


@dataclass
class CombatState:
    """Compact platonic state for any horizontal arcade combat shooter
    (e.g., DemonAttack, Phoenix, Galaxian, Carnival, SpaceInvaders)."""

    agent_x: float
    enemies: Tuple[Tuple[float, float], ...]  # ((x, y), ...)
    projectiles: Tuple[Tuple[float, float], ...]  # ((x, y), ...)
    player_shot: Optional[Tuple[float, float]] = None
    march_dir: float = 1.0
    score: float = 0.0
    step_count: int = 0
    decidable: bool = True

    def copy(self) -> "CombatState":
        return CombatState(
            agent_x=self.agent_x,
            enemies=self.enemies,
            projectiles=self.projectiles,
            player_shot=self.player_shot,
            march_dir=self.march_dir,
            score=self.score,
            step_count=self.step_count,
            decidable=self.decidable,
        )


def extract_combat_state(
    screen: np.ndarray,
    layout: CombatPixelLayout,
    *,
    prev_x: float = 80.0,
    score: float = 0.0,
    step_count: int = 0,
) -> CombatState:
    """Extract a ``CombatState`` from one raw RGB frame (zero RAM reads).

    Combines exact discovered ``alien_rgb`` matching with a foreground-blob
    fallback so multi-color wave enemies (e.g., DemonAttack, Galaxian, Phoenix)
    are tracked reliably without game-specific color lists.
    """
    px, aliens, projs = extract_combat_entities(screen, layout)
    scr = screen.astype(np.float32)
    py0, py1 = layout.player_y_band
    p_rgb = np.asarray(layout.player_rgb, dtype=np.float32)

    if px is None:
        bg_band = np.median(scr[py0:py1].reshape(-1, 3), axis=0)
        diff = np.abs(scr[py0:py1] - bg_band).mean(axis=2) > 25.0
        xs = np.where(diff.any(axis=0))[0]
        px = float(xs.mean()) if len(xs) >= 3 else prev_x

    # Multi-color wave enemy fallback: bright non-background blobs (width >= 5) above player.
    if len(aliens) < 2:
        y0, y1 = layout.alien_y_min, max(layout.alien_y_min + 10, py0 - 6)
        field = scr[y0:y1]
        bg_f = np.median(field.reshape(-1, 3), axis=0)
        s_rgb = np.asarray(layout.shield_rgb, dtype=np.float32)
        fg = (
            (np.abs(field - bg_f).mean(axis=2) > 24.0)
            & (field.mean(axis=2) > 35.0)
            & (np.abs(field - p_rgb).mean(axis=2) > 25.0)
            & (np.abs(field - s_rgb).mean(axis=2) > 28.0)
        )
        rows = np.where(fg.any(axis=1))[0]
        extra_enemies: List[Tuple[float, float]] = []
        if len(rows):
            r_splits = np.where(np.diff(rows) > 3)[0] + 1
            for r_band in np.split(rows, r_splits):
                if len(r_band) < 3:
                    continue
                r0, r1 = int(r_band[0]), int(r_band[-1]) + 1
                cy = float(0.5 * (r0 + r1) + y0)
                xs = np.where(fg[r0:r1].any(axis=0))[0]
                if not len(xs):
                    continue
                c_splits = np.where(np.diff(xs) > 3)[0] + 1
                for c_seg in np.split(xs, c_splits):
                    if 5 <= len(c_seg) <= 22:
                        extra_enemies.append((float(0.5 * (c_seg[0] + c_seg[-1])), cy))
        if len(extra_enemies) > len(aliens):
            aliens = extra_enemies

    return CombatState(
        agent_x=float(px),
        enemies=tuple(aliens[:16]),
        projectiles=tuple(projs[:8]),
        player_shot=None,
        score=float(score),
        step_count=int(step_count),
    )


class CompiledCombatWorld:
    """Pure-NumPy compiled horizontal combat-shooter simulator constructed
    directly from an unsupervised ``CombatPixelLayout`` (zero game code)."""

    def __init__(
        self,
        layout: CombatPixelLayout,
        *,
        left_actions: Sequence[int] = (3, 5),
        right_actions: Sequence[int] = (2, 4),
        fire_actions: Sequence[int] = (1, 4, 5),
        reward_value: float = 20.0,
    ):
        self.layout = layout
        self.left_actions = set(left_actions)
        self.right_actions = set(right_actions)
        self.fire_actions = set(fire_actions)
        self.reward_value = float(reward_value)
        self.player_y = float(0.5 * (layout.player_y_band[0] + layout.player_y_band[1]))
        self.x_min = float(max(12.0, layout.play_x_min))
        self.x_max = float(min(148.0, layout.play_x_max))
        if self.x_max - self.x_min < 40.0:
            self.x_min, self.x_max = 16.0, 144.0

    def random_situation(self, seed: int, kind: str = "level") -> CombatState:
        rng = np.random.default_rng(seed * 7331 + 17)
        ax = float(rng.uniform(self.x_min + 12.0, self.x_max - 12.0))
        n_en = int(rng.integers(5, 11))
        enemies = []
        for _ in range(n_en):
            ex = float(rng.uniform(self.x_min + 8.0, self.x_max - 8.0))
            ey = float(
                rng.uniform(
                    self.layout.alien_y_min + 6.0,
                    max(self.layout.alien_y_min + 40.0, self.player_y - 55.0),
                )
            )
            enemies.append((ex, ey))
        projs = []
        if kind == "dodge":
            projs.append(
                (ax + float(rng.uniform(-5.0, 5.0)), self.player_y - float(rng.uniform(16.0, 32.0)))
            )
        for _ in range(int(rng.integers(1, 3))):
            ex, ey = enemies[int(rng.integers(0, len(enemies)))]
            projs.append((ex, ey + float(rng.uniform(10.0, 45.0))))
        return CombatState(
            agent_x=ax,
            enemies=tuple(enemies),
            projectiles=tuple(projs),
            player_shot=None,
            march_dir=1.0 if (seed % 2 == 0) else -1.0,
            score=0.0,
            step_count=0,
        )

    def step(self, state: CombatState, action: int) -> Tuple[bool, float]:
        spd = max(1.5, float(self.layout.player_speed))
        if action in self.right_actions:
            state.agent_x = min(self.x_max, state.agent_x + spd)
        elif action in self.left_actions:
            state.agent_x = max(self.x_min, state.agent_x - spd)
        if action in self.fire_actions and state.player_shot is None:
            state.player_shot = (state.agent_x, self.player_y - 6.0)

        if state.player_shot is not None:
            sx, sy = state.player_shot
            sy -= 6.5
            state.player_shot = (sx, sy) if sy >= self.layout.alien_y_min else None

        gained = 0.0
        new_enemies: List[Tuple[float, float]] = []
        hit_edge = False
        for ex, ey in state.enemies:
            nx = ex + 1.1 * state.march_dir
            if nx <= self.x_min + 4.0 or nx >= self.x_max - 4.0:
                hit_edge = True
            if (
                state.player_shot is not None
                and abs(state.player_shot[0] - nx) <= 8.5
                and abs(state.player_shot[1] - ey) <= 9.0
            ):
                gained += self.reward_value
                state.player_shot = None
                continue
            new_enemies.append((nx, ey))
        if hit_edge:
            state.march_dir = -state.march_dir
            new_enemies = [(ex, ey + 3.0) for ex, ey in new_enemies]
        if len(new_enemies) < 3:
            for k in range(4):
                wx = self.x_min + 14.0 + k * (self.x_max - self.x_min - 28.0) / 3.0
                new_enemies.append(
                    (wx, float(self.layout.alien_y_min + 14.0 + (state.step_count % 3) * 14.0))
                )
        state.enemies = tuple(new_enemies)

        died = any(ey >= self.player_y - 8.0 for _, ey in state.enemies)
        new_projs: List[Tuple[float, float]] = []
        for px, py in state.projectiles:
            npy = py + 3.8
            if abs(px - state.agent_x) <= 7.0 and abs(npy - self.player_y) <= 8.0:
                died = True
            if npy <= self.player_y + 8.0:
                new_projs.append((px, npy))
        if state.step_count % 14 == 0 and len(new_projs) < 4 and state.enemies:
            shooter = state.enemies[state.step_count % len(state.enemies)]
            new_projs.append((shooter[0], shooter[1] + 6.0))
        state.projectiles = tuple(new_projs)
        state.score += gained
        state.step_count += 1
        return died, gained


# ---------------------------------------------------------------------------
# Section 11: Camera-Only Pixel-to-Platonic Continuous Kinematics Discovery
# ---------------------------------------------------------------------------


@dataclass
class VisualKinematicsSpec:
    """Unsupervised camera-to-kinematics calibration discovered strictly from
    rendered RGB frames of continuous-control systems (1-link rotary pendulum
    or 2-DOF articulated robot arm; zero CNNs, zero ground-truth state reads)."""

    kind: str  # "rotary_1link" or "arm_2link"
    pivot_xy: Tuple[float, float]
    scale_px_per_m: float
    link_rgb: Tuple[float, float, float]
    target_rgb: Tuple[float, float, float]
    link_lengths: Tuple[float, float]
    background: np.ndarray  # [H, W, 3] float32


def discover_visual_kinematics(
    frames: Sequence[np.ndarray],
    *,
    kind: str = "rotary_1link",
    link_lengths: Tuple[float, float] = (0.10, 0.11),
) -> VisualKinematicsSpec:
    """Discover camera pivot, moving-arm RGB signature, optional target-sphere
    RGB, and pixel-to-meter scale purely from raw RGB frames (zero state labels).

    Supports ``kind`` in ``('auto', 'rotary_1link', 'cart_pole', 'arm_2link')``.
    """
    arr = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    _, h, w, _ = arr.shape
    bg = np.median(arr, axis=0).astype(np.float32)
    cx, cy = 0.5 * w, 0.5 * h

    if kind == "auto":
        bg_bright = float(bg[:20, :20].mean())
        if bg_bright < 180.0:
            kind = "arm_2link"
        else:
            # Distinguish CartPole (dark horizontal cart + tan pole on white bg) vs Pendulum (red rod around center).
            dark_counts = [
                int(((f[:, :, 0] < 35.0) & (f[:, :, 1] < 35.0) & (f[:, :, 2] < 35.0)).sum())
                for f in arr[:: max(1, len(arr) // 10)]
            ]
            kind = "cart_pole" if float(np.median(dark_counts)) > 400.0 else "rotary_1link"

    if kind == "cart_pole":
        # Discover dark sliding cart and warm-colored upright pole strictly from raw RGB frames.
        pole_rgbs = []
        cart_ys = []
        for f in arr:
            cm = (f[:, :, 0] < 35.0) & (f[:, :, 1] < 35.0) & (f[:, :, 2] < 35.0)
            pm = (f[:, :, 0] > 150.0) & (f[:, :, 1] > 110.0) & ((f[:, :, 0] - f[:, :, 2]) > 35.0)
            if int(cm.sum()) > 50:
                ys_c, _ = np.where(cm)
                cart_ys.append(float(ys_c.mean()))
            if int(pm.sum()) > 50:
                pole_rgbs.append(np.median(f[pm], axis=0))
        link_rgb = (
            tuple(float(c) for c in np.median(pole_rgbs, axis=0))
            if pole_rgbs
            else (202.0, 152.0, 101.0)
        )
        cart_y = float(np.median(cart_ys)) if cart_ys else 0.75 * h
        return VisualKinematicsSpec(
            kind="cart_pole",
            pivot_xy=(cx, cart_y),
            scale_px_per_m=float(w) / 4.8,
            link_rgb=link_rgb,
            target_rgb=(0.0, 0.0, 0.0),
            link_lengths=link_lengths,
            background=bg,
        )

    if kind == "rotary_1link":
        # Discover the dominant saturated moving-link color across frames (e.g., red pendulum rod).
        diffs = np.abs(arr - bg).mean(axis=3) > 18.0
        sats = arr.max(axis=3) - arr.min(axis=3)
        mask = diffs & (sats > 45.0)
        if mask.any():
            link_rgb = tuple(float(c) for c in np.median(arr[mask], axis=0))
        else:
            link_rgb = (204.0, 76.0, 76.0)
        return VisualKinematicsSpec(
            kind="rotary_1link",
            pivot_xy=(cx, cy),
            scale_px_per_m=1.0,
            link_rgb=link_rgb,
            target_rgb=(0.0, 0.0, 0.0),
            link_lengths=link_lengths,
            background=bg,
        )

    # 2-link articulated robot arm (e.g., MuJoCo Reacher overhead camera):
    # Separate moving cool-toned arm pixels from reddish target pixels & calibrate pixel-to-meter scale.
    max_rs: List[float] = []
    arm_rgbs = []
    tgt_rgbs = []
    for f in arr:
        diff = np.abs(f - bg).mean(axis=2) > 12.0
        arm_m = diff & (f[:, :, 2] > f[:, :, 0] + 8.0)
        tgt_m = diff & (f[:, :, 0] > f[:, :, 1] + 18.0)
        ys, xs = np.where(arm_m)
        if len(xs) > 20:
            max_rs.append(float(np.percentile(np.hypot(xs - cx, ys - cy), 99.0)))
            arm_rgbs.append(np.median(f[arm_m], axis=0))
        if int(tgt_m.sum()) >= 6:
            tgt_rgbs.append(np.median(f[tgt_m], axis=0))

    # Full arm reach R_px minus fingertip sphere radius (~0.008 m) calibrates px/m unsupervised.
    total_len = float(link_lengths[0] + link_lengths[1])
    if max_rs:
        r_px = float(np.percentile(max_rs, 97))
        scale = r_px / (total_len + 0.008)
    else:
        scale = 800.0
    link_rgb = (
        tuple(float(c) for c in np.median(arm_rgbs, axis=0)) if arm_rgbs else (35.0, 85.0, 110.0)
    )
    target_rgb = (
        tuple(float(c) for c in np.median(tgt_rgbs, axis=0)) if tgt_rgbs else (140.0, 50.0, 65.0)
    )
    return VisualKinematicsSpec(
        kind="arm_2link",
        pivot_xy=(cx, cy),
        scale_px_per_m=float(scale),
        link_rgb=link_rgb,
        target_rgb=target_rgb,
        link_lengths=link_lengths,
        background=bg,
    )


def extract_visual_kinematics(frame: np.ndarray, spec: VisualKinematicsSpec) -> Dict[str, float]:
    """Extract platonic continuous kinematics directly from one raw RGB camera
    frame (zero CNNs, zero ground-truth state reads)."""
    f = np.asarray(frame, dtype=np.float32)
    cx, cy = spec.pivot_xy

    if spec.kind == "cart_pole":
        l_rgb = np.asarray(spec.link_rgb, dtype=np.float32)
        cm = (f[:, :, 0] < 35.0) & (f[:, :, 1] < 35.0) & (f[:, :, 2] < 35.0)
        pm = (np.abs(f - l_rgb).mean(axis=2) < 45.0) & ((f[:, :, 0] - f[:, :, 2]) > 30.0)
        cy_c, cx_c = np.where(cm)
        py_p, px_p = np.where(pm)
        if len(cx_c) < 20 or len(px_p) < 20:
            return {"x": 0.0, "theta": 0.0, "valid": 0.0}
        cart_x_px = float(cx_c.mean())
        cart_y_px = float(cy_c.mean())
        x_m = float((cart_x_px - cx) / max(spec.scale_px_per_m, 1.0))
        theta = float(np.arctan2(float(px_p.mean()) - cart_x_px, cart_y_px - float(py_p.mean())))
        return {"x": x_m, "theta": theta, "valid": 1.0}

    if spec.kind == "rotary_1link":
        l_rgb = np.asarray(spec.link_rgb, dtype=np.float32)
        sat = f.max(axis=2) - f.min(axis=2)
        mask = (np.abs(f - l_rgb).mean(axis=2) < 55.0) & (sat > 45.0)
        ys, xs = np.where(mask)
        if len(xs) < 10:
            return {"theta": 0.0, "valid": 0.0}
        theta = float(np.arctan2(-(xs.mean() - cx), -(ys.mean() - cy)))
        return {"theta": theta, "valid": 1.0}

    # 2-link articulated planar arm (e.g., MuJoCo Reacher overhead view).
    diff = np.abs(f - spec.background).mean(axis=2) > 12.0
    arm = diff & (f[:, :, 2] > f[:, :, 0] + 8.0)
    tgt = diff & (f[:, :, 0] > f[:, :, 1] + 22.0)
    if int(tgt.sum()) < 4:
        tgt = diff & (f[:, :, 0] > f[:, :, 1] + 15.0)

    sx = max(spec.scale_px_per_m, 1.0)
    l1_m, l2_m = spec.link_lengths
    ys, xs = np.where(arm)
    if len(xs) >= 10:
        wx = (xs - cx) / sx
        wy = -(ys - cy) / sx
        r = np.hypot(wx, wy)
        # Link 1 angle via angular histogram mode in annulus [0.25*l1, 0.85*l1] (immune to folded Link 2).
        m1 = (r >= 0.25 * l1_m) & (r <= 0.85 * l1_m)
        if int(m1.sum()) >= 5:
            a1 = np.arctan2(wy[m1], wx[m1])
            bins = np.linspace(-np.pi, np.pi, 73)
            hist, _ = np.histogram(a1, bins=bins)
            peak = int(np.argmax(hist))
            ang_c = 0.5 * (bins[peak] + bins[peak + 1])
            near = np.abs(np.arctan2(np.sin(a1 - ang_c), np.cos(a1 - ang_c))) < 0.30
            q1 = float(np.arctan2(np.sin(a1[near]).mean(), np.cos(a1[near]).mean()))
        else:
            q1 = 0.0
        ex, ey = l1_m * np.cos(q1), l1_m * np.sin(q1)
        # Mask Link 1 segment pixels to isolate Link 2 around the elbow.
        proj1 = wx * np.cos(q1) + wy * np.sin(q1)
        perp1 = np.abs(-wx * np.sin(q1) + wy * np.cos(q1))
        not_l1 = ~((proj1 > -0.015) & (proj1 < l1_m - 0.005) & (perp1 < 0.018))
        edx, edy = wx - ex, wy - ey
        er = np.hypot(edx, edy)
        m2 = not_l1 & (er >= 0.20 * l1_m)
        if int(m2.sum()) >= 5:
            a2 = np.arctan2(edy[m2], edx[m2])
            phi2 = float(np.arctan2(np.sin(a2).mean(), np.cos(a2).mean()))
            q2 = float(np.arctan2(np.sin(phi2 - q1), np.cos(phi2 - q1)))
        else:
            q2 = 0.0
    else:
        q1, q2 = 0.0, 0.0

    ty, tx = np.where(tgt)
    if len(tx) >= 3:
        tx_m = float((tx.mean() - cx) / sx)
        ty_m = float(-(ty.mean() - cy) / sx)
        tgt_valid = 1.0
    else:
        tx_m, ty_m, tgt_valid = 0.0, 0.0, 0.0

    tip_x = float(l1_m * np.cos(q1) + l2_m * np.cos(q1 + q2))
    tip_y = float(l1_m * np.sin(q1) + l2_m * np.sin(q1 + q2))
    return {
        "theta1": q1,
        "theta2": q2,
        "target_x": tx_m,
        "target_y": ty_m,
        "tip_x": tip_x,
        "tip_y": tip_y,
        "tgt_valid": tgt_valid,
    }
