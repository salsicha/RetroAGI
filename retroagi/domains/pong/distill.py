"""Stage 1 AI World Distiller for Pong: discover entities, arena bounds,
paddle contact zones, bounce angle law, opponent cadence, and scoring/serve
rules from bounded interaction with the real game, and compile them into a
fast executable ``DistilledPongModel`` (distilled_world.py).

Supports two observation modes:
- ``source="pixels"``: 100% unsupervised entity discovery directly from raw
  Atari 2600 RGB screens + actions + rewards (zero RAM reads).
- ``source="observations"``: reads only the observable entity positions
  ``(ball_x, ball_y, our_paddle, our_drawn, their_paddle)`` + actions +
  rewards (no internal velocity, bounce, frame-count, or serve rules) so
  the compiled ``DistilledPongModel`` operates natively in ``PongState``
  coordinates for ``--domain pong --use world=distilled``.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill

from .controller import Choice
from .distilled_world import (
    PARTS,
    DistilledController,
    DistilledPongModel,
    DistilledPongWorld,
    pong_skill_features,
    predict_arrival_y,
)
from .game import DOWN, STAY, UP


@dataclass
class ScreenLayout:
    """Unsupervised playfield & entity layout discovered from raw RGB screens."""

    background: np.ndarray  # [H, W, 3] uint8 temporal median
    play_y_min: int
    play_y_max: int
    our_x_band: Tuple[int, int]
    their_x_band: Tuple[int, int]
    ball_area_max: int = 24


def discover_screen_layout(screens: Sequence[np.ndarray], actions: Sequence[int]) -> ScreenLayout:
    """Discover the static background, playfield walls, ball, agent paddle
    (by action-motion correlation), and opponent paddle purely from raw RGB
    frames and actions — zero game-memory labels."""
    sample = np.stack(screens[:: max(1, len(screens) // 120)], axis=0)
    bg = np.median(sample, axis=0).astype(np.uint8)
    h, w, _ = bg.shape

    # Locate the top and bottom static horizontal walls: rows where nearly
    # every pixel across the frame shares the same color (different from the
    # dominant interior playfield color).
    mid_color = np.median(bg[h // 3 : 2 * h // 3], axis=(0, 1))
    row_std = bg.std(axis=1).mean(axis=1)
    row_diff = np.abs(bg.mean(axis=1) - mid_color).mean(axis=1)
    wall_rows = np.where((row_std < 3.0) & (row_diff > 15.0))[0]

    # Top wall is the lowest wall band in the upper third; bottom wall is the
    # highest wall band in the lower third.
    upper = wall_rows[wall_rows < h // 3]
    lower = wall_rows[wall_rows > 2 * h // 3]
    play_y_min = int(upper.max() + 1) if len(upper) else 34
    play_y_max = int(lower.min()) if len(lower) else 194

    # Track x-column occupancy of moving foreground pixels inside the playfield.
    col_hits = np.zeros(w, dtype=np.int64)
    col_y_hist: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    bg_play = bg[play_y_min:play_y_max]

    for t, scr in enumerate(screens):
        diff = np.any(np.abs(scr[play_y_min:play_y_max].astype(np.int16) - bg_play.astype(np.int16)) > 10, axis=2)
        if not diff.any():
            continue
        col_counts = diff.sum(axis=0)
        # Tall vertical bars (>= 8 px tall in a column) belong to paddles.
        paddle_cols = np.where(col_counts >= 8)[0]
        if len(paddle_cols):
            col_hits[paddle_cols] += 1
            # Split contiguous x-clusters.
            splits = np.where(np.diff(paddle_cols) > 2)[0] + 1
            for cluster in np.split(paddle_cols, splits):
                cx = int(round(float(cluster.mean())))
                ys = np.where(diff[:, cluster].any(axis=1))[0]
                col_y_hist[cx // 8].append((t, float(ys.min() + play_y_min)))

    # Find the two dominant fixed-x paddle bands (left and right).
    active_cols = np.where(col_hits > max(5, len(screens) // 50))[0]
    splits = np.where(np.diff(active_cols) > 4)[0] + 1
    clusters = [c for c in np.split(active_cols, splits) if len(c) >= 2]
    clusters.sort(key=lambda c: -int(col_hits[c].sum()))
    assert len(clusters) >= 2, f"Expected 2 paddle clusters, found {len(clusters)}"
    band_a = (int(clusters[0].min()) - 2, int(clusters[0].max()) + 2)
    band_b = (int(clusters[1].min()) - 2, int(clusters[1].max()) + 2)

    # Identify WHICH paddle band is controlled by our actions via action-dy
    # correlation (UP -> dy < 0, DOWN -> dy > 0).
    def action_corr(band: Tuple[int, int]) -> float:
        x0, x1 = max(0, band[0]), min(w, band[1] + 1)
        prev_y = None
        score, n = 0.0, 0
        for t, scr in enumerate(screens):
            diff = np.any(
                np.abs(scr[play_y_min:play_y_max, x0:x1].astype(np.int16) - bg_play[:, x0:x1].astype(np.int16)) > 10,
                axis=2,
            )
            ys = np.where(diff.any(axis=1))[0]
            if len(ys) < 6:
                prev_y = None
                continue
            y_now = float(ys.min() + play_y_min)
            if prev_y is not None and t >= 2:
                dy = y_now - prev_y
                act = actions[t - 2]  # allow 1-2 frame actuator lag
                if act == UP and dy != 0:
                    score += -dy
                    n += 1
                elif act == DOWN and dy != 0:
                    score += dy
                    n += 1
            prev_y = y_now
        return score / max(1, n)

    if action_corr(band_a) >= action_corr(band_b):
        our_band, their_band = band_a, band_b
    else:
        our_band, their_band = band_b, band_a

    return ScreenLayout(
        background=bg,
        play_y_min=play_y_min,
        play_y_max=play_y_max,
        our_x_band=our_band,
        their_x_band=their_band,
    )


def extract_entities_from_screen(screen: np.ndarray, layout: ScreenLayout) -> Tuple[int, int, Optional[int], Optional[int]]:
    """Extract ``(ball_x, ball_y, our_y, their_y)`` in raw screen coordinates
    from a single RGB frame using ``layout`` (zero RAM)."""
    y0, y1 = layout.play_y_min, layout.play_y_max
    diff = np.any(
        np.abs(screen[y0:y1].astype(np.int16) - layout.background[y0:y1].astype(np.int16)) > 10,
        axis=2,
    )
    h_play, w = diff.shape

    def paddle_top(band: Tuple[int, int]) -> Optional[int]:
        x0, x1 = max(0, band[0]), min(w, band[1] + 1)
        ys = np.where(diff[:, x0:x1].any(axis=1))[0]
        return int(ys.min() + y0) if len(ys) >= 4 else None

    our_y = paddle_top(layout.our_x_band)
    their_y = paddle_top(layout.their_x_band)

    # Mask out only each paddle's active vertical rectangle so a ball approaching
    # a paddle's column above/below it or grazing its edge remains visible.
    ball_mask = diff.copy()
    for (bx0, bx1), py in ((layout.our_x_band, our_y), (layout.their_x_band, their_y)):
        if py is not None:
            ry0 = max(0, py - y0 - 1)
            ry1 = min(h_play, py - y0 + 18)
            ball_mask[ry0:ry1, max(0, bx0) : min(w, bx1 + 1)] = False

    bys, bxs = np.where(ball_mask)
    if (
        1 <= len(bys) <= layout.ball_area_max
        and int(bxs.max() - bxs.min()) <= 4
        and int(bys.max() - bys.min()) <= 6
    ):
        ball_x = int(bxs.min())
        ball_y = int(bys.min() + y0)
    else:
        ball_x, ball_y = 0, 0
    return ball_x, ball_y, our_y, their_y


def _mode_int(values: Sequence[int], default: int) -> int:
    if not values:
        return default
    return Counter(int(v) for v in values).most_common(1)[0][0]


def _discover_cadence(zeros: Sequence[int], moving: Sequence[int], min_p: int = 2, max_p: int = 16) -> int:
    """Discover a periodic rest cadence ``p`` (entity skips motion when
    ``t % p == r``) from frame indices where motion stalled vs occurred."""
    if len(zeros) < 10 or len(moving) < 20:
        return 0
    best_p, best_score = 0, 0.0
    for p in range(min_p, max_p + 1):
        z_counts = Counter(t % p for t in zeros)
        m_counts = Counter(t % p for t in moving)
        for r in range(p):
            z_in = z_counts[r]
            m_in = m_counts[r]
            total_in = z_in + m_in
            if total_in < 5:
                continue
            prec = z_in / total_in
            rec = z_in / len(zeros)
            if prec >= 0.85 and rec >= 0.70:
                f1 = 2 * prec * rec / (prec + rec)
                # Prefer smaller period on near-ties (e.g. 8 over 16).
                score = f1 - 0.002 * p
                if score > best_score:
                    best_score = score
                    best_p = p
    return best_p


def _build_bounce_table(
    hits: Dict[int, List[int]],
    lo_reach: int,
    hi_reach: int,
) -> Dict[int, int]:
    """Fit a smooth monotonic bounce-speed lookup table ``meet -> vy`` from
    observed paddle contact offsets and outgoing vertical speeds."""
    if not hits:
        return {m: 0 for m in range(lo_reach, hi_reach + 1)}

    # Median outgoing speed at each observed integer meet offset.
    obs_keys = sorted(hits)
    raw = {k: int(round(float(np.median(hits[k])))) for k in obs_keys}

    # Pool adjacent violators (isotonic non-decreasing regression) so noisy
    # single-sample offsets cannot invert the physical paddle-angle gradient.
    vals = [float(raw[k]) for k in obs_keys]
    weights = [float(len(hits[k])) for k in obs_keys]
    blocks = [[vals[i], weights[i], [i]] for i in range(len(obs_keys))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w_sum = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w_sum
            blocks[i] = [avg, w_sum, blocks[i][2] + blocks[i + 1][2]]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    mono: Dict[int, int] = {}
    for avg, _, idxs in blocks:
        v = int(round(avg))
        for idx in idxs:
            mono[obs_keys[idx]] = v

    # Fill every integer offset in [lo_reach, hi_reach] by linear interpolation.
    table: Dict[int, int] = {}
    m_keys = sorted(mono)
    for m in range(lo_reach, hi_reach + 1):
        if m in mono:
            table[m] = mono[m]
        elif m < m_keys[0]:
            table[m] = mono[m_keys[0]]
        elif m > m_keys[-1]:
            table[m] = mono[m_keys[-1]]
        else:
            right_idx = next(j for j, k in enumerate(m_keys) if k > m)
            k0, k1 = m_keys[right_idx - 1], m_keys[right_idx]
            frac = (m - k0) / (k1 - k0)
            table[m] = int(round(mono[k0] * (1.0 - frac) + mono[k1] * frac))
    return table


def distill_from_traces(traces: Sequence[Sequence[dict]]) -> DistilledPongModel:
    """Identify every rule of ``DistilledPongModel`` purely from observed
    interaction traces — zero hand-coded game physics constants.

    Each frame dict contains ``ball_x``, ``ball_y``, ``our_y``, ``our_drawn``,
    ``their_y``, ``action``, ``reward`` (and optional ``knob_charge``,
    ``knob_reading``).
    """
    free_vx: List[int] = []
    top_wall_ys: List[int] = []
    bot_wall_ys: List[int] = []
    wall_nudges: List[int] = []

    our_hit_xs: List[int] = []
    their_hit_xs: List[int] = []
    our_meets: List[int] = []
    their_meets: List[int] = []
    bounce_obs: Dict[int, List[int]] = defaultdict(list)

    opp_steps: List[int] = []
    opp_zero_t: List[int] = []
    opp_move_t: List[int] = []
    their_serve_ys: List[int] = []

    our_ys: List[int] = []
    our_zero_t: List[int] = []
    our_move_t: List[int] = []

    past_us_xs: List[int] = []
    past_them_xs: List[int] = []
    serve_waits: List[int] = []
    serve_x_l: List[int] = []
    serve_x_r: List[int] = []
    serve_y_u: List[int] = []
    serve_y_d: List[int] = []

    global_t = 0
    # First pass: collect horizontal range so we know left/right ends.
    all_bx = [f["ball_x"] for tr in traces for f in tr if f["ball_y"] > 0]
    if not all_bx:
        raise ValueError("No active ball frames found in interaction traces")
    x_min_obs, x_max_obs = min(all_bx), max(all_bx)
    x_mid = 0.5 * (x_min_obs + x_max_obs)
    mid_lo = x_min_obs + 0.22 * (x_max_obs - x_min_obs)
    mid_hi = x_max_obs - 0.22 * (x_max_obs - x_min_obs)

    for tr in traces:
        n = len(tr)
        # Track runs of ball_y == 0 for serve_wait.
        out_run = 0
        just_scored = False
        for t in range(n):
            f = tr[t]
            our_ys.append(int(f["our_y"]))

            # Score events.
            if f["reward"] < 0:
                if t > 0 and tr[t - 1]["ball_y"] > 0:
                    past_us_xs.append(int(tr[t - 1]["ball_x"]))
                elif f["ball_y"] > 0:
                    past_us_xs.append(int(f["ball_x"]))
                just_scored = True
                out_run = 0
            elif f["reward"] > 0:
                if t > 0 and tr[t - 1]["ball_y"] > 0:
                    past_them_xs.append(int(tr[t - 1]["ball_x"]))
                elif f["ball_y"] > 0:
                    past_them_xs.append(int(f["ball_x"]))
                just_scored = True
                out_run = 0

            if f["ball_y"] == 0:
                if just_scored:
                    out_run += 1
            else:
                if just_scored and out_run >= 10:
                    serve_waits.append(out_run)
                    their_serve_ys.append(int(f["their_y"]))
                    if t + 1 < n and tr[t + 1]["ball_y"] > 0:
                        vx0 = int(tr[t + 1]["ball_x"] - f["ball_x"])
                        vy0 = int(tr[t + 1]["ball_y"] - f["ball_y"])
                        if vx0 < 0:
                            serve_x_l.append(int(f["ball_x"]))
                        elif vx0 > 0:
                            serve_x_r.append(int(f["ball_x"]))
                        if vy0 < 0:
                            serve_y_u.append(int(f["ball_y"]))
                        elif vy0 > 0:
                            serve_y_d.append(int(f["ball_y"]))
                just_scored = False
                out_run = 0

            # Opponent motion and cadence (while ball is in play and far enough).
            if t + 1 < n and f["ball_y"] > 0 and tr[t + 1]["ball_y"] > 0:
                gap = int(f["ball_y"] - f["their_y"])
                d_theirs = int(tr[t + 1]["their_y"] - f["their_y"])
                if abs(gap) >= 4:
                    if d_theirs == 0:
                        opp_zero_t.append(global_t + t)
                    elif np.sign(d_theirs) == np.sign(gap) and abs(d_theirs) <= 6:
                        opp_steps.append(abs(d_theirs))
                        opp_move_t.append(global_t + t)

            # Our paddle cadence (during sustained motion away from walls).
            if 1 <= t < n - 1 and f["action"] in (UP, DOWN):
                d_prev = int(f["our_y"] - tr[t - 1]["our_y"])
                d_next = int(tr[t + 1]["our_y"] - f["our_y"])
                if d_next != 0 and abs(d_next) <= 20:
                    our_move_t.append(global_t + t)
                elif d_prev != 0 and d_next == 0:
                    our_zero_t.append(global_t + t)

            # Ball transitions (requires t-1, t, t+1 all in play).
            if 1 <= t < n - 1 and tr[t - 1]["ball_y"] > 0 and f["ball_y"] > 0 and tr[t + 1]["ball_y"] > 0:
                bx_prev, by_prev = int(tr[t - 1]["ball_x"]), int(tr[t - 1]["ball_y"])
                bx, by = int(f["ball_x"]), int(f["ball_y"])
                bx_next, by_next = int(tr[t + 1]["ball_x"]), int(tr[t + 1]["ball_y"])
                vx_in, vy_in = bx - bx_prev, by - by_prev
                vx_out, vy_out = bx_next - bx, by_next - by

                if vx_in == vx_out and 0 < abs(vx_in) <= 4:
                    free_vx.append(abs(vx_in))

                # Mid-arena wall bounces (away from both paddles, vx unchanged).
                if vx_in == vx_out and mid_lo <= bx <= mid_hi:
                    if vy_in < 0 and vy_out > 0:
                        top_wall_ys.append(by)
                        nudge = vy_out - (-vy_in)
                        if 0 <= nudge <= 3:
                            wall_nudges.append(nudge)
                    elif vy_in > 0 and vy_out < 0:
                        bot_wall_ys.append(by)
                        nudge = (-vy_out) - vy_in
                        if 0 <= nudge <= 3:
                            wall_nudges.append(nudge)

                # Paddle hits (vx reverses sign cleanly, without teleportation).
                if 0 < vx_in <= 3 and -3 <= vx_out < 0 and abs(vy_in) <= 4 and abs(vy_out) <= 4 and bx > x_mid:
                    meet = by - int(f["our_drawn"])
                    if -10 <= meet <= 24:
                        our_hit_xs.append(bx)
                        our_meets.append(meet)
                        if t + 2 < n and tr[t + 2]["ball_y"] > 0:
                            vy_after = int(tr[t + 2]["ball_y"] - by_next)
                            if abs(vy_after) <= 4:
                                bounce_obs[meet].append(vy_after)
                elif -3 <= vx_in < 0 and 0 < vx_out <= 3 and abs(vy_in) <= 4 and abs(vy_out) <= 4 and bx < x_mid:
                    meet = by - int(f["their_y"])
                    if -10 <= meet <= 24:
                        their_hit_xs.append(bx)
                        their_meets.append(meet)
                        if t + 2 < n and tr[t + 2]["ball_y"] > 0:
                            vy_after = int(tr[t + 2]["ball_y"] - by_next)
                            if abs(vy_after) <= 4:
                                bounce_obs[meet].append(vy_after)

        global_t += n

    ball_vx = _mode_int(free_vx, 1)
    top_wall = int(np.percentile(top_wall_ys, 90)) if top_wall_ys else int(min(f["ball_y"] for tr in traces for f in tr if f["ball_y"] > 0))
    bottom_wall = int(np.percentile(bot_wall_ys, 10)) if bot_wall_ys else int(max(f["ball_y"] for tr in traces for f in tr if f["ball_y"] > 0))
    wall_nudge = _mode_int(wall_nudges, 1)

    if our_hit_xs:
        ox0 = int(np.percentile(our_hit_xs, 2))
        ox1 = int(np.percentile(our_hit_xs, 98))
        # Ensure contact zone spans at least 4 pixels (paddle thickness).
        if ox1 - ox0 < 4:
            ox1 = ox0 + 4
        our_turn_x = (ox0, ox1)
    else:
        our_turn_x = (x_max_obs - 17, x_max_obs - 13)

    if their_hit_xs:
        tx0 = int(np.percentile(their_hit_xs, 2))
        tx1 = int(np.percentile(their_hit_xs, 98))
        if tx1 - tx0 < 4:
            tx0 = tx1 - 4
        their_turn_x = (tx0, tx1)
    else:
        their_turn_x = (x_min_obs + 12, x_min_obs + 16)

    our_reach = (int(min(our_meets)), int(max(our_meets))) if our_meets else (-2, 15)
    their_reach = (int(min(their_meets)), int(max(their_meets))) if their_meets else (-4, 14)

    lo_b = min(our_reach[0], their_reach[0])
    hi_b = max(our_reach[1], their_reach[1])
    bounce_table = _build_bounce_table(bounce_obs, lo_b, hi_b)

    opp_step = _mode_int(opp_steps, 2)
    opp_rest = _discover_cadence(opp_zero_t, opp_move_t, min_p=3, max_p=16) or 8
    their_serve_top = _mode_int(their_serve_ys, (top_wall + bottom_wall) // 2)

    our_top = int(min(our_ys)) if our_ys else 38
    our_bottom = int(max(our_ys)) if our_ys else 219
    our_cadence = _discover_cadence(our_zero_t, our_move_t, min_p=2, max_p=4) or 2

    past_us = _mode_int(past_us_xs, x_max_obs)
    past_them = _mode_int(past_them_xs, x_min_obs)
    serve_wait = int(round(float(np.median(serve_waits)))) if serve_waits else 63
    mid_x = int(round(x_mid))
    mid_y = (top_wall + bottom_wall) // 2
    serve_x_left = _mode_int(serve_x_l, mid_x - 1)
    serve_x_right = _mode_int(serve_x_r, mid_x + 1)
    serve_y_up = _mode_int(serve_y_u, mid_y)
    serve_y_down = _mode_int(serve_y_d, mid_y + 2)

    return DistilledPongModel(
        ball_vx=ball_vx,
        top_wall=top_wall,
        bottom_wall=bottom_wall,
        wall_nudge=wall_nudge,
        our_turn_x=our_turn_x,
        their_turn_x=their_turn_x,
        our_reach=our_reach,
        their_reach=their_reach,
        bounce_table=bounce_table,
        opp_step=opp_step,
        opp_rest=opp_rest,
        their_serve_top=their_serve_top,
        our_top=our_top,
        our_bottom=our_bottom,
        our_cadence=our_cadence,
        past_us=past_us,
        past_them=past_them,
        serve_wait=serve_wait,
        serve_x_left=serve_x_left,
        serve_x_right=serve_x_right,
        serve_y_up=serve_y_up,
        serve_y_down=serve_y_down,
    )


def collect_exploratory_traces(
    total_frames: int = 16000,
    seed: int = 42,
    source: str = "observations",
) -> Tuple[List[List[dict]], Optional[ScreenLayout]]:
    """Run a bounded exploratory session in real Atari Pong to excite every
    physical mode (paddle sweeps, full range of bounce contact offsets, wall
    bounces, opponent tracking, and scoring/serves).

    When ``source == "pixels"``, returns tracks extracted 100% unsupervised
    from raw RGB screens (zero RAM reads). When ``source == "observations"``,
    reads only the observable entity positions ``(ball_x, ball_y, our_y,
    our_drawn, their_y)`` (no velocity, frame counter, or internal timers).
    """
    from .game import RealPong

    rng = np.random.default_rng(seed)
    game = RealPong()
    screen = game.reset()
    screens: List[np.ndarray] = []
    actions: List[int] = []
    rewards: List[int] = []
    obs_trace: List[dict] = []

    # Simple exploratory policy that:
    # - spends the first 400 frames sweeping UP/DOWN to cover full paddle bounds,
    # - then tracks the ball with a randomly drawn offset in [-4, 15] per rally
    #   so hits cover the ENTIRE paddle face, plus occasional misses so both
    #   sides score and serve timers are observed.
    # In pixel mode, first collect 600 warmup frames to discover the screen
    # layout unsupervised (zero RAM), then use the discovered pixel tracker
    # to sweep hits across the entire paddle face — still with ZERO RAM!
    layout: Optional[ScreenLayout] = None
    offset = 6
    miss_rally = False
    last_act = STAY
    last_pix_by, last_pix_oy = 0, 110

    for t in range(total_frames):
        if t < 180:
            action = UP
        elif t < 360:
            action = DOWN
        elif source == "pixels" and t < 600:
            if t % 20 == 0:
                last_act = int(rng.choice([STAY, UP, DOWN], p=[0.2, 0.4, 0.4]))
            action = last_act
        else:
            if source == "pixels" and layout is None:
                layout = discover_screen_layout(screens, actions)
            if t % 90 == 0:
                offset = int(rng.integers(-4, 17))
                miss_rally = bool(rng.random() < 0.12)
            if source == "observations":
                m_now = game.memory()
                by, py = m_now.ball_y, m_now.our_paddle
            else:
                by, py = last_pix_by, last_pix_oy
            if by > 0 and not miss_rally:
                target = by - offset
                action = UP if py > target + 2 else (DOWN if py < target - 2 else STAY)
            else:
                if t % 18 == 0:
                    last_act = int(rng.choice([STAY, UP, DOWN], p=[0.2, 0.4, 0.4]))
                action = last_act

        next_screen, reward, over = game.step(action)
        screens.append(next_screen)
        actions.append(action)
        rewards.append(reward)

        if source == "pixels" and layout is not None:
            _, pby, poy, _ = extract_entities_from_screen(next_screen, layout)
            last_pix_by = pby
            if poy is not None:
                last_pix_oy = poy

        if source == "observations":
            m = game.memory()
            obs_trace.append(
                {
                    "ball_x": m.ball_x,
                    "ball_y": m.ball_y,
                    "our_y": m.our_paddle,
                    "our_drawn": m.our_drawn,
                    "their_y": m.their_paddle,
                    "action": action,
                    "reward": reward,
                }
            )
        if over:
            screen = game.reset()

    game.close()

    if source == "observations":
        return [obs_trace], None

    if layout is None:
        layout = discover_screen_layout(screens[: min(len(screens), 2500)], actions[: min(len(actions), 2500)])
    pix_trace: List[dict] = []
    last_our = (layout.play_y_min + layout.play_y_max) // 2
    last_their = last_our
    for t, scr in enumerate(screens):
        bx, by, oy, ty = extract_entities_from_screen(scr, layout)
        if oy is not None:
            last_our = oy
        if ty is not None:
            last_their = ty
        pix_trace.append(
            {
                "ball_x": bx,
                "ball_y": by,
                "our_y": last_our,
                "our_drawn": last_our,
                "their_y": last_their,
                "action": actions[t],
                "reward": rewards[t],
            }
        )
    return [pix_trace], layout


def verify_against_real_pong(model: DistilledPongModel, frames: int = 5000, seed: int = 999) -> dict:
    """Measure 1-step state agreement of ``model`` against real Atari Pong on
    held-out interaction frames, plus execution throughput (fps)."""
    from .block_pong import PongState
    from .game import RealPong
    from .knob import Knob
    from .real import state_from_memory

    rng = np.random.default_rng(seed)
    game = RealPong()
    game.reset()
    knob = Knob(step=0)

    checked = 0
    ball_exact = 0
    ball_close = 0
    ours_exact = 0
    theirs_exact = 0
    score_exact = 0

    for t in range(frames):
        m_before = game.memory()
        s = state_from_memory(m_before, Knob(knob.charge, knob.step, knob.held))
        action = int(rng.choice([STAY, UP, DOWN])) if t % 12 == 0 else (UP if m_before.ball_y and m_before.our_paddle > m_before.ball_y - 6 else DOWN)
        _, _, over = game.step(action)
        knob.press(action)
        m_after = game.memory()

        model.step(s, action)
        checked += 1
        if s.ball_x == m_after.ball_x and s.ball_y == m_after.ball_y:
            ball_exact += 1
        if abs(s.ball_x - m_after.ball_x) <= 1 and abs(s.ball_y - m_after.ball_y) <= 2:
            ball_close += 1
        if s.ours == m_after.our_paddle and s.drawn == m_after.our_drawn:
            ours_exact += 1
        if s.theirs == m_after.their_paddle:
            theirs_exact += 1
        if s.points == (m_after.our_score, m_after.their_score):
            score_exact += 1
        if over:
            game.reset()
            knob = Knob(step=0)
    game.close()

    # Speed benchmark (100,000 steps in pure Python arithmetic).
    bench_state = model.random_situation(0, "level")
    t0 = time.perf_counter()
    n_bench = 100_000
    for i in range(n_bench):
        model.step(bench_state, i % 3)
    dt = time.perf_counter() - t0

    return {
        "checked": checked,
        "ball_exact": ball_exact / max(1, checked),
        "ball_close": ball_close / max(1, checked),
        "ours_exact": ours_exact / max(1, checked),
        "theirs_exact": theirs_exact / max(1, checked),
        "score_exact": score_exact / max(1, checked),
        "fps": n_bench / max(dt, 1e-9),
        "realtime_x": (n_bench / max(dt, 1e-9)) / 60.0,
    }


def distill_pong_fast_skill(
    model: DistilledPongModel,
    n_episodes: int = 180,
    hidden: int = 48,
    steps: int = 1800,
    seed: int = 7,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill Pong's multi-frame rollout search planner inside
    ``DistilledPongWorld`` into a tiny compiled pure-NumPy ``CompiledSkillPolicy``
    (<0.015 ms/step, zero rollout search, zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X_rows = []
    Y_rows = []
    teacher = DistilledController(model)

    for ep in range(n_episodes):
        st = model.random_situation(ep * 13 + seed, "level" if (ep % 2 == 0) else "return")
        if ep % 4 == 0:
            # Include fresh-knob starts (step=0, held=False) matching RealPong resets.
            from .knob import Knob

            st.knob = Knob()
        world = DistilledPongWorld(model, st, "level")
        world.reset()
        for _ in range(4):
            s = world.state
            if teacher._coming(s):
                part = int(PARTS[int(rng.integers(len(PARTS)))])
                choice = Choice("return", part)
            else:
                choice = Choice("rest", int(rng.integers(3)))
            teacher.start(choice, s)
            if teacher.event is not None:
                continue
            for _ in range(180):
                s = world.state
                phase = teacher.phase or "rest"
                if phase == "meet":
                    frames_left, ay = predict_arrival_y(s, model)
                    goal_top = float(ay - teacher.aim[choice.part])
                elif phase == "away":
                    frames_left, goal_top = 0, float(teacher.middle)
                else:
                    frames_left, goal_top = 0, float(teacher.rests[choice.part])
                act = teacher.press(s)
                if teacher.event is not None:
                    break
                X_rows.append(pong_skill_features(s, phase, goal_top, frames_left, model))
                Y_rows.append(int(act))
                if world.step(act).over:
                    break
            if world.state.points != st.points:
                break

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    # Balance UP/DOWN/STAY classes so rare movement frames aren't drowned out by STAY.
    idx_stay = np.where(Y == STAY)[0]
    idx_up = np.where(Y == UP)[0]
    idx_dn = np.where(Y == DOWN)[0]
    per_cls = max(len(idx_up), len(idx_dn), 4000)
    sel = np.concatenate(
        [
            rng.choice(idx_stay, size=min(per_cls, len(idx_stay)), replace=False),
            rng.choice(idx_up, size=per_cls, replace=True),
            rng.choice(idx_dn, size=per_cls, replace=True),
        ]
    )
    rng.shuffle(sel)
    t0 = time.perf_counter()
    policy = distill_fast_skill(
        X[sel],
        Y[sel],
        mode="discrete",
        hidden=hidden,
        steps=steps,
        batch_size=256,
        lr=5e-3,
        seed=seed,
    )
    train_s = time.perf_counter() - t0
    acc = float(np.mean(np.argmax(policy.forward(X), axis=1) == Y))
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return policy, {"train_s": train_s, "samples": len(X), "acc": acc, "ms_per_step": ms_per_step}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Distill a fast Block Pong world from bounded real-Pong interaction")
    parser.add_argument("--frames", type=int, default=16000)
    parser.add_argument("--source", choices=("observations", "pixels"), default="observations")
    parser.add_argument("--output", default="artifacts/pong/distilled_world.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    traces, layout = collect_exploratory_traces(total_frames=args.frames, seed=args.seed, source=args.source)
    model = distill_from_traces(traces)
    model.save(args.output)
    dt = time.perf_counter() - t0

    print(f"Distilled Block Pong ({args.source}, {args.frames} frames in {dt:.1f}s) -> {args.output}")
    if layout is not None:
        print(
            f"  Discovered screen layout: play_y=[{layout.play_y_min}, {layout.play_y_max}] "
            f"ours_x={layout.our_x_band} theirs_x={layout.their_x_band}"
        )
    print(f"  Ball: vx={model.ball_vx} walls=({model.top_wall}, {model.bottom_wall}) nudge={model.wall_nudge}")
    print(f"  Our paddle: x={model.our_turn_x} reach={model.our_reach} range=({model.our_top}, {model.our_bottom}) cadence={model.our_cadence}")
    print(f"  Their paddle: x={model.their_turn_x} reach={model.their_reach} step={model.opp_step} rest={model.opp_rest} serve_top={model.their_serve_top}")
    print(f"  Scoring/serve: past_us={model.past_us} past_them={model.past_them} wait={model.serve_wait} serve_x=({model.serve_x_left}, {model.serve_x_right}) serve_y=({model.serve_y_up}, {model.serve_y_down})")
    print(f"  Bounce table: {model.bounce_table}")

    if args.source == "observations":
        stats = verify_against_real_pong(model, frames=5000)
        print(
            f"  Held-out real Pong verification ({stats['checked']} frames): "
            f"ball_exact={stats['ball_exact']*100:.2f}% ball_close={stats['ball_close']*100:.2f}% "
            f"ours={stats['ours_exact']*100:.2f}% theirs={stats['theirs_exact']*100:.2f}% "
            f"score={stats['score_exact']*100:.2f}%"
        )
        print(f"  Compiled Block Pong speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
