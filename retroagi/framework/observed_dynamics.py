"""A dynamics model identified from what is seen (interfaces.Dynamics), for
worlds of boxes moving in a plane: x to the right, y downward, solids as
boxes with a top to stand on.

Nothing here knows what any thing is. Each thing's motion is fitted to its
own recent places (its ``track``): how fast it moves, whether it speeds up
downward (it falls) or not (it flies), whether it rests on a solid, comes
out of one, or bounces. What the fit of one thing shows is remembered for
its ``type`` (any label the state source gives: things of one type are
taken to move alike), so the second thing of a type is predicted from its
first sighting: how hard that type falls, how fast it leaves the ground when
it bounces, how far below its box its feet are, how far out of a solid it
comes. The memory starts empty with each new model (one a play), with the
domain's priors for what has not been seen.

A thing needs ``box`` (x0, y0, x1, y1 now), ``vx`` and ``vy`` (the state
source's own estimate, used until its track says more), ``track`` (its
places as seen, oldest first, ending now: (x, y) of one point of it each
frame; None or short: not known yet), ``type`` and ``ref`` (which thing it
is, from frame to frame). A solid needs ``x0``, ``top``, ``x1``, ``bottom``
and ``kind``. Each thing is given ``path``: its box each frame from now.

How a thing moves on, by what is seen of it now:
- inside a solid (its box overlaps one) and not of a type seen to fall, or
  seen to come out of one: it passes through solids, straight on at its
  type's pace; rising, until it is out of the solid by as much as its type
  has been seen to come out (its own height, if never seen);
- resting (still vertically, a solid's top just under it): it moves along
  the top at its speed, turns back at a wall it walks into, and falls off
  the end under its type's gravity;
- in the air and moving up or down, or of a type seen to fall: it falls on
  until it lands on a top (rising, it passes through what is above it), and
  leaves the top again at its type's bounce speed if that type has been
  seen to bounce;
- in the air otherwise, or of a type seen to move on steadily inside
  solids: it flies straight on through everything.
A type seen to turn back often with no wall in its way (it paces to and
fro) is taken to move sideways at its track's average speed, not its
latest.
A track shorter than ``measured`` frames says nothing yet: the state
source's own estimate of its speed stands.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from numba import njit

# A fit explains a stretch of a track if it is nowhere further off than
# this (pixels: places are whole pixels).
FIT = 1.0
STILL = 0.75
# The simplest motion (still, steady, speeding up) that explains at least
# this share of the longest stretch any of them explains is the one taken.
SHARE = 0.75
# A box this far into a solid on both axes (pixels), with this share of
# its area in it, is inside it (a thing landing on a corner is not).
INSIDE = 2.0
INSIDE_SHARE = 0.3
# Speeding up downward at least this much is falling (pixels a frame, a frame).
FALLS = 0.04
# A fall seen over at least this many frames tells its type's gravity; a
# thing still that long on a top, how far below its box its feet are (at the
# top of a slow hop it is still a few frames).
TOLD = 8
# A move down of at least this much, then RISES moves up of as much each,
# is a bounce (pixels a frame; a thing set back a pixel or two as it lands
# has not bounced).
BOUNCED = 1.0
RISES = 3
# A thing still for this many frames after coming out of a solid has come
# out as far as it does.
OUT_FRAMES = 4
# A steady move seen over at least this many frames tells its type's pace
# in and out of a solid; a thing moving on inside a solid that long tells
# that solids do not stop its type.
PACED = 6
# A steady fall seen over at least this many frames is the fastest its type
# falls (a slow fall looks steady over fewer).
FASTEST_FRAMES = 12
# A type whose sideways runs between turns with no wall in the way last
# fewer frames than this (the middle one of its last TURNS) paces to and fro.
PACES = 32
TURNS = 5
# A wall this near ahead of a thing that turned explains the turn (pixels).
WALL_NEAR = 6.0
# A falling thing lands on a top it is already this far below (pixels: the
# game lets a landing sink in a pixel or two before it sets it back).
SUNK = 3.0
# Passive prediction-error horizon (frames) and uncertainty safety pad bounds.
ERROR_HORIZON = 8
UNCERT_FLOOR = 0.20
MAX_UNCERT_PAD = 1.5
UNCERT_SCALE = 3.0
# Circular-orbit fit thresholds (minimum frames, minimum radius, max radial
# error in pixels, minimum angular speed in rad/frame, max angular jitter).
CIRCLE_MIN_FRAMES = 8
CIRCLE_MIN_RADIUS = 6.0
CIRCLE_TOL = 2.0
CIRCLE_MIN_OMEGA = 0.015
CIRCLE_OMEGA_STD = 0.08


def _ema(old: Optional[float], new: float, alpha: float = 0.25) -> float:
    return new if old is None else (1.0 - alpha) * old + alpha * new


@dataclass
class Seen:
    """What has been seen of the things of one type (None: not yet)."""

    gravity: Optional[float] = None  # speeding up downward, in the air
    fastest: Optional[float] = None  # the steady speed its fall ends at
    fell: float = 0.0  # the fastest it has been seen to fall
    bounce: Optional[float] = None  # speed upward as it leaves the ground it landed on
    feet: Optional[float] = None  # a top it rests on, below its box's bottom
    out: Optional[float] = None  # its box's bottom above a solid's top it came out of, once still
    through_frames: int = 0  # frames observed moving continuously inside a solid
    solid_frames: int = 0  # frames observed resting on or bouncing off a solid
    runs: tuple = ()  # frames its last sideways runs lasted before a turn no wall explains
    edge_turns: int = 0  # turns observed right at a supporting solid's edge
    ledge_falls: int = 0  # times observed walking off a solid's edge and falling
    orbit_frames: int = 0  # frames observed matching a circular orbit
    err_rate: float = 0.0  # EMA of passive prediction error (pixels per frame)
    err_samples: int = 0  # number of passive error evaluations observed
    pace: Optional[float] = (
        None  # its steady speed up or down in and out of a solid (the most seen)
    )

    @property
    def through(self) -> bool:
        """Whether solids do not stop this type (statistical evidence over
        frames spent moving through solids vs resting/bouncing on them)."""
        if self.pace is not None:
            return True
        return self.through_frames >= PACED and self.through_frames >= self.solid_frames

    @property
    def paces(self) -> bool:
        """Whether it turns back often with no wall in its way."""
        return len(self.runs) >= 2 and sorted(self.runs)[len(self.runs) // 2] < PACES

    @property
    def turns_at_edge(self) -> bool:
        """Whether it patrols a ledge by turning back at its ends."""
        return self.edge_turns >= 2 and self.edge_turns > self.ledge_falls

    @classmethod
    def from_dict(cls, d: dict) -> "Seen":
        data = dict(d)
        if "runs" in data:
            data["runs"] = tuple(data["runs"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _fit_circle(track: np.ndarray) -> Optional[tuple]:
    """Fit a constant-speed circular orbit ``(cx, cy, radius, theta0, omega)``
    to ``track`` (shape [N, 2], oldest first), or None if the points do not
    lie tightly on a rotating circle."""
    n = len(track)
    if n < CIRCLE_MIN_FRAMES:
        return None
    pts = track[-min(n, 24) :]
    x, y = pts[:, 0], pts[:, 1]
    if np.ptp(x) < 2.0 or np.ptp(y) < 2.0:
        return None
    # Reject linear-x motion (straight flights and ballistic parabolas) so
    # parabolic hops never alias to a large-radius circular arc.
    t = np.arange(len(pts), dtype=np.float64)
    tm = t.mean()
    vx_lin = float(((t - tm) * (x - x.mean())).sum() / max(1.0, ((t - tm) ** 2).sum()))
    x_lin_err = float(np.max(np.abs(x - (x.mean() + vx_lin * (t - tm)))))
    if x_lin_err <= 0.9:
        return None
    # Linear least-squares circle fit: 2*x*cx + 2*y*cy + c = x^2 + y^2
    A = np.column_stack((2.0 * x, 2.0 * y, np.ones(len(pts))))
    b = x * x + y * y
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if r2 <= CIRCLE_MIN_RADIUS * CIRCLE_MIN_RADIUS or r2 > 140.0 * 140.0:
        return None
    radius = float(np.sqrt(r2))
    radii = np.hypot(x - cx, y - cy)
    if float(np.max(np.abs(radii - radius))) > CIRCLE_TOL:
        return None
    angles = np.unwrap(np.arctan2(y - cy, x - cx))
    if abs(float(angles[-1] - angles[0])) < 0.35:
        return None
    dtheta = np.diff(angles)
    omega = float(np.mean(dtheta))
    if abs(omega) < CIRCLE_MIN_OMEGA or float(np.std(dtheta)) > CIRCLE_OMEGA_STD:
        return None
    return cx, cy, radius, float(angles[-1]), omega


def _roll_circle(
    box: tuple, cx: float, cy: float, radius: float, theta0: float, omega: float, frames: int
) -> np.ndarray:
    """Roll ``box`` (whose top-left corner sits at ``theta0`` on the fitted
    circle) forward ``frames`` frames at angular speed ``omega``."""
    w, h = box[2] - box[0], box[3] - box[1]
    k = np.arange(frames + 1, dtype=np.float64)
    angles = theta0 + omega * k
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    out = np.empty((frames + 1, 4), dtype=np.float64)
    out[:, 0] = xs
    out[:, 1] = ys
    out[:, 2] = xs + w
    out[:, 3] = ys + h
    out[0] = box
    return out


@njit(cache=True)
def _stretch(series, degree, tolerance):
    """The longest recent stretch of ``series`` (oldest first) that a
    polynomial of ``degree`` in time fits within ``tolerance``: (its
    frames, the speed now, the speeding up); 0 frames if none does."""
    n = series.shape[0]
    for w in range(n, degree + 1, -1):
        s = series[n - w :]
        t = np.arange(-(w - 1), 1).astype(np.float64)
        if degree == 0:
            speed, more = 0.0, 0.0
            fitted = np.full(w, s.mean())
        elif degree == 1:
            tm, sm = t.mean(), s.mean()
            speed = ((t - tm) * (s - sm)).sum() / ((t - tm) ** 2).sum()
            more = 0.0
            fitted = sm + speed * (t - tm)
        else:
            a = np.empty((w, 3))
            a[:, 0] = 1.0
            a[:, 1] = t
            a[:, 2] = t * t
            c = np.linalg.solve(a.T @ a, a.T @ s)
            speed, more = c[1], 2.0 * c[2]
            fitted = a @ c
        if np.abs(s - fitted).max() <= tolerance:
            return w, speed, more
    return 0, 0.0, 0.0


@njit(cache=True)
def _motion(series, curved):
    """(speed now, speeding up, frames it has been still, frames a steady
    speed was read over) of one axis of a track: the simplest of still,
    steady and (``curved``) speeding up that explains SHARE of the longest
    stretch any explains; (nan, 0, 0, 0) when the track is too short to
    say."""
    still, _, _ = _stretch(series, 0, STILL)
    steady, speed, _ = _stretch(series, 1, FIT)
    bent, bent_speed, more = (0, 0.0, 0.0)
    if curved:
        bent, bent_speed, more = _stretch(series, 2, FIT)
        if bent < 5:
            bent = 0
    longest = max(still, steady, bent)
    if bent and more < FALLS:
        # (a curve that is not a fall: a thing slowing to a stop, or noise)
        bent, longest = 0, max(still, steady)
    if still >= 2 and still >= SHARE * longest:
        return 0.0, 0.0, still, 0
    if steady >= 3 and steady >= SHARE * longest:
        return speed, 0.0, 0, steady
    if bent:
        return bent_speed, more, 0, 0
    return np.nan, 0.0, 0, 0


@njit(cache=True)
def _roll(things, solids, frames, wall_depth, sunk):
    """Each thing's box for ``frames`` frames. A row of ``things``: box (4),
    vx, vy, gravity, fastest fall, through (1: solids do not stop it),
    resting (1), feet (a top it stands on, below its box's bottom), bounce
    (speed upward off a landing; 0: it stays down), the highest and the
    lowest its top may go (through things: nan, no end), turns_at_edge (1:
    reverses horizontally when the solid beneath its middle ends)."""
    out = np.empty((things.shape[0], frames + 1, 4))
    for e in range(things.shape[0]):
        x0, y0, x1, y1 = things[e, 0], things[e, 1], things[e, 2], things[e, 3]
        vx, vy, gravity, fastest = things[e, 4], things[e, 5], things[e, 6], things[e, 7]
        through, resting, feet, bounce = (
            things[e, 8] > 0,
            things[e, 9] > 0,
            things[e, 10],
            things[e, 11],
        )
        highest, lowest = things[e, 12], things[e, 13]
        turns_at_edge = things[e, 14] > 0
        out[e, 0] = (x0, y0, x1, y1)
        for k in range(1, frames + 1):
            if through:
                if gravity > 0.0:
                    vy = min(vy + gravity, fastest)
                dy = vy
                if not np.isnan(highest) and y0 + dy < highest:
                    dy, vy = min(0.0, highest - y0), 0.0
                if not np.isnan(lowest) and y0 + dy > lowest:
                    dy, vy = max(0.0, lowest - y0), 0.0
                x0, x1, y0, y1 = x0 + vx, x1 + vx, y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
                continue
            nx0, nx1 = x0 + vx, x1 + vx
            if vx != 0.0:  # a wall (a solid beside it, rising above its feet) turns it back
                for i in range(solids.shape[0]):
                    if (
                        nx0 < solids[i, 2]
                        and solids[i, 0] < nx1
                        and solids[i, 1] < y1 - wall_depth
                        and y0 < solids[i, 3]
                        and not (x0 < solids[i, 2] and solids[i, 0] < x1)
                    ):
                        vx = -vx
                        nx0, nx1 = x0 + vx, x1 + vx
                        break
            dy = 0.0
            if resting:
                mid = 0.5 * (nx0 + nx1)
                under = False
                for i in range(solids.shape[0]):
                    if turns_at_edge:
                        if (
                            solids[i, 0] <= mid <= solids[i, 2]
                            and abs(solids[i, 1] - (y1 + feet)) <= 1.0
                        ):
                            under = True
                            break
                    else:
                        if (
                            nx0 < solids[i, 2]
                            and solids[i, 0] < nx1
                            and abs(solids[i, 1] - (y1 + feet)) <= 1.0
                        ):
                            under = True
                            break
                if not under:
                    if turns_at_edge and vx != 0.0:
                        vx = -vx
                        nx0, nx1 = x0 + vx, x1 + vx
                    else:
                        resting, vy = False, 0.0  # off its end: it falls
            if not resting:
                vy = min(vy + gravity, fastest)
                dy = vy
                if vy > 0:
                    low = y1 + feet
                    for i in range(solids.shape[0]):
                        if (
                            nx0 < solids[i, 2]
                            and solids[i, 0] < nx1
                            and low - sunk <= solids[i, 1] <= low + vy
                        ):
                            dy = solids[i, 1] - low
                            if bounce > 0:
                                vy = -bounce
                            else:
                                resting, vy = True, 0.0
                            break
            x0, x1, y0, y1 = nx0, nx1, y0 + dy, y1 + dy
            out[e, k] = (x0, y0, x1, y1)
    return out


class ObservedDynamics:
    """The model (module notes). The priors, for what has not been seen:
    ``gravity`` and ``fastest`` (how a thing falls: pixels a frame gained
    each frame, and at most), ``reach`` (how far from a box's bottom the top it
    rests on may be), ``wall_depth`` (a side this far below a solid's top
    is a wall), ``measured`` (frames of a track before it is believed over
    the state source's estimate), ``ignored`` (kinds of solid that stop
    none of these things)."""

    def __init__(
        self,
        gravity: float = 0.5,
        fastest: float = 4.5,
        reach: float = 6.0,
        wall_depth: float = 2.0,
        measured: int = 8,
        ignored: Sequence[str] = (),
        priors: Optional[dict] = None,
        uncertainty_pad: bool = False,
    ):
        self.gravity, self.fastest, self.reach, self.wall_depth = (
            gravity,
            fastest,
            reach,
            wall_depth,
        )
        self.measured, self.ignored = measured, tuple(ignored)
        self.uncertainty_pad = uncertainty_pad
        self.seen: dict = {
            k: (Seen.from_dict(v) if isinstance(v, dict) else Seen(**asdict(v)))
            for k, v in (priors or {}).items()
        }  # type -> Seen
        self.came_out: dict = (
            {}
        )  # ref -> the top of the solid it was seen coming out of (it goes back in there)
        self.inside: dict = {}  # ref -> frames it has been inside a solid
        self.heading: dict = {}  # ref -> [the way it moves sideways (1, -1), frames it has]
        self.was_resting: dict = {}  # ref -> whether resting last frame (to count ledge falls)
        self._preds: dict = {}  # ref -> [(target_frame, pred_x0, pred_y0)]
        self.frame: int = 0

    def save_priors(self, path: str | Path) -> None:
        """Persist the learned per-type dynamics parameters to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {str(k): asdict(v) for k, v in self.seen.items()}
        Path(path).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")

    @classmethod
    def from_priors(cls, path: str | Path, **kwargs) -> "ObservedDynamics":
        """Create an ObservedDynamics pre-seeded with learned priors from ``path``
        while keeping passive online adaptation active during play."""
        raw = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        return cls(priors=raw, **kwargs)

    def uncertainty(self, thing) -> float:
        """Empirical safety pad (pixels) driven by passive prediction errors for
        ``thing``'s type above UNCERT_FLOOR."""
        if not self.uncertainty_pad:
            return 0.0
        seen = self.seen.get(thing.type)
        if seen is None or seen.err_samples < 4 or seen.err_rate <= UNCERT_FLOOR:
            return 0.0
        return float(min(MAX_UNCERT_PAD, (seen.err_rate - UNCERT_FLOOR) * UNCERT_SCALE))

    def _solids(self, solids: Sequence) -> np.ndarray:
        kept = [(s.x0, s.top, s.x1, s.bottom) for s in solids if s.kind not in self.ignored]
        return np.array(kept, np.float64).reshape(-1, 4)

    def _track(self, thing) -> Optional[np.ndarray]:
        """``thing``'s track if it is long enough to believe."""
        if thing.track is None or len(thing.track) < self.measured:
            return None
        return np.asarray(thing.track, np.float64).reshape(-1, 2)

    def _read(self, thing, solids: np.ndarray) -> tuple:
        """What ``thing``'s track and the solids say of it now: (vx, vy,
        speeding up downward, frames still vertically, frames its steady
        vertical speed was read over, the solid it is inside or -1, the top
        it rests on or None)."""
        vx, vy, more, still, steady = thing.vx, thing.vy, 0.0, 0, 0
        track = self._track(thing)
        if track is not None:
            speed, _, _, _ = _motion(track[:, 0].copy(), False)
            if not np.isnan(speed):
                vx = speed
            speed, more, still, steady = _motion(track[:, 1].copy(), True)
            if not np.isnan(speed):
                vy = speed
            if (self.seen.get(thing.type) or Seen()).paces:
                vx = (track[-1, 0] - track[0, 0]) / (len(track) - 1)
        x0, y0, x1, y1 = thing.box
        inside, deepest = -1, 0.0
        for i, (sx0, top, sx1, bottom) in enumerate(solids):
            across, down = min(x1, sx1) - max(x0, sx0), min(y1, bottom) - max(y0, top)
            if (
                min(across, down) >= INSIDE
                and across * down >= INSIDE_SHARE * (x1 - x0) * (y1 - y0)
                and (across * down > deepest)
            ):
                inside, deepest = i, across * down
        rests = None
        if inside < 0 and vy == 0.0:
            # (the top nearest its box's bottom: some boxes reach below their feet)
            tops = [
                top
                for sx0, top, sx1, _ in solids
                if x0 < sx1 and sx0 < x1 and -self.reach <= top - y1 <= self.reach
            ]
            rests = min(tops, key=lambda top: abs(top - y1)) if tops else None
        return vx, vy, more, still, steady, inside, rests

    def observe(self, things: Sequence, solids: Sequence) -> None:
        """Remember for each thing's type what its track shows now, and update
        passive prediction-error statistics from earlier predictions."""
        self.frame += 1
        packed = self._solids(solids)
        present = set()
        for thing in things:
            present.add(thing.ref)
            seen = self.seen.setdefault(thing.type, Seen())
            x0, y0, x1, y1 = thing.box
            # Passive prediction-error update against what we predicted ERROR_HORIZON ago.
            preds = self._preds.get(thing.ref)
            if preds:
                kept_preds = []
                for tf, px, py in preds:
                    if tf == self.frame:
                        err = float(np.hypot(x0 - px, y0 - py))
                        seen.err_rate = _ema(
                            seen.err_rate if seen.err_samples else None, err / ERROR_HORIZON, 0.1
                        )
                        seen.err_samples += 1
                    elif tf > self.frame:
                        kept_preds.append((tf, px, py))
                self._preds[thing.ref] = kept_preds
            vx, vy, more, still, steady, inside, rests = self._read(thing, packed)
            # Count ledge falls (was resting, now falling in air) to distinguish
            # walkers from ledge-turning pacers.
            if self.was_resting.get(thing.ref) and rests is None and vy > 0.2:
                seen.ledge_falls += 1
            self.was_resting[thing.ref] = rests is not None
            # A thing in a solid that neither falls nor is of a type seen to
            # (a hop passes up through the blocks above it) is passing through it;
            # a falling thing moving downward inside a solid (not stopped by its
            # top) also passes through solids (ballistic projectiles / fountains).
            falling_inside = inside >= 0 and vy > 0.5
            passing = inside >= 0 and more < FALLS and seen.gravity is None
            if passing or falling_inside:
                self.inside[thing.ref] = self.inside.get(thing.ref, 0) + 1
                if (passing and self.inside[thing.ref] >= PACED and (vx != 0.0 or vy != 0.0)) or (
                    falling_inside and self.inside[thing.ref] >= 2
                ):
                    seen.through_frames += 1
                if passing and (
                    vy < 0 or self._track(thing) is None
                ):  # (first seen in a solid: coming out of it)
                    self.came_out[thing.ref] = packed[inside, 1]
            else:
                self.inside.pop(thing.ref, None)
                if (
                    inside < 0
                    and thing.ref in self.came_out
                    and still >= OUT_FRAMES
                    and seen.pace is not None
                ):
                    emerged = self.came_out[thing.ref] - y1
                    if emerged > 0.0:
                        seen.out = _ema(seen.out, emerged, 0.35)
            self._turns(thing, seen, packed, rests)
            track = self._track(thing)
            emerging = thing.ref in self.came_out
            purely_vertical = track is not None and float(np.ptp(track[:, 0])) < 1.0
            if (
                (passing or emerging)
                and purely_vertical
                and seen.orbit_frames == 0
                and vy != 0.0
                and abs(vy) <= 1.5
                and steady >= PACED
            ):
                # (its full speed: slowing to a stop it shows less; pure vertical solid-emergers only)
                seen.pace = max(seen.pace or 0.0, abs(vy))
                seen.through_frames += PACED
            if rests is not None and not (passing or emerging):
                seen.solid_frames += 1
                if still >= TOLD:
                    seen.feet = _ema(seen.feet, rests - y1, 0.35)
            if track is None or passing or emerging or seen.out is not None:
                continue
            if len(track) >= CIRCLE_MIN_FRAMES and _fit_circle(track) is not None:
                seen.orbit_frames += 1
                seen.through_frames += PACED
                if seen.orbit_frames >= PACED:
                    seen.pace = None
                    seen.out = None
                continue
            if rests is None and more >= FALLS and abs(vy) < 0.85 * (seen.fastest or self.fastest):
                # Trim any leading flat/grounded frames from the track before fitting
                # gravity so walking off a ledge doesn't dilute the parabola's curvature.
                ys = track[:, 1].copy()
                dy = np.diff(ys)
                start = 0
                for k in range(len(dy) - 1, 0, -1):
                    if dy[k] == 0.0 and dy[k - 1] == 0.0:
                        start = k + 1
                        break
                sub = ys[start:]
                sub_dy = np.diff(sub)
                # Require genuine downward acceleration (velocity actually increased,
                # not a piecewise-linear bend from rising to level flight).
                if len(sub) >= TOLD and float(sub_dy[-1] - sub_dy[0]) >= 1.0:
                    frames_fit, _, gained = _stretch(sub, 2, FIT)
                    if frames_fit >= TOLD and gained >= FALLS:
                        seen.gravity = _ema(seen.gravity, gained, 0.25)
            if rests is None and seen.gravity is not None:
                seen.fell = max(seen.fell, vy)
                if steady >= FASTEST_FRAMES and vy >= 1.0:
                    seen.fastest = _ema(seen.fastest, vy, 0.25)
            # A bounce: down, then up off a supporting solid top.
            moves = np.diff(track[:, 1])
            for k in range(len(moves) - RISES, 0, -1):
                if moves[k - 1] >= BOUNCED and (moves[k : k + RISES] <= -BOUNCED).all():
                    low = track[k, 1] + (y1 - y0)  # its box's bottom where it turned
                    at = track[k, 0] - track[-1, 0]
                    tops = [
                        top
                        for sx0, top, sx1, _ in packed
                        if x0 + at < sx1
                        and sx0 < x1 + at
                        and -self.reach <= top - low <= self.reach
                    ]
                    if tops:
                        seen.solid_frames += PACED
                        seen.feet = _ema(
                            seen.feet, min(tops, key=lambda top: abs(top - low)) - low, 0.35
                        )
                        rise = track[k + 1 :, 1].copy()
                        frames_fit, speed, gained = _stretch(rise, 2, FIT)
                        if frames_fit == len(rise) >= TOLD:
                            seen.bounce = _ema(seen.bounce, -(speed - gained * frames_fit), 0.35)
                    break
        # Record lightweight passive predictions every ERROR_HORIZON // 2 frames
        # when uncertainty padding is enabled.
        if self.uncertainty_pad and things and (self.frame % (ERROR_HORIZON // 2) == 0):
            self.paths(things, solids, ERROR_HORIZON)
            for thing in things:
                if thing.path is not None and len(thing.path) > ERROR_HORIZON:
                    p = thing.path[ERROR_HORIZON]
                    self._preds.setdefault(thing.ref, []).append(
                        (self.frame + ERROR_HORIZON, float(p[0]), float(p[1]))
                    )
        for kept in (self.came_out, self.inside, self.heading, self.was_resting, self._preds):
            for ref in [ref for ref in kept if ref not in present]:
                del kept[ref]

    def _turns(self, thing, seen: Seen, solids: np.ndarray, rests: Optional[float] = None) -> None:
        """Note the run a thing ended if it has turned back with no wall
        ahead of it, and detect ledge-edge patrol turns."""
        track = self._track(thing)
        if track is None:
            return
        speed, _, _, _ = _motion(track[:, 0].copy(), False)
        if np.isnan(speed) or speed == 0.0:
            return
        way = 1 if speed > 0 else -1
        heading = self.heading.setdefault(thing.ref, [way, 0])
        if heading[0] == way:
            heading[1] += 1
            return
        x0, y0, x1, y1 = thing.box
        walled = any(
            top < y1 - self.wall_depth
            and y0 < bottom
            and (0.0 <= sx0 - x1 <= WALL_NEAR if heading[0] > 0 else 0.0 <= x0 - sx1 <= WALL_NEAR)
            for sx0, top, sx1, bottom in solids
        )
        if not walled:
            # Check whether the supporting solid ended right ahead in the old direction.
            if rests is not None:
                mid = 0.5 * (x0 + x1)
                probe_x = mid + (WALL_NEAR if heading[0] > 0 else -WALL_NEAR)
                continues = any(
                    sx0 <= probe_x <= sx1 and abs(top - rests) <= 1.0 for sx0, top, sx1, _ in solids
                )
                if not continues:
                    seen.edge_turns += 1
            seen.runs = (seen.runs + (heading[1],))[-TURNS:]
        self.heading[thing.ref] = [way, 1]

    def _prior_gravity(self) -> float:
        """How a type not yet seen to fall is taken to: as the types seen
        to do (their middle one), or the prior."""
        known = sorted(seen.gravity for seen in self.seen.values() if seen.gravity is not None)
        return known[len(known) // 2] if known else self.gravity

    def paths(self, things: Sequence, solids: Sequence, frames: int) -> None:
        if not things:
            return
        packed = self._solids(solids)
        rows = np.empty((len(things), 15))
        roll_indices = []
        for idx, thing in enumerate(things):
            seen = self.seen.get(thing.type) or Seen()
            vx, vy, more, _, steady, inside, rests = self._read(thing, packed)
            # Check for constant-speed circular orbit (e.g. rotating arms/firebars)
            # when horizontal motion is genuinely curved (not steady linear vx) and not resting.
            track = self._track(thing)
            if track is not None and rests is None and len(track) >= CIRCLE_MIN_FRAMES:
                _, _, _, x_steady = _motion(track[:, 0].copy(), False)
                if x_steady < len(track) - 2:
                    circle = _fit_circle(track)
                    if circle is not None:
                        thing.path = _roll_circle(thing.box, *circle, frames)
                        if hasattr(thing, "pad"):
                            thing.pad = self.uncertainty(thing)
                        continue
            x0, y0, x1, y1 = thing.box
            feet = seen.feet if seen.feet is not None else 0.0
            gravity, through, resting, highest = 0.0, True, False, np.nan
            falls = more >= FALLS or seen.gravity is not None
            came_out = (
                packed[inside, 1] if inside >= 0 and not falls else self.came_out.get(thing.ref)
            )
            passing = came_out is not None or (seen.through and rests is None)
            if passing and seen.pace is not None and (vy != 0.0 or (inside >= 0 and track is None)):
                # just begun to move, or just seen: at its type's pace (out, if not seen to go in)
                vy = seen.pace if vy > 0 else -seen.pace
            if came_out is not None:
                if vy < 0:  # coming out of a solid: as far as its type does
                    out = seen.out if seen.out is not None else y1 - y0
                    highest = came_out - out - (y1 - y0)
            elif rests is not None:
                through, resting, feet = False, True, rests - y1
                gravity = seen.gravity if seen.gravity is not None else self._prior_gravity()
            elif seen.through and falls:
                # Ballistic projectile/fountain/leaper passing through solids under gravity.
                through = True
                gravity = more if more >= FALLS else seen.gravity
                if more < FALLS and steady:
                    vy += gravity * (steady - 1) / 2
            elif not seen.through and (vy != 0.0 or falls):
                through = False
                gravity = (
                    more
                    if more >= FALLS
                    else seen.gravity if seen.gravity is not None else self._prior_gravity()
                )
                if (
                    more < FALLS and steady
                ):  # a steady speed read over frames it was gaining speed: their middle's
                    vy += gravity * (steady - 1) / 2
            fastest = max(seen.fastest if seen.fastest is not None else self.fastest, seen.fell)
            row = rows[len(roll_indices)]
            row[:] = (
                x0,
                y0,
                x1,
                y1,
                vx,
                vy,
                gravity,
                fastest,
                through,
                resting,
                feet,
                (seen.bounce or 0.0) if not through else 0.0,
                highest,
                np.nan,
                1.0 if seen.turns_at_edge else 0.0,
            )
            roll_indices.append(idx)
        if roll_indices:
            rolled = _roll(rows[: len(roll_indices)], packed, frames, self.wall_depth, SUNK)
            for idx, path in zip(roll_indices, rolled):
                thing = things[idx]
                thing.path = path
                if hasattr(thing, "pad"):
                    thing.pad = self.uncertainty(thing)


def fit_priors(
    domain, levels: int = 80, scenes: int = 15, first_seed: int = 50000, max_frames: int = 1200
) -> ObservedDynamics:
    """Identify per-type dynamics parameters purely from passive observation
    during random practice-world interaction (no real-game data, no hand-coded
    entity motion constants)."""
    from .agent import Agent

    model = domain.using(dynamics="observed").controller().dynamics
    model.uncertainty_pad = True
    plays = [("level", s) for s in range(first_seed, first_seed + levels)]
    plays += [
        (k, s)
        for s in range(first_seed, first_seed + scenes)
        for k in domain.practices
        if k != "level"
    ]
    for kind, seed in plays:
        world = domain.practice(seed, kind)
        world.reset()
        source = domain.truth_source()
        agent = Agent(source, domain.behaviour, domain.controller, domain.idle)
        agent.reset(seed, domain.modes[0])
        for _ in range(min(world.budget, max_frames)):
            state = source.read(world)
            if state is not None:
                model.observe(state.enemies + state.items, state.solids)
            if world.step(agent.step(state)).over or world.passed:
                break
        world.close()
        # Reset per-episode ref caches between plays while keeping learned ``seen``.
        model.came_out.clear()
        model.inside.clear()
        model.heading.clear()
        model.was_resting.clear()
        model._preds.clear()
    return model


def main(argv=None) -> int:
    import argparse

    from . import registry

    parser = argparse.ArgumentParser(
        description="Identify entity dynamics priors from practice worlds"
    )
    registry.arguments(parser)
    parser.add_argument("--levels", type=int, default=80)
    parser.add_argument("--scenes", type=int, default=15)
    parser.add_argument("--first-seed", type=int, default=50000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    domain = registry.chosen(args)
    model = fit_priors(domain, levels=args.levels, scenes=args.scenes, first_seed=args.first_seed)
    model.save_priors(args.output)
    print(f"Identified {len(model.seen)} entity types -> {args.output}")
    for k, v in sorted(model.seen.items()):
        print(
            f"  {k:12s}: g={v.gravity} max={v.fastest} bounce={v.bounce} feet={v.feet} "
            f"through={v.through} edge={v.turns_at_edge} pace={v.pace} out={v.out} err={v.err_rate:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
