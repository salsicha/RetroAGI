"""Passive self-motion identification: learn an agent's own horizontal and
vertical kinematics from interaction trajectories, in plain arithmetic.

Reads recorded trajectories of ``(x, y, direction, jump, grounded, run)``
— integer or sub-pixel positions and the buttons pressed — and identifies
the agent's motion parameters (walk/run top speeds, accelerations, coasting
and skidding decelerations, air control, terminal fall speed, and
speed-dependent jump takeoff and rising/falling gravities) by fitting
position quadratics over contiguous motion segments.

Zero deep-learning libraries and zero domain imports: runs in microseconds
per frame for fast control loops and predictive rollouts.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class JumpRegime:
    """Identified vertical jump law for takeoffs at ``abs(vx) >= min_speed``."""

    min_speed: float
    takeoff_vy: float
    g_up: float
    g_down: float


@dataclass
class SelfMotionParams:
    """Identified kinematic parameters for a 2D land/jump body."""

    max_walk: float = 1.5
    max_run: float = 2.5
    accel_walk: float = 0.0371
    accel_run: float = 0.0557
    decel: float = 0.0508
    skid_decel: float = 0.1016
    air_accel_walk: float = 0.0371
    air_accel_run: float = 0.0557
    air_decel: float = 0.0508
    run_carry_frames: int = 10
    max_fall: float = 4.0
    stomp_vy: float = -4.0
    jump_regimes: Tuple[JumpRegime, ...] = (JumpRegime(0.0, -4.0, 0.125, 0.4375),)

    def regime_for(self, abs_vx: float) -> JumpRegime:
        chosen = self.jump_regimes[0]
        for regime in self.jump_regimes:
            if abs_vx >= regime.min_speed:
                chosen = regime
        return chosen

    def to_dict(self) -> dict:
        d = asdict(self)
        d["jump_regimes"] = [asdict(r) for r in self.jump_regimes]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "SelfMotionParams":
        regimes = tuple(JumpRegime(**r) for r in data.get("jump_regimes", ()))
        kwargs = {k: v for k, v in data.items() if k != "jump_regimes"}
        if regimes:
            kwargs["jump_regimes"] = regimes
        return cls(**kwargs)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path) -> "SelfMotionParams":
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class IdentifiedMotion:
    """Stateful kinematic stepper executing ``SelfMotionParams``.

    Implements the same ``advance(direction, jump, grounded, y, run=True)``,
    ``wall_contact()``, ``vertical_contact()``, and ``bounce()`` interface
    as a hand-transcribed body model, using only the identified parameters.
    """

    params: SelfMotionParams = field(default_factory=SelfMotionParams)
    vx: float = 0.0
    vy: float = 0.0
    x_rem: float = 0.0
    y_rem: float = 0.0
    g_up: float = 0.125
    g_down: float = 0.4375
    gravity: float = 0.4375
    origin_y: float = 0.0
    previous_jump: bool = False
    facing: int = 1
    moving: int = 0
    running_timer: int = 0

    def sync(
        self,
        vx: float,
        vy: float,
        *,
        previous_jump: bool = False,
        facing: Optional[int] = None,
        origin_y: float = 0.0,
    ) -> None:
        self.vx = float(vx)
        self.vy = float(vy)
        self.x_rem = 0.0
        self.y_rem = 0.0
        self.previous_jump = bool(previous_jump)
        if facing is not None:
            self.facing = int(facing)
        elif abs(vx) > 1e-6:
            self.facing = 1 if vx > 0 else -1
        self.moving = 1 if vx > 1e-6 else (-1 if vx < -1e-6 else 0)
        regime = self.params.regime_for(abs(vx))
        self.g_up = regime.g_up
        self.g_down = regime.g_down
        self.gravity = regime.g_up if vy < 0 and previous_jump else regime.g_down
        self.origin_y = float(origin_y)

    def advance(
        self, *, direction: int, jump: bool, grounded: bool, y: float, run: bool = True
    ) -> Tuple[int, int, bool]:
        """Step one frame and return integer ``(dx, dy, jumped)``."""
        p = self.params
        self.running_timer = max(0, self.running_timer - 1)
        abs_vx = abs(self.vx)
        jumped = bool(jump and not self.previous_jump and grounded)
        if jumped:
            regime = p.regime_for(abs_vx)
            self.g_up = regime.g_up
            self.g_down = regime.g_down
            self.gravity = regime.g_up
            self.vy = regime.takeoff_vy
            self.y_rem = 0.0
            self.origin_y = float(y)
            grounded = False

        if grounded:
            running = (direction == self.moving) and (run or self.running_timer > 0)
            if direction == self.moving and run and direction != 0:
                self.running_timer = p.run_carry_frames
        else:
            running = abs_vx >= 0.625 * p.max_run

        cap = p.max_run if running else p.max_walk

        if grounded:
            if direction != 0:
                if self.moving != 0 and direction != self.moving:
                    accel = p.skid_decel
                    if abs_vx < 0.6875:
                        self.vx = 0.0
                        self.moving = direction
                else:
                    accel = p.accel_run if running else p.accel_walk
                self.facing = direction
                self.vx += direction * accel
                if direction > 0:
                    self.vx = min(cap, self.vx)
                else:
                    self.vx = max(-cap, self.vx)
            else:
                if abs_vx <= p.decel:
                    self.vx = 0.0
                else:
                    self.vx -= np.sign(self.vx) * p.decel
        elif direction != 0:
            if self.moving != 0 and direction != self.moving:
                accel = p.air_decel
            else:
                accel = p.air_accel_run if running else p.air_accel_walk
            self.vx += direction * accel
            if direction > 0:
                self.vx = min(cap, self.vx)
            else:
                self.vx = max(-cap, self.vx)

        if abs(self.vx) > 1e-9:
            self.moving = 1 if self.vx > 0 else -1
        else:
            self.moving = 0

        raw_x = self.x_rem + self.vx
        dx = int(np.floor(raw_x))
        self.x_rem = raw_x - dx

        dy = 0
        if not grounded:
            if self.vy >= 0.0 or (
                not (jump and self.previous_jump) and self.origin_y - float(y) >= 1.0
            ):
                self.gravity = self.g_down
            raw_y = self.y_rem + self.vy
            dy = int(np.floor(raw_y))
            self.y_rem = raw_y - dy
            self.vy = min(p.max_fall, self.vy + self.gravity)
        else:
            self.vy = 0.0
            self.y_rem = 0.0

        self.previous_jump = bool(jump)
        return dx, dy, jumped

    def wall_contact(self) -> None:
        self.vx = 0.0

    def vertical_contact(self) -> None:
        self.vy = 0.0
        self.y_rem = 0.0

    def bounce(self) -> None:
        self.vy = self.params.stomp_vy
        self.gravity = self.g_down


def _quad_fit(ys: np.ndarray) -> Tuple[float, float, float]:
    """Fit ``y(t) = c0 + v0 * t + 0.5 * a * t^2``; return ``(v0, a, rmse)``."""
    t = np.arange(len(ys), dtype=np.float64)
    design = np.column_stack((np.ones_like(t), t, 0.5 * t * t))
    coef, *_ = np.linalg.lstsq(design, ys.astype(np.float64), rcond=None)
    pred = design @ coef
    rmse = float(np.sqrt(np.mean((ys - pred) ** 2)))
    return float(coef[1]), float(coef[2]), rmse


def _contiguous_runs(mask: np.ndarray, min_len: int = 6) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start = -1
    for i, flag in enumerate(mask):
        if flag and start < 0:
            start = i
        elif not flag and start >= 0:
            if i - start >= min_len:
                runs.append((start, i))
            start = -1
    if start >= 0 and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def _smooth_vx(xs: np.ndarray, half: int = 2) -> np.ndarray:
    """Central difference velocity estimate robust to integer pixel rounding."""
    n = len(xs)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n - 1, i + half)
        out[i] = (xs[hi] - xs[lo]) / max(1, hi - lo)
    return out


def identify_self_motion(
    trajectories: Sequence[Sequence[Tuple[float, float, int, bool, bool, bool]]],
    speed_thresholds: Sequence[float] = (0.0, 1.0, 1.5625, 1.75),
) -> SelfMotionParams:
    """Fit ``SelfMotionParams`` from passive interaction trajectories.

    Each trajectory is a sequence of ``(x, y, direction, jump, grounded, run)``
    frames where ``(x, y)`` is the agent's position before taking
    ``(direction, jump, run)`` on that frame.
    """
    walk_speeds: List[float] = []
    run_speeds: List[float] = []
    accel_walk_est: List[float] = []
    accel_run_est: List[float] = []
    decel_est: List[float] = []
    skid_est: List[float] = []
    air_accel_walk_est: List[float] = []
    air_accel_run_est: List[float] = []
    air_decel_est: List[float] = []
    fall_speeds: List[float] = []

    # Per-jump observations: (takeoff_abs_vx, takeoff_vy, g_up, g_down)
    jump_obs: List[Tuple[float, float, Optional[float], Optional[float]]] = []

    for traj in trajectories:
        if len(traj) < 8:
            continue
        xs = np.array([f[0] for f in traj], dtype=np.float64)
        ys = np.array([f[1] for f in traj], dtype=np.float64)
        dirs = np.array([int(f[2]) for f in traj], dtype=np.int64)
        jumps = np.array([bool(f[3]) for f in traj], dtype=bool)
        grounds = np.array([bool(f[4]) for f in traj], dtype=bool)
        runs = np.array([bool(f[5]) for f in traj], dtype=bool)

        dy = np.diff(ys)
        vx = _smooth_vx(xs, half=2)

        # 1. Steady-state walk / run caps from sustained grounded motion.
        for t in range(3, len(traj) - 3):
            if (
                grounds[t]
                and dirs[t] != 0
                and np.all(dirs[t - 2 : t + 2] == dirs[t])
                and np.all(grounds[t - 2 : t + 2])
            ):
                spd = abs(vx[t])
                if spd > 0.25:
                    if runs[t] and np.all(runs[t - 2 : t + 2]):
                        run_speeds.append(spd)
                    elif not runs[t] and np.all(~runs[t - 2 : t + 2]):
                        walk_speeds.append(spd)

        # 2. Terminal fall speed from sustained airborne descents (smoothed
        # over a 4-frame window so single-frame fractional carries don't
        # inflate the cap).
        vy = _smooth_vx(ys, half=2)
        air_down = (~grounds[:-1]) & (dy > 0)
        for lo, hi in _contiguous_runs(air_down, min_len=8):
            fall_speeds.extend(vy[lo + 2 : hi - 1].tolist())

    max_walk = float(np.percentile(walk_speeds, 95)) if walk_speeds else 1.5
    max_run = float(np.percentile(run_speeds, 95)) if run_speeds else max(2.5, max_walk)
    max_fall = float(np.percentile(fall_speeds, 95)) if fall_speeds else 4.0

    # Second pass: fit accelerations below saturation and jump arcs.
    for traj in trajectories:
        if len(traj) < 8:
            continue
        xs = np.array([f[0] for f in traj], dtype=np.float64)
        ys = np.array([f[1] for f in traj], dtype=np.float64)
        dirs = np.array([int(f[2]) for f in traj], dtype=np.int64)
        jumps = np.array([bool(f[3]) for f in traj], dtype=bool)
        grounds = np.array([bool(f[4]) for f in traj], dtype=bool)
        runs = np.array([bool(f[5]) for f in traj], dtype=bool)

        n = len(traj) - 1
        dy = np.diff(ys)
        vx = _smooth_vx(xs, half=2)[:n]

        # Ground walk acceleration (below 88% of max_walk).
        m_aw = (
            grounds[:n]
            & (~runs[:n])
            & (dirs[:n] != 0)
            & (dirs[:n] * vx >= -0.05)
            & (np.abs(vx) < 0.88 * max_walk)
        )
        for lo, hi in _contiguous_runs(m_aw, min_len=6):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.005 and rmse < 1.0:
                    accel_walk_est.append(a)

        # Ground run acceleration (below 90% of max_run).
        m_ar = (
            grounds[:n]
            & runs[:n]
            & (dirs[:n] != 0)
            & (dirs[:n] * vx >= -0.05)
            & (np.abs(vx) < 0.90 * max_run)
        )
        for lo, hi in _contiguous_runs(m_ar, min_len=6):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.005 and rmse < 1.0:
                    accel_run_est.append(a)

        # Ground coasting deceleration (direction == 0 while still moving).
        m_dec = grounds[:n] & (dirs[:n] == 0) & (np.abs(vx) > 0.25)
        for lo, hi in _contiguous_runs(m_dec, min_len=6):
            sign = 1.0 if np.mean(vx[lo:hi]) > 0 else -1.0
            _, a, rmse = _quad_fit(xs[lo : hi + 1] * sign)
            if -a > 0.005 and rmse < 1.0:
                decel_est.append(-a)

        # Ground skidding deceleration (direction opposing velocity).
        m_skid = grounds[:n] & (dirs[:n] != 0) & (dirs[:n] * vx < -0.35)
        for lo, hi in _contiguous_runs(m_skid, min_len=5):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.01 and rmse < 1.0:
                    skid_est.append(a)

        # Air horizontal acceleration & deceleration.
        m_air_w = (
            (~grounds[:n])
            & (dirs[:n] != 0)
            & (dirs[:n] * vx >= 0.0)
            & (np.abs(vx) < 0.85 * max_walk)
        )
        for lo, hi in _contiguous_runs(m_air_w, min_len=6):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.005 and rmse < 1.0:
                    air_accel_walk_est.append(a)

        m_air_r = (
            (~grounds[:n])
            & (dirs[:n] != 0)
            & (dirs[:n] * vx >= 0.0)
            & (np.abs(vx) >= 0.65 * max_run)
            & (np.abs(vx) < 0.92 * max_run)
        )
        for lo, hi in _contiguous_runs(m_air_r, min_len=6):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.005 and rmse < 1.0:
                    air_accel_run_est.append(a)

        m_air_d = (~grounds[:n]) & (dirs[:n] != 0) & (dirs[:n] * vx < -0.25)
        for lo, hi in _contiguous_runs(m_air_d, min_len=6):
            if np.all(dirs[lo:hi] == dirs[lo]):
                _, a, rmse = _quad_fit(xs[lo : hi + 1] * dirs[lo])
                if a > 0.005 and rmse < 1.0:
                    air_decel_est.append(a)

        # Jump arcs: detect takeoff frame t where grounded[t] and jump[t] and not grounded[t+1]
        t = 1
        while t < n - 6:
            if grounds[t] and jumps[t] and not jumps[t - 1] and not grounds[t + 1] and dy[t] < 0:
                takeoff_spd = abs(vx[t])
                # Find end of airborne phase.
                end = t + 1
                while end < n and not grounds[end]:
                    end += 1
                # Held rising segment: from t while jump stays held and y is still decreasing.
                rise_end = t + 1
                while rise_end < end and jumps[rise_end] and dy[rise_end - 1] < 0:
                    rise_end += 1
                g_up_val: Optional[float] = None
                takeoff_vy = float(dy[t])
                if rise_end - t >= 6:
                    v0, a_up, rmse_up = _quad_fit(ys[t : rise_end + 1])
                    if a_up > 0.02 and v0 < -1.0 and rmse_up < 1.0:
                        # Discrete Euler step y[k+1] = y[k] + vy[k], vy[k+1] = vy[k] + g
                        # has continuous fit y(k) = y0 + (vy0 - 0.5*g)*k + 0.5*g*k^2,
                        # so vy0 = v0 + 0.5*a_up.
                        takeoff_vy = v0 + 0.5 * a_up
                        g_up_val = a_up

                # Falling / released segment: after rise_end, below terminal fall speed.
                fall_start = rise_end
                fall_end = fall_start
                while fall_end < end and dy[fall_end] < 0.90 * max_fall:
                    fall_end += 1
                g_down_val: Optional[float] = None
                if fall_end - fall_start >= 6:
                    _, a_dn, rmse_dn = _quad_fit(ys[fall_start : fall_end + 1])
                    if a_dn > 0.05 and rmse_dn < 1.0:
                        g_down_val = a_dn

                if g_up_val is not None or g_down_val is not None:
                    jump_obs.append((takeoff_spd, takeoff_vy, g_up_val, g_down_val))
                t = end
            else:
                t += 1

    accel_walk = float(np.median(accel_walk_est)) if accel_walk_est else 0.0371
    accel_run = float(np.median(accel_run_est)) if accel_run_est else max(accel_walk, 0.0557)
    decel = float(np.median(decel_est)) if decel_est else accel_walk
    skid_decel = float(np.median(skid_est)) if skid_est else 2.0 * decel
    air_accel_walk = float(np.median(air_accel_walk_est)) if air_accel_walk_est else accel_walk
    air_accel_run = float(np.median(air_accel_run_est)) if air_accel_run_est else accel_run
    air_decel = float(np.median(air_decel_est)) if air_decel_est else decel

    # Group jump observations by takeoff speed threshold bins.
    thresholds = sorted(set(float(th) for th in speed_thresholds))
    if not thresholds or thresholds[0] > 0.0:
        thresholds = [0.0] + thresholds

    all_vy = [o[1] for o in jump_obs]
    all_up = [o[2] for o in jump_obs if o[2] is not None]
    all_dn = [o[3] for o in jump_obs if o[3] is not None]
    def_vy = float(np.median(all_vy)) if all_vy else -4.0
    def_up = float(np.median(all_up)) if all_up else 0.125
    def_dn = float(np.median(all_dn)) if all_dn else 0.4375

    regimes: List[JumpRegime] = []
    for idx, lo in enumerate(thresholds):
        hi = thresholds[idx + 1] if idx + 1 < len(thresholds) else float("inf")
        bucket = [o for o in jump_obs if lo <= o[0] < hi]
        if not bucket:
            continue
        b_vy = float(np.median([o[1] for o in bucket]))
        b_ups = [o[2] for o in bucket if o[2] is not None]
        b_dns = [o[3] for o in bucket if o[3] is not None]
        b_up = float(np.median(b_ups)) if b_ups else def_up
        b_dn = float(np.median(b_dns)) if b_dns else def_dn
        regimes.append(JumpRegime(lo, b_vy, b_up, b_dn))

    if not regimes:
        regimes = [JumpRegime(0.0, def_vy, def_up, def_dn)]

    return SelfMotionParams(
        max_walk=max_walk,
        max_run=max_run,
        accel_walk=accel_walk,
        accel_run=accel_run,
        decel=decel,
        skid_decel=skid_decel,
        air_accel_walk=air_accel_walk,
        air_accel_run=air_accel_run,
        air_decel=air_decel,
        max_fall=max_fall,
        jump_regimes=tuple(regimes),
    )
