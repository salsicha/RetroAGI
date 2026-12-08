"""Enemies and moving platforms followed from picture to picture.

Vision reports boxes only. VisualTracks keeps one Track per thing seen, with
its identity and its velocity (the mean of its last moves in world pixels:
the screen's move plus the camera's scroll), through frames in which vision
misses it.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..planner import TRACK_FRAMES


def translated(box, dx=0, dy=0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _shift(old, box, scroll=0.0):
    """How far a thing seen at ``old`` last frame and at ``box`` now moved
    in the world (the camera having moved ``scroll``): by its left side and
    top, or, where one of those jumped more than 8 pixels and the opposite
    side did not, by that side (its sprite changed shape: a falling 3-1
    Koopa's drawn top dropped 11 pixels while its feet fell 3, it was taken
    for a new thing, unmeasured, a walker on the air)."""
    moves = []
    for near, far in ((0, 2), (1, 3)):
        a, b = box[near] - old[near], box[far] - old[far]
        if near == 0:
            a, b = a + scroll, b + scroll
        moves.append(b if abs(a) > 8 and abs(b) <= 8 else a)
    return moves[0], moves[1]


# The executor's first-order state estimate of each tracked sprite (user,
# 2026-10-16: vision reports boxes only; the executor estimates position and
# velocity, assuming constant velocity, and the world model and the collision
# trackers read its estimates). Velocity is the mean world movement per frame
# over the last ESTIMATE_SAMPLES sightings: boxes move by whole pixels, so a
# walker at 0.3 pixels a frame moves 0 or 1 between two frames (its last
# movement continued for 64 frames was 21 pixels off on average, the mean of
# 16 sightings 3). A turn starts the mean again.
ESTIMATE_SAMPLES = 16
# A track's velocity is its mean once it has this many samples; before
# that, after a turn, its velocity before the turn reversed on the turned
# axis (Track.estimate); a new track's is the state's to guess
# (perception/state: a walker's walk toward Mario).
MEASURED = 8
# A turn is taken only once its moves against the course add up to
# TURN_PIXELS over at least TURN_MOVES frames; moves against it that the
# next frames take back are samples like any other, and after
# TURN_WAIT frames unconfirmed so are they. Vision's sprites and its
# scroll are a frame apart now and then: a Goomba walking right on 1-1
# moved -1 pixel and then +2, each such one-frame move was taken for a
# turn, its 16 samples emptied, and for the next 7 frames it was taken to
# walk toward Mario, the wrong way (enemy speeds off by more than half a
# pixel a frame in 8% of Goomba frames and 42% of green Koopa ones, 9 in
# 10 of them so).
TURN_PIXELS, TURN_MOVES, TURN_WAIT = 2, 2, 8
# A track's moves kept for a model identified from what is seen (frames;
# turns included, unlike the samples the velocity is averaged over): as long
# as every state source keeps a thing's track (planner.TRACK_FRAMES).
# A track not seen in a frame (vision missed it, or it crossed another) is
# kept this many frames, moved by its velocity, and found again near there
# with its identity and velocity. While missed for up to HOLD_LOST frames
# (after at least MIN_HOLD_SEEN visual sightings), perception still reports
# its forward-propagated belief box unless a defeated sprite shows near it
# (DEFEATED_NEAR pixels) or it leaves the screen.
LOST_FRAMES = 8
HOLD_LOST = 4
MIN_HOLD_SEEN = 2
DEFEATED_NEAR = 14


def _compatible(a: str, b: str) -> bool:
    """Whether two visual kinds can belong to the same tracked object:
    platforms and plants never mix with other kinds, while walkers and
    "other" enemies may flicker between labels on a single frame."""
    return a == b or {a, b} == {"walker", "other"}


def _near_box(a: tuple, b: tuple, limit: float = DEFEATED_NEAR) -> bool:
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return abs(ax - bx) <= limit and abs(ay - by) <= limit


@dataclass
class Track:
    box: tuple
    kind: str
    samples: list = field(default_factory=list)
    identity: int = 0
    # Frames since it was last seen (0: seen this frame).
    missed: int = 0
    # Number of frames this track has actually been seen by vision.
    seen: int = 1
    # Its object type as vision last told it (EnemyView.type; -1 not told).
    type: int = -1
    # Its move each frame it has been followed (world pixels), oldest first.
    moves: list = field(default_factory=list)
    # Moves against its course since it may have turned, not yet a turn
    # (TURN_PIXELS).
    pending: list = field(default_factory=list)
    # After a turn, its velocity before it reversed on the turned axis
    # (estimate); None before any.
    course: Optional[tuple] = None

    def places(self, x: float, y: float) -> tuple:
        """Where a point of it now at (x, y) was each frame, oldest first
        and ending now."""
        out = [(x, y)]
        for dx, dy in reversed(self.moves):
            x, y = x - dx, y - dy
            out.append((x, y))
        return tuple(reversed(out))

    @property
    def velocity(self):
        if not self.samples:
            return None
        vx, vy = tuple(sum(s[k] for s in self.samples) / len(self.samples) for k in (0, 1))
        return vx, vy

    @property
    def estimate(self):
        """Its velocity as far as it is known: the mean of its samples once
        there are MEASURED of them, else after a turn its course, else
        None."""
        if len(self.samples) >= MEASURED:
            return self.velocity
        return self.course

    def follow(self, move, reckoned=False) -> None:
        """Takes its move this frame (world pixels) into its samples:
        against its course, the move waits in ``pending`` until the moves
        there add up to a turn (TURN_PIXELS), when they become its samples
        and its course the old velocity reversed on the turned axes, or are
        taken back or wait TURN_WAIT frames, when they join its samples.
        ``reckoned``: the scroll was dead-reckoned, a move against the
        course is not one."""
        known = self.estimate or self.velocity
        against = not reckoned and known is not None and any(
            abs(v) > 0.1 and d * v < 0 for d, v in zip(move, known))
        if not self.pending and not against:
            self.samples = (self.samples + [move])[-ESTIMATE_SAMPLES:]
            return
        self.pending.append(move)
        net = [sum(m[k] for m in self.pending) for k in (0, 1)]
        moving = [k for k in (0, 1) if abs(known[k]) > 0.1]
        turned = [k for k in moving if net[k] * known[k] < 0 and abs(net[k]) >= TURN_PIXELS]
        if turned and len(self.pending) >= TURN_MOVES:
            self.course = tuple(-known[k] if k in turned else known[k] for k in (0, 1))
            self.samples, self.pending = self.pending[-ESTIMATE_SAMPLES:], []
        elif all(net[k] * known[k] >= 0 for k in moving) or len(self.pending) >= TURN_WAIT:
            self.samples = (self.samples + self.pending)[-ESTIMATE_SAMPLES:]
            self.pending = []


@dataclass
class VisualTracks:
    tracks: list = field(default_factory=list)
    next_identity: int = 1
    # Training only: exact(track, frames) -> where the simulator will have
    # moved the walker the track follows, ``frames`` from now (a box in the
    # scene's pixels), or None. A jump aimed at a walker then lands where it
    # will be (aimed_goal): the ground truth a prediction will stand for
    # (the target tracker's collision point; user, 2026-10-14/15). None when
    # the agent plays without the teacher.
    exact: Optional[Callable] = None
    # Tracks not seen this frame, for up to LOST_FRAMES (Track.missed).
    lost: list = field(default_factory=list)

    def observe(self, scene, scroll, reckoned=False):
        """The tracks after seeing ``scene``, the camera having moved
        ``scroll`` pixels (None: unknown); ``reckoned``: that scroll was
        dead-reckoned, a fraction off the game's whole-pixel step, so one
        frame's move against a track's course is no turn (it reset every
        track's speed on 5-1's bare floor)."""
        objects = [(e.box, e.kind, e.type) for e in scene.enemies if e.kind != "defeated"]
        defeated = [e.box for e in scene.enemies if e.kind == "defeated"]
        objects += [(b, "platform", -1) for b in scene.moving_platforms]
        # Tracks unseen since an earlier frame move on by their velocity (and
        # the scroll) to where they should be now.
        lost = []
        if scroll is not None:
            for old in self.lost:
                vx, vy = old.estimate or old.velocity or (0.0, 0.0)
                old.box = translated(old.box, vx - scroll, vy)
                lost.append(old)
        found = set()
        updated, used = [], set()
        for box, kind, seen_type in objects:
            matches = []
            if scroll is not None:
                for i, old in enumerate(self.tracks):
                    if i in used or not _compatible(old.kind, kind):
                        continue
                    dx, dy = _shift(old.box, box, scroll)
                    if abs(dx) <= 8 and abs(dy) <= 8:
                        penalty = 0.0 if old.kind == kind else 0.5
                        matches.append((abs(dx) + abs(dy) + penalty, i, dx, dy))
            matches.sort()
            track = Track(box, kind, identity=self.next_identity)
            self.next_identity += 1
            if matches and (len(matches) == 1 or matches[1][0] - matches[0][0] > 1):
                score, i, dx, dy = matches[0]
                old = self.tracks[i]
                # Do not let observation order transfer a target identity to
                # a neighbour when two visible objects both match this track.
                competitors = sorted(
                    abs(a) + abs(b) + (0.0 if old.kind == other_kind else 0.5)
                    for other, other_kind, _ in objects if _compatible(old.kind, other_kind)
                    for a, b in (_shift(old.box, other, scroll),) if abs(a) <= 8 and abs(b) <= 8
                )
                if len(competitors) > 1 and competitors[1] - competitors[0] <= 1:
                    track.type = seen_type
                    updated.append(track)
                    continue
                if score != competitors[0]:
                    track.type = seen_type
                    updated.append(track)
                    continue
                used.add(i)
                # Preserve this visual identity across motion and turns.
                # Flights may hold a reference to this particular walker.
                track = old
                track.box = box
                track.kind = kind
                track.seen += 1
                track.follow((dx, dy), reckoned)
                track.moves = (old.moves + [(dx, dy)])[-TRACK_FRAMES:]
            elif not matches:
                track = self._found_again(box, kind, lost, found) or track
            track.type = seen_type
            updated.append(track)
        if scroll is None:
            self.lost = []
        else:
            # Seen last frame but not now: kept where they should be next,
            # unless a defeated sprite sits there or they left the screen.
            missing = [t for i, t in enumerate(self.tracks) if i not in used]
            for old in missing:
                vx, vy = old.estimate or old.velocity or (0.0, 0.0)
                old.box = translated(old.box, vx - scroll, vy)
            kept = []
            for old in missing + [t for t in lost if t.identity not in found]:
                old.missed += 1
                b = old.box
                off_screen = b[2] <= 0 or b[0] >= 256 or b[1] >= 232 or b[3] <= 0
                killed = any(_near_box(b, d) for d in defeated)
                if old.missed <= LOST_FRAMES and not off_screen and not killed:
                    kept.append(old)
            self.lost = kept
        self.tracks = updated

    def _found_again(self, box, kind, lost, found):
        """The lost track this unmatched sighting continues (one whose
        predicted box is within 8 pixels, unambiguously), with its identity
        and velocity, the movement over the gap added as one sample; or
        None."""
        shifts = [(_shift(old.box, box), j, 0.0 if old.kind == kind else 0.5) for j, old in enumerate(lost)
                  if _compatible(old.kind, kind) and old.identity not in found]
        near = sorted((abs(a) + abs(b) + pen, j) for (a, b), j, pen in shifts if abs(a) <= 8 and abs(b) <= 8)
        if not near or (len(near) > 1 and near[1][0] - near[0][0] <= 1):
            return None
        old = lost[near[0][1]]
        vx, vy = old.estimate or old.velocity or (0.0, 0.0)
        gap = old.missed + 1
        sx, sy = _shift(old.box, box)
        sample = (vx + sx / gap, vy + sy / gap)
        old.samples = (old.samples + [sample])[-ESTIMATE_SAMPLES:]
        old.moves = (old.moves + [sample] * gap)[-TRACK_FRAMES:]
        old.box, old.kind, old.missed = box, kind, 0
        old.seen += 1
        found.add(old.identity)
        return old

    @property
    def ready(self):
        return all(len(t.samples) >= 2 for t in self.tracks)
