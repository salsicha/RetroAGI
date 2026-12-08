"""The jump planner of the choose-and-control controller
(docs/choose-and-control-plan.md phase 1; user, 2026-11-07): the learned
layers choose a goal (land on this thing, stomp this enemy, pass it), the
planner works out how, from what perception reports.

It searches takeoff after a few frames of running (PRE_RUNS) and every
jump-button hold (1 to 32 frames), and walking on without jumping (off a
ledge, down a step), rolling each out with the NES motion
model (smb_physics) and checking it against the scene: walls (which stop
Mario's sideways motion, as the game's do: a jump pressed against a pipe
rises along it and over), blocks hit from below, landings on tops, enemies
met on their estimated paths (their velocity, turned back at walls as the
game turns walkers: enemy_paths). The plan reaching the goal with the most margin wins;
none reaching it is an answer too (None: infeasible, for the chooser to
decide again).

In the air, plan_flight corrects a jump whose landing has stopped meeting
its goal (an enemy woken by the scroll after takeoff waiting where Mario
comes down): it searches how much longer the jump button stays held and a
few frames of steering (released or braking, STEERS) before steering on
toward the goal again.

Everything is in world pixels (screen pixels plus the camera's position),
so the camera's scrolling during a jump changes nothing.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from numba import njit

from .physics import (NES_JUMP_FRAMES, SPRING_FORCE, SPRING_LAUNCH, SPRING_SQUASH, SPRING_STRONG, SPRING_THROW,
                      NESPlayerMotion)

# Frames of running before takeoff the planner tries.
PRE_RUNS = (0, 2, 4, 6, 8, 12, 16, 20, 24, 32)
# Frames a rollout lasts at most; from a springboard (whose throw takes
# Mario up 150 pixels and down again: about 120 frames to the floor's
# height), SPRING_HORIZON.
HORIZON = 96
SPRING_HORIZON = 160
# Below this the screen ends: Mario has fallen (pixels).
SCREEN_BOTTOM = 240
# A side touching a solid more than this far below its top is a wall, not a
# ledge: the game sets Mario on top of a block he meets with his feet up to
# 3 pixels below its top (so he walks or runs across a one-tile pit), and
# stops him at 4 (measured in the game, 2026-11-16: scripts/dev/gap_rule.py).
WALL_DEPTH = 3
# Feet this close to a solid's top stand on it (pixels).
STAND = 1
# Enemies are kept this much wider on every side than their boxes when a
# hit is checked (pixels): the game's boxes include their last pixel, and
# estimates are not exact. A stomp needs the box itself.
ENEMY_MARGIN = 2
# Walkers: their feet up to this far below their boxes (pixels: a Goomba's
# collision box ends 4 above its feet), and how they fall off a ledge
# (pixels a frame, gained each frame and at most: the game's, fitted to
# Goombas and Koopas falling in worlds 1-1 to 5-1, and the simulator's
# under the game's rules; the 0.5 up to 4.5 written first put a falling
# Goomba 11 pixels off on average).
FEET_BELOW = 4
# A lift meets a rising Mario's head LIFT_REACH pixels below its drawn bottom;
# with up to LIFT_BUMP pixels of it there he falls from where he is at
# LIFT_DROP pixels a frame. Falling or level, he is set on it with his feet
# from LIFT_TOUCH above its top to LIFT_LAND into it, whether he comes from
# above or from beside; met from beside rising, or deeper, it is a wall
# (the game's, as Block SMB has them: sim/env.py LIFT_*).
LIFT_LAND, LIFT_REACH, LIFT_BUMP, LIFT_DROP, LIFT_TOUCH = 4, 5, 4, 1, 1
FEET_ABOVE = 4  # a Hammer Bro's feet over its box's bottom (sim/env.py HAMMER_BRO_FEET)
# A Hammer Bro (Enemy.throws; a walker to the chooser) has a path of its own
# (Block SMB's, the game's measured: sim/env.HAMMER_BRO_*): it walks at its
# vx through everything (its turns at the ends of its few pixels' patrol are
# not known), and standing it stays at its height; in the air it falls under
# BRO_GRAVITY to at most ENEMY_FALL until its feet meet a top, but for the
# top it dropped from: a drop down starts with a hop up at BRO_DOWN, and the
# top under it where that hop would have started is passed through. Taken
# for a walker, one dropping through a brick row was turned back by the row
# every frame, foreseen 1.5 pixels off, and a jump past it grazed it.
BRO_GRAVITY, BRO_DOWN = 0.25, -3.25
BRO = 12  # (its path's code in _paths, after ENEMY_KINDS')
AIRBORNE = -99.0  # (a walker's offset to its feet while it is in the air)
ENEMY_GRAVITY = 0.2
ENEMY_FALL = 3.4
# What an enemy is, for its path (enemy_paths): a walker walks and falls off
# ledges; a hopper (a Paratroopa) hops HOP_SPEED pixels a frame up each time
# it lands, under HOP_GRAVITY; a plant rises out of its pipe at PLANT_SPEED
# to PLANT_TOP above the pipe's top (its box's bottom) and stays (sinking, it
# goes down and stays: Mario on or by its pipe keeps it down); a flier (a
# Bullet Bill, anything else) flies straight through everything; a thrown
# thing (a Hammer Bro's hammer) flies through everything falling under
# THROWN_GRAVITY to at most THROWN_FALL (Block SMB's hammer, measured in the
# game: sim/env.HAMMER_GRAVITY and HAMMER_FALL); a pacer (a red Koopa) is a
# walker that turns back where the floor under its middle would end; an egg
# (Lakitu's) falls straight down under EGG_GRAVITY to at most EGG_FALL until
# its feet (EGG_FEET below its box) meet a top, then walks at its vx, the
# walk a Spiny starts on landing (Block SMB's: sim/env.EGG_GRAVITY,
# EGG_FALL); a leaper (a leaping Cheep Cheep) flies through everything
# falling under LEAPER_GRAVITY (sim/env.CHEEP_GRAVITY); a turner (a fire
# bar's fireball) goes round its hub (Enemy.hub) at its turn (Enemy.turn),
# through everything; a fountain (a lava fireball) goes straight up and
# down through everything under FOUNTAIN_GRAVITY, falling at most
# FOUNTAIN_FALL (sim/env.LAVA_GRAVITY, LAVA_FALL); a jumper (Bowser) walks
# at its vx and, in the air, falls under JUMPER_GRAVITY to at most
# JUMPER_FALL until its feet (JUMPER_FEET below its box) meet a top (when
# it will next jump is not known: standing, it stays standing;
# sim/env.BOWSER_GRAVITY, BOWSER_FALL); a flame (Bowser's) flies through
# everything at its vx, and at its vy until its box's top is at its level
# (Enemy.level; not known, it flies level), then level.
ENEMY_KINDS = ("walker", "hopper", "plant", "flier", "thrown", "pacer", "egg", "leaper", "turner", "fountain",
               "jumper", "flame")
FOUNTAIN_GRAVITY, FOUNTAIN_FALL = 28 / 256, 3.25
JUMPER_GRAVITY, JUMPER_FALL, JUMPER_FEET = 15 / 256, 2.0, 3.0
THROWN_GRAVITY, THROWN_FALL = 0.0625, 4.5
# A thrown thing still held (a hammer over its Hammer Bro's head: it has
# moved only as the Bro walks, never up or down, all the time it has been
# seen) is thrown THROWN_HOLD frames after it appeared, toward Mario,
# THROWN_SPEED pixels a frame sideways and THROWN_UP upward (the game's,
# 116 throws: sim/env.HAMMER_HOLD, HAMMER_SPEED, HAMMER_THROW). Taken for
# thrown already, a held hammer was foreseen falling from over the Bro's
# head, and the one actually thrown at Mario met him in 4 of 15 deaths by
# Hammer Bros in fresh Block SMB levels (2026-11-16).
THROWN_HOLD, THROWN_SPEED, THROWN_UP = 14, 1.0, -2.0
HELD_NEAR = 24.0  # (holder: pixels at most between a held thing's middle and its holder's)
# A thrower (Enemy.throws: a Hammer Bro) throws its next THROWN_EVERY frames
# after its last, held with its middle THROWN_OVER above the thrower's top,
# then thrown as above (the game's, sim/env.HAMMER_FRAMES and HAMMER_OVER;
# the longer wait once in eight throws aside). Foreseen from the last one
# seen (its age: its track's length), as the thrower moves; with none of
# its own seen, one may appear any frame: one is held over its head all the
# while (coming_throws). Not foreseen, a hammer appearing over a Hammer
# Bro's head as Mario jumped over or onto it killed him in most deaths by
# hammers in fresh Block SMB levels (2026-11-17). A thrown thing is a
# thrower's when first seen within THROWER_NEAR of its middle.
# The places of a thing every state source keeps as its track (Enemy.track;
# frames): Block SMB's, the game's memory's, vision's.
TRACK_FRAMES = 32
THROWN_EVERY, THROWN_OVER, THROWER_NEAR, THROWN_SIDE = 49, 5, 10, 8  # (THROWN_SIDE: a hammer's box, sim/env.HAMMER_W)
EGG_GRAVITY, EGG_FALL, EGG_FEET = 0.125, 3.25, 4.0
LEAPER_GRAVITY = 0.0524
HOP_SPEED, HOP_GRAVITY, HOPPER_FEET = -3.25, 0.12, 3
PLANT_SPEED, PLANT_TOP = 0.5, 4
# A plant's box is at most this far below its pipe's top while it is seen
# (its head showing: pixels).
PLANT_DEEP = 24
# A stomp bounces Mario up at this vertical speed (the game's $FC).
STOMP_BOUNCE = -4
# A stomp needs this much sideways overlap with the enemy (pixels): in 1-1 a
# fall grazing a Goomba's top corner by one pixel was a hit, not a stomp.
STOMP_OVERLAP = 4
# A landing is safe only if no enemy reaches Mario within this many frames
# after it, as he slides on his momentum, buttons released (time to decide
# and jump again): dropping off 1-1's second pipe and sliding toward a
# Goomba left no room to jump it.
SAFE_AFTER = 12
# A jump starts only while Mario would still stand on something this many
# pixels further the way he moves (standing still, where he is); else the
# rollout says "fell" (no plan): he would run off before the jump took.
# Vision placed 1-1's second pipe's end 2 pixels too far, a run-up and jump
# from its last pixels was planned, and Mario dropped off unjumped behind a
# Goomba. (Measured on both sides, standing at the back of a step vision
# began a pixel late refused every jump up the 2368 staircase.)
TAKEOFF_KEEP = 4
# _reached's answer for a landing Mario slides off into a pit.
SLID_OFF = -2
# In the air with no landing that safe, one no enemy reaches within this
# many frames is taken (plan_flight): Mario can jump again as he lands.
LAST_RESORT_SAFE = 4
# A pass lands this far clear of the enemy (pixels).
PASS_GAP = 4
# Plans that still meet their goal from this many pixels further back are
# preferred (plan_jump): on a 16-pixel step across 1-1's second staircase
# pit, the soonest landing was a 3-frame hop that a few pixels of vision's
# error put against the step's side.
ROBUST_SHIFT = 3
# How much of Mario's width a landing should put on what he lands on
# (pixels; all of a thing narrower than that): a plan landing so is firm,
# and firm plans are preferred. Of the landings planned with 1 to 3 pixels
# on the solid, 37% did not happen where planned in fresh Block SMB levels
# (a pixel of drift, a lift, a wall's corner), against 2.4% of those with
# all of him on it (scripts/dev/jump_check.py, 2026-11-16).
FOOTING = 4
# How far inside a thing's ends a landing is kept (pixels; Mario is 10-12
# wide): the goal region's margin. On a thing too narrow for it (a 16-pixel
# step), at least NARROW_KEEP of it: Mario's middle stays on the top.
INSET = 8
NARROW_KEEP = 3
# Frames of steering (released, or braking against the jump's direction) an
# in-flight correction tries before steering toward the goal again.
STEERS = (2, 4, 8, 12, 16, 24, 32, HORIZON)
# Further frames of the jump button an in-flight correction tries, while
# the button is still held.
FLIGHT_HOLDS = (0, 2, 4, 8, 12, 16, 24, 32)
# A gap in the floor this narrow (pixels) with an enemy standing in it,
# feet at most HIDDEN_FEET above the floor's top (or 2 below: vision's
# boxes include their last pixel row), is the enemy hiding the floor
# (floor_behind).
HIDDEN_GAP = 20
HIDDEN_FEET = 8
# The kinds of solid that are blocks (a question block not yet hit is one).
BLOCK_KINDS = ("block", "question")
# Buttons: SMBAction RIGHT 1, LEFT 3, RIGHT_JUMP 2, LEFT_JUMP 4, NOOP 0, JUMP 5.
BUTTON = {(1, False): 1, (-1, False): 3, (0, False): 0, (1, True): 2, (-1, True): 4, (0, True): 5}


@dataclass
class Solid:
    """Something Mario cannot pass through, in world pixels; ``ref`` names
    it as the policy's pointers do ((list, slot) into packed_lists); a lift
    moves ``vx``, ``vy`` pixels a frame (the planner keeps it at that speed:
    _solid_paths), carrying Mario standing on it; a springboard (``spring``
    not None) is at that frame of its squash (physics.SPRING_SQUASH; -1 at
    rest), its top where it is pressed down to now: Mario standing on it is
    thrown up."""

    x0: float
    top: float
    x1: float
    bottom: float
    kind: str
    ref: tuple
    vx: float = 0.0
    vy: float = 0.0
    spring: Optional[int] = None
    # Lava in a pit: frames since its fireball was last seen (0 while it is
    # in sight; None: never seen). Only seen, never planned on.
    unseen: Optional[int] = None


@dataclass
class Enemy:
    """An enemy's box now (world pixels) and its velocity (pixels a frame);
    ``path``: its box each frame from now, when predicted (a dynamics
    model's paths). For a model identified from what is seen
    (framework/observed_dynamics): ``track``, its places as seen, oldest
    first and ending now ((x, y) of one point of it each frame; None: not
    kept), and ``type``, what the state source calls it (any label: things
    of one type are taken to move alike). A turner goes round ``hub`` (x,
    y) at ``turn`` radians a frame (clockwise on the screen positive); a
    flame goes up or down until its box's top is at ``level``. One that
    ``throws`` (a Hammer Bro) throws thrown things (coming_throws)."""

    box: tuple
    vx: float
    vy: float
    ref: tuple
    stompable: bool = True
    path: Optional[list] = None
    kind: str = "walker"  # one of ENEMY_KINDS
    track: Optional[tuple] = None
    type: object = None
    hub: Optional[tuple] = None
    turn: float = 0.0
    level: Optional[float] = None
    toward: int = 1  # a held thrown thing: the way it will be thrown (toward Mario)
    throws: bool = False
    pad: float = 0.0  # extra safety berth from dynamics prediction uncertainty

    def at(self, frame: int) -> tuple:
        if self.path is not None and frame < len(self.path):
            return self.path[frame]
        b = self.box
        dx, dy = self.vx * frame, self.vy * frame
        return (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)


def _straight(e: Enemy, frames: int) -> np.ndarray:
    """``e``'s boxes for ``frames`` frames from now at its velocity."""
    k = np.arange(frames + 1, dtype=np.float64)[:, None]
    return np.asarray(e.box, np.float64)[None, :] + k * np.array([e.vx, e.vy, e.vx, e.vy])


def enemy_paths(enemies: Sequence[Enemy], solids: Sequence[Solid], frames: int) -> None:
    """Each enemy's box every frame for ``frames`` frames (Enemy.path), by its
    kind (ENEMY_KINDS): moving at its velocity, turned back when it walks
    into a wall (a solid rising above its feet), as the game turns walkers
    at pipes and steps, and falling once it walks off what it stands on (a
    Goomba off a brick row); hopping; rising from its pipe; flying; a thing
    still held over its thrower's head going where the thrower goes."""
    holders = {id(e): holder(e, enemies) for e in enemies if e.kind == "thrown"}
    is_held = {key for key, h in holders.items() if h is not None}
    is_held |= {id(e) for e in enemies if e.kind == "thrown" and id(e) not in is_held and held(e)}
    for e in enemies:
        if e.kind == "turner":
            e.path = _turning(e, frames)
        elif e.kind == "fountain":
            e.path = _fountain(e, frames)
        elif e.kind == "flame":
            e.path = _flame(e, frames)
    moving = [e for e in enemies if e.kind not in ("turner", "fountain", "flame") and id(e) not in is_held]
    if moving:
        boxes = np.array([e.box for e in moving], np.float64)
        velocities = np.array([(e.vx, e.vy) for e in moving], np.float64)
        kinds = np.array([BRO if e.throws else ENEMY_KINDS.index(e.kind) for e in moving], np.int64)
        # (the screen's edge stops Mario only: walkers walk off the screen)
        paths = _paths(boxes, velocities, kinds, _solid_array([s for s in solids if s.kind != "edge"]), frames)
        for e, path in zip(moving, paths):
            e.path = path
    for e in enemies:
        if id(e) in is_held:
            e.path = _held(e, frames, holders.get(id(e)))


def aim_throws(enemies: Sequence[Enemy], body: tuple) -> None:
    """Each held thrown thing's way (Enemy.toward): toward Mario's middle now."""
    middle = (body[0] + body[2]) / 2
    for e in enemies:
        if e.kind == "thrown":
            e.toward = 1 if middle > (e.box[0] + e.box[2]) / 2 else -1


def held(e: Enemy) -> bool:
    """Whether a thrown thing is still held (THROWN_HOLD), its thrower not
    seen (holder): seen a while, and neither moving up or down nor ever
    having moved so."""
    track = e.track
    return (e.vy == 0.0 and track is not None and len(track) >= 2
            and max(p[1] for p in track) - min(p[1] for p in track) < 0.5)


def holder(e: Enemy, enemies: Sequence[Enemy]) -> Optional[Enemy]:
    """The thing holding the thrown thing ``e``, if one is: a thrower
    (Enemy.throws, a Hammer Bro) or a jumper (Bowser) within HELD_NEAR of it
    whose last moves it has made exactly (a held thing goes where its holder
    goes), the nearest; ``e`` not yet seen longer than a hold lasts. Told
    only by its never moving up or down (held), a hammer over Bowser jumping
    was taken for thrown already and foreseen falling, 56 pixels below where
    it went."""
    track = e.track or ()
    if len(track) > THROWN_HOLD + 2:  # (Bowser holds one a frame longer than a Hammer Bro)
        return None
    mx, my = (e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2
    best = None
    for t in enemies:
        if not (t.throws or t.kind == "jumper"):
            continue
        apart = max(abs((t.box[0] + t.box[2]) / 2 - mx), abs((t.box[1] + t.box[3]) / 2 - my))
        if apart > HELD_NEAR:
            continue
        theirs = t.track or ()
        n = min(len(track), len(theirs)) - 1
        if any(abs((track[-k][0] - track[-k - 1][0]) - (theirs[-k][0] - theirs[-k - 1][0])) > 0.5
               or abs((track[-k][1] - track[-k - 1][1]) - (theirs[-k][1] - theirs[-k - 1][1])) > 0.5
               for k in range(1, n + 1)):
            continue
        if best is None or apart < best[0]:
            best = (apart, t)
    return None if best is None else best[1]


def _held(e: Enemy, frames: int, by: Optional[Enemy] = None) -> np.ndarray:
    """A held thing's boxes for ``frames`` frames from now: over the head of
    its thrower ``by`` as it goes (its path), or moving as it does when its
    thrower is not seen, until THROWN_HOLD frames from its first sighting,
    then thrown toward Mario (Enemy.toward) under THROWN_GRAVITY."""
    hold = max(0, THROWN_HOLD - len(e.track or ()))
    half_w, half_h = (e.box[2] - e.box[0]) / 2, (e.box[3] - e.box[1]) / 2
    x, y = (e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2
    path = by.path if by is not None and by.path is not None else None
    out = np.empty((frames + 1, 4))
    out[0] = e.box
    vy = THROWN_UP
    for k in range(1, frames + 1):
        if k <= hold:
            if path is not None:  # (where its holder goes, as far from it as now)
                b = path[min(k, len(path) - 1)]
                x, y = (e.box[0] + e.box[2]) / 2 + b[0] - path[0][0], (e.box[1] + e.box[3]) / 2 + b[1] - path[0][1]
            else:
                x += e.vx
        else:  # (thrown at THROWN_UP, gravity added each frame before it moves, as in the game)
            vy = min(vy + THROWN_GRAVITY, THROWN_FALL)
            x += THROWN_SPEED * e.toward
            y += vy
        out[k] = (x - half_w, y - half_h, x + half_w, y + half_h)
    return out


def coming_throws(enemies: Sequence[Enemy], frames: int) -> list:
    """The thrown things each thrower (Enemy.throws) will throw within
    ``frames`` frames (THROWN_EVERY after the last it was seen to throw),
    as enemies on their paths (their boxes far off before they appear):
    held over the thrower's head as it moves (its path), then thrown
    toward Mario (Enemy.toward of its last throw) under THROWN_GRAVITY.
    A thrower none of whose throws is in sight holds one all the while. A
    thrown thing seen as long as tracks are kept (TRACK_FRAMES) tells neither its age nor its thrower: it counts as none
    (taken for 31 frames old, a hammer 47 frames old put the next throw 16
    frames late, and Mario jumped into it)."""
    last = {k: (None, None) for k, e in enumerate(enemies) if e.throws}  # -> (age of its latest throw, that thing)
    for t in enemies:
        if t.kind != "thrown" or not t.track or len(t.track) >= TRACK_FRAMES:
            continue
        first_x = (t.box[0] + t.box[2]) / 2 + t.track[0][0] - t.track[-1][0]  # (its middle when first seen)
        near = [(abs((e.box[0] + e.box[2]) / 2 - first_x), k) for k, e in enumerate(enemies)
                if e.throws and abs((e.box[0] + e.box[2]) / 2 - first_x) <= THROWER_NEAR]
        if near:
            k = min(near)[1]
            age = len(t.track) - 1
            if last[k][0] is None or age < last[k][0]:
                last[k] = (age, t)
    coming = []
    for k, (age, t) in last.items():
        thrower = enemies[k]
        path = np.asarray(thrower.path if thrower.path is not None else _straight(thrower, frames), np.float64)
        path = np.concatenate([path, np.repeat(path[-1:], max(0, frames + 1 - len(path)), axis=0)])[:frames + 1]
        if t is None:  # (none of its throws in sight: one held over its head all the while)
            middle, top = (path[:, 0] + path[:, 2]) / 2, path[:, 1] - THROWN_OVER
            boxes = np.stack([middle - THROWN_SIDE / 2, top - THROWN_SIDE / 2, middle + THROWN_SIDE / 2,
                              top + THROWN_SIDE / 2], axis=1)
            coming.append(Enemy(boxes[0], 0.0, 0.0, ("coming", len(coming)), stompable=False, path=boxes,
                                kind="thrown"))
            continue
        half_w, half_h = (t.box[2] - t.box[0]) / 2, (t.box[3] - t.box[1]) / 2
        start = max(0, THROWN_EVERY - age)
        while start <= frames:
            boxes = np.full((frames + 1, 4), -10_000.0)
            x = y = vy = 0.0
            for f in range(start, frames + 1):
                if f <= start + THROWN_HOLD:
                    x, y = (path[f, 0] + path[f, 2]) / 2, path[f, 1] - THROWN_OVER
                    vy = THROWN_UP
                else:
                    vy = min(vy + THROWN_GRAVITY, THROWN_FALL)
                    x, y = x + THROWN_SPEED * t.toward, y + vy
                boxes[f] = (x - half_w, y - half_h, x + half_w, y + half_h)
            coming.append(Enemy(boxes[start], 0.0, 0.0, ("coming", len(coming)), stompable=False, path=boxes,
                                kind="thrown"))
            start += THROWN_EVERY
    return coming


def _fountain(e: Enemy, frames: int) -> np.ndarray:
    """A fountain's boxes for ``frames`` frames from now: up and down
    under FOUNTAIN_GRAVITY from its vy, falling at most FOUNTAIN_FALL."""
    vy = e.vy + FOUNTAIN_GRAVITY * np.arange(frames, dtype=np.float64)
    drop = np.concatenate([[0.0], np.cumsum(np.minimum(vy, FOUNTAIN_FALL))])
    return np.asarray(e.box, np.float64)[None, :] + drop[:, None] * np.array([0.0, 1.0, 0.0, 1.0])


def _flame(e: Enemy, frames: int) -> np.ndarray:
    """A flame's boxes for ``frames`` frames from now: at its vx, and at
    its vy until its top is at its level (none given: level now)."""
    k = np.arange(frames + 1, dtype=np.float64)
    dx = e.vx * k
    if e.level is None or e.vy == 0.0:
        dy = np.zeros_like(k)
    else:
        reach = e.level - e.box[1]
        dy = np.clip(e.vy * k, min(reach, 0.0), max(reach, 0.0))
    return np.asarray(e.box, np.float64)[None, :] + np.stack([dx, dy, dx, dy], axis=1)


# A fire bar's fireballs are where the whole step of its turn puts them,
# TURN_STEP radians a step (sim/env.FIREBAR_STEPS; the step reached counted
# down, whichever way it turns).
TURN_STEP = 2 * np.pi / 32


def _turning(e: Enemy, frames: int) -> np.ndarray:
    """A turner's boxes for ``frames`` frames from now: at the whole steps
    (TURN_STEP) its turn reaches round its hub (angles from straight up,
    clockwise). How far into its step it is now is told by when it last
    stepped (its track: each frame since then turned it on by its turn);
    when its track does not show, it is foreseen turning smoothly from half
    a step on (at most half a step off). Foreseen turning
    smoothly from half a step on, a fireball far out on its bar was up to 5
    pixels from where it went, and one turning the other way a whole half
    step more."""
    x0, y0, x1, y1 = e.box
    hx, hy = e.hub
    dx, dy = (x0 + x1) / 2 - hx, (y0 + y1) / 2 - hy
    radius, step = np.hypot(dx, dy), round(np.arctan2(dx, -dy) / TURN_STEP)
    turn = e.turn / TURN_STEP  # (steps a frame)
    k = np.arange(frames + 1, dtype=np.float64)
    track = e.track or ()
    angle = None
    for j in range(1, len(track)):
        a, b = track[-j], track[-j - 1]
        if abs(a[0] - b[0]) > 0.5 or abs(a[1] - b[1]) > 0.5:  # (it stepped j - 1 frames ago)
            done = (j - 0.5) * abs(turn)
            into = min(done, 0.999) if turn > 0 else max(1.0 - done, 0.001)
            angle = np.floor(step + into + turn * k) * TURN_STEP
            break
    if angle is None:  # (not known: turning smoothly from half a step on, at most half a step off)
        angle = np.arctan2(dx, -dy) + np.sign(e.turn) * TURN_STEP / 2 + e.turn * k
    mx, my = hx + radius * np.sin(angle), hy - radius * np.cos(angle)
    half_w, half_h = (x1 - x0) / 2, (y1 - y0) / 2
    return np.stack([mx - half_w, my - half_h, mx + half_w, my + half_h], axis=1)


class RuleDynamics:
    """The planner's model of how the game's things move, written by hand
    from the game: each by its kind (enemy_paths). Any object with the same
    ``paths`` can stand in for it (framework/interfaces.Dynamics): a model
    identified from what is seen, or a learned one."""

    paths = staticmethod(enemy_paths)

    def observe(self, things: Sequence, solids: Sequence) -> None:
        pass  # (the rules are fixed: nothing seen changes them)

    def __deepcopy__(self, memo) -> "RuleDynamics":
        return self  # (and there is nothing learned to copy)


RULES = RuleDynamics()


@dataclass
class Goal:
    """What the chooser asked for: "land" on the thing ``ref`` whose top is
    ``top``, inside x0..x1 by INSET (matched by where it is: the slots
    renumber as the camera scrolls; ``top`` None: on whatever lies there,
    a staircase's steps), "bump" the block over x0..x1 whose bottom is
    ``top`` from below, "collect" the item ``ref``, "stomp" the enemy ``ref``, or "pass" it
    (land on its ``side``, 1 right of it, -1 left, PASS_GAP clear of where
    it is at the landing, without touching it: a walker coming at Mario can
    pass under a jump). ``prefer``: where on a landing, "near", "middle" or
    "far"."""

    kind: str
    ref: tuple
    x0: float = 0.0
    x1: float = 0.0
    prefer: str = "middle"
    side: int = 1
    top: Optional[float] = None


@dataclass
class Outcome:
    """How a rollout ends: "landed" (on ``solid``), "hit" (``enemy``; also a
    landing an enemy reaches within SAFE_AFTER frames), "fell" (also a jump
    started within TAKEOFF_KEEP of an end), "timeout"; at ``frame``, Mario's
    body then. A stomp on the way bounces Mario, and a block hit from below
    stops his rise, and the rollout goes on to his landing; ``stomped`` is
    the enemy stomped, ``bumped`` the block hit, ``collected`` the item he
    touched."""

    end: str
    frame: int
    body: tuple
    solid: Optional[Solid] = None
    enemy: Optional[Enemy] = None
    stomped: Optional[Enemy] = None
    collected: Optional[Enemy] = None
    bumped: Optional[Solid] = None


@dataclass
class Plan:
    pre_run: int
    hold: int
    direction: int
    outcome: Outcome
    margin: float
    buttons: list = field(default_factory=list)


def _overlap(a0, a1, b0, b1) -> bool:
    return a0 < b1 and b0 < a1


def firm(outcome: "Outcome") -> bool:
    """Whether a landing puts at least FOOTING pixels of Mario's width on
    what he lands on (all of it, if it is narrower), a lift where it will
    be by then."""
    s, (x0, _, x1, _) = outcome.solid, outcome.body
    if outcome.end != "landed" or s is None:
        return False
    moved = s.vx * outcome.frame
    on = min(x1, s.x1 + moved) - max(x0, s.x0 + moved)
    return on >= min(FOOTING, s.x1 - s.x0, x1 - x0)


def screen_edge(camera: float) -> Solid:
    """The screen's left edge as a wall (world pixels): Mario cannot walk
    back past it, the camera never scrolling back."""
    return Solid(camera - 64, -SCREEN_BOTTOM, camera, SCREEN_BOTTOM, "edge", ("edge", 0))


def floor_behind(solids: Sequence[Solid], enemies: Sequence[Enemy]) -> list:
    """``solids`` with each gap in the floor that enemies standing in it
    hide (no wider than HIDDEN_GAP for each, their middles inside it, their
    feet at the floor's height) joined: in 1-1 a Goomba drawn over the ground
    split it, a pit to the chooser (and a pair of them, side by side, a pit
    two Goombas wide)."""
    grounds = sorted((s for s in solids if s.kind == "ground"), key=lambda s: s.x0)
    joined = []
    for s in grounds:
        last = joined[-1] if joined else None
        hiding = 0 if last is None else sum(
            last.x1 <= (e.box[0] + e.box[2]) / 2 <= s.x0 and -2 <= last.top - e.box[3] <= HIDDEN_FEET
            for e in enemies
        )
        if hiding and abs(last.top - s.top) <= 2 and 0 < s.x0 - last.x1 <= HIDDEN_GAP * hiding:
            joined[-1] = Solid(last.x0, last.top, s.x1, last.bottom, "ground", last.ref)
        else:
            joined.append(s)
    return [s for s in solids if s.kind != "ground"] + joined


# The compiled core (numba): the same physics and checks as plain Python
# loops would do, about a hundred times faster (a plan took 275 ms in
# Python, most of the controller's time; the controller is meant to be
# arithmetic of about a millisecond a frame).
_MOTION_FIELDS = (
    "x_speed", "x_accumulator", "x_fraction", "y_speed", "y_force", "y_fraction", "force_up",
    "force_down", "force", "origin_y", "previous_jump", "facing", "moving", "running_speed", "running_timer",
)
ENDS = ("landed", "hit", "fell", "timeout")
_LANDED, _HIT, _FELL, _TIMEOUT = range(4)


def _motion_array(motion: NESPlayerMotion) -> np.ndarray:
    return np.array([int(getattr(motion, f)) for f in _MOTION_FIELDS], np.int64)


def _solid_array(solids: Sequence[Solid]) -> np.ndarray:
    return np.array([(s.x0, s.top, s.x1, s.bottom) for s in solids], np.float64).reshape(-1, 4)


# A solid that is not a springboard, in _solid_paths' springboard column.
NO_SPRING = -2


def _solid_paths(solids: Sequence[Solid], frames: int) -> np.ndarray:
    """Each solid's box every frame for ``frames`` frames from now, and the
    frame of its squash a springboard is at now (Solid.spring; NO_SPRING:
    none), and 1 for a lift (0 for the rest) [frames + 1, solids, 6]: a lift
    at its velocity, the rest where they are (a springboard moves only
    pressed down by Mario: _rollout), at whole pixels each frame as Block
    SMB places them (a head bump on a lift going down, foreseen with it a
    fifth of a pixel lower, was missed)."""
    now = _solid_array(solids)
    speed = np.array([(0, 0, 0, 0) if s.spring is not None else (s.vx, s.vy, s.vx, s.vy) for s in solids],
                     np.float64).reshape(-1, 4)
    boxes = now[None] + np.arange(frames + 1, dtype=np.float64)[:, None, None] * speed[None]
    moving = np.any(speed != 0, axis=1)
    boxes[:, moving] = np.round(boxes[:, moving])
    springs = np.array([NO_SPRING if s.spring is None else s.spring for s in solids], np.float64)
    lifts = np.array([float(s.kind == "moving") for s in solids], np.float64)
    columns = np.stack([springs, lifts], axis=1)
    return np.concatenate([boxes, np.broadcast_to(columns[None], (frames + 1, len(solids), 2))], axis=2)


# Motion parameter table for _advance (int64, length 22):
#   [0:5]   force_up (1/256 px/f^2) for takeoff speeds 0, 9, 16, 25, 28 (1/16 px/f)
#   [5:10]  force_down (1/256 px/f^2) for those 5 speed buckets
#   [10:15] takeoff_vy (px/f) for those 5 speed buckets
#   [15]    max_run (1/16 px/f), [16] max_walk (1/16 px/f)
#   [17]    accel_run (1/4096 px/f^2), [18] decel_high, [19] accel_walk
#   [20]    skid multiplier, [21] max_fall integer speed (px/f)
DEFAULT_MOTION_TABLE = np.array([
    0x20, 0x20, 0x1E, 0x28, 0x28,
    0x70, 0x70, 0x60, 0x90, 0x90,
    -4, -4, -4, -5, -5,
    40, 24, 0xE4, 0xD0, 0x98, 2, 4,
], dtype=np.int64)


def motion_table_from_params(params) -> np.ndarray:
    """Pack an interaction-identified ``SelfMotionParams`` into the 22-entry
    integer table consumed by ``_advance``."""
    speeds = (0.0, 9.0 / 16.0, 16.0 / 16.0, 25.0 / 16.0, 28.0 / 16.0)
    f_up = [max(8, int(round(params.regime_for(s).g_up * 256.0))) for s in speeds]
    f_dn = [max(16, int(round(params.regime_for(s).g_down * 256.0))) for s in speeds]
    v_up = [min(-1, int(round(params.regime_for(s).takeoff_vy))) for s in speeds]
    max_run = max(8, int(round(params.max_run * 16.0)))
    max_walk = max(8, int(round(params.max_walk * 16.0)))
    accel_run = max(16, int(round(params.accel_run * 4096.0)))
    accel_walk = max(16, int(round(params.accel_walk * 4096.0)))
    decel_hi = max(accel_walk, int(round(params.decel * 4096.0)))
    skid_mult = max(1, min(4, int(round(params.skid_decel / max(params.decel, 1e-4)))))
    max_fall = max(2, int(round(params.max_fall - 0.25)))
    return np.array(
        f_up + f_dn + v_up + [max_run, max_walk, accel_run, decel_hi, accel_walk, skid_mult, max_fall],
        dtype=np.int64,
    )


@njit(cache=True)
def _advance(m, direction, jump, grounded, y, run, mt=DEFAULT_MOTION_TABLE):
    """NESPlayerMotion.advance on its fields as an array (_MOTION_FIELDS):
    (dx, dy, jumped), parameterized by ``mt`` (defaults to NES constants, or
    supplied from ``motion_table_from_params`` when ``--use motion=learned``)."""
    m[14] = max(0, m[14] - 1)
    absolute = abs(m[0])
    jumped = jump and m[10] == 0 and grounded
    if jumped:
        index = (absolute >= 9) + (absolute >= 16) + (absolute >= 25) + (absolute >= 28)
        m[6] = mt[index]
        m[7] = mt[5 + index]
        m[8] = m[6]
        m[3] = mt[10 + index]
        m[4] = 0
        m[5] = 0
        m[9] = int(y)
        grounded = False
    if grounded:
        running = direction == m[12] and (run or m[14] > 0)
        if direction == m[12] and run:
            m[14] = 10
    else:
        running = absolute >= 25
    maximum = mt[15] if running else mt[16]
    friction = mt[17] if running else (mt[18] if (m[13] != 0 or absolute >= 33) else mt[19])
    if m[11] != m[12]:
        friction *= mt[20]
    if grounded:
        if absolute >= 28:
            m[13] = absolute
        elif direction == m[12]:
            m[13] = 0
        elif direction != 0 and absolute < 11:
            m[12] = m[11]
            m[0] = 0
            m[1] = 0
        if direction != 0:
            m[11] = direction
    if grounded or direction != 0:
        if direction != 0:
            sign = direction
        else:
            sign = -1 if m[0] > 0 else (1 if m[0] < 0 else 0)
        if sign != 0:
            total = m[1] + sign * friction
            m[1] = total % 256
            m[0] += total // 256
            m[0] = min(maximum, m[0]) if sign > 0 else max(-maximum, m[0])
    t = m[2] + m[0] * 16
    dx = t // 256
    m[2] = t % 256
    if m[0] != 0:
        m[12] = 1 if m[0] > 0 else -1
    dy = 0
    if not grounded:
        if m[3] >= 0 or (not (jump and m[10] != 0) and m[9] - int(y) >= 1):
            m[8] = m[7]
        t = m[5] + m[4]
        m[5] = t % 256
        dy = m[3] + t // 256
        t = m[4] + m[8]
        m[4] = t % 256
        m[3] += t // 256
        if m[3] >= mt[21] and m[4] >= 128:
            m[3] = mt[21]
            m[4] = 0
    m[10] = 1 if jump else 0
    return dx, dy, jumped


@njit(cache=True)
def _blocked(x, start, width, top, feet, solids, dy=0.0, rising=False):
    """Whether a body moved from ``start`` to ``x`` goes deeper into a solid's
    side (a wall, not a ledge it stands on); one already overlapping a wall
    may move out (Mario pressed against a pipe overlaps it by a few pixels:
    the game tests walls at points inside his box; taken for blocked every
    way, he stood by 5-1's tall pipe until the time ran out). A lift (a
    sixth column of 1) is a wall only to a body coming from beside it (one
    under or over it already passes), as it moves ``dy`` this frame:
    ``rising`` (its speed upward after the move) with its feet from
    LIFT_TOUCH above the lift's top down, or falling or level with them
    deeper than LIFT_LAND (between, it is set on the lift). A block met
    with the feet up to WALL_DEPTH into its top is a ledge he is set on only
    falling or level: rising, it is a wall (Block SMB's, the game's; taken
    for a ledge, a jump at a brick row was foreseen landing on it, and was
    stopped against its side, down onto a Hammer Bro)."""
    for i in range(solids.shape[0]):
        if not (x < solids[i, 2] and solids[i, 0] < x + width):
            continue
        now = min(x + width, solids[i, 2]) - max(x, solids[i, 0])
        before = min(start + width, solids[i, 2]) - max(start, solids[i, 0])
        if solids.shape[1] > 5 and solids[i, 5] > 0:
            depth = feet + dy - solids[i, 1]
            if (before <= 0 and feet > solids[i, 1] and depth >= -LIFT_TOUCH and top + dy < solids[i, 3]
                    and (rising or depth > LIFT_LAND) and now > before):  # (feet crossing its top: a landing)
                return True
            continue
        if (feet > solids[i, 1] + WALL_DEPTH or (rising and feet > solids[i, 1])) and top < solids[i, 3] and now > before:
            return True  # (set on a block met with his feet just into its top only falling or level, as Block SMB's)
    return False


@njit(cache=True)
def _flush(nx, x, width, top, feet, solids, dy=0.0, rising=False):
    """Where a body moved from ``x`` toward ``nx`` and blocked (_blocked)
    stops: flush against the wall it meets, as Block SMB sets Mario (his
    side at its side), not back where it was (2 pixels short of a brick
    row's side, a fall past its corner was foreseen landing beside it)."""
    best = nx
    for i in range(solids.shape[0]):
        if not _blocked(nx, x, width, top, feet, solids[i:i + 1], dy, rising):
            continue
        at = solids[i, 0] - width if nx > x else solids[i, 2]
        best = min(best, at) if nx > x else max(best, at)
    return max(x, best) if nx > x else min(x, best)


@njit(cache=True)
def _floor_under(x0, x1, feet, solids):
    """The top of a solid under x0..x1 that ``feet`` stand on; -1 if none."""
    for i in range(solids.shape[0]):
        if x0 < solids[i, 2] and solids[i, 0] < x1 and abs(solids[i, 1] - feet) <= 0.5:
            return solids[i, 1]
    return -1.0


@njit(cache=True)
def _paths(boxes, velocities, kinds, solids, frames):
    out = np.empty((boxes.shape[0], frames + 1, 4))
    for e in range(boxes.shape[0]):
        x0, y0, x1, y1 = boxes[e, 0], boxes[e, 1], boxes[e, 2], boxes[e, 3]
        vx, vy = velocities[e, 0], velocities[e, 1]
        out[e, 0] = (x0, y0, x1, y1)
        if kinds[e] == 3:  # flier
            for k in range(1, frames + 1):
                out[e, k] = (x0 + vx * k, y0 + vy * k, x1 + vx * k, y1 + vy * k)
            continue
        if kinds[e] == 6:  # egg
            landed = False
            for k in range(1, frames + 1):
                if landed:
                    x0, x1 = x0 + vx, x1 + vx
                else:
                    vy = min(vy + EGG_GRAVITY, EGG_FALL)
                    feet, dy = y1 + EGG_FEET, vy
                    if vy > 0:
                        for i in range(solids.shape[0]):
                            if x0 < solids[i, 2] and solids[i, 0] < x1 and feet <= solids[i, 1] <= feet + vy:
                                dy, landed = solids[i, 1] - feet, True
                                break
                    y0, y1 = y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
            continue
        if kinds[e] == 7:  # leaper
            for k in range(1, frames + 1):
                vy += LEAPER_GRAVITY
                x0, x1, y0, y1 = x0 + vx, x1 + vx, y0 + vy, y1 + vy
                out[e, k] = (x0, y0, x1, y1)
            continue
        if kinds[e] == 10:  # jumper: walking; in the air falling to a top, where it stays
            standing = False
            if vy >= 0.0:
                for i in range(solids.shape[0]):
                    if x0 < solids[i, 2] and solids[i, 0] < x1 and abs(solids[i, 1] - (y1 + JUMPER_FEET)) <= 2.0:
                        standing = True
                        break
            for k in range(1, frames + 1):
                x0, x1 = x0 + vx, x1 + vx
                if not standing:
                    dy = vy
                    vy = min(vy + JUMPER_GRAVITY, JUMPER_FALL)
                    if dy > 0:
                        feet = y1 + JUMPER_FEET
                        for i in range(solids.shape[0]):
                            if x0 < solids[i, 2] and solids[i, 0] < x1 and feet <= solids[i, 1] <= feet + dy:
                                dy, standing, vy = solids[i, 1] - feet, True, 0.0
                                break
                    y0, y1 = y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
            continue
        if kinds[e] == BRO:
            feet, standing, through = y1 - FEET_ABOVE, False, -1.0
            if vy == 0.0:  # (standing, or at the top of its flight)
                for i in range(solids.shape[0]):
                    if x0 < solids[i, 2] and solids[i, 0] < x1 and abs(solids[i, 1] - feet) <= 1.0:
                        standing = True
                        break
            if not standing and vy < ENEMY_FALL:
                hopped = round((vy - BRO_DOWN) / BRO_GRAVITY)  # (frames since a drop's hop, were it one)
                if hopped >= 1:
                    start = feet - (hopped * BRO_DOWN + BRO_GRAVITY * hopped * (hopped + 1) / 2)
                    for i in range(solids.shape[0]):
                        if x0 < solids[i, 2] and solids[i, 0] < x1 and abs(solids[i, 1] - start) <= 2.0:
                            through = solids[i, 1]
                            break
            if not standing and vy > 0.0:
                for i in range(solids.shape[0]):
                    if (x0 < solids[i, 2] and solids[i, 0] < x1 and abs(solids[i, 1] - feet) <= 1.0
                            and solids[i, 1] != through):
                        standing = True
                        break
            for k in range(1, frames + 1):
                x0, x1 = x0 + vx, x1 + vx
                if not standing:
                    vy = min(vy + BRO_GRAVITY, ENEMY_FALL)
                    dy = vy
                    if vy > 0:
                        feet = y1 - FEET_ABOVE
                        for i in range(solids.shape[0]):
                            if (x0 < solids[i, 2] and solids[i, 0] < x1 and feet <= solids[i, 1] <= feet + vy
                                    and solids[i, 1] != through):
                                dy, standing, vy = solids[i, 1] - feet, True, 0.0
                                break
                    y0, y1 = y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
            continue
        if kinds[e] == 4:  # thrown
            for k in range(1, frames + 1):
                vy = min(vy + THROWN_GRAVITY, THROWN_FALL)
                x0, x1, y0, y1 = x0 + vx, x1 + vx, y0 + vy, y1 + vy
                out[e, k] = (x0, y0, x1, y1)
            continue
        if kinds[e] == 2:
            # plant: its pipe is the solid under its middle whose top is
            # nearest its box (above it while only its head shows: its box,
            # 14 below its head, is still in the pipe)
            middle, pipe = (x0 + x1) / 2, -1.0
            for i in range(solids.shape[0]):
                if solids[i, 0] <= middle <= solids[i, 2] and solids[i, 1] >= y0 - PLANT_DEEP and (
                        pipe < 0 or abs(solids[i, 1] - y1) < abs(pipe - y1)):
                    pipe = solids[i, 1]
            height = y1 - y0
            top = (pipe - PLANT_TOP - height) if pipe >= 0 else y0
            bottom = pipe + 1.0 if pipe >= 0 else y0
            for k in range(1, frames + 1):
                if vy > 0:
                    y0 = min(y0 + PLANT_SPEED, max(bottom, y0))
                else:
                    y0 = max(y0 - PLANT_SPEED, min(top, y0))
                out[e, k] = (x0, y0, x1, y0 + height)
            continue
        # A walker standing on something (its feet from FEET_ABOVE over its
        # box's bottom to FEET_BELOW under it) falls once it walks off it;
        # one in the air falls as the game's do (ENEMY_GRAVITY, up to
        # ENEMY_FALL: a stomped Paratroopa) and lands on the first top its
        # box's bottom meets on the way down.
        offset = AIRBORNE
        for i in range(solids.shape[0]):
            # (a hopper only when not moving up or down: one falling the last
            # pixels onto the floor, taken for standing, hopped a frame early
            # from where it was)
            if (x0 < solids[i, 2] and solids[i, 0] < x1 and not (kinds[e] == 1 and abs(vy) >= 0.5)
                    and -FEET_ABOVE - 1.0 <= solids[i, 1] - y1 <= FEET_BELOW + 2.0):
                offset = solids[i, 1] - y1
                vy = 0.0
                break
        for k in range(1, frames + 1):
            nx0, nx1 = x0 + vx, x1 + vx
            if vx != 0.0:
                for i in range(solids.shape[0]):
                    if (nx0 < solids[i, 2] and solids[i, 0] < nx1 and solids[i, 1] < y1 - WALL_DEPTH
                            and y0 < solids[i, 3]):
                        vx = -vx
                        nx0, nx1 = x0 + vx, x1 + vx
                        break
            if kinds[e] == 5 and offset >= -2.0 and vx != 0.0:
                # pacer: turned back where the floor under its middle would end
                middle = (nx0 + nx1) / 2
                if _floor_under(middle - 0.5, middle + 0.5, y1 + offset, solids) < 0:
                    vx = -vx
                    nx0, nx1 = x0 + vx, x1 + vx
            if kinds[e] == 1:  # hopper: up each time it stands, then down under its own gravity
                if offset >= -2.0 and vy >= 0.0 and _floor_under(nx0, nx1, y1 + offset, solids) >= 0:
                    vy = HOP_SPEED
                vy += HOP_GRAVITY
                if offset < -2.0:
                    offset = float(HOPPER_FEET)  # in the air: a Koopa's feet below its box
                feet = y1 + offset
                dy = vy
                if vy > 0:
                    for i in range(solids.shape[0]):
                        if nx0 < solids[i, 2] and solids[i, 0] < nx1 and feet <= solids[i, 1] <= feet + vy:
                            dy = solids[i, 1] - feet
                            vy = 0.0
                            break
                else:  # (its head meeting a solid's bottom stops its rise, as Block SMB's: under a
                    # brick row one was foreseen hopping on up through it, and fell on Mario)
                    for i in range(solids.shape[0]):
                        if nx0 < solids[i, 2] and solids[i, 0] < nx1 and y0 + vy <= solids[i, 3] <= y0:
                            dy = solids[i, 3] - y0
                            vy = 0.0
                            break
                x0, x1, y0, y1 = nx0, nx1, y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
                continue
            if offset == AIRBORNE:
                vy = min(vy + ENEMY_GRAVITY, ENEMY_FALL)
                dy = vy
                if vy > 0:
                    for i in range(solids.shape[0]):
                        if nx0 < solids[i, 2] and solids[i, 0] < nx1 and y1 <= solids[i, 1] <= y1 + vy:
                            dy, vy, offset = solids[i, 1] - y1, 0.0, 0.0
                            break
                x0, x1, y0, y1 = nx0, nx1, y0 + dy, y1 + dy
                out[e, k] = (x0, y0, x1, y1)
                continue
            if _floor_under(nx0, nx1, y1 + offset, solids) < 0:
                vy = min(vy + ENEMY_GRAVITY, ENEMY_FALL)
                feet, landed = y1 + offset + vy, -1.0
                for i in range(solids.shape[0]):
                    if (nx0 < solids[i, 2] and solids[i, 0] < nx1
                            and y1 + offset <= solids[i, 1] <= feet):
                        landed = solids[i, 1]
                        break
                dy = vy if landed < 0 else landed - (y1 + offset)
                if landed >= 0:
                    vy = 0.0
            else:
                dy = 0.0
            x0, x1, y0, y1 = nx0, nx1, y0 + dy, y1 + dy
            out[e, k] = (x0, y0, x1, y1)
    return out


@njit(cache=True)
def _reached(x0, y0, x1, y1, m0, paths, stomped, frame, safe_after, solids, margin, pressed=False, pads=None,
             mt=DEFAULT_MOTION_TABLE):
    """The enemy reaching Mario, landed at the box at ``frame`` and sliding
    on (buttons released), within ``safe_after`` frames (enemies ``margin``
    wider on every side),
    those in the bit mask ``stomped`` aside (landed on a springboard,
    ``pressed``: held where he is and pressed down with it,
    physics.SPRING_SQUASH); -1 if none does, SLID_OFF if
    he slides off what he landed on with nothing below to catch him (a
    landing on the last pixels before a pit at speed: he was falling before
    anything could be chosen), or so near its end, still sliding, that no
    jump could start (_footing: on the far end of 1-1's last staircase top,
    every jump was refused and he slid into the pit)."""
    m = m0.copy()
    if pressed:
        m[0] = 0  # (held on the springboard: no slide)
        m[1] = 0
        m[2] = 0
    last = paths.shape[1] - 1
    falling = False
    for k in range(1, safe_after + 1):
        if falling:
            # Slid off onto something lower: falling to it, released, the
            # enemies still watched on the way (taken for out of reach once
            # off the step, Mario dropped from its last pixel into the sweep
            # of a fire bar beside it).
            dx, dy, _ = _advance(m, 0, False, False, y0, False, mt)
            if _blocked(x0 + dx, x0, x1 - x0, y0, y1, solids, dy, False):
                dx = _flush(x0 + dx, x0, x1 - x0, y0, y1, solids, dy, False) - x0
            for i in range(solids.shape[0]):
                if x0 + dx < solids[i, 2] and solids[i, 0] < x1 + dx and y1 <= solids[i, 1] <= y1 + dy:
                    dy, falling = solids[i, 1] - y1, False
                    m[3] = 0
                    m[4] = 0
                    break
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        else:
            dx, _, _ = _advance(m, 0, False, True, y0, False, mt)
            if _blocked(x0 + dx, x0, x1 - x0, y0, y1, solids):
                dx = _flush(x0 + dx, x0, x1 - x0, y0, y1, solids) - x0  # stopped by a wall (the next step up)
                m[0] = 0
            x0 += dx
            x1 += dx
            off = _slid(x0, x1, y1, m, solids)
            if off == SLID_OFF:
                return SLID_OFF
            if off == 1:
                falling = True  # off onto something lower
                m[3] = 0
                m[4] = 0
        for e in range(paths.shape[0]):
            if (stomped >> e) & 1:
                continue
            b = paths[e, min(frame + k, last)]
            m_e = margin + (pads[e] if pads is not None else 0.0)
            sink = SPRING_SQUASH[min(k, len(SPRING_SQUASH) - 1)] if pressed else 0
            if x0 < b[2] + m_e and b[0] - m_e < x1 and y0 + sink < b[3] + m_e and b[1] - m_e < y1 + sink:
                return e
    following = falling
    for _ in range(240):
        # Off what he landed on when the window ended: followed down to what
        # catches him, or off the screen (a column a step lower under the
        # step's end caught him only if he was still over it when he got
        # down to it; at speed he was past it and in the pit beyond), and
        # his slide there until he has footing to jump from, stops, or goes
        # off it too (two steps down a staircase, down at speed on the
        # floor's last pixels, he slid into the pit).
        if not following:
            break
        if falling:
            if y0 > SCREEN_BOTTOM:
                return SLID_OFF
            dx, dy, _ = _advance(m, 0, False, False, y0, False, mt)
            if _blocked(x0 + dx, x0, x1 - x0, y0, y1, solids, dy, False):
                dx = _flush(x0 + dx, x0, x1 - x0, y0, y1, solids, dy, False) - x0
            landed = False
            for i in range(solids.shape[0]):
                if x0 + dx < solids[i, 2] and solids[i, 0] < x1 + dx and y1 <= solids[i, 1] <= y1 + dy:
                    falling, landed, dy = False, True, solids[i, 1] - y1
                    m[3] = 0
                    m[4] = 0
                    break
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
            if landed and _footing(x0, x1 - x0, y1, solids, (m[0] > 0) - (m[0] < 0)):
                return -1  # (footing to jump from: he can choose again there)
        else:
            dx, _, _ = _advance(m, 0, False, True, y0, False, mt)
            if _blocked(x0 + dx, x0, x1 - x0, y0, y1, solids):
                dx = _flush(x0 + dx, x0, x1 - x0, y0, y1, solids) - x0
                m[0] = 0
            x0 += dx
            x1 += dx
            off = _slid(x0, x1, y1, m, solids)
            if off == SLID_OFF:
                return SLID_OFF
            if off == 1:
                falling = True
            elif m[0] == 0 or _footing(x0, x1 - x0, y1, solids, (m[0] > 0) - (m[0] < 0)):
                return -1
    return -1


@njit(cache=True)
def _slid(x0, x1, feet, m, solids):
    """Mario sliding at ``x0``..``x1``, feet at ``feet``: 0 still on what he
    slides on; 1 off it (his body past its end, as Block SMB drops him)
    with something lower under him to fall to; SLID_OFF off it with
    nothing under him, or still on it but so near its end, sliding, that
    no jump could start (_footing) with nothing lower to catch him (on the
    far end of 1-1's last staircase top every jump was refused and he slid
    into the pit). (Taken off as soon as no jump could start, a slide down
    a staircase was foreseen falling two frames early, onto a step Block
    SMB's Mario flew past.)"""
    on, below = False, False
    for i in range(solids.shape[0]):
        if x0 < solids[i, 2] and solids[i, 0] < x1:
            if abs(solids[i, 1] - feet) <= STAND:
                on = True
            elif solids[i, 1] > feet + STAND:
                below = True
    if not on:
        return 1 if below else SLID_OFF
    if not below and not _footing(x0, x1 - x0, feet, solids, (m[0] > 0) - (m[0] < 0)):
        return SLID_OFF
    return 0


@njit(cache=True)
def _touch(x0, y0, x1, y1, items, frame, got):
    """``got``, or the first of ``items`` (paths) the body touches at
    ``frame`` if none yet."""
    if got >= 0:
        return got
    last = items.shape[1] - 1
    for k in range(items.shape[0]):
        b = items[k, min(frame + 1, last)]
        if x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1:
            return k
    return -1


@njit(cache=True)
def _footing(x, width, feet, solids, moving):
    """Whether a body at ``x``, moved TAKEOFF_KEEP the way it is ``moving``
    (the sign of its speed), still stands on a solid at its feet, or a wall
    there holds it (the next step up a staircase: taken for an end, every
    step was a dead end)."""
    x += TAKEOFF_KEEP * moving
    for i in range(solids.shape[0]):
        if x < solids[i, 2] and solids[i, 0] < x + width and (
                abs(solids[i, 1] - feet) <= STAND or solids[i, 1] < feet - WALL_DEPTH < solids[i, 3]):
            return True
    return False


@njit(cache=True)
def _rollout(m0, x, y, x1, y1, pre_run, hold, direction, solid_paths, paths, pads, stompable, horizon,
             airborne, steer, steer_direction, safe_after, items, margin, mt=DEFAULT_MOTION_TABLE):
    """rollout on arrays (``solid_paths``: each solid's box by frame, a
    lift carrying Mario standing on it; from the air when ``airborne``, steering
    ``steer_direction`` the first ``steer`` frames): (end, frame, body x0,
    y0, x1, y1, solid, enemy, stomped, got, bumped), indexes -1 where none;
    ``stomped`` is the first enemy stomped (a bounce can stomp the next one
    too: the ones stomped are a bit mask, ``down``); ``got`` the first of
    ``items`` (paths, as enemies') Mario touched; ``bumped`` the first solid
    hit from below (his rise stops there, as the game's: he falls on and
    the landing counts, a bump next to a woken Goomba included). Standing
    on a springboard at the start, he is pressed down with it and thrown
    up (physics.SPRING_SQUASH), held where he is until then, the jump
    button doing nothing else; a landing on one ends the rollout as any
    landing does."""
    m = m0.copy()
    width, height = x1 - x, y1 - y
    stomped = -1
    got = -1
    bumped = -1
    down = 0
    last = paths.shape[1] - 1
    final = solid_paths.shape[0] - 1
    # The springboard he stands on (-1: none), the frame of its squash, its
    # top at rest, whether he is still on it and whether the throw will be
    # the strong one.
    spring, squash, rest, on_spring, strong = -1, -1, 0.0, False, False
    if not airborne:
        start = solid_paths[0]
        for i in range(start.shape[0]):
            if (start[i, 4] > NO_SPRING and x < start[i, 2] and start[i, 0] < x + width
                    and abs(start[i, 1] - (y + height)) <= STAND):
                spring, squash, on_spring = i, int(start[i, 4]), True
                rest = start[i, 1] - (SPRING_SQUASH[squash] if squash >= 0 else 0)
                break
    squashes = len(SPRING_SQUASH)
    for frame in range(horizon):
        solids = solid_paths[min(frame, final)]
        after = solid_paths[min(frame + 1, final)]
        jump = pre_run <= frame < pre_run + hold
        if spring >= 0:
            solids = solids.copy()
            after = after.copy()
            solids[spring, 1] = rest + (SPRING_SQUASH[squash] if 0 <= squash < squashes else 0)
            squash += 1
            after[spring, 1] = rest + (SPRING_SQUASH[squash] if squash < squashes else 0)
            if on_spring and jump and SPRING_STRONG[0] <= squash <= SPRING_STRONG[1]:
                strong = True
        pressed = jump and not on_spring  # (on a springboard the button does nothing else)
        moving = (m[0] > 0) - (m[0] < 0)
        if pressed and frame == pre_run and not airborne and not _footing(x, width, y + height, solids, moving):
            return _FELL, frame, x, y, x + width, y + height, -1, -1, stomped, got, bumped  # off the end before it takes
        d = steer_direction if frame < steer else direction
        dx, dy, jumped = _advance(m, d, pressed, not airborne and not on_spring, y, d > 0, mt)  # (the run button held going right only, as the game is played)
        if on_spring:
            dx = 0  # (held where he is while it presses him down: his speed as in the air)
        airborne = airborne or jumped
        nx = x + dx
        feet = y + height
        rising = airborne and m[3] + m[4] / 256 < 0
        if _blocked(nx, x, width, y, feet, solids, dy if airborne else 0.0, rising):
            nx = _flush(nx, x, width, y, feet, solids, dy if airborne else 0.0, rising)  # a wall: flush against it
            m[0] = 0  # (his speed stopped, its fractions kept: Block SMB's wall contact)
        got = _touch(nx, y, nx + width, y + height, items, frame, got)
        if not airborne:
            ny = y
            supported = False
            on_spring = False
            for k in range(-1, solids.shape[0]):
                i = spring if k < 0 else k  # (the springboard first: pressed down, it is level with its block)
                if i < 0:
                    continue
                if nx < solids[i, 2] and solids[i, 0] < nx + width and abs(solids[i, 1] - feet) <= STAND:
                    supported = True
                    on_spring = i == spring
                    nx += after[i, 0] - solids[i, 0]  # (carried by what he stands on)
                    ny = y + after[i, 1] - solids[i, 1]
                    break
            if not supported:
                airborne = True  # ran off a ledge
        else:
            ny = y + dy
            if rising:  # (by his speed after the move, as Block SMB's: at the top of a rise, set on a block)
                for i in range(solids.shape[0]):
                    if after[i, 5] > 0:  # a lift (where it is after its move this frame)
                        reach = after[i, 3] + LIFT_REACH
                        if (nx < after[i, 2] and after[i, 0] < nx + width
                                and (ny < reach <= y or 0 < reach - ny <= LIFT_BUMP)):
                            m[3] = LIFT_DROP  # (he falls from where he is)
                            m[4] = 0
                            break
                        continue
                    if nx < solids[i, 2] and solids[i, 0] < nx + width and ny < solids[i, 3] <= y:
                        if bumped < 0:
                            bumped = i
                        ny = solids[i, 3]
                        m[3] = 0  # (the game's vertical contact: his rise stops)
                        m[4] = 0
                        break
            else:
                for i in range(after.shape[0]):
                    # (his feet crossing its top; or met with them just into
                    # it: a block's up to WALL_DEPTH before the move, a
                    # lift's LIFT_TOUCH above to LIFT_LAND into it after)
                    step = WALL_DEPTH if after[i, 5] == 0 else 0.0
                    if (nx < after[i, 2] and after[i, 0] < nx + width
                            and (min(feet, feet + solids[i, 1] - after[i, 1]) - step <= after[i, 1] <= ny + height
                                 or (after[i, 5] > 0
                                     and -LIFT_TOUCH <= ny + height - after[i, 1] <= LIFT_LAND))):
                        top = after[i, 1]
                        for k in range(safe_after + 1):
                            # (on a lift gone down past the screen's bottom,
                            # or carrying him there before he can choose
                            # again: off the screen he is dead, whatever is
                            # under him)
                            if solid_paths[min(frame + 1 + k, final), i, 1] - height > SCREEN_BOTTOM:
                                return _FELL, frame, nx, top - height, nx + width, top, -1, -1, stomped, got, bumped
                        got = _touch(nx, top - height, nx + width, top, items, frame, got)
                        # (on a springboard nothing can be done until it
                        # throws him: watched that long, pressed down with it)
                        on = after[i, 4] > NO_SPRING
                        threat = _reached(nx, top - height, nx + width, top, m, paths, down, frame,
                                          max(safe_after, SPRING_THROW) if on else safe_after, after, margin, on, pads, mt)
                        if threat == SLID_OFF:
                            return _FELL, frame, nx, top - height, nx + width, top, -1, -1, stomped, got, bumped
                        if threat >= 0:
                            return _HIT, frame, nx, top - height, nx + width, top, -1, threat, stomped, got, bumped
                        return _LANDED, frame, nx, top - height, nx + width, top, i, -1, stomped, got, bumped
        got = _touch(nx, ny, nx + width, ny + height, items, frame, got)
        hit = -1
        for e in range(paths.shape[0]):
            if (down >> e) & 1:
                continue
            b = paths[e, min(frame + 1, last)]
            m_e = margin + pads[e]
            if not (nx < b[2] + m_e and b[0] - m_e < nx + width
                    and ny < b[3] + m_e and b[1] - m_e < ny + height):
                continue
            touching = nx < b[2] and b[0] < nx + width and ny < b[3] and b[1] < ny + height
            across = min(nx + width, b[2]) - max(nx, b[0])
            from_above = feet <= b[1]  # last frame's feet above its top
            if (touching and airborne and dy > 0 and stompable[e]
                    and from_above and across >= STOMP_OVERLAP):
                if stomped < 0:
                    stomped = e
                down |= 1 << e
                m[3] = STOMP_BOUNCE  # (the fraction of speed he carries kept, as Block SMB's and the game's)
                m[8] = m[7]
                break
            hit = e
            break
        if hit >= 0:
            return _HIT, frame, nx, ny, nx + width, ny + height, -1, hit, stomped, got, bumped
        if ny > SCREEN_BOTTOM:
            return _FELL, frame, nx, ny, nx + width, ny + height, -1, -1, stomped, got, bumped
        x, y = nx, ny
        if on_spring and not airborne and squash == SPRING_THROW:  # thrown up
            m[3] = SPRING_LAUNCH[1] if strong else SPRING_LAUNCH[0]
            m[4] = 0
            m[5] = 0
            m[6] = SPRING_FORCE
            m[7] = SPRING_FORCE
            m[8] = SPRING_FORCE
            m[9] = int(y)
            airborne = True
            on_spring = False
    return _TIMEOUT, horizon, x, y, x + width, y + height, -1, -1, stomped, got, bumped


def blocked(x: float, start: float, width: float, top: float, feet: float, solids: Sequence[Solid]) -> bool:
    """Whether a body moved from ``start`` to ``x`` (``width`` wide, from
    ``top`` to ``feet``) would go deeper into a solid's side: a wall, not a
    ledge it stands on (_blocked)."""
    return bool(_blocked(float(x), float(start), float(width), float(top), float(feet), _solid_array(solids)))


def _packed(enemies: Sequence[Enemy], frames: int) -> tuple:
    """(paths [enemies, frames + 1, 4], pads [enemies], stompable) for the
    compiled core: each enemy's predicted path (or its straight course when
    none is) and its uncertainty pad."""
    paths = np.zeros((len(enemies), frames + 1, 4))
    for i, e in enumerate(enemies):
        path = np.asarray(e.path, np.float64) if e.path is not None else _straight(e, frames)
        n = min(len(path), frames + 1)
        paths[i, :n] = path[:n]
        paths[i, n:] = path[n - 1]
    return paths, np.array([e.pad for e in enemies], np.float64), np.array([e.stompable for e in enemies], np.bool_)


def _outcome(raw, solids: Sequence[Solid], enemies: Sequence[Enemy], items: Sequence[Enemy] = ()) -> Outcome:
    end, frame, x0, y0, x1, y1, solid, enemy, stomped, got, bumped = raw
    return Outcome(
        ENDS[end], int(frame), (float(x0), float(y0), float(x1), float(y1)),
        solid=solids[solid] if solid >= 0 else None,
        enemy=enemies[enemy] if enemy >= 0 else None,
        stomped=enemies[stomped] if stomped >= 0 else None,
        collected=items[got] if got >= 0 else None,
        bumped=solids[bumped] if bumped >= 0 else None,
    )


def _item_paths(items: Sequence[Enemy], solids: Sequence[Solid], frames: int, dynamics) -> np.ndarray:
    """The items' predicted paths (they move as walkers do) for the compiled
    core."""
    dynamics.paths(items, solids, frames)
    return _packed(items, frames)[0]


def rollout(motion: NESPlayerMotion, body: tuple, pre_run: int, hold: int, direction: int,
            solids: Sequence[Solid], enemies: Sequence[Enemy], horizon: int = HORIZON,
            airborne: bool = False, steer: int = 0, steer_direction: int = 0,
            items: Sequence[Enemy] = (), dynamics=RULES, berth: float = ENEMY_MARGIN,
            safe_after: int = SAFE_AFTER, motion_table: Optional[np.ndarray] = None) -> Outcome:
    """Mario from ``body`` (world pixels), standing (or in the air,
    ``airborne``), running ``pre_run`` frames then holding the jump button
    ``hold`` frames, steering ``steer_direction`` the first ``steer`` frames
    and ``direction`` after, until something ends it; enemies kept
    ``berth`` wider, a landing safe once none reaches him within
    ``safe_after`` frames."""
    mt = DEFAULT_MOTION_TABLE if motion_table is None else motion_table
    paths, pads, stompable = _packed(enemies, horizon + max(safe_after, SPRING_THROW) + 1)
    x, y, x1, y1 = (float(v) for v in body)
    raw = _rollout(_motion_array(motion), x, y, x1, y1, pre_run, hold, direction, _solid_paths(solids, horizon),
                   paths, pads, stompable, horizon, airborne, steer, steer_direction, safe_after,
                   _item_paths(items, solids, horizon + max(safe_after, SPRING_THROW) + 1, dynamics), float(berth), mt)
    return _outcome(raw, solids, enemies, items)


def _meets(goal: Goal, outcome: Outcome, enemies: Sequence[Enemy] = ()) -> Optional[float]:
    """The margin by which ``outcome`` meets ``goal`` (larger is better);
    None if it does not."""
    middle = (outcome.body[0] + outcome.body[2]) / 2
    if goal.kind == "bump":
        # the block hit from below, and a safe landing after, the nearer under
        # it the better (landing on past it, Mario slid to a Goomba ahead)
        block = outcome.bumped
        hit = outcome.end == "landed" and block is not None and _overlap(block.x0, block.x1, goal.x0, goal.x1) \
            and abs(block.bottom - goal.top) <= STAND + 1
        return -abs(middle - (goal.x0 + goal.x1) / 2) if hit else None
    if goal.kind == "collect":
        got = outcome.end == "landed" and outcome.collected is not None and outcome.collected.ref == goal.ref
        return 0.0 if got else None
    if goal.kind == "stomp":
        stomped = outcome.end == "landed" and outcome.stomped is not None and outcome.stomped.ref == goal.ref
        return 0.0 if stomped else None
    if goal.kind == "pass":
        enemy = next((e for e in enemies if e.ref == goal.ref), None)
        if outcome.end != "landed" or enemy is None:
            return None
        b = enemy.at(outcome.frame + 1)
        edge = outcome.body[0] if goal.side > 0 else outcome.body[2]
        beyond = (edge - b[2]) - PASS_GAP if goal.side > 0 else (b[0] - edge) - PASS_GAP
        if beyond < 0:
            return None
        return min(beyond, 64.0)
    solid = outcome.solid
    if (outcome.end != "landed" or not _overlap(solid.x0, solid.x1, goal.x0, goal.x1)
            or (goal.top is not None and abs(solid.top - goal.top) > STAND + 1)):
        return None
    inset = min(INSET, max(NARROW_KEEP, (goal.x1 - goal.x0) / 2 - NARROW_KEEP))
    left, right = goal.x0 + inset, goal.x1 - inset
    if not left - 0.5 <= middle <= right + 0.5:
        return None
    room = min(middle - goal.x0, goal.x1 - middle)
    if goal.prefer == "near":
        return room - abs(middle - left)
    if goal.prefer == "far":
        return room - abs(right - middle)
    return room


def buttons_of(pre_run: int, hold: int, direction: int, frames: int, steer: int = 0,
               steer_direction: int = 0) -> list:
    """The button pressed each frame of a plan, as the rollout pressed them."""
    return [BUTTON[steer_direction if f < steer else direction, pre_run <= f < pre_run + hold]
            for f in range(frames)]


def plan_jump(goal: Optional[Goal], motion: NESPlayerMotion, body: tuple, solids: Sequence[Solid],
              enemies: Sequence[Enemy], direction: int, latest_takeoff: int = HORIZON,
              items: Sequence[Enemy] = (), dynamics=RULES, berth: float = ENEMY_MARGIN,
              safe_after: int = SAFE_AFTER, motion_table: Optional[np.ndarray] = None) -> Optional[Plan]:
    """The plan meeting ``goal`` (None: any safe landing), robust to a seen
    position's error (ROBUST_SHIFT) if any is, then firm (FOOTING) if any
    is, with the most margin (then the soonest);
    None when no takeoff and hold (nor walking on) does: the goal is
    infeasible from here. ``latest_takeoff``: no plan taking off later
    (frames of running) than this; walking on without jumping is a plan that
    never takes off, allowed only when unbounded. ``dynamics``: the model
    of how the enemies and items move; ``berth`` and ``safe_after`` as in
    rollout (how carefully: the choice's care, controller.CARE)."""
    mt = DEFAULT_MOTION_TABLE if motion_table is None else motion_table
    best = None
    spring = standing_spring(body, solids)
    horizon = HORIZON if spring is None else SPRING_HORIZON
    frames = horizon + max(safe_after, SPRING_THROW) + 1
    aim_throws(enemies, body)
    dynamics.paths(enemies, solids, frames)
    enemies = list(enemies) + coming_throws(enemies, frames)
    paths, pads, stompable = _packed(enemies, frames)
    item_paths = _item_paths(items, solids, frames, dynamics)
    m, packed_solids = _motion_array(motion), _solid_paths(solids, horizon)
    x, y, x1, y1 = (float(v) for v in body)
    if spring is not None:
        tries = _spring_tries(spring.spring, direction)
    else:
        tries = [(pre_run, hold, 0, 0) for pre_run in PRE_RUNS if pre_run <= latest_takeoff
                 for hold in NES_JUMP_FRAMES]
        if latest_takeoff >= HORIZON:
            tries.insert(0, (HORIZON, 0, 0, 0))
    # (when none of those does: toward the goal a while, then released, as a
    # drop from a height with speed wants: RELEASES)
    releases = [(pre_run, hold, steer, direction) for pre_run, hold in RELEASE_TAKEOFFS
                if pre_run <= latest_takeoff for steer in RELEASES]
    for k, (pre_run, hold, steer, steer_direction) in enumerate(tries + releases):
        if k == len(tries) and best is not None:
            break
        after = 0 if k >= len(tries) else direction
        raw = _rollout(m, x, y, x1, y1, pre_run, hold, after, packed_solids, paths, pads, stompable, horizon,
                       False, steer, steer_direction, safe_after, item_paths, float(berth), mt)
        if raw[0] != _LANDED:  # every goal ends standing
            continue
        outcome = _outcome(raw, solids, enemies, items)
        margin = 0.0 if goal is None else _meets(goal, outcome, enemies)
        if margin is None:
            continue
        # Robust: it still meets the goal from ROBUST_SHIFT pixels further
        # back (the error of a seen position).
        back = ROBUST_SHIFT * direction
        again = _rollout(m, x - back, y, x1 - back, y1, pre_run, hold, after, packed_solids, paths, pads,
                         stompable, horizon, False, steer, steer_direction, safe_after, item_paths, float(berth), mt)
        robust = again[0] == _LANDED and (
            goal is None or _meets(goal, _outcome(again, solids, enemies, items), enemies) is not None)
        key = (robust, firm(outcome), margin, -outcome.frame)
        if best is None or key > best[0]:
            best = (key, Plan(pre_run, hold, direction, outcome, margin,
                              buttons_of(pre_run, hold, after, outcome.frame + 1, steer, steer_direction)))
    return None if best is None else best[1]


def standing_spring(body: tuple, solids: Sequence[Solid]) -> Optional[Solid]:
    """The springboard Mario (``body``) stands on, if any."""
    x0, _, x1, feet = body
    return next((s for s in solids if s.spring is not None and x0 < s.x1 and s.x0 < x1
                 and abs(s.top - feet) <= STAND), None)


# A jump no plan above meets is tried pressed toward the goal RELEASES
# frames, then released, from these takeoffs (frames of running, frames of
# the jump button; HORIZON: walking off without jumping).
RELEASES = (4, 8, 12, 16, 24, 32)
RELEASE_TAKEOFFS = ((HORIZON, 0), (0, 1), (0, 8), (0, 16), (0, 32))
# Frames Mario may stay on a springboard after it throws him before he
# steers toward the goal (STEERS' spacing).
SPRING_STEERS = (0, 2, 4, 8, 12, 16, 24, 32)


def _spring_tries(squash: int, direction: int) -> list:
    """The plans tried from a springboard at that frame of its squash
    (physics.SPRING_SQUASH; -1 at rest): (pre_run, hold, steer, steer
    direction). It holds Mario until it throws him; he presses toward the
    goal from the start, or nothing (or back) until a little after the
    throw and toward the goal then, the jump button held through the throw
    for the strong one while it can still be had."""
    throw_in = SPRING_THROW - squash  # (frames of the rollout until the throw, the throw's included)
    holds = (0, throw_in) if squash + 1 <= SPRING_STRONG[1] else (0,)
    return [(0, hold, 0, 0) for hold in holds] + [
        (0, hold, throw_in + extra, still) for hold in holds for extra in SPRING_STEERS for still in (0, -direction)]


def plan_flight(goal: Optional[Goal], motion: NESPlayerMotion, body: tuple, solids: Sequence[Solid],
                enemies: Sequence[Enemy], direction: int, hold_left: int, aim: float,
                items: Sequence[Enemy] = (), dynamics=RULES, berth: float = ENEMY_MARGIN,
                safe_after: int = SAFE_AFTER, motion_table: Optional[np.ndarray] = None) -> Optional[Plan]:
    """In the air: the jump's rest, ``hold_left`` more frames of the jump
    button steering ``direction``, if it still meets ``goal`` (None: any
    safe landing); else the correction meeting it with the most margin: the
    button released sooner (or held as long as the jump allows, while it is
    still held) and STEERS frames released or braking first; a firm
    landing (FOOTING) before one that is not, the jump as planned among the
    ones that are not. Failing all,
    the safe landing nearest ``aim`` (the planned landing's middle); with no
    safe landing, the one nearest ``aim`` that no enemy reaches within
    LAST_RESORT_SAFE frames (time to jump again on landing: better than a
    plan known to hit); None when nothing lands even so. ``berth`` and
    ``safe_after`` as in rollout."""
    mt = DEFAULT_MOTION_TABLE if motion_table is None else motion_table
    frames = HORIZON + max(safe_after, SPRING_THROW) + 1
    aim_throws(enemies, body)
    dynamics.paths(enemies, solids, frames)
    enemies = list(enemies) + coming_throws(enemies, frames)
    paths, pads, stompable = _packed(enemies, frames)
    item_paths = _item_paths(items, solids, frames, dynamics)
    m, packed_solids = _motion_array(motion), _solid_paths(solids, HORIZON)
    x, y, x1, y1 = (float(v) for v in body)
    holds = FLIGHT_HOLDS if motion.previous_jump else (0,)
    tries = [(hold_left, 0, 0)] + [(h, 0, 0) for h in holds if h != hold_left] + [
        (h, steer, d) for h in holds for steer in STEERS for d in (0, -direction)
    ]
    best, best_key, fallback = None, None, None
    for hold, steer, d in tries:
        raw = _rollout(m, x, y, x1, y1, 0, hold, direction, packed_solids, paths, pads, stompable, HORIZON,
                       True, steer, d, safe_after, item_paths, float(berth), mt)
        if raw[0] != _LANDED:
            continue
        outcome = _outcome(raw, solids, enemies, items)
        plan = Plan(0, hold, direction, outcome, 0.0,
                    buttons_of(0, hold, direction, outcome.frame + 1, steer, d))
        margin = 0.0 if goal is None else _meets(goal, outcome, enemies)
        if margin is not None:
            plan.margin = margin
            as_planned = (hold, steer) == (hold_left, 0)
            if as_planned and firm(outcome):
                return plan  # the jump as planned still does
            # (a firm correction before the plan as it is, landing less firmly)
            key = (firm(outcome), as_planned, margin, -outcome.frame)
            if best is None or key > best_key:
                best, best_key = plan, key
        near = -abs((outcome.body[0] + outcome.body[2]) / 2 - aim)
        if fallback is None or near > fallback[0]:
            fallback = (near, plan)
    if best is not None:
        return best
    if fallback is not None:
        return fallback[1]
    for hold, steer, d in tries:
        raw = _rollout(m, x, y, x1, y1, 0, hold, direction, packed_solids, paths, pads, stompable, HORIZON,
                       True, steer, d, LAST_RESORT_SAFE, item_paths, float(berth), mt)
        if raw[0] != _LANDED:
            continue
        outcome = _outcome(raw, solids, enemies, items)
        near = -abs((outcome.body[0] + outcome.body[2]) / 2 - aim)
        if fallback is None or near > fallback[0]:
            fallback = (near, Plan(0, hold, direction, outcome, 0.0,
                                   buttons_of(0, hold, direction, outcome.frame + 1, steer, d)))
    return fallback[1] if fallback is not None else None
