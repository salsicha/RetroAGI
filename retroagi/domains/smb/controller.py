"""The controller of the choose-and-control agent
(docs/choose-and-control-plan.md phase 1; user, 2026-11-07): it carries
out one choice at a time, every frame, from the state it is given, and
reports how the choice ended (an event) so the chooser decides again.

A choice is a verb, the thing it is about and a coarse modifier:
- "jump" to land on a still thing (``prefer``: near, middle or far), to
  stomp an enemy, or to pass it: planned by smb_planner (takeoff after some
  running, the jump-button hold) and played frame by frame, re-planned
  while Mario is still on the ground, checked every REPLAN_EVERY frames in
  the air and corrected when its landing no longer meets the goal
  (smb_planner.plan_flight), done when he stands again;
- "run" to a level x: running there and braking so as to stop at it (the
  motion model's stopping distance), or keeping speed (``keep_speed``),
  never into a pit (it ends at the edge: pit_ahead);
- "wait": standing, braking to a stop (_brake), until an enemy is clear of
  a level x (``until_clear``), a hit is due, or at most ``frames``.

Events: "landed", "stomped", "arrived", "waited", "infeasible", "hit",
"blocked", "threat" (a run meeting an enemy soon: meets_soon), "edge" (a
run stopped before a pit). The state
each frame (State) is the scene's solids and enemies in world pixels,
Mario's body and his motion: from vision and the
executor's estimates in play (perceived), or from game memory to test the
controller alone.
"""

from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .physics import SPRING_THROW, NESPlayerMotion
from .planner import (
    BLOCK_KINDS,
    BUTTON,
    ENEMY_MARGIN,
    HORIZON,
    RULES,
    SAFE_AFTER,
    SCREEN_BOTTOM,
    SPRING_HORIZON,
    WALL_DEPTH,
    Enemy,
    Goal,
    Plan,
    blocked,
    plan_flight,
    plan_jump,
    rollout,
    standing_spring,
)

# Frames of a planned jump after which the chooser decides again even if
# Mario has not landed (a plan gone wrong).
PLAN_SLACK = 24
# A jump has landed once Mario has stood this many frames in a row (vision
# said "standing" for one frame mid-jump over 1-1's second pit; the jump
# ended, its buttons released, and he fell in).
LANDING_FRAMES = 2
# Re-plan before takeoff, and check the flight after it, every this many
# frames (the scene moves on).
REPLAN_EVERY = 4
# A run ends this close to its x (pixels).
ARRIVE = 2
# A wait brakes while Mario's speed is at least this (sixteenths of a pixel a
# frame: below it the game's skid turns him round); a run ends this many
# pixels before Mario would slide over a pit (pit_ahead).
BRAKE_SPEED, EDGE_KEEP = 11, 4
# (a solid's top this far above his feet still counts as under them)
STAND_SLACK = 2
# A gap in what he runs on this wide or less (one tile) is crossed walking or
# running when its far side is at most a step (WALL_DEPTH) above his feet;
# met at a higher side he falls in, if he is narrower than it (the game's,
# scripts/dev/gap_rule.py).
GAP_CROSS = 16
# A wait ends when a coming enemy is this close (pixels) whatever else.
TOO_CLOSE = 24
# Frames a run may last before the chooser decides again.
RUN_FRAMES = 240
# An enemy ahead at Mario's level (feet within LEVEL pixels) meeting him
# within this many frames at their closing speed ends a run ("threat"): a
# jump's length, time to choose and make one. A run of 96 pixels blind to
# enemies ran Mario at full speed into a pair of Goombas too close to jump.
THREAT_FRAMES = 48
LEVEL = 24


@dataclass(frozen=True)
class Care:
    """How carefully a choice is carried out: enemies kept ``berth`` pixels
    wider on every side when a jump's path is checked, a landing safe only
    if no enemy reaches Mario within ``clear`` frames after it, and a run
    ended by an enemy meeting Mario within ``threat`` frames."""

    name: str
    berth: float
    clear: int
    threat: int


# The ways of carrying a choice out, each a variant of every jump and run
# (the choice menu's cares, choices.py): the outcome network predicts what
# each leads to and the chooser picks among them as among any choices
# (user, 2026-11-12: "make them part of each choice"). "usual" is the
# controller's way when a choice names none (the hand-written chooser's).
CARE = (Care("bold", 0.0, 6, 32), Care("usual", ENEMY_MARGIN, SAFE_AFTER, THREAT_FRAMES), Care("careful", 4.0, 20, 64))
USUAL = 1


@dataclass
class Choice:
    verb: str  # "run", "jump", "wait"
    goal: Optional[Goal] = None  # jump
    x: float = 0.0  # run: the level x to reach
    keep_speed: bool = False
    until_clear: Optional[tuple] = None  # wait: (enemy ref, level x)
    frames: int = 120  # wait: at most
    care: Care = CARE[USUAL]  # jump, run: how carefully


@dataclass
class State:
    """What the controller reads each frame (world pixels)."""

    body: tuple
    motion: NESPlayerMotion
    grounded: bool
    solids: list = field(default_factory=list)
    enemies: list = field(default_factory=list)
    # Whether Mario's motion is known well enough to plan from (perceived:
    # the executor has measured his speed; always, from game memory).
    ready: bool = True
    # Things to collect (a mushroom out of a question block), as enemies'
    # boxes and velocities.
    items: list = field(default_factory=list)
    # Lava seen in pits (Solids of kind "lava", which nothing stands on: only
    # seen, never planned on; from Block SMB's record, not yet from vision).
    lava: list = field(default_factory=list)

    @property
    def decidable(self) -> bool:
        """Whether a choice can be made now: Mario stands and his motion is
        known (a plan made in the air would start from a standing jump)."""
        return self.grounded and self.ready


def on_the_way(state: State, enemy: Enemy) -> bool:
    """Whether ``enemy`` is on Mario's way: its feet within LEVEL of his, or
    of a floor he reaches walking toward it, down steps or off an edge onto
    anything lower (Goombas at the foot of a staircase, ignored while he ran
    down it, were met at full speed; a Goomba on the floor beyond a pipe,
    ignored as he ran off it, was landed on)."""
    body, feet = state.body, state.body[3]
    if abs(enemy.box[3] - feet) < LEVEL:
        return True
    if enemy.box[3] < feet:
        return False
    toward = 1 if (enemy.box[0] + enemy.box[2]) / 2 >= (body[0] + body[2]) / 2 else -1
    floor = next((s for s in state.solids if s.x0 < body[2] and body[0] < s.x1 and abs(s.top - feet) <= 2), None)
    while floor is not None:
        if abs(enemy.box[3] - floor.top) < LEVEL:
            return True
        edge = floor.x1 + 2 if toward > 0 else floor.x0 - 2
        floor = next((s for s in state.solids if s.x0 <= edge < s.x1 and s.top > floor.top
                      and s.kind not in (*BLOCK_KINDS, "edge")), None)
    return False


def meets_soon(state: State, enemy: Enemy, frames: int = THREAT_FRAMES) -> bool:
    """Whether ``enemy``, on Mario's way (on_the_way), meets him within
    ``frames`` at their present closing speed."""
    body = state.body
    if not on_the_way(state, enemy):
        return False
    speed = state.motion.x_speed / 16
    if (enemy.box[0] + enemy.box[2]) / 2 >= (body[0] + body[2]) / 2:
        gap, closing = enemy.box[0] - body[2], speed - enemy.vx
    else:
        gap, closing = body[0] - enemy.box[2], enemy.vx - speed
    return closing > 0 and max(gap, 0.0) <= closing * frames


def falls_on_run(state: State, direction: int, care: "Care", dynamics=RULES) -> bool:
    """Whether something above Mario's level (a hammer coming down, a
    Spiny's egg) meets him, running on ``direction``, within the care's
    threat frames, each along its own foreseen path (``dynamics``) and kept
    the care's berth wider. (Run back under a hammer falling just behind
    him: on_the_way looks at his level only.)"""
    frames = care.threat
    x0, top, x1, feet = state.body
    reach = (4.0 + 4.5) * frames  # (his top speed and a thrown thing's)
    above = [copy(e) for e in state.enemies
             if e.box[3] <= feet - LEVEL and abs((e.box[0] + e.box[2]) / 2 - (x0 + x1) / 2) <= reach]
    if not above:
        return False
    dynamics.paths(above, state.solids, frames)
    motion, dx = copy(state.motion), 0.0
    for k in range(1, frames + 1):
        step, _, _ = motion.advance(direction=direction, jump=False, grounded=True, y=top, run=direction > 0)
        dx += step
        for e in above:
            b = e.at(k)
            if (x0 + dx < b[2] + care.berth and b[0] - care.berth < x1 + dx
                    and top < b[3] + care.berth and b[1] - care.berth < feet):
                return True
    return False


def _thrown_clear(state: State, care: "Care", frames: int, dynamics=RULES) -> bool:
    """Whether a wait of ``frames`` frames is safe as far as a springboard
    goes: standing on one, waiting is no wait (it presses him down and
    throws him up), and the throw, braked as the wait brakes (_braked)
    and released after, must come down clear of every enemy (along
    its foreseen path, the care's berth) and of every pit, as a jump's
    landing must. (Waits on springboards, rated safe, threw Mario into a
    Bullet Bill, a pit and Lakitu. Foreseen braked only until the throw,
    a wait braking on in the air left him slower than foreseen, short of
    the next floor: docs/generalization.md, 2026-12-04.) True off one."""
    spring = standing_spring(state.body, state.solids)
    if spring is None:
        return True
    speed = state.motion.x_speed
    brake = -1 if speed > 0 else (1 if speed < 0 else 0)
    squash = spring.spring if spring.spring is not None and spring.spring >= 0 else -1
    steer = _braked(state, brake, frames, SPRING_THROW - squash)
    enemies = [copy(e) for e in state.enemies]
    dynamics.paths(enemies, state.solids, SPRING_HORIZON + care.clear + 1)
    outcome = rollout(state.motion, state.body, 0, 0, 0, state.solids, enemies, horizon=SPRING_HORIZON,
                      steer=steer, steer_direction=brake, berth=care.berth, safe_after=care.clear)
    return outcome.end not in ("hit", "fell")


def _braked(state: State, brake: int, frames: int, throw_in: int) -> int:
    """The frames, of the first ``frames``, a wait (_brake) presses
    ``brake`` from ``state`` on a springboard that throws Mario in
    ``throw_in`` frames: until the throw, standing, while he is BRAKE_SPEED
    or faster or released would slide over a pit (pit_ahead); thrown, while
    he is BRAKE_SPEED or faster. Pressed down on one and thrown, his speed
    changes as in the air; once let go it stays, so the presses are the
    first frames only."""
    if not brake:
        return 0
    m = copy(state.motion)
    for k in range(frames):
        speed = m.x_speed
        if speed * brake >= 0:
            return k  # (stopped)
        if abs(speed) < BRAKE_SPEED and not (k < throw_in and pit_ahead(replace(state, motion=m), -brake)):
            return k
        m.advance(direction=brake, jump=False, grounded=False, y=0)
    return frames


def _brake(state: State) -> int:
    """Waiting Mario stops where he is: the button against his motion while
    it is BRAKE_SPEED or more (slower, the game turns him round instead),
    else none, in the air as on the ground. (Released, he slid off a 5-1
    pillar into Goombas. Braking on the ground only, he slid off a step in
    a wait and flew down to the next at full speed, landing too fast to
    stop before the pit beyond, where a run back, pressed on in the air,
    lived: docs/generalization.md, 2026-12-04.) Slower on the ground, but
    released he would slide over a pit (pit_ahead), the button is held on
    and he is turned round."""
    speed = state.motion.x_speed
    if not speed:
        return 0
    if abs(speed) >= BRAKE_SPEED or (state.grounded and pit_ahead(state, 1 if speed > 0 else -1)):
        return BUTTON[-1 if speed > 0 else 1, False]
    return 0


def pit_ahead(state: State, direction: int) -> bool:
    """Whether Mario, released now, would slide (EDGE_KEEP more) over a pit:
    on the way his front goes, a stretch with no solid at his feet or above
    them (the floor, or a pipe or step: a wall stops him; taken for a pit,
    every run at 1-1's first pipe stopped short of it) that he would fall
    into: as wide as he is or wider, and not a gap of GAP_CROSS with its far
    side at most a step above his feet. (Asked only where he would stop, a
    run went on at a step up beyond a one-tile gap, taking the step for a
    wall that stops him; he fell into the gap against it.) Off an edge, a
    lower solid, beyond its gap or under him already, holds him only if,
    carried on at his speed as he falls, he comes down over it, with his
    top still above the screen's bottom. (At full speed off a ledge he flew
    past a short platform below into the pit; off a row of bricks, past the
    end of the floor under them; a run went for a lift down below the
    screen: docs/generalization.md, 2026-12-04.)"""
    x0, top, x1, feet = state.body
    width, height = x1 - x0, feet - top
    start = x1 if direction > 0 else x0
    end = (start + direction * (stopping_distance(state.motion, direction) + EDGE_KEEP)) * direction
    spans = [(min(s.x0 * direction, s.x1 * direction), max(s.x0 * direction, s.x1 * direction), s.top)
             for s in state.solids if s.bottom >= feet - STAND_SLACK and s.kind != "edge"]
    at = start * direction  # (along the run: how far it is known to hold him)
    while True:
        on = [a1 for a0, a1, t in spans if a0 <= at < a1 and t <= feet + STAND_SLACK]
        while on:  # (on along what holds him at his level, one solid to the next)
            at = max(on)
            on = [a1 for a0, a1, t in spans if a0 <= at < a1 and t <= feet + STAND_SLACK]
        if at >= end:
            return False
        level = [(a0, t) for a0, _, t in spans if a0 > at and t <= feet + STAND_SLACK]
        if level:
            far, t = min(level)
            gap = far - at
            if far <= end and not (gap >= width and (gap > GAP_CROSS or t < feet - WALL_DEPTH)):
                at = far  # (across the gap, or stopped by a wall beyond it)
                continue
        # Off the edge: down on the highest lower solid he comes down over.
        lower = sorted((t, a0, a1) for a0, a1, t in spans
                       if a1 > at and feet + STAND_SLACK < t <= SCREEN_BOTTOM + height)
        for t, a0, a1 in lower:
            if a0 > max(at, end):
                continue  # (beyond a gap, past where he would stop: as with nothing there)
            fall = _carried(state.motion, direction, at + width - start, t - feet)
            if fall is None:
                return False  # (he stops before he is off)
            carried, landed = fall
            back = at + carried
            if back + width <= a0 or back >= a1:
                continue  # (short of it, or carried past it)
            # (down on it at the speed he fell with: his slide from there)
            end = back + width + stopping_distance(landed, direction) + EDGE_KEEP
            feet = t
            spans = [span for span in spans if span[2] >= feet - STAND_SLACK]
            at = max(back, a0)
            break
        else:
            return True

def _stops_on_spring(state: State, choice: "Choice") -> bool:
    """Whether a run started now on a springboard would stop at once for
    an edge (as _run's edge would). The stop pressed away from the pit:
    moving away from it already, a run toward it was chosen again each frame
    until the throw, sped him up the other way and threw him into a pit
    there, where a jump back onto the springboard lived
    (docs/generalization.md, 2026-12-06). Refused instead, the next choice
    is taken in the same frame. False off one."""
    if standing_spring(state.body, state.solids) is None:
        return False
    middle = (state.body[0] + state.body[2]) / 2
    direction = 1 if choice.x >= middle else -1
    return pit_ahead(state, direction) or pit_ahead(_pressed(state, direction), direction)


def _pressed(state: State, direction: int) -> State:
    """The state a frame on, Mario running ``direction`` on the ground."""
    motion = copy(state.motion)
    dx, _, _ = motion.advance(direction=direction, jump=False, grounded=True, y=state.body[1], run=direction > 0)
    x0, top, x1, feet = state.body
    return replace(state, body=(x0 + dx, top, x1 + dx, feet), motion=motion)


def _carried(motion: NESPlayerMotion, direction: int, slide: float, drop: float) -> Optional[tuple]:
    """How far Mario, released now, has gone on when he has come down
    ``drop`` pixels after sliding ``slide`` pixels off an edge (pixels, from
    where he left it), and his motion then; None if he stops before."""
    m = copy(motion)
    slid = 0.0
    while slid < slide:
        dx, _, _ = m.advance(direction=0, jump=False, grounded=True, y=0, run=False)
        slid += abs(dx)
        if m.x_speed == 0:
            return None
    m.y_speed = m.y_force = 0
    m.force = m.force_down
    carried, fallen, y = 0.0, 0.0, 0
    for _ in range(240):
        dx, dy, _ = m.advance(direction=0, jump=False, grounded=False, y=y, run=False)
        carried += abs(dx)
        fallen += dy
        y += dy
        if fallen >= drop:
            break
    m.y_speed = m.y_force = 0
    return carried, m


def stopping_distance(motion: NESPlayerMotion, direction: int) -> float:
    """How far Mario slides, ``direction`` released now (pixels)."""
    m = copy(motion)
    total = 0.0
    for _ in range(64):
        dx, _, _ = m.advance(direction=0, jump=False, grounded=True, y=0, run=False)
        total += dx
        if m.x_speed == 0:
            break
    return abs(total)


def smb_skill_features(state: State, choice: Choice, frame: int = 0) -> np.ndarray:
    """Compact 46-D pure-NumPy local-geometry + motion + enemy feature vector
    for SMB's compiled fast-skill jump executor (zero search rollouts, zero
    deep-learning imports)."""
    mx = 0.5 * (state.body[0] + state.body[2])
    my = float(state.body[3])
    mtop = float(state.body[1])
    goal = choice.goal
    gx0, gx1, gy = mx + 48.0, mx + 64.0, my
    g_kind = goal.kind if goal is not None else "land"
    prefer = goal.prefer if goal is not None else "middle"
    if goal is not None:
        if g_kind in ("land", "bump"):
            gx0, gx1 = float(goal.x0), float(goal.x1)
            gy = float(goal.top) if goal.top is not None else my
            if prefer == "near":
                tx = gx0 + 8.0
            elif prefer == "far":
                tx = gx1 - 8.0
            else:
                tx = 0.5 * (gx0 + gx1)
        else:
            thing = next((e for e in state.enemies + state.items if e.ref == goal.ref), None)
            if thing is not None:
                gx0, gx1 = float(thing.box[0]), float(thing.box[2])
                gy = float(thing.box[1])
                tx = 0.5 * (gx0 + gx1) + (24.0 * goal.side if g_kind == "pass" else 0.0)
            else:
                tx = mx + 32.0 * (goal.side or 1)
    else:
        tx = float(choice.x)

    dir_sign = 1.0 if tx >= mx else -1.0

    # Top-2 nearest enemies around Mario (10 features).
    sorted_e = sorted(
        state.enemies,
        key=lambda e: abs(0.5 * (e.box[0] + e.box[2]) - mx) + abs(e.box[1] - my),
    )
    e_feats = []
    for k in range(2):
        if k < len(sorted_e):
            ek = sorted_e[k]
            e_feats.extend(
                [
                    float(np.clip((0.5 * (ek.box[0] + ek.box[2]) - mx) * dir_sign / 80.0, -2.5, 2.5)),
                    float(np.clip((ek.box[1] - my) / 80.0, -2.5, 2.5)),
                    float(ek.vx) * dir_sign / 3.0,
                    float(ek.vy) / 5.0,
                    1.0 if ek.stompable else 0.0,
                ]
            )
        else:
            e_feats.extend([2.5, 0.0, 0.0, 0.0, 0.0])

    # 8-column relative floor-height strip & 8-column wall/ceiling clearance strip (16 features)
    # oriented along the jump direction so left/right jumps share identical geometry semantics!
    floor_strip = []
    wall_strip = []
    solids = [s for s in state.solids if s.kind != "lava" and s.kind != "edge"]
    for dx_probe in (-16.0, 0.0, 16.0, 32.0, 48.0, 64.0, 80.0, 96.0):
        px = mx + dir_sign * dx_probe
        best_floor = None
        best_wall = 0.0
        for s in solids:
            if s.x0 - 2.0 <= px <= s.x1 + 2.0:
                if s.top >= my - 6.0:
                    if best_floor is None or s.top < best_floor:
                        best_floor = float(s.top)
                elif s.bottom > mtop - 24.0:
                    # Wall or overhead block blocking/above Mario.
                    best_wall = max(best_wall, float(my - s.top))
        floor_strip.append(2.0 if best_floor is None else float(np.clip((best_floor - my) / 64.0, -1.5, 2.0)))
        wall_strip.append(float(np.clip(best_wall / 64.0, 0.0, 2.5)))

    m = state.motion
    vy = float(m.y_speed + m.y_force / 256.0)
    # In NES SMB, m.force < m.force_down indicates jump-hold low gravity is still active!
    hold_gravity = 1.0 if (not state.grounded and m.force < m.force_down) else 0.0

    return np.array(
        [
            float(np.clip((tx - mx) * dir_sign / 80.0, -2.5, 2.5)),
            float(np.clip((gx0 - mx) * dir_sign / 80.0, -2.5, 2.5)),
            float(np.clip((gx1 - mx) * dir_sign / 80.0, -2.5, 2.5)),
            float(np.clip((gy - my) / 80.0, -2.5, 2.5)),
            dir_sign,
            float(m.x_speed) * dir_sign / 40.0,
            vy / 5.0,
            1.0 if state.grounded else 0.0,
            1.0 if (vy < 0.0 and not state.grounded) else 0.0,
            hold_gravity,
            1.0 if (my - mtop > 18.0) else 0.0,
            1.0 if g_kind == "land" else 0.0,
            1.0 if g_kind == "stomp" else 0.0,
            1.0 if g_kind == "pass" else 0.0,
            1.0 if g_kind == "bump" else 0.0,
            1.0 if prefer == "near" else 0.0,
            1.0 if prefer == "far" else 0.0,
            float(choice.care.berth) / 6.0,
            float(frame) / 50.0,
            1.0 if (state.grounded and pit_ahead(state, int(dir_sign))) else 0.0,
            *e_feats,
            *floor_strip,
            *wall_strip,
        ],
        dtype=np.float32,
    )


class Controller:
    """One choice at a time; ``press(state)`` gives this frame's button and
    sets ``event`` when the choice has ended. ``dynamics``: its model of how
    the other things move (planner.RULES, written by hand, by default). When
    ``fast_skill`` is provided, jumps execute via a tiny compiled pure-NumPy
    MLP (<0.015 ms/step) instead of ``planner.plan_jump`` search."""

    def __init__(self, dynamics=RULES, motion_table=None, fast_skill: Optional[CompiledSkillPolicy] = None):
        self.dynamics = dynamics
        self.motion_table = motion_table
        self.fast_skill = fast_skill
        self.choice: Optional[Choice] = None
        self.plan: Optional[Plan] = None
        self.frame = 0
        self.event: Optional[str] = None

    def observe(self, state: State) -> None:
        self.dynamics.observe(state.enemies + state.items, state.solids)

    def another(self) -> "Controller":
        """A new controller whose dynamics model knows what this one's has
        learned (a copy: what either learns from here on is its own)."""
        return Controller(deepcopy(self.dynamics), self.motion_table, fast_skill=self.fast_skill)

    def start(self, choice: Choice, state: State) -> None:
        self.choice, self.plan, self.frame, self.event = choice, None, 0, None
        self.stood = 0  # frames in a row Mario has stood
        self.flown = False  # Mario seen in the air since the jump took off
        self.touched = False  # and seen on something since
        self._fast_params = None  # (pre_run, hold, direction, target_x)
        if choice.verb == "jump":
            if self.fast_skill is None:
                self._plan(state)
            else:
                # Single O(1) pure-NumPy forward pass (~0.01 ms, zero search rollouts!)
                # predicts [feasible, pre_run, hold, direction] from 46-D local geometry.
                mx = 0.5 * (state.body[0] + state.body[2])
                if choice.goal is not None and choice.goal.kind in ("land", "bump"):
                    if choice.goal.x1 < mx - 140 or choice.goal.x0 > mx + 180:
                        self.event = "infeasible"
                        return
                out = np.asarray(
                    self.fast_skill.act(smb_skill_features(state, choice, 0)),
                    dtype=np.float64,
                ).reshape(-1)
                if len(out) >= 4:
                    if out[0] < -0.10:
                        self.event = "infeasible"
                        return
                    pre_run = int(round(np.clip((out[1] + 1.0) * 14.0, 0.0, 28.0)))
                    hold = int(round(np.clip((out[2] + 1.0) * 11.0, 1.0, 22.0)))
                    direction = 1 if out[3] >= 0.0 else -1
                    tx = mx + direction * 48.0
                    g = choice.goal
                    if g is not None and g.kind in ("land", "bump"):
                        tx = (g.x0 + 8.0) if g.prefer == "near" else ((g.x1 - 8.0) if g.prefer == "far" else 0.5 * (g.x0 + g.x1))
                    elif g is not None and g.kind in ("stomp", "pass"):
                        thing = next((e for e in state.enemies + state.items if e.ref == g.ref), None)
                        if thing is not None:
                            ex = 0.5 * (thing.box[0] + thing.box[2]) + float(thing.vx) * 14.0
                            tx = ex + (24.0 * g.side if g.kind == "pass" else 0.0)
                    self._fast_params = (pre_run, hold, direction, tx)
        elif choice.verb == "wait" and state.grounded and not _thrown_clear(state, choice.care, choice.frames, self.dynamics):
            self.event = "infeasible"
        elif choice.verb == "run" and state.grounded and _stops_on_spring(state, choice):
            self.event = "infeasible"

    def _plan(self, state: State, latest_takeoff: int = HORIZON) -> None:
        goal = self.choice.goal
        middle = (state.body[0] + state.body[2]) / 2
        if goal.kind in ("land", "bump"):
            direction = 1 if (goal.x0 + goal.x1) / 2 >= middle else -1
        elif goal.kind == "pass":
            direction = goal.side
        else:
            thing = next((e for e in state.enemies + state.items if e.ref == goal.ref), None)
            target = (thing.box[0] + thing.box[2]) / 2 if thing else middle
            direction = 1 if target >= middle else -1
        care = self.choice.care
        self.plan = plan_jump(goal, state.motion, state.body, state.solids, state.enemies, direction,
                              latest_takeoff=latest_takeoff, items=state.items, dynamics=self.dynamics,
                              berth=care.berth, safe_after=care.clear, motion_table=self.motion_table)
        # The plan's first button is pressed this frame (or, from start, the
        # first press).
        self.plan_frame = max(0, self.frame - 1)
        if self.plan is None:
            self.event = "infeasible"

    def press(self, state: State) -> int:
        choice = self.choice
        if choice is None or self.event is not None:
            return 0
        self.frame += 1
        if choice.verb == "jump":
            return self._jump(state)
        if choice.verb == "run":
            return self._run(state)
        return self._wait(state)

    def _jump(self, state: State) -> int:
        if self.fast_skill is not None:
            self.stood = self.stood + 1 if state.grounded else 0
            self.flown = self.flown or (not state.grounded)
            if self.flown and self.stood >= LANDING_FRAMES and self.frame > 3:
                self.event = "landed"
                return 0
            if self.frame >= 75:
                self.event = "landed"
                return 0
            if self._fast_params is not None:
                pre_run, hold, direction, tx = self._fast_params
                step = self.frame - 1
                mx = 0.5 * (state.body[0] + state.body[2])
                my = float(state.body[3])
                # Guards during pre_run: never walk off a pit, into a wall, or face-first into an enemy!
                if step < pre_run and state.grounded:
                    x0, top, x1, feet = state.body
                    wall_close = blocked(x0 + direction * 2, x0, x1 - x0, top, feet, state.solids)
                    enemy_close = any(
                        0.0 <= ((0.5 * (e.box[0] + e.box[2]) - mx) * direction) <= 30.0
                        and abs(e.box[3] - my) <= 20.0
                        for e in state.enemies
                    )
                    if pit_ahead(state, direction) or wall_close or enemy_close:
                        self._fast_params = (step, hold, direction, tx)
                        pre_run = step
                if step < pre_run:
                    return BUTTON[direction, False]
                if step < pre_run + hold:
                    return BUTTON[direction, True]
                # Post-hold airborne steering toward target x (with live enemy-lead for stomp/pass
                # plus O(1) descending hazard-avoidance & pit-clearance guards — zero rollout search!).
                g = self.choice.goal
                if g is not None and g.kind in ("stomp", "pass"):
                    thing = next((e for e in state.enemies + state.items if e.ref == g.ref), None)
                    if thing is not None:
                        ex = 0.5 * (thing.box[0] + thing.box[2]) + float(thing.vx) * 6.0
                        tx = ex + (26.0 * g.side if g.kind == "pass" else 0.0)
                if not state.grounded:
                    # 1. Pit-clearance guard: if no solid lies below Mario, keep pushing forward
                    #    (and keep holding jump while still rising!) across the gap!
                    has_floor = any(s.x0 - 4 <= mx <= s.x1 + 4 and s.top >= my - 4 for s in state.solids)
                    if not has_floor:
                        return BUTTON[direction, state.motion.y_speed < 0]
                    # 2. Descending enemy-avoidance guard (unless goal is stomping that enemy):
                    if state.motion.y_speed > 0 and (g is None or g.kind != "stomp"):
                        vx_est = float(state.motion.x_speed) / 16.0
                        mx_next = mx + vx_est * 5.0
                        for e in state.enemies:
                            ex_next = 0.5 * (e.box[0] + e.box[2]) + float(e.vx) * 5.0
                            if my <= e.box[3] + 6 and (e.box[1] - my) <= 44 and abs(ex_next - mx_next) <= 18.0:
                                dodge_dir = -1 if ex_next >= mx_next else 1
                                safe_floor = any(
                                    s.x0 - 4 <= mx + dodge_dir * 16.0 <= s.x1 + 4 and s.top >= my - 4
                                    for s in state.solids
                                )
                                if safe_floor:
                                    return BUTTON[dodge_dir, False]
                if (mx - tx) * direction > 8.0:
                    return 0
                return BUTTON[direction, False]
            return int(self.fast_skill.act(smb_skill_features(state, self.choice, self.frame)))
        plan = self.plan
        step = self.frame - 1 - self.plan_frame
        taken_off = step >= plan.pre_run
        if not taken_off and state.grounded and step % REPLAN_EVERY == 0 and step:
            # Re-planned on the new state, taking off no later than the plan
            # it replaces (each re-plan postponing takeoff by its own run-up
            # ran Mario off the edge of 1-1's second pit).
            self._plan(state, latest_takeoff=plan.pre_run - step)
            if self.event:
                # The goal cannot be met any more: rather than run on at what
                # is ahead, any safe landing taking off as soon (in 5-1 the
                # pass over two Koopas, vision's one, failed in the run-up,
                # and Mario coasted into them).
                care = self.choice.care
                fallback = plan_jump(None, state.motion, state.body, state.solids, state.enemies,
                                     plan.direction, latest_takeoff=plan.pre_run - step, items=state.items,
                                     dynamics=self.dynamics, berth=care.berth, safe_after=care.clear,
                                     motion_table=self.motion_table)
                if fallback is None:
                    return 0
                self.plan, self.plan_frame, self.event = fallback, max(0, self.frame - 1), None
            plan, step = self.plan, self.frame - 1 - self.plan_frame
        if taken_off and not state.grounded and (step - plan.pre_run) % REPLAN_EVERY == 0:
            plan, step = self._check_flight(state, plan, step)
        self.stood = self.stood + 1 if state.grounded else 0
        # A jump lands only once Mario has been seen in the air: vision still
        # called him standing in the first frames after takeoff, the run-up's
        # standing frames counted on, and a jump across a 5-1 pit "landed"
        # at its top (a hop never seen in the air ends by PLAN_SLACK).
        self.flown = self.flown or (taken_off and not state.grounded)
        self.touched = self.touched or (self.flown and state.grounded)
        if taken_off and self.flown and self.stood >= LANDING_FRAMES and step > plan.pre_run + 1:
            # Landed (or stomped and landed): the choice is done, whatever
            # buttons the plan had left.
            self.event = "stomped" if plan.outcome.stomped is not None else "landed"
            return 0
        if step >= len(plan.buttons):
            if self.flown and self.stood >= LANDING_FRAMES:
                self.event = "stomped" if plan.outcome.stomped is not None else "landed"
                return 0
            if step >= len(plan.buttons) + PLAN_SLACK:
                self.event = "landed"
                return 0
            if self.touched:
                # Down on something, the plan's buttons done: released, as
                # the planner foresees him sliding on (planner._reached).
                # Steering on, Mario landed on a pipe's last pixel slid off
                # it past the ground beside it and into a pit.
                return 0
            return BUTTON[plan.direction, False]
        return plan.buttons[step]

    def _check_flight(self, state: State, plan: Plan, step: int) -> tuple:
        """(plan, step) after checking the rest of the flight against the
        state: the same when its landing still meets the goal, else the
        correction (an enemy woken after takeoff waits where Mario comes
        down). A goal whose enemy is gone (stomped, or off the screen)
        becomes any safe landing."""
        goal = self.choice.goal
        if goal.kind == "bump" or (goal.kind != "land" and not any(
                e.ref == goal.ref for e in state.enemies + state.items)):
            goal = None  # (after a bump, or its thing gone: any safe landing)
        rest = plan.buttons[step:]
        hold_left = next((k for k, b in enumerate(rest) if b not in (2, 4, 5)), len(rest))
        aim = (plan.outcome.body[0] + plan.outcome.body[2]) / 2
        care = self.choice.care
        flight = plan_flight(goal, state.motion, state.body, state.solids, state.enemies, plan.direction,
                             hold_left, aim, items=state.items, dynamics=self.dynamics, berth=care.berth,
                             safe_after=care.clear, motion_table=self.motion_table)
        if flight is None or flight.buttons == rest[:len(flight.buttons)]:
            return plan, step
        if flight.outcome.stomped is None:
            flight.outcome.stomped = plan.outcome.stomped  # a stomp already made counts
        self.plan, self.plan_frame = flight, self.frame - 1
        return flight, 0

    def _run(self, state: State) -> int:
        choice = self.choice
        middle = (state.body[0] + state.body[2]) / 2
        direction = 1 if choice.x >= middle else -1
        left = (choice.x - middle) * direction
        if left <= ARRIVE or self.frame > RUN_FRAMES:
            self.event = "arrived"
            return BUTTON[direction, False] if choice.keep_speed else 0
        x0, top, x1, feet = state.body
        if blocked(x0 + direction * 2, x0, x1 - x0, top, feet, state.solids):
            self.event = "blocked"
            return 0
        ahead = [e for e in state.enemies if ((e.box[0] + e.box[2]) / 2 - middle) * direction > 0]
        care = choice.care
        if (any(meets_soon(state, e, care.threat) for e in ahead)
                or falls_on_run(state, direction, care, self.dynamics)):
            self.event = "threat"
            return BUTTON[direction, False] if choice.keep_speed else 0
        if state.grounded and (pit_ahead(state, direction) or pit_ahead(_pressed(state, direction), direction)):
            # A run never takes Mario into a pit: it ends where he can still
            # stop (in 5-1 a run back slid him into the pit behind), this
            # frame's press counted: just turned back by the last run's end
            # at an edge, Mario skids and would stop short, but the next run
            # chosen pressed on, turning him round again, a frame each time,
            # and he went over.
            self.event = "edge"
            return BUTTON[-direction, False]
        if not choice.keep_speed and left <= stopping_distance(state.motion, direction):
            return 0  # braking: released, Mario slides to the x
        return BUTTON[direction, False]

    def _wait(self, state: State) -> int:
        choice = self.choice
        middle = (state.body[0] + state.body[2]) / 2
        coming = [e for e in state.enemies if abs((e.box[0] + e.box[2]) / 2 - middle) < TOO_CLOSE]
        if coming or self.frame > choice.frames:  # (frames waited, the frame it ends not among them)
            self.event = "waited"
            return 0
        if choice.until_clear is not None:
            ref, x = choice.until_clear
            enemy = next((e for e in state.enemies if e.ref == ref), None)
            if enemy is None or (enemy.box[2] < x if enemy.vx <= 0 else enemy.box[0] > x):
                self.event = "waited"
        return _brake(state)
