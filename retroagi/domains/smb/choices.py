"""The choices the chooser picks from and the state as the outcome network
reads it (docs/choose-and-control-plan.md phases 3 and 4), the same in
Block SMB and the real game: Super Mario Bros' choice space (framework/
interfaces.ChoiceSpace).

A choice is a verb, the thing it is about and a modifier, carried out by the
controller (controller.Controller):
- "land" on a surface on screen, near, in the middle or far along it;
- "stomp" an enemy on screen, or "pass" it, beyond it or back on Mario's
  side;
- "run" forward keeping speed, or back, as far as the menu's runs and backs;
- "wait" as long as one of the menu's waits;
- "bump" a block over Mario's reach from below (a question block gives a coin
  or a mushroom; big Mario breaks a brick);
- "collect" an item on screen (a mushroom).
Every jump and run comes in each of the menu's ways of carrying it out
(its cares: controller.Care), so that how carefully is chosen, by the
outcome network's predictions, as the choice itself is (user, 2026-11-12).
A modifier is variant * len(cares) + care, the variant being the placement,
the side or the run (0 where a choice has none).

The menu (Menu: the cares, the runs, the waits) is one of the domain's
parts (domain.py, --use menu=NAME) and is kept with every network learned
on it, which is played with it again (framework/chooser.network_choosers).
"usual" is the menu set by hand; "wide" spans more of each, so that the
network, not a hand-set value, picks how carefully and how far
(docs/requirements.md, sections 6 and 9). A menu a network has learned on
is not changed: a new one is added.

Choices(menu).candidates lists the choices for a state; .tokens turns the
state into the network's tokens and says which slot each thing took; the
rest tells the chooser what it needs to remember what it tried where.
"""

from dataclasses import dataclass

import numpy as np

from retroagi.framework.interfaces import Candidate
from retroagi.framework.outcome_network import ChoiceSpec, Kind, TokenGroup

from .controller import CARE, Care, Choice, State
from .planner import ENEMY_KINDS, Goal

KINDS = ("land", "stomp", "pass", "run", "wait", "bump", "collect")
PREFERS = ("near", "middle", "far")
RUN_SHORT, RUN_LONG, RUN_BACK = 32, 96, 48
WAITS = (8, 24)


@dataclass(frozen=True)
class Menu:
    """What the candidate choices are made of: the ways of carrying each
    jump and run out (``cares``), how far a run goes forward keeping speed
    (``runs``, pixels) and back (``backs``), and how long a wait lasts
    (``waits``, frames)."""

    cares: tuple
    runs: tuple
    backs: tuple
    waits: tuple

    def general(self) -> tuple:
        """The choices about no thing, in the order the network's general
        head gives them: (kind, modifier): each run in each care, then the
        waits."""
        runs = len(self.runs) + len(self.backs)
        return tuple((3, m) for m in range(runs * len(self.cares))) + tuple((4, m) for m in range(len(self.waits)))


# The menus by name. "wide": the usual three cares and one bolder (no berth,
# a landing clear for 3 frames, a run ended by an enemy 16 frames away) and
# one more careful (8 pixels, 32 frames, 96 frames) than any; runs from 16
# to 128 pixels on and 24 or 48 back; waits from 4 to 32 frames.
MENUS = {
    "usual": Menu(CARE, (RUN_SHORT, RUN_LONG), (RUN_BACK,), WAITS),
    "wide": Menu((Care("boldest", 0.0, 3, 16), CARE[0], CARE[1], CARE[2], Care("most careful", 8.0, 32, 96)),
                 (16, 32, 64, 96, 128), (24, 48), (4, 8, 16, 32)),
}
USUAL_MENU = MENUS["usual"]
# The usual menu's: the ways of carrying a choice out, and the choices about no thing.
CARES = len(USUAL_MENU.cares)
GENERAL = USUAL_MENU.general()
# How far ahead and behind Mario a surface is a landing candidate (pixels),
# and at most how many of each kind of thing are candidates (the nearest).
AHEAD, BEHIND = 176, 64
MAX_SURFACES, MAX_ENEMIES, MAX_BUMPS = 8, 4, 4
# A block is bumped from below when its bottom is at most this far above
# Mario's feet (pixels: a big jump).
BUMP_REACH = 96
# Token sizes: at most this many surfaces, enemies and items per state.
SURFACE_SLOTS, ENEMY_SLOTS, ITEM_SLOTS = 24, 8, 2
SURFACE_KINDS = ("ground", "pipe", "block", "question", "moving", "edge", "spring", "lava")  # (new kinds last: a network
# trained before one was added reads the numbers it knew)
# After the kinds, lava's two numbers (State.lava): frames since its pit's
# fireball was last seen, at most LAVA_UNSEEN (beyond the longest wait
# between its leaps, 315 frames, it tells nothing more), and whether one
# has been seen at all. (Last, so a network trained before reads the
# numbers it knew.)
LAVA_UNSEEN = 320
# Enemy temporal/role features appended after ENEMY_KINDS (last, so older
# networks with reads[2] == 7 + len(ENEMY_KINDS) ignore them cleanly):
# throws (Hammer Bro), track age (frames seen, capped at TRACK_AGE),
# displacement over the last 8 and 16 frames (dx8, dy8, dx16, dy16), and
# vertical span (max y - min y) over the track.
TRACK_AGE = 64
ENEMY_TRACK_FEATURES = 7
MARIO_WIDTH = 7
SURFACE_WIDTH = 4 + len(SURFACE_KINDS) + 2
ENEMY_WIDTH = 7 + len(ENEMY_KINDS) + ENEMY_TRACK_FEATURES
ITEM_WIDTH = 6
# The network's inputs are scaled to about one: x by the screen's width, y
# by its height, speeds by 4 pixels a frame.
X, Y, SPEED = 256.0, 240.0, 4.0


def spec_of(menu: Menu) -> ChoiceSpec:
    """The token groups (Mario's own token gives the choices about no
    thing: Menu.general) and the kinds of choice, in KINDS' order: each
    kind's variants on its group's heads (a surface's: the three landings,
    then the bump; an enemy's: the stomp, then the two passes), each in
    every care of ``menu``."""
    cares, runs = len(menu.cares), len(menu.runs) + len(menu.backs)
    return ChoiceSpec(
        groups=(
            TokenGroup("mario", 0, MARIO_WIDTH, len(menu.general()), (X, Y, X, Y, SPEED, SPEED, 1.0)),
            TokenGroup("surfaces", SURFACE_SLOTS, SURFACE_WIDTH, (len(PREFERS) + 1) * cares,
                       (X, Y, X, Y) + (1.0,) * len(SURFACE_KINDS) + (float(LAVA_UNSEEN), 1.0),
                       present=(4, SURFACE_WIDTH)),
            TokenGroup("enemies", ENEMY_SLOTS, ENEMY_WIDTH, 3 * cares,
                       (X, Y, X, Y, SPEED, SPEED, 1.0) + (1.0,) * len(ENEMY_KINDS)
                       + (1.0, float(TRACK_AGE), 32.0, 32.0, 64.0, 64.0, 64.0),
                       present=(0, 7 + len(ENEMY_KINDS))),
            TokenGroup("items", ITEM_SLOTS, ITEM_WIDTH, cares, (X, Y, X, Y, SPEED, SPEED), present=(0, ITEM_WIDTH)),
        ),
        kinds=(
            Kind("land", 1, 0, len(PREFERS) * cares),
            Kind("stomp", 2, 0, cares),
            Kind("pass", 2, cares, 2 * cares),
            Kind("run", 0, 0, runs * cares),
            Kind("wait", 0, runs * cares, len(menu.waits)),
            Kind("bump", 1, len(PREFERS) * cares, cares),
            Kind("collect", 3, 0, cares),
        ),
    )


SPEC = spec_of(USUAL_MENU)
# The chooser's memory of what it tried where: a spot is SPOT pixels square;
# NEW_GROUND pixels beyond Mario's furthest so far everything is forgotten.
SPOT = 8
NEW_GROUND = 16


def tokens(state: State) -> tuple:
    """([mario [MARIO_WIDTH], surfaces [SURFACE_SLOTS, SURFACE_WIDTH], enemies
    [ENEMY_SLOTS, ENEMY_WIDTH], items [ITEM_SLOTS, ITEM_WIDTH]], slot of each
    thing's ref): x relative to Mario's left side, y as on screen (his
    height says whether he is big); Mario's speeds (pixels a frame) and
    whether he stands; each surface's kind (lava in a pit among them:
    State.lava) and, for lava, the frames since its fireball was last seen
    and whether it has been (LAVA_UNSEEN); each enemy's velocity, whether
    it can be stomped and its kind (ENEMY_KINDS); each item's velocity. The nearest things
    take the slots; unused slots are zeros."""
    body = state.body
    x = body[0]
    mario = np.array([0.0, body[1], body[2] - x, body[3], state.motion.x_speed / 16,
                      state.motion.y_speed + state.motion.y_force / 256, float(state.grounded)], np.float32)
    surfaces = np.zeros((SURFACE_SLOTS, SURFACE_WIDTH), np.float32)
    enemies = np.zeros((ENEMY_SLOTS, ENEMY_WIDTH), np.float32)
    slots = {}
    near = sorted(state.solids + state.lava, key=lambda s: max(s.x0 - body[2], body[0] - s.x1, 0.0))
    for k, s in enumerate(near[:SURFACE_SLOTS]):
        surfaces[k, :4] = (s.x0 - x, s.top, s.x1 - x, s.bottom)
        surfaces[k, 4 + SURFACE_KINDS.index(s.kind)] = 1.0
        if s.unseen is not None:
            surfaces[k, 4 + len(SURFACE_KINDS)] = min(s.unseen, LAVA_UNSEEN)
            surfaces[k, 5 + len(SURFACE_KINDS)] = 1.0
        slots[s.ref] = k
    near = sorted(state.enemies, key=lambda e: abs(e.box[0] - x))
    track_col = 7 + len(ENEMY_KINDS)
    for k, e in enumerate(near[:ENEMY_SLOTS]):
        enemies[k, :7] = (e.box[0] - x, e.box[1], e.box[2] - x, e.box[3], e.vx, e.vy, float(e.stompable))
        enemies[k, 7 + ENEMY_KINDS.index(e.kind)] = 1.0
        enemies[k, track_col] = float(e.throws)
        if e.track:
            tr = e.track
            n = len(tr)
            x_now, y_now = tr[-1]
            x8, y8 = tr[max(0, n - 9)]
            x16, y16 = tr[max(0, n - 17)]
            ys = [pt[1] for pt in tr]
            enemies[k, track_col + 1:track_col + 7] = (
                min(n, TRACK_AGE), x_now - x8, y_now - y8, x_now - x16, y_now - y16, max(ys) - min(ys),
            )
        slots[e.ref] = k
    items = np.zeros((ITEM_SLOTS, ITEM_WIDTH), np.float32)
    for k, i in enumerate(sorted(state.items, key=lambda i: abs(i.box[0] - x))[:ITEM_SLOTS]):
        items[k] = (i.box[0] - x, i.box[1], i.box[2] - x, i.box[3], i.vx, i.vy)
        slots[i.ref] = k
    return [mario, surfaces, enemies, items], slots


def candidates(state: State, menu: Menu = USUAL_MENU) -> list:
    """Every candidate choice of ``menu`` from ``state`` (framework
    Candidates: the Choice, its kind, the ref of its thing or None, its
    modifier)."""
    body = state.body
    mx = (body[0] + body[2]) / 2
    out = []
    reach = [s for s in state.solids if s.kind in ("ground", "pipe", "block", "question", "moving", "spring")
             and s.x1 > mx - BEHIND and s.x0 < mx + AHEAD]
    reach.sort(key=lambda s: max(s.x0 - mx, mx - s.x1, 0.0))

    cares = menu.cares

    def each_care(kind, ref, variant, **choice):
        for k, care in enumerate(cares):
            out.append(Candidate(Choice(**choice, care=care), kind, ref, variant * len(cares) + k))

    for s in reach[:MAX_SURFACES]:
        for m, prefer in enumerate(PREFERS):
            each_care(0, s.ref, m, verb="jump", goal=Goal("land", s.ref, s.x0, s.x1, prefer=prefer, top=s.top))
    for e in sorted(state.enemies, key=lambda e: abs((e.box[0] + e.box[2]) / 2 - mx))[:MAX_ENEMIES]:
        beyond = 1 if (e.box[0] + e.box[2]) / 2 >= mx else -1
        each_care(1, e.ref, 0, verb="jump", goal=Goal("stomp", e.ref))
        each_care(2, e.ref, 0, verb="jump", goal=Goal("pass", e.ref, side=beyond))
        each_care(2, e.ref, 1, verb="jump", goal=Goal("pass", e.ref, side=-beyond))
    for m, run in enumerate(menu.runs):
        each_care(3, None, m, verb="run", x=mx + run, keep_speed=True)
    for m, run in enumerate(menu.backs, len(menu.runs)):
        each_care(3, None, m, verb="run", x=mx - run)
    for m, frames in enumerate(menu.waits):
        out.append(Candidate(Choice("wait", frames=frames), 4, None, m))
    above = [s for s in state.solids if s.kind in ("block", "question") and s.bottom <= body[1]
             and s.bottom >= body[3] - BUMP_REACH and s.x1 > mx - BEHIND and s.x0 < mx + AHEAD]
    above.sort(key=lambda s: abs((s.x0 + s.x1) / 2 - mx))
    for s in above[:MAX_BUMPS]:
        each_care(5, s.ref, 0, verb="jump", goal=Goal("bump", s.ref, s.x0, s.x1, top=s.bottom))
    for i in sorted(state.items, key=lambda i: abs((i.box[0] + i.box[2]) / 2 - mx))[:ITEM_SLOTS]:
        each_care(6, i.ref, 0, verb="jump", goal=Goal("collect", i.ref))
    return out


class Choices:
    """Super Mario Bros' choice space (framework/interfaces.ChoiceSpace) on
    a menu of choices."""

    new_ground = NEW_GROUND
    tokens = staticmethod(tokens)

    def __init__(self, menu: Menu = USUAL_MENU):
        self.menu, self.spec = menu, spec_of(menu)

    def candidates(self, state: State) -> list:
        return candidates(state, self.menu)

    @staticmethod
    def place(state: State) -> tuple:
        """(Mario's x, the spot he stands at)."""
        x = state.body[0]
        return x, (round(x / SPOT), round(state.body[3] / SPOT))

    @staticmethod
    def signature(candidate: Candidate, state: State) -> tuple:
        """What a choice is, the same from one decision to the next: its
        kind and modifier, and for a landing where it lands (its slot moves
        as the camera scrolls)."""
        goal = candidate.choice.goal
        if goal is not None and goal.kind in ("land", "bump"):
            return candidate.kind, candidate.modifier, round(goal.x0 / SPOT)
        return candidate.kind, candidate.modifier

    @staticmethod
    def waits(candidate: Candidate) -> bool:
        return candidate.choice.verb == "wait"

    @staticmethod
    def still(candidate: Candidate) -> bool:
        """About no enemy (a landing, a run, a bump): whether the controller
        can carry it out from a spot does not change as enemies move."""
        return KINDS[candidate.kind] in ("land", "run", "bump")

    @staticmethod
    def changing(state: State) -> bool:
        return bool(state.enemies)


SPACE = Choices(USUAL_MENU)
