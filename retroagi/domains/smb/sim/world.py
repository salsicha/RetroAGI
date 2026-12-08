"""Block SMB as a practice world (framework/interfaces.Practice) and the
controller's state from its truth.

SimWorld plays one level (a scenario: levels.random_level) in the simulator
(env.MarioScenarioEnv); its state can be saved and put back (env_state).
SimSource gives the controller its state from the simulator as nes/sources'
MemorySource does from the real game's memory: what is on screen (question
blocks not yet hit as their own kind, mushrooms as items), the screen's
left edge a wall, and each enemy's and item's track: its places while it
has been in sight (kept by SimWorld in the thing's own record, so they are
saved and put back with the world's state).
"""

import math
from typing import Optional
from copy import copy

from retroagi.domains.smb.controller import State
from retroagi.domains.smb.planner import TRACK_FRAMES, Enemy, Solid, screen_edge
from retroagi.framework.interfaces import Step

from .env import FIREBAR_STEPS, FLAME_BOX, LAVA_TOP, SPINY_SPEED, MarioScenarioEnv, unseen
from .env_state import restore_env_state, snapshot_env_state



def in_sight(env, thing: dict) -> bool:
    """Whether an enemy or item of the simulator is seen: on the screen,
    and for an enemy alive, awake and, a plant, out of its pipe."""
    if thing["x"] + thing["w"] <= env.camera_x or thing["x"] >= env.camera_x + env.width or thing["y"] >= env.height:
        return False
    if "dead" not in thing:
        return True  # (an item)
    awake = thing.get("awake", not thing.get("game_rules"))
    hidden = thing.get("kind") == "piranha_plant" and thing["exposed"] <= 0
    return not (thing["dead"] or thing["h"] <= 0 or not awake or hidden)


class SimWorld:
    def __init__(self, scenario: dict, seed: int = 0, jitter_physics: bool = False):
        self.scenario = scenario
        self.seed = seed
        self.jitter_physics = jitter_physics
        self.env = MarioScenarioEnv(world_width=scenario["world_width"])
        self.env.draws = False
        # Frames a play of the level may take.
        self.budget = scenario.get("frame_budget", 6000)
        # A skill scene is passed once Mario stands beyond this (None: a level, which is finished).
        self.passed_at = scenario.get("metadata", {}).get("scene", {}).get("passed")

    def reset(self) -> None:
        self.env.reset(scenario=self.scenario)
        if self.jitter_physics and _u01(self.seed, 0, 1) >= NOISE_CLEAN_SHARE:
            for k, e in enumerate(self.env.enemies):
                if e.get("speed"):
                    e["speed"] = float(e["speed"]) * (0.9 + 0.2 * _u01(self.seed, k, 9000))
        m = self.env.mario
        m["prev"] = (m["x"], m["y"], m["w"], m["h"], bool(m["on_ground"]))
        self._track()

    def step(self, action: int) -> Step:
        m = self.env.mario
        prev = (m["x"], m["y"], m["w"], m["h"], bool(m["on_ground"]))
        _, _, terminated, truncated, info = self.env.step(action)
        self.env.mario["prev"] = prev
        self._track()
        if not (terminated or truncated):
            return Step()
        return Step(over=True, died=bool(info["death"]), finished=bool(self.env._goal_credited))

    def _track(self) -> None:
        """Each enemy's and item's places while it has been in sight, this
        frame's added (out of sight, its track starts again); for a lava
        fireball once seen, the frames since it was last in sight
        (``unseen``: 0 while it is)."""
        env = self.env
        for thing in (*env.enemies, *env.items):
            sighted = in_sight(env, thing)
            seen = thing.get("track", ()) + ((thing["x"], thing["y"]),) if sighted else ()
            thing["track"] = seen[-TRACK_FRAMES:]
            if thing.get("kind") == "lava":
                if sighted:
                    thing["unseen"] = 0
                elif thing.get("unseen") is not None:
                    thing["unseen"] += 1

    @property
    def progress(self) -> float:
        return self.env.mario["x"]

    @property
    def furthest(self) -> float:
        return self.env._max_x_reached

    @property
    def score(self) -> float:
        return self.env.score

    @property
    def settled(self) -> bool:
        return bool(self.env.mario["on_ground"])

    @property
    def passed(self) -> bool:
        """Whether this skill scene has been got through."""
        return self.passed_at is not None and self.progress >= self.passed_at and self.settled

    def snapshot(self):
        return snapshot_env_state(self.env)

    def restore(self, saved) -> None:
        restore_env_state(self.env, saved)

    def close(self) -> None:
        pass  # (the simulator's window library is shared by every one in the process)


_KINDS = {"ground": "ground", "pipe": "pipe", "brick": "block", "question_block": "block", "moving_platform": "moving",
          "cannon": "ground", "spring": "spring", "hidden": "block"}  # (the game's labels call a cannon ground)


def enemy_kind(enemy: dict) -> str:
    """The planner's kind of a simulator enemy (smb_planner.ENEMY_KINDS)."""
    if enemy.get("kind") == "piranha_plant":
        return "plant"
    if enemy.get("kind") == "bullet":
        return "flier"
    if enemy.get("kind") == "hammer":
        return "thrown"
    if enemy.get("kind") == "firebar":
        return "turner"
    if enemy.get("kind") == "lava":
        return "fountain"
    if enemy.get("kind") == "bowser":
        return "jumper"
    if enemy.get("kind") == "flame":
        return "flame"
    if enemy.get("kind") == "lakitu":
        return "flier"
    if enemy.get("kind") == "cheep":
        return "leaper"
    if enemy.get("egg"):
        return "egg"
    if enemy.get("flight") and enemy.get("wings"):
        return "flier"
    if enemy.get("red") and not enemy.get("shell"):
        return "pacer"
    return "hopper" if enemy.get("wings") else "walker"


def plant_velocity(plant: dict) -> float:
    """A plant's vertical speed by its cycle (pixels a frame; up negative)."""
    rise, exposed = plant["rise_frames"], plant["exposed_frames"]
    phase = plant["plant_tick"] % (2 * rise + exposed + plant["hidden_frames"])
    speed = plant["plant_height"] / rise
    return -speed if phase < rise else speed if rise + exposed <= phase < 2 * rise + exposed else 0.0
# A question block not yet hit (the game draws it with its question mark).
QUESTION = "question"


def _unseen(env, x0: float, x1: float) -> Optional[int]:
    """Frames since a lava fireball of the pit ``x0``..``x1`` was last in
    sight (the soonest of its fireballs); None if none has been seen."""
    seen = [e["unseen"] for e in env.enemies
            if e.get("kind") == "lava" and e.get("unseen") is not None and x0 <= e["x"] + e["w"] / 2 <= x1]
    return min(seen) if seen else None


class SimSource:
    """The controller's state from the simulator: what is on the screen,
    in world pixels."""

    def reset(self) -> None:
        pass

    def acted(self, action: int) -> None:
        pass

    def read(self, world: SimWorld) -> State:
        env = world.env
        left, right = env.camera_x, env.camera_x + env.width
        solids = []
        for k, (p, kind) in enumerate(zip(env.platforms, env.platform_kinds)):
            r = p["rect"]
            if r.width == 0 or r.right <= left or r.left >= right or unseen(p):
                continue
            seen = QUESTION if p.get("contents") and not p.get("used") else _KINDS.get(kind, "block")
            solids.append(Solid(max(r.left, left), r.top, min(r.right, right), r.bottom, seen, ("platforms", k),
                                vx=p.get("vx", 0.0), vy=p.get("vy", 0.0),
                                spring=(-1 if p["squash"] is None else p["squash"]) if kind == "spring" else None))
        enemies = []
        for k, e in enumerate(env.enemies):
            if not in_sight(env, e):
                continue  # (a plant down in its pipe among them)
            box = (e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"])
            kind = enemy_kind(e)
            if kind == "turner":  # (going round its hub: its speed along the circle, and the turn)
                turn = 2 * math.pi * e["turn"] / FIREBAR_STEPS
                theta = 2 * math.pi * e["angle"] / FIREBAR_STEPS
                speed = turn * e["radius"]
                enemies.append(Enemy(box, speed * math.cos(theta), speed * math.sin(theta), ("enemies", k),
                                     stompable=False, kind=kind, track=e.get("track") or None, type=kind,
                                     hub=e["hub"], turn=turn))
                continue
            vx = e["speed"] * e["direction"]
            if kind == "plant":
                vy = plant_velocity(e)
            else:
                # (standing, its fall speed is gravity's step the floor stopped)
                vy = 0.0 if e["on_ground"] else e["vy"]
            if kind == "egg":  # (its vx: the walk it will start on landing, toward Mario)
                vx = SPINY_SPEED * (1 if env.mario["x"] + env.mario["w"] / 2 > (box[0] + box[2]) / 2 else -1)
            # (a flame: the top of its box where it goes level)
            level = e["level"] + FLAME_BOX[1] if kind == "flame" else None
            is_thrower = e.get("kind") == "hammer_bro"
            enemies.append(Enemy(box, vx, vy, ("enemies", k),
                                 stompable=bool(e.get("stompable", True)), kind=kind, track=e.get("track") or None,
                                 type="thrower" if is_thrower else kind, level=level, throws=is_thrower))
        items = [Enemy((i["x"], i["y"], i["x"] + i["w"], i["y"] + i["h"]), i["vx"], i["vy"], ("items", k),
                       stompable=False, track=i.get("track") or None, type="item")
                 for k, i in enumerate(env.items) if in_sight(env, i)]
        m = env.mario
        return State(
            body=(m["x"], m["y"], m["x"] + m["w"], m["y"] + m["h"]),
            motion=copy(env.motion),
            grounded=bool(m["on_ground"]),
            solids=solids + [screen_edge(left)],
            enemies=enemies,
            items=items,
            lava=[Solid(max(x0, left), LAVA_TOP, min(x1, right), env.height, "lava", ("lava", k),
                        unseen=_unseen(env, x0, x1))
                  for k, (x0, x1) in enumerate(env.lava) if x1 > left and x0 < right],
        )


NOISE_CLEAN_SHARE = 0.30


def _u01(a: int, b: int, c: int = 0) -> float:
    """Fast deterministic uniform float in [0, 1) from integer keys
    (snapshot/restore-safe, zero mutable RNG state)."""
    x = ((a * 0x9E3779B97F4A7C15) ^ (b * 0xBF58476D1CE4E5B9) ^ (c * 0x94D049BB133111EB)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    return (x >> 11) * (1.0 / (1 << 53))


class NoisySimSource(SimSource):
    """Observation domain randomization over SimSource: fast synthetic
    perception errors matching real-SMB vision measurements (1-frame lag with
    +1 px airborne vertical offset, Mario & enemy box jitter, velocity noise,
    and short correlated enemy dropouts). Stateless wrt world.snapshot/restore
    so outcome sampling and candidate branching remain exact."""

    def __init__(self, clean_share: float = NOISE_CLEAN_SHARE, delay_share: float = 0.70,
                 mario_xy: float = 1.0, mario_vx: int = 2, enemy_xy: float = 2.0,
                 enemy_v: float = 0.18, drop_prob: float = 0.06, drop_burst: int = 3,
                 plant_min_exposed: float = 8.0):
        self.clean_share = clean_share
        self.delay_share = delay_share
        self.mario_xy = mario_xy
        self.mario_vx = mario_vx
        self.enemy_xy = enemy_xy
        self.enemy_v = enemy_v
        self.drop_prob = drop_prob
        self.drop_burst = max(1, drop_burst)
        self.plant_min_exposed = plant_min_exposed

    def read(self, world: SimWorld) -> State:
        state = super().read(world)
        seed = int(getattr(world, "seed", 0))
        if _u01(seed, 0, 1) < self.clean_share:
            return state
        sev = 0.5 + 0.5 * _u01(seed, 0, 2)
        delayed = _u01(seed, 0, 3) < self.delay_share
        step = int(world.env.steps)

        body = state.body
        prev = world.env.mario.get("prev")
        if delayed and prev is not None:
            px, py, pw, ph, p_ground = prev
            y_off = 1.0 if not p_ground else 0.0
            body = (px, py + y_off, px + pw, py + ph + y_off)
        jx = (_u01(seed, step, 10) * 2.0 - 1.0) * self.mario_xy * sev
        body = (body[0] + jx, body[1], body[2] + jx, body[3])

        motion = copy(state.motion)
        motion.x_speed += round((_u01(seed, step, 11) * 2.0 - 1.0) * self.mario_vx * sev)

        burst = step // self.drop_burst
        enemies = []
        for e in state.enemies:
            eid = int(e.ref[1]) if isinstance(e.ref, tuple) and len(e.ref) > 1 else 0
            if (e.kind == "plant" and self.plant_min_exposed > 0
                    and eid < len(world.env.enemies)
                    and world.env.enemies[eid].get("exposed", 99) < self.plant_min_exposed * sev):
                continue
            if self.drop_prob > 0 and _u01(seed, burst, 1000 + eid) < self.drop_prob * sev:
                continue
            box = e.box
            track = e.track
            if delayed and track and len(track) >= 2:
                lx = track[-2][0] - track[-1][0]
                ly = track[-2][1] - track[-1][1]
                box = (box[0] + lx, box[1] + ly, box[2] + lx, box[3] + ly)
                track = track[:-1]
            dx = (_u01(seed, step, 2000 + eid) * 2.0 - 1.0) * self.enemy_xy * sev
            dy = (_u01(seed, step, 3000 + eid) * 2.0 - 1.0) * self.enemy_xy * sev
            dvx = (_u01(seed, step, 4000 + eid) * 2.0 - 1.0) * self.enemy_v * sev
            dvy = (_u01(seed, step, 5000 + eid) * 2.0 - 1.0) * self.enemy_v * sev
            enemies.append(Enemy(
                (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy),
                e.vx + dvx, e.vy + dvy, e.ref,
                stompable=e.stompable, kind=e.kind, track=track, type=e.type,
                hub=e.hub, turn=e.turn, level=e.level, throws=e.throws,
            ))

        return State(
            body=body,
            motion=motion,
            grounded=state.grounded,
            solids=state.solids,
            enemies=enemies,
            items=state.items,
            lava=state.lava,
        )
