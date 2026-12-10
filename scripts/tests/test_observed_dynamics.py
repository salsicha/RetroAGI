"""The dynamics model identified from what is seen
(framework/observed_dynamics.py): things here are plain boxes with tracks;
the model is told nothing of what they are."""

from dataclasses import dataclass
from typing import Optional

import pytest

from retroagi.domains.smb.planner import RULES
from retroagi.framework import registry
from retroagi.framework.observed_dynamics import ObservedDynamics

FLOOR = 208


@dataclass
class Thing:
    box: tuple
    vx: float = 0.0
    vy: float = 0.0
    ref: object = 0
    track: Optional[tuple] = None
    type: object = "a"
    path: object = None


@dataclass
class Solid:
    x0: float
    top: float
    x1: float
    bottom: float
    kind: str = "ground"


GROUND = Solid(0, FLOOR, 1000, 240)


def shown(model, places, solids, width=10, height=6, kind="a", ref=0, given=(0.0, 0.0)) -> Thing:
    """``model`` shown a thing at each of ``places`` (its box's left and
    top, a frame each) in turn, as a state source would give it; the thing
    as last shown."""
    for t in range(len(places)):
        x, y = places[t]
        thing = Thing((x, y, x + width, y + height), *given, ref, tuple(places[max(0, t - 31):t + 1]), kind)
        model.observe([thing], solids)
    return thing


def walk(x, y, speed, frames):
    """Whole-pixel places of a thing moving sideways at ``speed``."""
    return [(float(round(x + speed * t)), float(y)) for t in range(frames)]


def test_a_walker_moves_at_the_speed_its_track_shows_and_turns_at_a_wall():
    model = ObservedDynamics()
    wall = Solid(60, 160, 92, 240)
    # (its box ends 4 above the floor it walks on; the source's own estimate is wrong)
    thing = shown(model, walk(140, FLOOR - 10, -0.5, 24), [GROUND, wall], given=(0.3, 0.0))
    model.paths([thing], [GROUND, wall], 120)
    x_now = thing.box[0]
    assert thing.path[16][0] == pytest.approx(x_now - 8, abs=1) and thing.path[16][1] == FLOOR - 10
    assert min(p[0] for p in thing.path) >= wall.x1 - 1  # it never enters the wall
    assert thing.path[120][0] > thing.path[100][0]  # and walks back from it


def test_a_short_track_leaves_the_sources_estimate_standing():
    model = ObservedDynamics(measured=8)
    thing = shown(model, walk(140, FLOOR - 10, 0.0, 3), [GROUND], given=(-0.5, 0.0))
    model.paths([thing], [GROUND], 16)
    assert thing.path[16][0] == pytest.approx(140 - 8)


def test_a_type_seen_to_fall_falls_off_an_end_as_it_was_seen_to():
    model = ObservedDynamics(gravity=0.5)
    ledge = Solid(100, 100, 200, 116)
    # One thing of the type seen falling in the open at 0.2 a frame, a frame.
    shown(model, [(300.0, float(round(20 + 0.1 * t * t))) for t in range(20)], [GROUND], ref=1)
    assert model.seen["a"].gravity == pytest.approx(0.2, abs=0.03)
    # Another of the type walks off the ledge's end: it falls like the first.
    walker = shown(model, walk(120, 90, -0.5, 24), [GROUND, ledge], ref=2)
    model.paths([walker], [GROUND, ledge], 110)
    off = next(k for k, p in enumerate(walker.path) if p[1] > 90)
    assert walker.path[off + 10][1] - 90 == pytest.approx(0.1 * 11 * 11, abs=3)
    # A type not yet seen falling is taken to fall as the types seen do.
    other = Thing(walker.box, -0.5, 0.0, 3, walker.track, "b")
    model.observe([other], [GROUND, ledge])
    model.paths([other], [GROUND, ledge], 110)
    assert other.path[off + 10][1] == walker.path[off + 10][1]
    # With nothing seen to fall yet, by the prior (0.5): faster.
    fresh = ObservedDynamics(gravity=0.5)
    fresh.observe([other], [GROUND, ledge])
    fresh.paths([other], [GROUND, ledge], 110)
    assert other.path[off + 10][1] > walker.path[off + 10][1] + 8
    # Both land on the ground under the ledge (their feet 4 below their boxes, as on it) and walk on.
    assert walker.path[110][3] == pytest.approx(FLOOR - 4, abs=1) and other.path[110][3] == walker.path[110][3]
    assert walker.path[110][0] < walker.path[100][0]


def test_a_bounce_is_learned_from_seeing_one():
    model = ObservedDynamics()
    # Hops as a Paratroopa's: up at 3 a frame from the floor, 0.1 a frame heavier each frame.
    places, x, y, speed = [], 400.0, FLOOR - 15.0, -3.0
    for _ in range(150):
        places.append((float(round(x)), float(round(y))))
        x -= 0.5
        speed += 0.1
        y += speed
        if y >= FLOOR - 15:
            y, speed = FLOOR - 15.0, -3.0
    hopper = shown(model, places, [GROUND], width=12, height=12)
    seen = model.seen["a"]
    assert seen.gravity == pytest.approx(0.1, abs=0.02) and seen.bounce == pytest.approx(3.0, abs=0.4)
    assert seen.feet == pytest.approx(3, abs=1.5) and not seen.through
    # Its next landing is followed by a rise, not a rest.
    model.paths([hopper], [GROUND], 90)
    lowest = max(range(91), key=lambda k: hopper.path[k][1])
    assert lowest < 80 and hopper.path[lowest + 8][1] < hopper.path[lowest][1] - 12


def test_a_thing_coming_out_of_a_solid_stops_where_its_type_was_seen_to():
    model = ObservedDynamics()
    pipe = Solid(300, 144, 332, 240)
    # A plant: up out of the pipe at half a pixel a frame until its box ends 4 above the pipe, then still.
    rise = [(311.0, float(round(142 - 0.5 * t))) for t in range(17)] + [(311.0, 134.0)] * 12
    shown(model, rise, [GROUND, pipe], ref=1)
    seen = model.seen["a"]
    assert seen.through and seen.out == 4 and seen.pace == pytest.approx(0.5, abs=0.05)
    # The next one of its type, only just seen in its pipe: predicted up and out to there.
    second = Thing((411.0, 142.0, 421.0, 148.0), 0.0, 0.0, 2, ((411.0, 142.0),), "a")
    other_pipe = Solid(400, 144, 432, 240)
    model.observe([second], [GROUND, other_pipe])
    model.paths([second], [GROUND, other_pipe], 48)
    assert second.path[8][1] == pytest.approx(138, abs=1) and second.path[48][3] == 140


def test_a_thing_in_the_air_that_does_not_fall_flies_through_everything():
    model = ObservedDynamics()
    pipe = Solid(300, 144, 332, 240)
    bullet = shown(model, walk(400, 170, -1.5, 16), [GROUND, pipe], width=14, height=10)
    model.paths([bullet], [GROUND, pipe], 96)
    assert bullet.path[96][0] == pytest.approx(bullet.box[0] - 144, abs=2) and bullet.path[96][1] == 170


def test_super_mario_bros_takes_either_dynamics_model_by_name():
    rules = registry.load("smb")
    assert rules.controller().dynamics is RULES and rules.chosen == {
        "controller": "search", "dynamics": "rules", "menu": "usual", "sim": "clean", "motion": "rules", "world": "hand",
    }
    observed = registry.load("smb", ("dynamics=observed",))
    assert isinstance(observed.controller().dynamics, ObservedDynamics)
    assert observed.controller().dynamics is not observed.controller().dynamics  # (a new one each play)
    assert registry.used(observed) == ("controller=search", "dynamics=observed", "menu=usual", "motion=rules", "sim=clean", "world=hand")
    learned = registry.load("smb", ("dynamics=learned",))
    assert isinstance(learned.controller().dynamics, ObservedDynamics)
    assert learned.controller().dynamics.uncertainty_pad is True
    with pytest.raises(ValueError):
        registry.load("smb", ("dynamics=guessed",))
    # A controller made from another's knows what that one's model has learned, and learns apart from it.
    first = observed.controller()
    first.dynamics.seen["a"] = "learned"
    second = first.another()
    assert second.dynamics.seen == {"a": "learned"} and second.dynamics.seen is not first.dynamics.seen
    assert rules.controller().another().dynamics is RULES


def test_the_simulator_gives_each_thing_its_track_and_puts_it_back_with_a_saved_state():
    from retroagi.domains.smb.domain import DOMAIN
    from retroagi.framework.agent import Agent

    enemy = None
    for seed in range(100003, 100013):  # (a level played until an enemy has been in sight a while)
        world = DOMAIN.practice(seed)
        world.reset()
        source = DOMAIN.truth_source()
        agent = Agent(source, DOMAIN.behaviour, DOMAIN.controller, DOMAIN.idle)
        agent.reset(0, "speed_run")
        for _ in range(1500):
            state = source.read(world)
            enemy = next((e for e in state.enemies if len(e.track or ()) >= 8), None)
            if enemy is not None or world.step(agent.step(state)).over:
                break
        if enemy is not None:
            break
    assert enemy is not None and enemy.track[-1] == (enemy.box[0], enemy.box[1]) and enemy.type is not None
    saved = world.snapshot()
    world.step(0)
    longer = next(e for e in source.read(world).enemies if e.ref == enemy.ref).track
    assert longer[-2] == enemy.track[-1] and len(longer) == min(len(enemy.track) + 1, 32)
    world.restore(saved)
    assert next(e for e in source.read(world).enemies if e.ref == enemy.ref).track == enemy.track


def test_a_vision_track_gives_its_places_through_a_turn():
    from retroagi.domains.smb.perception.tracks import Track

    track = Track((10, 20, 26, 36), "walker", moves=[(-1, 0), (-1, 0), (1, 0), (1, 2)])
    assert track.places(100.0, 50.0) == ((100.0, 48.0), (99.0, 48.0), (98.0, 48.0), (99.0, 48.0), (100.0, 50.0))


def test_ballistic_projectile_passes_through_solids_under_gravity():
    """A projectile thrown through a brick floor keeps falling under its
    identified gravity without stopping on solids."""
    model = ObservedDynamics()
    brick = Solid(100, 140, 300, 156)
    places, x, y, vy = [], 180.0, 120.0, -1.0
    for _ in range(52):
        places.append((x, y))
        x += 1.0
        vy += 0.08
        y += vy
    proj = shown(model, places, [GROUND, brick], width=8, height=8, kind="proj")
    assert model.seen["proj"].through is True
    assert model.seen["proj"].gravity == pytest.approx(0.08, abs=0.02)
    model.paths([proj], [GROUND, brick], 20)
    # Continues accelerating downward through everything.
    assert proj.path[20][1] > proj.box[1] + 20 * (vy - 0.5)


def test_ledge_patroller_learns_to_turn_back_at_ledge_ends():
    """A walker that reverses at both ends of a raised ledge without walls
    learns turns_at_edge and stays on the ledge instead of walking off."""
    model = ObservedDynamics()
    ledge = Solid(100, 140, 180, 156)
    places = (walk(120, 130, 1.0, 55) + walk(174, 130, -1.0, 68)
              + walk(106, 130, 1.0, 68) + walk(174, 130, -1.0, 40))
    pacer = shown(model, places, [GROUND, ledge], width=12, height=10, kind="pacer")
    assert model.seen["pacer"].turns_at_edge is True
    model.paths([pacer], [GROUND, ledge], 80)
    assert all(p[1] == pytest.approx(130.0, abs=1.0) for p in pacer.path)
    assert min(p[0] for p in pacer.path) >= ledge.x0 - 8


def test_circular_orbit_is_identified_from_track_alone():
    """A rotating hazard moving in a circle is predicted along its orbit from
    its recent track with no domain-specific hub or turn inputs."""
    import math

    model = ObservedDynamics()
    cx, cy, r, omega = 200.0, 140.0, 32.0, 0.08
    places = [(cx + r * math.cos(omega * t), cy + r * math.sin(omega * t)) for t in range(20)]
    orb = shown(model, places, [GROUND], width=8, height=8, kind="orb")
    model.paths([orb], [GROUND], 24)
    theta_end = omega * (19 + 24)
    assert orb.path[24][0] == pytest.approx(cx + r * math.cos(theta_end), abs=1.5)
    assert orb.path[24][1] == pytest.approx(cy + r * math.sin(theta_end), abs=1.5)


def test_priors_save_reload_and_passive_uncertainty_pad(tmp_path):
    """Learned priors round-trip through JSON, and passive prediction errors
    drive a positive uncertainty safety pad."""
    model = ObservedDynamics(uncertainty_pad=True)
    # Jittery unpredictable motion drives a positive passive error pad.
    places = [(100.0 + 3.0 * t + (6.0 if t % 5 == 0 else -4.0), 180.0) for t in range(40)]
    erratic = shown(model, places, [GROUND], width=10, height=10, kind="erratic")
    assert model.seen["erratic"].err_samples > 0
    assert model.uncertainty(erratic) > 0.0
    out = tmp_path / "priors.json"
    model.save_priors(out)
    reloaded = ObservedDynamics.from_priors(out, uncertainty_pad=True)
    assert reloaded.seen["erratic"].err_samples == model.seen["erratic"].err_samples
    assert reloaded.uncertainty(erratic) == pytest.approx(model.uncertainty(erratic))
