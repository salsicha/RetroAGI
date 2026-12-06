"""The choose-and-control controller (docs/choose-and-control-plan.md phase
1): rollouts with the NES motion model checked against the scene, the jump
planner's goals and its "infeasible" answer, and the controller's runs."""

from copy import copy

from retroagi.domains.smb.controller import (
    Choice,
    Controller,
    State,
    meets_soon,
    pit_ahead,
    stopping_distance,
)
from retroagi.domains.smb.perception.scene_labels import (
    BlockView,
    MarioView,
    SceneObservation,
    Surface,
)
from retroagi.domains.smb.perception.state import _collision_box, solids_of
from retroagi.domains.smb.physics import NESPlayerMotion
from retroagi.domains.smb.planner import (
    INSET,
    Enemy,
    Goal,
    Solid,
    blocked,
    enemy_paths,
    floor_behind,
    plan_flight,
    plan_jump,
    rollout,
    screen_edge,
)

FLOOR = Solid(0, 208, 4000, 240, "ground", ("surfaces", 0))
STANDING = (100.0, 192.0, 112.0, 208.0)  # Mario's body on the floor


def pipe(x0, top, slot=0):
    return Solid(x0, top, x0 + 32, 240, "pipe", ("pipes", slot))


def test_a_rollout_lands_hits_walls_and_bumps_blocks():
    motion = NESPlayerMotion()
    assert rollout(motion, STANDING, 0, 16, 1, [FLOOR], []).end == "landed"
    # A pipe in the way of a low hop: its side stops Mario, who lands back
    # on the floor before it; a high jump pressed against it rises over it.
    hop = rollout(motion, STANDING, 0, 1, 1, [FLOOR, pipe(116, 176)], [])
    assert hop.end == "landed" and hop.solid is FLOOR and hop.body[2] <= 116
    tall = rollout(motion, (104.0, 192.0, 116.0, 208.0), 0, 20, 1, [FLOOR, pipe(116, 176)], [])
    assert tall.end == "landed" and tall.solid.kind == "pipe"
    # A block just above Mario's head: jumping into it bumps it, and he
    # falls back to the floor.
    block = Solid(98, 160, 114, 176, "block", ("blocks", 0))
    bump = rollout(motion, STANDING, 0, 16, 0, [FLOOR, block], [])
    assert bump.end == "landed" and bump.bumped is block and bump.solid is FLOOR
    # Running on a floor that ends: Mario falls.
    short = Solid(0, 208, 130, 240, "ground", ("surfaces", 0))
    assert rollout(motion, STANDING, 64, 0, 1, [short], []).end == "fell"


def test_the_planner_lands_on_a_pipe_inside_its_ends():
    solids = [FLOOR, pipe(150, 176)]
    plan = plan_jump(Goal("land", ("pipes", 0), 150, 182, top=176), NESPlayerMotion(), STANDING, solids, [], 1)
    assert plan is not None and plan.outcome.end == "landed"
    middle = (plan.outcome.body[0] + plan.outcome.body[2]) / 2
    assert 150 + INSET <= middle <= 182 - INSET
    assert plan.outcome.body[3] == 176
    assert len(plan.buttons) == plan.outcome.frame + 1
    # The same pipe in another slot (relabelled after a scroll) is the same goal.
    renumbered = [FLOOR, pipe(150, 176, slot=3)]
    assert plan_jump(Goal("land", ("pipes", 0), 150, 182, top=176), NESPlayerMotion(), STANDING, renumbered, [], 1)


def test_too_far_is_infeasible():
    solids = [FLOOR, pipe(900, 144)]
    assert plan_jump(Goal("land", ("pipes", 0), 900, 932, top=144), NESPlayerMotion(), STANDING, solids, [], 1) is None


def test_stomping_and_passing_a_walker():
    walker = Enemy((170.0, 194.0, 186.0, 208.0), -0.5, 0.0, ("slots", 0))
    stomp = plan_jump(Goal("stomp", ("slots", 0)), NESPlayerMotion(), STANDING, [FLOOR], [walker], 1)
    # The stomp bounces Mario, who then lands.
    assert stomp is not None and stomp.outcome.stomped is walker and stomp.outcome.end == "landed"
    passing = plan_jump(Goal("pass", ("slots", 0)), NESPlayerMotion(), STANDING, [FLOOR], [walker], 1)
    assert passing is not None and passing.outcome.end == "landed"
    # Beyond where the walker is when Mario lands.
    assert passing.outcome.body[0] >= walker.at(passing.outcome.frame + 1)[2]


def test_a_run_stops_at_its_x():
    motion = NESPlayerMotion()
    controller = Controller()
    state = State(STANDING, motion, True, [FLOOR], [])
    controller.start(Choice("run", x=180), state)
    x, frames = STANDING[0], 0
    body = STANDING
    while controller.event is None and frames < 300:
        button = controller.press(State(body, motion, True, [FLOOR], []))
        dx, _, _ = motion.advance(direction={1: 1, 3: -1}.get(button, 0), jump=False, grounded=True, y=192, run=True)
        x += dx
        body = (x, 192.0, x + 12, 208.0)
        frames += 1
    while motion.x_speed:
        dx, _, _ = motion.advance(direction=0, jump=False, grounded=True, y=192, run=False)
        x += dx
    assert controller.event == "arrived"
    assert abs(x + 6 - 180) <= 6
    assert stopping_distance(NESPlayerMotion(), 1) == 0


def test_a_walker_turns_back_at_a_wall():
    from retroagi.domains.smb.planner import enemy_paths

    # Walking right at half a pixel a frame into a pipe 20 pixels away: it
    # comes back, as the game turns walkers.
    walker = Enemy((200.0, 194.0, 216.0, 208.0), 0.5, 0.0, ("slots", 0))
    enemy_paths([walker], [FLOOR, pipe(236, 176)], 120)
    xs = [b[0] for b in walker.path]
    assert max(xs) <= 236 - 16 + 0.5 and xs[-1] < xs[60]


def test_the_compiled_motion_matches_the_motion_model():
    import random

    from retroagi.domains.smb.planner import _MOTION_FIELDS, _advance, _motion_array

    rng = random.Random(0)
    for trial in range(300):
        motion = NESPlayerMotion(x_speed=rng.randint(-40, 40), moving=rng.choice((-1, 1)), facing=rng.choice((-1, 1)))
        array = _motion_array(motion)
        grounded, y = rng.random() < 0.7, 192.0
        for _ in range(60):
            direction, jump, run = rng.choice((-1, 0, 1)), rng.random() < 0.4, rng.random() < 0.8
            expected = motion.advance(direction=direction, jump=jump, grounded=grounded, y=y, run=run)
            got = _advance(array, direction, jump, grounded, y, run)
            assert tuple(int(v) for v in got) == tuple(int(v) for v in expected)
            assert [int(getattr(motion, f)) for f in _MOTION_FIELDS] == list(array)
            y += expected[1]
            grounded = rng.random() < 0.5


def test_a_flight_is_corrected_when_an_enemy_wakes_where_it_lands():
    walker = Enemy((170.0, 194.0, 186.0, 208.0), -0.5, 0.0, ("slots", 0))
    goal = Goal("pass", ("slots", 0), side=1)
    plan = plan_jump(goal, NESPlayerMotion(), STANDING, [FLOOR], [walker], 1)
    # Played to the middle of the flight.
    motion, (x0, y0, x1, y1), airborne = NESPlayerMotion(), STANDING, False
    for button in plan.buttons[: plan.pre_run + 12]:
        dx, dy, jumped = motion.advance(direction=1, jump=button in (2, 4, 5), grounded=not airborne, y=y0, run=True)
        airborne = airborne or jumped
        x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + (dy if airborne else 0), y1 + (dy if airborne else 0)
    body, frame = (x0, y0, x1, y1), plan.pre_run + 12
    walker_now = Enemy(walker.at(frame), -0.5, 0.0, ("slots", 0))
    rest = plan.buttons[frame:]
    hold_left = next((k for k, b in enumerate(rest) if b not in (2, 4, 5)), len(rest))
    # Nothing new: the jump goes on as planned.
    aim = (plan.outcome.body[0] + plan.outcome.body[2]) / 2
    same = plan_flight(goal, copy(motion), body, [FLOOR], [walker_now], 1, hold_left, aim)
    assert same.buttons == rest[: len(same.buttons)]
    # Something that cannot be stomped woken where Mario comes down: the
    # correction lands clear of it.
    landing = (plan.outcome.body[0] + plan.outcome.body[2]) / 2
    woken = Enemy((landing - 8, 194.0, landing + 8, 208.0), 0.0, 0.0, ("slots", 1), stompable=False)
    as_planned = rollout(copy(motion), body, 0, hold_left, 1, [FLOOR], [walker_now, woken], airborne=True)
    assert as_planned.end == "hit"
    corrected = plan_flight(goal, copy(motion), body, [FLOOR], [walker_now, woken], 1, hold_left, aim)
    assert corrected is not None and corrected.outcome.end == "landed"
    assert corrected.buttons != rest[: len(corrected.buttons)]


def test_a_floor_gap_an_enemy_stands_in_is_floor():
    left, right = Solid(500, 208, 697, 240, "ground", ("surfaces", 0)), Solid(713, 208, 900, 240, "ground", ("surfaces", 1))
    goomba = Enemy((700.0, 198.0, 710.0, 204.0), -0.5, 0.0, ("slots", 0))
    floor = [s for s in floor_behind([left, right], [goomba]) if s.kind == "ground"]
    assert [(s.x0, s.x1, s.ref) for s in floor] == [(500, 900, ("surfaces", 0))]
    # As vision boxes it: drawn, its last row one below the floor's top.
    seen = Enemy((697.0, 193.0, 713.0, 209.0), -0.5, 0.0, ("enemies", 4))
    assert len(floor_behind([left, right], [seen])) == 1
    # Two side by side hide a gap two of them wide.
    wide = Solid(737, 208, 900, 240, "ground", ("surfaces", 1))
    pair = [goomba, Enemy((723.0, 198.0, 733.0, 204.0), -0.5, 0.0, ("slots", 1))]
    assert len(floor_behind([left, wide], pair)) == 1
    assert len(floor_behind([left, wide], [goomba])) == 2
    # A real pit, or an enemy elsewhere, keeps the gap.
    assert len(floor_behind([left, right], [])) == 2
    falling = Enemy((700.0, 220.0, 710.0, 226.0), -0.5, 1.0, ("slots", 0))
    assert len(floor_behind([left, right], [falling])) == 2


def test_a_bounce_can_stomp_the_next_walker_too():
    # Two Goombas close together: the first stomp's bounce comes down on the
    # second, a second stomp, and Mario lands beyond them.
    first = Enemy((170.0, 194.0, 186.0, 208.0), -0.5, 0.0, ("slots", 0))
    second = Enemy((194.0, 194.0, 210.0, 208.0), -0.5, 0.0, ("slots", 1))
    plan = plan_jump(Goal("stomp", ("slots", 0)), NESPlayerMotion(), STANDING, [FLOOR], [first, second], 1)
    assert plan is not None and plan.outcome.end == "landed" and plan.outcome.stomped is first
    assert plan.outcome.body[0] > second.at(plan.outcome.frame)[2]


def test_a_stomp_s_bounce_is_foreseen_as_block_smb_moves_it():
    # Block SMB's bounce (NESPlayerMotion.bounce, the game's) sets Mario's
    # upward speed and keeps the fraction of speed he carried; the planner
    # dropped that fraction and foresaw him bouncing a pixel a frame higher
    # (a Paratroopa beside the one stomped was foreseen passed under).
    goomba = Enemy((96.0, 192.0, 112.0, 208.0), 0.0, 0.0, ("slots", 0))
    for force in (0, 60, 120, 200):
        motion = NESPlayerMotion(y_speed=1, y_force=force, force=0x28, origin_y=150)
        moved, y, heights = copy(motion), 150, []
        for _ in range(30):
            _, dy, _ = moved.advance(direction=0, jump=False, grounded=False, y=y)
            y += dy
            if y + 12 > goomba.box[1] and moved.y_speed > 0:
                moved.bounce()
            heights.append(y)
        foreseen = [rollout(motion, (100.0, 150.0, 110.0, 162.0), 0, 0, 0, [FLOOR], [goomba], airborne=True,
                            horizon=h) for h in range(1, 31)]
        assert all(o.stomped is goomba for o in foreseen[-10:])
        assert [o.body[1] for o in foreseen] == heights


def test_a_run_ends_when_an_enemy_will_meet_mario_soon():
    running = NESPlayerMotion(x_speed=32, moving=1)  # two pixels a frame
    near = Enemy((172.0, 194.0, 188.0, 208.0), -0.5, 0.0, ("slots", 0))
    far = Enemy((400.0, 194.0, 416.0, 208.0), -0.5, 0.0, ("slots", 1))
    behind = Enemy((40.0, 194.0, 56.0, 208.0), -0.5, 0.0, ("slots", 2))
    above = Enemy((172.0, 130.0, 188.0, 144.0), -0.5, 0.0, ("slots", 3))
    state = State(STANDING, running, True, [FLOOR], [near])
    assert meets_soon(state, near)
    assert not any(meets_soon(state, e) for e in (far, behind, above))
    controller = Controller()
    controller.start(Choice("run", x=600, keep_speed=True), state)
    assert controller.press(state) == 1 and controller.event == "threat"  # still running on
    ledge = Solid(120, 144, 240, 160, "block", ("blocks", 0))  # (what the one above walks on)
    clear = State(STANDING, running, True, [FLOOR, ledge], [far, behind, above])
    controller.start(Choice("run", x=600, keep_speed=True), clear)
    controller.press(clear)
    assert controller.event is None


def test_a_walker_falls_off_a_ledge_and_walks_off_the_screen():
    # A Goomba on a brick row (its box 4 above its feet) walking left off
    # its end falls to the floor and walks on, past the screen's edge.
    row = Solid(100, 80, 148, 96, "block", ("blocks", 0))
    goomba = Enemy((104.0, 70.0, 114.0, 76.0), -0.5, 0.0, ("slots", 0))
    enemy_paths([goomba], [FLOOR, row, screen_edge(40.0)], 240)
    assert goomba.at(4)[3] == 76.0  # still on the row
    assert goomba.at(120)[3] == 204.0  # on the floor
    assert goomba.at(240)[0] < 40.0  # walked on past the edge
    # One already in the air (a Paratroopa stomped out of the air) falls as
    # the game's do, 0.2 faster each frame up to 3.4 (sim/env.py
    # ENEMY_GRAVITY), and lands on the floor.
    falling = Enemy((200.0, 100.0, 210.0, 106.0), -0.5, 0.0, ("slots", 1))
    enemy_paths([falling], [FLOOR], 60)
    assert abs(falling.at(20)[1] - (100.0 + 0.2 * 17 * 18 / 2 + 3 * 3.4)) < 1e-9
    assert falling.at(60)[3] == FLOOR.top and falling.at(60)[0] == 170.0


def test_the_planner_bumps_a_block_and_collects_an_item():
    # A question block four tiles over the floor ahead: a jump hits it from
    # below.
    block = Solid(128, 144, 144, 160, "question", ("blocks", 0))
    plan = plan_jump(Goal("bump", block.ref, 128, 144, top=160), NESPlayerMotion(), STANDING, [FLOOR, block], [], 1)
    assert plan is not None and plan.outcome.end == "landed" and plan.outcome.bumped is block
    # Not when every landing after the bump is among enemies (1-1: a bump
    # landed Mario by two Goombas woken in the run-up).
    row = Enemy((120.0, 198.0, 240.0, 204.0), 0.0, 0.0, ("slots", 0), stompable=False)
    assert plan_jump(Goal("bump", block.ref, 128, 144, top=160), NESPlayerMotion(), STANDING, [FLOOR, block],
                     [row], 1) is None
    # A mushroom on the floor moving away at a pixel a frame: a jump that
    # lands touching it on the way collects it.
    mushroom = Enemy((150.0, 192.0, 166.0, 208.0), 1.0, 0.0, ("items", 0), stompable=False)
    plan = plan_jump(Goal("collect", mushroom.ref), NESPlayerMotion(), STANDING, [FLOOR], [], 1, items=[mushroom])
    assert plan is not None and plan.outcome.collected is mushroom


def test_a_landing_mario_would_slide_off_into_a_pit_is_no_landing():
    # Running fast at a pit: no plan lands on the last pixels before it (he
    # would slide off before anything could be chosen); the far side is fine.
    near = Solid(0, 208, 160, 240, "ground", ("surfaces", 0))
    far = Solid(208, 208, 600, 240, "ground", ("surfaces", 1))
    fast = NESPlayerMotion(x_speed=40, moving=1)
    o = rollout(fast, (140.0, 192.0, 150.0, 208.0), 0, 1, 1, [near, far], [])
    assert o.end == "fell"
    plan = plan_jump(Goal("land", far.ref, far.x0, far.x1, top=208), fast, (100.0, 192.0, 110.0, 208.0), [near, far], [], 1)
    assert plan is not None and plan.outcome.solid is far
    # Nor one he would slide on to its last pixels, where no jump can start
    # (1-1's last staircase top): 8 pixels from the end is a landing, 4 not.
    slow = NESPlayerMotion(x_speed=8, moving=1)
    assert rollout(copy(slow), (124.0, 192.0, 134.0, 208.0), 0, 1, 1, [near, far], []).end == "landed"
    assert rollout(copy(slow), (128.0, 192.0, 138.0, 208.0), 0, 1, 1, [near, far], []).end == "fell"


def test_a_seen_walker_collides_with_the_games_box_not_the_drawn_one():
    # A Goomba drawn 16 by 16 at screen x 183 (1-1, game memory: 184-194, 198-204).
    assert _collision_box((183, 193, 199, 209)) == (184, 198, 194, 204)
    # A Koopa drawn 16 by 24 at 195 (game memory: 195-207, 193-205).
    assert _collision_box((195, 185, 211, 209)) == (195, 193, 207, 205)
    # Two Koopas side by side drawn as one 29 wide: the box spans both.
    assert _collision_box((57, 185, 86, 209)) == (57, 193, 82, 205)


def test_a_jump_from_the_last_pixels_of_a_pipe_is_a_drop():
    # Running at a pipe's end 4 pixels onto it (1-1's second pipe, where
    # vision misplaced the end by 2), no jump is planned: Mario would run off
    # before it took; 8 pixels on, he jumps. Standing still, or at the back
    # of what he stands on, a little footing is enough.
    top = pipe(0, 160)
    running = NESPlayerMotion(x_speed=24, moving=1)
    edge = rollout(copy(running), (28.0, 144.0, 38.0, 160.0), 0, 10, 1, [top, FLOOR], [])
    assert edge.end == "fell" and edge.frame == 0
    footing = rollout(copy(running), (24.0, 144.0, 34.0, 160.0), 0, 10, 1, [top, FLOOR], [])
    assert footing.end == "landed" and footing.solid is FLOOR
    still = rollout(NESPlayerMotion(), (30.0, 144.0, 40.0, 160.0), 0, 10, 1, [top, FLOOR], [])
    assert still.end == "landed" and still.frame > 0
    back = rollout(copy(running), (-6.0, 144.0, 4.0, 160.0), 0, 10, 1, [top, FLOOR], [])
    assert back.end == "landed" and back.frame > 0


def test_a_sliver_of_pipe_does_not_hide_the_step_under_it():
    # 1-1's staircase at 2368: vision made up a 2-pixel pipe at the end of
    # the step Mario stood on; the step stays, a pipe's own top does not.
    scene = SceneObservation(
        mario=MarioView((86, 177, 98, 192), True, "ground", True),
        pipes=((81, 193, 83, 208), (130, 160, 162, 208)),
        surfaces=(Surface(81, 97, 192, False), Surface(130, 162, 160, False)),
    )
    tops = [(s.kind, s.x0, s.x1) for s in solids_of(scene, 0.0)]
    assert ("ground", 81, 97) in tops and ("ground", 130, 162) not in tops
    # A row of blocks' top is theirs, not a floor down to the screen's bottom.
    row = SceneObservation(
        mario=MarioView((86, 177, 98, 192), True, "ground", True),
        blocks=tuple(BlockView((x, 144, x + 16, 160), "brick") for x in range(320, 400, 16)),
        surfaces=(Surface(320, 400, 144, False),),
    )
    assert all(s.kind != "ground" for s in solids_of(row, 0.0))


def test_hoppers_plants_and_fliers_have_their_own_paths():
    # A Paratroopa standing on the floor hops about 44 pixels and lands again.
    hopper = Enemy((200.0, 193.0, 212.0, 205.0), -0.5, 0.0, ("slots", 0), kind="hopper")
    enemy_paths([hopper], [FLOOR], 120)
    tops = [b[1] for b in hopper.path]
    assert 40 <= 193 - min(tops) <= 48 and max(tops) == 193.0 and tops[60] < 193
    # A plant halfway out rises to 4 pixels above its pipe's top and stays;
    # one going down sinks into the pipe.
    top = pipe(160, 160)
    plant = Enemy((171.0, 160.0, 181.0, 166.0), 0.0, 0.0, ("slots", 1), stompable=False, kind="plant")
    enemy_paths([plant], [top, FLOOR], 60)
    assert plant.path[-1][3] == 160 - 4 and plant.path[-1][0] == 171.0
    sinking = Enemy((171.0, 150.0, 181.0, 156.0), 0.0, 0.5, ("slots", 2), stompable=False, kind="plant")
    enemy_paths([sinking], [top, FLOOR], 60)
    assert sinking.path[-1][1] > 160
    # A Bullet Bill flies straight through a pipe.
    bullet = Enemy((300.0, 182.0, 310.0, 188.0), -1.5, 0.0, ("slots", 3), kind="flier")
    enemy_paths([bullet], [top, FLOOR], 100)
    assert tuple(bullet.path[100]) == (150.0, 182.0, 160.0, 188.0)


def test_a_hoppers_speed_is_its_recent_moves_plus_gravity():
    from retroagi.domains.smb.perception.state import hopper_speed
    from retroagi.domains.smb.planner import HOP_GRAVITY

    # Falling ever faster: the last four moves 1, 2, 2, 3 (mean 2) are its
    # speed two and a half frames ago.
    assert hopper_speed([0, 0, 1, 2, 2, 3]) == 2 + HOP_GRAVITY * 2.5


def test_a_run_up_whose_goal_fails_jumps_to_any_safe_landing():
    # Running at a Koopa to pass it, the goal turns out unmeetable in the
    # run-up (a second Koopa just behind it, as vision split one into two):
    # the jump still goes, to a safe landing (a stomp), not into them.
    koopa = Enemy((180.0, 193.0, 192.0, 205.0), -0.5, 0.0, ("slots", 0))
    start = State(body=(100.0, 196.0, 110.0, 208.0), motion=NESPlayerMotion(x_speed=24, moving=1), grounded=True,
                  solids=[FLOOR], enemies=[koopa])
    controller = Controller()
    controller.start(Choice("jump", Goal("pass", ("slots", 0), side=1)), start)
    assert controller.plan is not None and controller.plan.pre_run > 0
    # Two Koopas now: passing beyond both is out of reach.
    wall = [Enemy((180.0 + 14 * k, 193.0, 192.0 + 14 * k, 205.0), -0.5, 0.0, ("slots", k)) for k in range(6)]
    later = State(body=start.body, motion=start.motion, grounded=True, solids=[FLOOR], enemies=wall)
    for _ in range(4):
        controller.press(later)
    assert controller.event is None and controller.plan is not None


def test_mario_pressed_against_a_pipe_can_still_move_away_and_jump():
    # Overlapping a tall pipe's side by 2 pixels (5-1: the game tests walls
    # inside his box): moving away and jumping are not blocked, deeper is.
    tall = pipe(70, 112)
    assert not blocked(102.0, 100.0, 10.0, 196.0, 208.0, [tall, FLOOR])
    assert blocked(98.0, 100.0, 10.0, 196.0, 208.0, [tall, FLOOR])
    step = Solid(118, 176, 134, 240, "ground", ("surfaces", 1))
    body = (100.0, 196.0, 110.0, 208.0)
    plan = plan_jump(Goal("land", step.ref, 118, 134, top=176), NESPlayerMotion(), body, [tall, step, FLOOR], [], 1)
    assert plan is not None and plan.outcome.solid is step


def test_a_step_up_ahead_is_a_wall_not_an_end():
    # On a staircase's 16-pixel step, running at the next one up: the jump
    # is no drop and a landing that slides into it is no slide-off.
    low = Solid(100, 176, 116, 240, "ground", ("surfaces", 1))
    high = Solid(116, 160, 132, 240, "ground", ("surfaces", 2))
    running = NESPlayerMotion(x_speed=24, moving=1)
    hop = rollout(copy(running), (104.0, 164.0, 114.0, 176.0), 0, 10, 1, [low, high, FLOOR], [])
    assert hop.end == "landed"
    slow = NESPlayerMotion(x_speed=16, moving=1)
    onto = rollout(copy(slow), (98.0, 150.0, 108.0, 162.0), 0, 0, 1, [low, high, FLOOR], [], airborne=True)
    assert onto.end == "landed" and onto.solid is low


def test_a_wait_brakes_to_a_stop():
    # Moving right at 2 pixels a frame: a wait presses left (the game's skid)
    # until he is slow, then nothing.
    moving = State(body=STANDING, motion=NESPlayerMotion(x_speed=32, moving=1), grounded=True, solids=[FLOOR],
                   enemies=[])
    controller = Controller()
    controller.start(Choice("wait", frames=24), moving)
    assert controller.press(moving) == 3
    slow = State(body=STANDING, motion=NESPlayerMotion(x_speed=8, moving=1), grounded=True, solids=[FLOOR],
                 enemies=[])
    assert controller.press(slow) == 0
    # Slow on a ledge's last pixels, a pit beyond: let go, he would slide
    # over; the button is held on and the game turns him round.
    ledge = Solid(0, 208, 112, 240, "ground", ("surfaces", 0))
    at_edge = State(body=(100.0, 196.0, 110.0, 208.0), motion=NESPlayerMotion(x_speed=8, moving=1), grounded=True,
                    solids=[ledge], enemies=[])
    assert controller.press(at_edge) == 3
    turned = State(body=at_edge.body, motion=NESPlayerMotion(x_speed=-4, moving=-1), grounded=True,
                   solids=[ledge], enemies=[])
    assert controller.press(turned) == 0
    # Off a step in a wait, still fast: braked in the air too.
    flying = State(body=(100.0, 180.0, 110.0, 192.0), motion=NESPlayerMotion(x_speed=26, moving=1), grounded=False,
                   solids=[FLOOR], enemies=[])
    assert controller.press(flying) == 3


def test_a_run_at_a_pipe_is_no_pit_but_one_over_a_gap_is():
    # The floor is cut where a pipe stands: running at it is no edge.
    left = Solid(0, 208, 160, 240, "ground", ("surfaces", 0))
    tube = pipe(160, 176)
    right = Solid(192, 208, 600, 240, "ground", ("surfaces", 1))
    state = State(body=(130.0, 196.0, 140.0, 208.0), motion=NESPlayerMotion(x_speed=24, moving=1), grounded=True,
                  solids=[left, tube, right], enemies=[])
    assert not pit_ahead(state, 1)
    # A block overhead does not cover a pit.
    block = Solid(160, 144, 176, 160, "block", ("blocks", 0))
    gap = State(body=state.body, motion=state.motion, grounded=True, solids=[left, block, right], enemies=[])
    assert pit_ahead(gap, 1)
    # A one-tile gap is crossed when its far side is level; before a step up
    # it is a pit (he meets the step's side and falls in); narrower than
    # Mario, he cannot fall in.
    fast = NESPlayerMotion(x_speed=40, moving=1)
    for width, far_top, pit in ((16, 208, False), (16, 192, True), (8, 192, False), (32, 208, True)):
        far = Solid(160 + width, far_top, 600, 240, "ground", ("surfaces", 1))
        ahead = State(body=state.body, motion=fast, grounded=True, solids=[left, far], enemies=[])
        assert pit_ahead(ahead, 1) == pit, (width, far_top)
        mirrored = State(body=(320 - 140, 196.0, 320 - 130, 208.0), motion=fast, grounded=True, enemies=[],
                         solids=[Solid(320 - 160, 208, 320, 240, "ground", ("surfaces", 0)),
                                 Solid(-280, far_top, 320 - 160 - width, 240, "ground", ("surfaces", 1))])
        assert pit_ahead(mirrored, -1) == pit, ("left", width, far_top)


def test_a_goomba_on_the_floor_beyond_a_pipe_is_on_the_way():
    # Running on a pipe's top at a Goomba on the floor beyond it (1-1's
    # second pipe): Mario runs off onto that floor, the Goomba is a threat.
    tube = pipe(100, 160)
    floor = Solid(132, 208, 400, 240, "ground", ("surfaces", 1))
    goomba = Enemy((180.0, 198.0, 190.0, 204.0), 0.5, 0.0, ("slots", 0))
    state = State(body=(110.0, 148.0, 120.0, 160.0), motion=NESPlayerMotion(x_speed=32, moving=1), grounded=True,
                  solids=[tube, floor], enemies=[goomba])
    assert meets_soon(state, goomba)


def test_a_jump_to_a_narrow_step_across_a_pit_keeps_room_for_error():
    # 1-1's second staircase pair: from one 2-column top across a 32-pixel
    # pit to a 16-pixel top. The plan still lands from 3 pixels further back.
    near = Solid(400, 144, 432, 240, "ground", ("surfaces", 0))
    far = Solid(464, 144, 480, 240, "ground", ("surfaces", 1))
    lower = Solid(480, 160, 496, 240, "ground", ("surfaces", 2))
    body = (418.0, 132.0, 428.0, 144.0)
    goal = Goal("land", far.ref, far.x0, far.x1, top=144)
    solids = [near, far, lower]
    plan = plan_jump(goal, NESPlayerMotion(), body, solids, [], 1)
    assert plan is not None
    back = rollout(NESPlayerMotion(), (415.0, 132.0, 425.0, 144.0), plan.pre_run, plan.hold, 1, solids, [])
    assert back.end == "landed" and back.solid is far


def test_a_jump_lands_only_after_mario_is_seen_in_the_air():
    # Vision still calling Mario standing in the frames after takeoff: the
    # jump goes on (it ended "landed" at its top over a 5-1 pit).
    standing = State(body=STANDING, motion=NESPlayerMotion(), grounded=True, solids=[FLOOR], enemies=[])
    controller = Controller()
    controller.start(Choice("jump", Goal("land", ("surfaces", 0), 140, 200, top=208)), standing)
    takeoff = controller.plan.pre_run
    for _ in range(takeoff + 4):
        controller.press(standing)
    assert controller.event is None


def test_a_jump_whose_buttons_are_done_lets_go_once_mario_is_down():
    # Past the plan's last button Mario steers on toward its landing while
    # he is still in the air; once down on something, even for a frame (a
    # landing on a pipe's last pixel, sliding off it), the buttons are
    # released, as the planner foresees him sliding on.
    start = State(body=STANDING, motion=NESPlayerMotion(), grounded=True, solids=[FLOOR], enemies=[])
    controller = Controller()
    controller.start(Choice("jump", Goal("land", FLOOR.ref, 150, 200, side=1)), start)
    plan = controller.plan
    assert plan is not None
    controller._check_flight = lambda state, plan, step: (plan, step)  # (no corrections: the plan as it is)
    air = State(body=(160.0, 150.0, 172.0, 166.0), motion=start.motion, grounded=False, solids=[FLOOR], enemies=[])
    down = State(body=(160.0, 192.0, 172.0, 208.0), motion=start.motion, grounded=True, solids=[FLOOR], enemies=[])
    for _ in range(plan.pre_run + 1):
        controller.press(start)
    while controller.frame - controller.plan_frame < len(controller.plan.buttons):  # (its buttons played out)
        controller.press(air)
    assert controller.event is None
    assert controller.press(air) == 1  # (still in the air: steering on to the right)
    assert controller.press(down) == 0 and controller.event is None  # (down a frame: let go)
    assert controller.press(air) == 0  # (slid off: still let go)


def test_a_hammer_bros_next_hammer_is_foreseen_from_its_last():
    from retroagi.domains.smb.planner import THROWN_EVERY, THROWN_HOLD, THROWN_OVER, coming_throws

    # (standing on the floor: its box reaches 4 below its feet, sim/env.HAMMER_BRO_FEET)
    bro = Enemy((200.0, 188.0, 208.0, 212.0), 0.0, 0.0, ("enemies", 0), kind="walker", throws=True)
    # Its last hammer was first seen over its head 20 frames ago, thrown since.
    track = tuple((201.0 + k, 150.0 + k) for k in range(21))
    hammer = Enemy((221.0, 170.0, 229.0, 178.0), 1.0, 1.0, ("enemies", 1), kind="thrown", track=track)
    enemies = [bro, hammer]
    enemy_paths(enemies, [FLOOR], 120)
    (coming, later) = coming_throws(enemies, 120)
    first = THROWN_EVERY - 20
    assert coming.path[first - 1][0] < -1000  # (not there before it appears)
    middle = (coming.path[first][0] + coming.path[first][2]) / 2
    assert middle == 204.0 and (coming.path[first][1] + coming.path[first][3]) / 2 == 188.0 - THROWN_OVER
    assert coming.path[first + THROWN_HOLD][0] == coming.path[first][0]  # (held over its head)
    assert coming.path[first + THROWN_HOLD + 10][0] > coming.path[first][0]  # (then thrown toward Mario)
    assert later.path[first + THROWN_EVERY][0] > -1000 > later.path[first + THROWN_EVERY - 1][0]
    # None of its throws in sight: one is held over its head all the while.
    enemy_paths([bro], [FLOOR], 120)
    (always,) = coming_throws([bro], 120)
    assert all((b[0] + b[2]) / 2 == 204.0 for b in always.path)


def test_a_landing_that_slides_off_a_step_is_watched_on_the_way_down():
    # Landed on a step's last pixels with speed, Mario slides off onto the
    # floor below; an enemy beside the step on his way down reaches him.
    step = Solid(768, 176, 800, 240, "ground", ("surfaces", 1))
    floor = Solid(800, 208, 1200, 240, "ground", ("surfaces", 2))
    low = Solid(600, 208, 768, 240, "ground", ("surfaces", 0))
    motion = NESPlayerMotion(x_speed=24, y_speed=3)  # (falling, moving right)
    body = (790.0, 150.0, 800.0, 162.0)
    clear = rollout(motion, body, 0, 0, 0, [low, step, floor], [], airborne=True)
    assert clear.end == "landed" and clear.body[3] == 176 and clear.body[2] > 800  # (on its last pixels)
    beside = Enemy((816.0, 178.0, 824.0, 186.0), 0.0, 0.0, ("enemies", 0), stompable=False, kind="flier")
    assert rollout(motion, body, 0, 0, 0, [low, step, floor], [beside], airborne=True).end == "hit"


def test_a_slide_off_a_step_past_the_column_under_it_is_a_fall():
    # Under the step's end a one-tile column three tiles lower, a pit beyond.
    # Landed slowly, Mario slides off the step, past the column before he is
    # down to it, into the pit; fast, he is carried over the pit (Block SMB
    # has it so from both starts).
    step = Solid(1424, 160, 1456, 240, "ground", ("surfaces", 1))
    column = Solid(1456, 208, 1472, 240, "ground", ("surfaces", 2))
    far = Solid(1520, 208, 1600, 240, "ground", ("surfaces", 3))
    low = Solid(1300, 208, 1424, 240, "ground", ("surfaces", 0))
    solids = [low, step, column, far]
    slow = rollout(NESPlayerMotion(x_speed=24, y_speed=3), (1436.0, 135.0, 1446.0, 147.0), 0, 0, 0, solids, [],
                   airborne=True)
    assert slow.end == "fell"
    fast = rollout(NESPlayerMotion(x_speed=39, y_speed=3), (1436.0, 135.0, 1446.0, 147.0), 0, 0, 0, solids, [],
                   airborne=True)
    assert fast.end == "landed" and fast.body[3] == 160


def test_a_landing_on_a_lift_gone_below_the_screen_is_a_fall():
    # A lift going down met past the screen's bottom (a looping lift on its
    # way round), or carrying him past it before he can choose again: Block
    # SMB takes Mario off the screen for dead, whatever is under him; met
    # higher up, it is a landing.
    from retroagi.domains.smb.planner import SCREEN_BOTTOM
    from retroagi.domains.smb.sim.env import LIFT_LOOP_SPEED, MarioScenarioEnv
    assert MarioScenarioEnv().height == SCREEN_BOTTOM
    for top, end in ((150, "landed"), (200, "fell"), (196, "fell")):
        lift = Solid(96, top, 144, top + 8, "moving", ("platforms", 1), 0.0, LIFT_LOOP_SPEED)
        outcome = rollout(NESPlayerMotion(), (110.0, 60.0, 120.0, 72.0), 0, 0, 0, [lift], [], airborne=True)
        assert outcome.end == end


def test_a_run_s_edge_follows_his_fall_to_a_lower_platform_and_his_slide_off_it():
    # Off a ledge at speed, a short platform below and beyond a gap: taken
    # for floor he would slide onto, he flew past it, or landed on it at
    # speed and slid off its end. Checked against Block SMB released at each
    # speed and place: every release that kills him is a pit to the run.
    from retroagi.domains.smb.sim.world import SimSource, SimWorld

    def released(x, speed, lower):
        world = SimWorld({"world_width": 800, "scroll_x": 115, "mario": [float(x), 68.0], "frame_budget": 3000,
                          "platforms": [[0, 80, 120, 16], [136, 192, lower, 16], [400, 208, 400, 32]],
                          "platform_kinds": ["ground", "ground", "ground"], "enemies": [],
                          "task": {"family": "game_level"}})
        world.reset()
        world.env.motion.x_speed, world.env.motion.moving, world.env.motion.facing = speed, 1, 1
        verdict = pit_ahead(SimSource().read(world), 1)
        for _ in range(200):
            step = world.step(0)
            if step.over:
                return verdict, step.died
        return verdict, False

    safe = 0
    for lower in (32, 96):
        for speed in (16, 32, 40):
            for x in (76, 92, 104):
                pit, died = released(x, speed, lower)
                assert pit or not died, (lower, speed, x)
                safe += not pit
    assert safe  # (a wide one below still holds him)


def test_a_run_s_edge_follows_his_fall_to_the_floor_under_a_ledge():
    # Running on a row of bricks over a floor that ends a little beyond
    # them, the floor under him was taken for one he ran on: off the bricks
    # at full speed he flew past its end into the pit. A floor down below
    # the screen holds no one (a run went for a lift down there). Checked
    # against Block SMB released at each speed and place: every release
    # that kills him is a pit to the run, and a floor wide enough still
    # holds him.
    from retroagi.domains.smb.sim.world import SimSource, SimWorld

    def released(x, speed, platforms):
        world = SimWorld({"world_width": 800, "scroll_x": 115, "mario": [float(x), 68.0], "frame_budget": 3000,
                          "platforms": platforms, "platform_kinds": ["ground"] * len(platforms), "enemies": [],
                          "task": {"family": "game_level"}})
        world.reset()
        world.env.motion.x_speed, world.env.motion.moving, world.env.motion.facing = speed, 1, 1
        verdict = pit_ahead(SimSource().read(world), 1)
        for _ in range(200):
            step = world.step(0)
            if step.over:
                return verdict, step.died
        return verdict, False

    safe = caught = 0
    for under in ([[0, 144, 136, 16]], [[0, 144, 168, 16]], [[0, 144, 400, 16]], [[120, 256, 64, 16]]):
        for speed in (16, 32, 40):
            for x in (76, 92, 104):
                pit, died = released(x, speed, [[0, 80, 120, 16], *under, [400, 208, 400, 32]])
                assert pit or not died, (under, speed, x)
                safe += not pit
                caught += died
    assert safe and caught  # (a wide one below still holds him; short ones killed him)
    # Stopping across a narrow gap on a short level one, its end within the
    # margin kept from an edge, a lower floor beyond further still: a pit,
    # as with nothing beyond.
    fast = NESPlayerMotion(x_speed=40, moving=1)
    near = State(body=(140.0, 196.0, 150.0, 208.0), motion=fast, grounded=True, enemies=[],
                 solids=[Solid(0, 208, 160, 240, "ground", ("surfaces", 0)), Solid(174, 208, 210, 216, "moving", ("platforms", 1)),
                         Solid(260, 224, 600, 240, "ground", ("surfaces", 1))])
    assert pit_ahead(near, 1)


def test_a_run_s_edge_counts_this_frame_s_press():
    # Just turned back by a run ended at an edge, Mario skids (facing back,
    # moving on: his braking doubled) and would stop short; the next run
    # chosen pressed on, turning him round again, and he went over. A run
    # now ends at the edge wherever a press this frame would take him over,
    # checked against Block SMB.
    from retroagi.domains.smb.controller import BUTTON
    from retroagi.domains.smb.sim.world import SimSource, SimWorld

    def skidding(x, speed):
        world = SimWorld({"world_width": 800, "scroll_x": 115, "mario": [float(x), 68.0], "frame_budget": 3000,
                          "platforms": [[0, 80, 120, 16], [400, 208, 400, 32]], "platform_kinds": ["ground", "ground"],
                          "enemies": [], "task": {"family": "game_level"}})
        world.reset()
        motion = world.env.motion
        motion.x_speed, motion.moving, motion.facing, motion.running_speed = speed, 1, -1, speed
        return world

    def dies(world, first):
        for k in range(150):
            step = world.step(first if k == 0 else 0)
            if step.over:
                return step.died
        return False

    pressed_over = 0
    for speed in (30, 38):
        for x in range(60, 100, 4):
            state = SimSource().read(skidding(x, speed))
            controller = Controller()
            controller.start(Choice("run", x=300, keep_speed=True), state)
            button = controller.press(state)
            if dies(skidding(x, speed), BUTTON[1, False]):
                pressed_over += 1
                assert controller.event == "edge" and button == BUTTON[-1, False], (speed, x)
    assert pressed_over


def test_a_run_on_a_springboard_that_would_stop_at_once_for_an_edge_is_refused():
    # On a springboard moving away from a pit, a run toward it stopped at
    # once for the edge, pressing away from the pit: chosen again each frame
    # until the throw, it sped him up the other way and threw him into a pit
    # there (docs/generalization.md, 2026-12-06). Refused instead; with
    # floor beyond, the run goes.
    from retroagi.domains.smb.sim.world import SimSource, SimWorld
    from test_springboards import dropped_on, scene

    for floor_end, refused in ((216, True), (800, False)):
        level = scene(wall=False)
        level["platforms"][0] = [0, 208, floor_end, 32]
        world = SimWorld(level)
        world.reset()
        dropped_on(world)
        world.env.motion.x_speed = -24
        controller = Controller()
        controller.start(Choice("run", x=400), SimSource().read(world))
        assert (controller.event == "infeasible") == refused, floor_end


def test_a_run_ends_under_something_falling_onto_its_way():
    # A hammer coming down just ahead: on_the_way looks at Mario's level
    # only, and a run back took him under it. Along its own foreseen path,
    # it meets his run within the care's threat frames; one falling well
    # behind him does not.
    from retroagi.domains.smb.controller import CARE, falls_on_run
    running_left = NESPlayerMotion(x_speed=-16, moving=-1, facing=-1)
    for x, meets in ((86.0, True), (140.0, False)):
        hammer = Enemy((x, 150.0, x + 8, 158.0), -1.0, 2.0, ("slots", 0), kind="thrown")
        state = State(STANDING, running_left, True, [FLOOR], [hammer])
        assert falls_on_run(state, -1, CARE[1]) == meets, x
    controller = Controller()
    hammer = Enemy((86.0, 150.0, 94.0, 158.0), -1.0, 2.0, ("slots", 0), kind="thrown")
    state = State(STANDING, running_left, True, [FLOOR], [hammer])
    controller.start(Choice("run", x=20, keep_speed=True), state)
    controller.press(state)
    assert controller.event == "threat"


def test_a_jump_at_a_block_is_foreseen_frame_by_frame_as_block_smb_plays_it():
    # Against a block's side Block SMB sets Mario flush with it, stops his
    # speed but keeps its fractions, takes the block for a wall while he
    # rises (by his speed after the move) and sets him on it at the top of a
    # rise; the planner left him where he was the frame before, zeroed the
    # fractions, let him through a block met rising with his feet just into
    # its top, and went by the pixel moved (a jump at a brick row foreseen
    # landing on it was stopped against its side, down onto a Hammer Bro).
    from retroagi.domains.smb.planner import buttons_of
    from retroagi.domains.smb.sim.world import SimSource, SimWorld
    for row_top in (126, 138, 150, 168):
        for x in (70, 100, 135):
            for hold in (4, 16, 24):
                world = SimWorld({"world_width": 800, "scroll_x": 115, "mario": [float(x), 196.0],
                                  "frame_budget": 3000, "platforms": [[0, 208, 800, 32], [160, row_top, 64, 16]],
                                  "platform_kinds": ["ground", "brick"], "enemies": [],
                                  "task": {"family": "game_level"}})
                world.reset()
                world.env.motion.x_speed, world.env.motion.moving, world.env.motion.facing = 40, 1, 1
                state = SimSource().read(world)
                for frame, button in enumerate(buttons_of(0, hold, 1, 40), 1):
                    world.step(button)
                    mario = world.env.mario
                    foreseen = rollout(state.motion, state.body, 0, hold, 1, state.solids, [], horizon=frame)
                    assert foreseen.body[:2] == (mario["x"], mario["y"]), (row_top, x, hold, frame)
                    if foreseen.end != "timeout":
                        break


def test_a_landing_that_slides_down_a_staircase_into_the_pit_is_foreseen():
    # Down at speed on the last pixels of a staircase's top step, Mario
    # slides off and comes down the steps to the floor's end, over the pit.
    # Taken off the step as soon as no jump could start (two frames early),
    # he was foreseen landing on a lower step and safe; Block SMB has him
    # fly past it and land on the floor's last pixel, into the pit. (Slower,
    # both set him on that step, with room to jump from.)
    import numpy as np
    from retroagi.domains.smb.planner import SLID_OFF, _motion_array, _reached, _solid_paths
    from retroagi.domains.smb.sim.world import SimWorld
    steps = [(400, 208, 576, 240), (624, 208, 640, 240), (576, 160, 592, 240), (592, 176, 608, 240),
             (608, 192, 624, 240), (900, 208, 1200, 240)]
    solids = [Solid(*box, "ground", ("platforms", k)) for k, box in enumerate(steps)]
    for speed in (40,):
        motion = NESPlayerMotion(x_speed=speed, x_accumulator=152, x_fraction=112, moving=1, facing=1,
                                 force_down=144, force=144)
        after = _solid_paths(solids, 2)[1]
        assert _reached(587.0, 148.0, 597.0, 160.0, _motion_array(motion), np.zeros((0, 60, 4)), 0, 26, 6,
                        after, 0.0, False) == SLID_OFF, speed
        world = SimWorld({"world_width": 1400, "scroll_x": 115, "mario": [587.0, 148.0], "frame_budget": 3000,
                          "platforms": [[x0, top, x1 - x0, bottom - top] for x0, top, x1, bottom in steps],
                          "platform_kinds": ["ground"] * len(steps), "enemies": [], "task": {"family": "game_level"}})
        world.reset()
        played = world.env.motion
        played.x_speed, played.moving, played.facing, played.x_accumulator, played.x_fraction = speed, 1, 1, 152, 112
        played.force_down = played.force = 144  # (down from a jump: its pull)
        assert any(world.step(0).died for _ in range(60)), speed


def test_a_jump_to_the_left_is_foreseen_at_a_walk_as_the_game_is_played():
    # The run button is held going right only (Block SMB's, and the real
    # game's buttons: nes/game.RUN_ACTIONS); the planner took every press
    # for a run, and foresaw a jump to the left landing 20 pixels further
    # than Block SMB's, on the Spiny it meant to pass.
    from retroagi.domains.smb.planner import buttons_of
    from retroagi.domains.smb.sim.world import SimSource, SimWorld
    for speed in (0, -16, -24):
        for pre_run, hold in ((0, 12), (12, 24)):
            world = SimWorld({"world_width": 800, "scroll_x": 115, "mario": [400.0, 196.0], "frame_budget": 3000,
                              "platforms": [[0, 208, 800, 32]], "platform_kinds": ["ground"], "enemies": [],
                              "task": {"family": "game_level"}})
            world.reset()
            motion = world.env.motion
            motion.x_speed = speed
            if speed:
                motion.moving = motion.facing = -1
            state = SimSource().read(world)
            for frame, button in enumerate(buttons_of(pre_run, hold, -1, 50), 1):
                world.step(button)
                mario = world.env.mario
                foreseen = rollout(state.motion, state.body, pre_run, hold, -1, state.solids, [], horizon=frame)
                assert foreseen.body[:2] == (mario["x"], mario["y"]), (speed, pre_run, hold, frame)
                if foreseen.end != "timeout":
                    break
