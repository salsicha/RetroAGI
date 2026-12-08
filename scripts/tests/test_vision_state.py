"""The planner's state made from what vision shows (perception/state.py)."""

from types import SimpleNamespace

from retroagi.domains.smb.perception.state import perceived
from retroagi.domains.smb.physics import NESPlayerMotion

HOPPER = 5  # (vision's type of a Paratroopa that hops: state.TYPE_KINDS)


def _seen(track):
    """The state's enemies when vision shows Mario standing at the screen's
    left and ``track``."""
    mario = SimpleNamespace(box=(40, 193, 52, 208), on_something=True, support="ground")
    scene = SimpleNamespace(mario=mario, enemies=[], moving_platforms=[], blocks=[], surfaces=[], uncut_surfaces=[],
                            gaps=[], coins=[], power_ups=[], pipes=[])
    feedback = SimpleNamespace(camera_position=0.0, tracks=SimpleNamespace(tracks=[track]), feet_velocity=0.0,
                               motion=NESPlayerMotion(), motion_ready=True)
    return perceived(feedback, scene).enemies


def test_a_hopper_just_bounced_is_seen_rising():
    """A Paratroopa that has fallen 12 frames and bounced 3 frames ago is
    rising, as the game's memory shows at once. The bounce reverses its
    course and starts its averaged samples again; read from them it was
    taken to stand still for 7 frames, and a flight over it at 8-1 was
    pulled back short of it, where it came down on Mario."""
    moves = [(-0.5, 2.5)] * 12 + [(-0.5, -2.5)] * 3
    track = SimpleNamespace(kind="other", type=HOPPER, box=(190, 190, 202, 202), missed=0, samples=moves[-3:],
                            velocity=(-0.5, -2.5), identity=3, moves=moves,
                            places=lambda x, y: ((x, y),))
    (hopper,) = _seen(track)
    assert hopper.kind == "hopper"
    assert hopper.vy < -0.5  # (-0.95: the game memory's reading 3 frames after a bounce)
    assert abs(hopper.vx + 0.5) < 0.01


def _koopa_scene(box):
    return SimpleNamespace(enemies=[SimpleNamespace(box=box, kind="walker", type=0)], moving_platforms=[])


def test_a_falling_koopa_whose_drawn_top_jumps_keeps_its_track():
    """A Koopa falling 3 pixels a frame whose drawn box's top drops 11 (its
    sprite changing: 3-1) is the same thing: it keeps its identity, and its
    fall is read from the edge that held. Taken for a new thing, it was
    unmeasured for 8 frames, a walker on the air, and a jump planned over it
    then met its fall."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    tracks.observe(_koopa_scene((130, 122, 146, 145)), 0)
    tracks.observe(_koopa_scene((128, 125, 144, 148)), 0)
    tracks.observe(_koopa_scene((126, 128, 142, 151)), 0)
    (before,) = tracks.tracks
    tracks.observe(_koopa_scene((125, 139, 139, 154)), 0)
    (after,) = tracks.tracks
    assert after.identity == before.identity
    assert after.moves[-1][1] == 3


def _goomba_scene(x):
    return SimpleNamespace(enemies=[SimpleNamespace(box=(x, 193, x + 16, 209), kind="walker", type=-1)],
                           moving_platforms=[])


def _seen_tracks(tracks):
    mario = SimpleNamespace(box=(40, 193, 52, 208), on_something=True, support="ground")
    scene = SimpleNamespace(mario=mario, enemies=[], moving_platforms=[], blocks=[], surfaces=[], uncut_surfaces=[],
                            gaps=[], coins=[], power_ups=[], pipes=[])
    feedback = SimpleNamespace(camera_position=0.0, tracks=tracks, feet_velocity=0.0,
                               motion=NESPlayerMotion(), motion_ready=True)
    return perceived(feedback, scene).enemies


def test_a_walker_seen_a_pixel_back_for_one_frame_keeps_its_speed():
    """A Goomba walking right, away from Mario, at half a pixel a frame is
    seen a pixel back for one frame and two on the next (vision's sprites and
    its scroll a frame apart, 1-1): that is no turn, and it keeps walking
    right. Taken for one, its samples were emptied and for 7 frames it was
    taken to walk toward Mario."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    xs = [100 + t // 2 for t in range(24)]
    xs += [xs[-1] - 1, xs[-1] + 1] + [xs[-1] + 1 + t // 2 for t in range(1, 12)]
    for frame, x in enumerate(xs):
        tracks.observe(_goomba_scene(x), 0)
        if frame >= 8:
            (goomba,) = _seen_tracks(tracks)
            assert 0.3 < goomba.vx < 0.7, (frame, goomba.vx)


def test_a_walker_that_turns_walks_back_at_its_speed():
    """A Goomba walking left toward Mario that turns (at a pipe) is taken to
    walk right, away from him, at the speed it had, once its moves back add
    up to 2 pixels, before 8 moves have measured it again (not to walk toward
    Mario as a walker not yet measured is)."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    xs = [200 - t // 2 for t in range(24)]
    xs += [xs[-1] + (t + 1) // 2 for t in range(1, 6)]
    for x in xs:
        tracks.observe(_goomba_scene(x), 0)
    (goomba,) = _seen_tracks(tracks)
    assert len(tracks.tracks[0].samples) < 8
    assert 0.3 < goomba.vx < 0.7


def test_transiently_missed_enemy_is_held_and_dropped_when_defeated():
    """An enemy seen for several frames that flickers out of vision for 1..4
    frames stays in the perceived state with its identity and predicted box,
    and is dropped immediately if a defeated sprite shows in its place."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    for t in range(10):
        tracks.observe(_goomba_scene(180 - t), 0)
    (before,) = _seen_tracks(tracks)
    empty = SimpleNamespace(enemies=[], moving_platforms=[])
    tracks.observe(empty, 0)
    (held,) = _seen_tracks(tracks)
    assert held.ref == before.ref
    assert held.box[0] < before.box[0]

    # Defeated sprite where it was: dropped immediately.
    defeated = SimpleNamespace(
        enemies=[SimpleNamespace(box=(168, 193, 184, 209), kind="defeated", type=-1)],
        moving_platforms=[],
    )
    tracks.observe(defeated, 0)
    assert _seen_tracks(tracks) == []


def test_enemy_keeps_identity_across_single_frame_kind_flicker():
    """A walker misclassified as 'other' on a single frame keeps its track."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    tracks.observe(SimpleNamespace(enemies=[SimpleNamespace(box=(150, 193, 166, 209), kind="walker", type=0)],
                                   moving_platforms=[]), 0)
    first_id = tracks.tracks[0].identity
    tracks.observe(SimpleNamespace(enemies=[SimpleNamespace(box=(149, 193, 165, 209), kind="other", type=0)],
                                   moving_platforms=[]), 0)
    assert tracks.tracks[0].identity == first_id


def test_emerging_piranha_plant_under_min_enemy_height_is_not_filtered():
    """An emerging Piranha Plant whose head is 14 px wide and only 2 px tall
    must stay visible instead of being discarded by MIN_ENEMY."""
    from retroagi.domains.smb.perception.tracks import VisualTracks

    tracks = VisualTracks()
    tracks.observe(SimpleNamespace(enemies=[SimpleNamespace(box=(140, 142, 154, 144), kind="plant", type=4)],
                                   moving_platforms=[]), 0)
    enemies = _seen_tracks(tracks)
    assert len(enemies) == 1
    assert enemies[0].kind == "plant"


def test_perceived_advances_mario_one_frame_with_airborne_offset():
    """With predicted_dx/dy from the motion model, perceived() advances Mario's
    1-frame-lagged screen box forward onto the current frame (including the
    1-pixel airborne sprite offset)."""
    mario = SimpleNamespace(box=(100, 150, 112, 166), on_something=False, support="air")
    scene = SimpleNamespace(mario=mario, enemies=[], moving_platforms=[], blocks=[], surfaces=[], uncut_surfaces=[],
                            gaps=[], coins=[], power_ups=[], pipes=[])
    base = SimpleNamespace(camera_position=200.0, tracks=SimpleNamespace(tracks=[]), feet_velocity=3.0,
                           motion=NESPlayerMotion(), motion_ready=True)
    synced = SimpleNamespace(camera_position=200.0, tracks=SimpleNamespace(tracks=[]), feet_velocity=3.0,
                             motion=NESPlayerMotion(), motion_ready=True, predicted_dx=2.0, predicted_dy=4.0,
                             mario_missed=0)
    s_raw = perceived(base, scene)
    s_sync = perceived(synced, scene)
    assert s_sync.body[0] == s_raw.body[0] + 2.0
    assert s_sync.body[3] == s_raw.body[3] + 3.0  # +4.0 dy - 1.0 airborne offset


def test_noisy_sim_source_is_snapshot_restore_safe_and_perturbs():
    """NoisySimSource gives bit-identical observations across snapshot/restore
    and perturbs noisy episodes while leaving clean ones exact."""
    from retroagi.domains.smb.domain import DOMAIN
    from retroagi.domains.smb.sim.world import NoisySimSource, SimSource

    domain = DOMAIN.using(sim="noisy")
    # Find a noisy seed (about 70% of seeds)
    clean_src = SimSource()
    noisy_src = NoisySimSource(clean_share=0.0, drop_prob=0.0)
    world = domain.practice(7, "level")
    world.reset()
    for _ in range(5):
        world.step(1)
    saved = world.snapshot()
    s1 = noisy_src.read(world)
    clean_s = clean_src.read(world)
    assert s1.body != clean_s.body
    for _ in range(10):
        world.step(2)
    world.restore(saved)
    s2 = noisy_src.read(world)
    assert s1.body == s2.body
    assert s1.motion.x_speed == s2.motion.x_speed
    assert [(e.ref, e.box, e.vx, e.vy) for e in s1.enemies] == [(e.ref, e.box, e.vx, e.vy) for e in s2.enemies]
