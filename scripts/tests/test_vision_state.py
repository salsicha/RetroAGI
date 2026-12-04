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
