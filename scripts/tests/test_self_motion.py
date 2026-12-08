"""Passive self-motion identification (framework/self_motion.py) recovers
Mario's hand-transcribed NES kinematics from raw interaction trajectories
without reading any disassembly constants."""

from pathlib import Path

import numpy as np

from retroagi.domains.smb.physics import NESPlayerMotion
from retroagi.framework.self_motion import IdentifiedMotion, SelfMotionParams, identify_self_motion


def _record_nes(schedule, *, floor_y: float = 200.0):
    """Run ``NESPlayerMotion`` on a schedule of ``(direction, jump, run)``
    buttons above a flat floor at ``floor_y`` and return raw trajectories
    ``[(x, y, direction, jump, grounded, run), ...]``."""
    m = NESPlayerMotion()
    x, y = 0.0, floor_y
    grounded = True
    traj = []
    for direction, jump, run in schedule:
        traj.append((x, y, direction, bool(jump), grounded, bool(run)))
        dx, dy, jumped = m.advance(direction=direction, jump=jump, grounded=grounded, y=y, run=run)
        if jumped:
            grounded = False
        x += dx
        y += dy
        if y >= floor_y:
            y = floor_y
            grounded = True
            m.vertical_contact()
    traj.append((x, y, 0, False, grounded, False))
    return traj


def _exploration_trajectories():
    """Bounded passive exploration: walk, run, coast, skid, and jumps at
    several takeoff speeds and hold lengths."""
    trajs = []
    # 1. Walk acceleration, steady walk, coasting stop.
    trajs.append(_record_nes([(1, False, False)] * 70 + [(0, False, False)] * 50))
    # 2. Run acceleration, steady run, coasting stop.
    trajs.append(_record_nes([(1, False, True)] * 70 + [(0, False, True)] * 60))
    # 3. Run right, then skid left.
    trajs.append(_record_nes([(1, False, True)] * 60 + [(-1, False, True)] * 40))
    # 4. Standing jump (full hold) + short hop.
    trajs.append(_record_nes(
        [(0, False, False)] * 5
        + [(0, True, False)] * 28
        + [(0, False, False)] * 35
        + [(0, True, False)] * 6
        + [(0, False, False)] * 30
    ))
    # 5. Walk-speed jumps (full hold + medium hold).
    trajs.append(_record_nes(
        [(1, False, False)] * 45
        + [(1, True, False)] * 28
        + [(1, False, False)] * 35
        + [(1, True, False)] * 10
        + [(1, False, False)] * 30
    ))
    # 6. Medium-speed jumps (run up for 30 frames, ~1.6 px/frame).
    trajs.append(_record_nes(
        [(1, False, True)] * 30
        + [(1, True, True)] * 28
        + [(1, False, True)] * 35
    ))
    # 7. Full-speed running jumps (full hold + short release + long fall).
    trajs.append(_record_nes(
        [(1, False, True)] * 55
        + [(1, True, True)] * 30
        + [(1, False, True)] * 40
        + [(1, True, True)] * 8
        + [(1, False, True)] * 35
    ))
    # 8. High drop to observe terminal fall speed cleanly.
    trajs.append(_record_nes([(1, True, True)] * 30 + [(0, False, False)] * 60, floor_y=400.0))
    return trajs


def test_identifies_nes_kinematics_from_interaction_only(tmp_path: Path):
    params = identify_self_motion(_exploration_trajectories())

    # Top speeds: walk = 24/16 = 1.5, run = 40/16 = 2.5, NES terminal fall cycles 4.0..4.5 (~4.25 avg).
    assert abs(params.max_walk - 1.5) < 0.08
    assert abs(params.max_run - 2.5) < 0.08
    assert 3.95 <= params.max_fall <= 4.55

    # Horizontal accelerations: walk ~ 0x98/4096 (0.0371), run ~ 0xE4/4096 (0.0557).
    assert abs(params.accel_walk - (0x98 / 4096.0)) < 0.008
    assert abs(params.accel_run - (0xE4 / 4096.0)) < 0.008
    assert params.skid_decel > params.decel * 1.4

    # Slow vs fast jump regimes recovered without reading physics.py.
    slow = params.regime_for(0.0)
    fast = params.regime_for(2.5)
    assert abs(slow.takeoff_vy - (-4.0)) < 0.25
    assert abs(slow.g_up - (0x20 / 256.0)) < 0.025
    assert abs(slow.g_down - (0x70 / 256.0)) < 0.05
    assert abs(fast.takeoff_vy - (-5.0)) < 0.30
    assert abs(fast.g_up - (0x28 / 256.0)) < 0.025
    assert abs(fast.g_down - (0x90 / 256.0)) < 0.06

    # Save / reload round-trip.
    out = tmp_path / "self_motion.json"
    params.save(out)
    reloaded = SelfMotionParams.load(out)
    assert reloaded == params


def test_identified_motion_matches_nes_over_unseen_jump_arcs():
    params = identify_self_motion(_exploration_trajectories())

    unseen_schedules = [
        # Standing medium jump (14-frame hold).
        [(0, False, False)] * 4 + [(0, True, False)] * 14 + [(0, False, False)] * 30,
        # Walking jump (18-frame hold).
        [(1, False, False)] * 42 + [(1, True, False)] * 18 + [(1, False, False)] * 35,
        # Full running jump (22-frame hold).
        [(1, False, True)] * 52 + [(1, True, True)] * 22 + [(1, False, True)] * 40,
    ]

    for sched in unseen_schedules:
        nes = NESPlayerMotion()
        learned = IdentifiedMotion(params=params)
        nx, ny, ng = 0.0, 200.0, True
        lx, ly, lg = 0.0, 200.0, True
        errs = []
        for direction, jump, run in sched:
            ndx, ndy, nj = nes.advance(direction=direction, jump=jump, grounded=ng, y=ny, run=run)
            if nj:
                ng = False
            nx += ndx
            ny += ndy
            if ny >= 200.0:
                ny, ng = 200.0, True
                nes.vertical_contact()

            ldx, ldy, lj = learned.advance(direction=direction, jump=jump, grounded=lg, y=ly, run=run)
            if lj:
                lg = False
            lx += ldx
            ly += ldy
            if ly >= 200.0:
                ly, lg = 200.0, True
                learned.vertical_contact()

            errs.append(float(np.hypot(lx - nx, ly - ny)))

        # Mean trajectory error across full unseen run+jump arc stays tight (< 2.5 px).
        assert np.mean(errs) < 2.5, f"mean error {np.mean(errs):.2f}, max {np.max(errs):.2f}"
        assert np.max(errs) < 5.0, f"max error {np.max(errs):.2f}"
