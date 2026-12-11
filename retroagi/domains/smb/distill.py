"""Stage 1 AI World Distiller for Super Mario Bros: discover Mario's body
kinematics, enemy dynamics, arena/contact geometry, and a procedural library
of local structural motifs from bounded interaction on the allowed building
levels (Worlds 2-1, 3-1, 5-1 only — never touching held-out scoring levels
1-1, 4-1, 6-1, 7-1, 8-1 per docs/requirements.md).

Compiles the discovered rules into ``DistilledSMBModel`` (distilled_world.py),
saved as ``artifacts/smb/distilled_world.json`` for ``--domain smb --use world=distilled``.
"""

import time
from collections import Counter
from dataclasses import asdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from retroagi.domains.smb.distilled_world import (
    ACTION_MAP,
    DistilledSMBModel,
    DistilledSMBWorld,
    MotifEnemy,
    MotifSolid,
    SMBMotif,
)
from retroagi.framework.observed_dynamics import ObservedDynamics
from retroagi.framework.self_motion import SelfMotionParams, identify_self_motion

# Building levels only (docs/requirements.md §3); held-out scoring levels
# (1-1, 4-1, 6-1, 7-1, 8-1) are strictly excluded.
BUILDING_LEVELS = ("Level2-1", "Level3-1", "Level5-1")


def _probe_self_motion_from_real_smb(level: str = "Level2-1") -> Tuple[SelfMotionParams, dict]:
    """Run bounded kinematic probes (walk, run, coast, skid, and jumps across
    takeoff speeds) on the real NES emulator's opening runway of ``level``
    to identify ``SelfMotionParams`` and body/floor geometry without reading
    any disassembly constants."""
    from retroagi.domains.smb.domain import DOMAIN

    # Action schedules using SMB's discrete buttons:
    # 0=idle, 1=right+run, 2=right+jump+run, 3=left, 4=left+jump, 5=jump
    schedules = [
        # Run right, coast, skid left.
        [1] * 50 + [0] * 35 + [3] * 25,
        # Standing jump (long hold) + short hop.
        [0] * 4 + [5] * 26 + [0] * 30 + [5] * 6 + [0] * 25,
        # Medium-speed running jump (25 frames run-up).
        [1] * 25 + [2] * 26 + [1] * 30,
        # Full-speed running jump (55 frames run-up, long hold + short hop).
        [1] * 55 + [2] * 28 + [1] * 35 + [2] * 8 + [1] * 30,
        # Leftward walk (run=False) acceleration & coast + walk-speed jump.
        [1] * 35 + [0] * 20 + [3] * 45 + [0] * 30 + [3] * 40 + [4] * 24 + [3] * 30,
    ]

    trajs = []
    body_ws, body_hs, floor_ys, tile_sizes = [], [], [], []

    world = DOMAIN.real_world(level)
    source = DOMAIN.source("memory", level)
    for sched in schedules:
        world.reset()
        source.reset()
        traj = []
        for act in sched:
            st = source.read(world)
            if st is None:
                world.step(0)
                continue
            x0, y0, x1, y1 = st.body
            body_ws.append(round(x1 - x0))
            body_hs.append(round(y1 - y0))
            for s in st.solids:
                if s.kind == "ground":
                    floor_ys.append(round(s.top))
                if s.kind in ("block", "question", "used"):
                    h = round(s.bottom - s.top)
                    if 8 <= h <= 32:
                        tile_sizes.append(h)
            direction, jump, run = ACTION_MAP[act]
            traj.append((float(x0), float(y0), direction, jump, bool(st.grounded), run))
            step = world.step(act)
            source.acted(act)
            if step.over:
                break
        if len(traj) >= 12:
            trajs.append(traj)
    world.close()

    params = identify_self_motion(trajs)
    geom = {
        "tile_size": Counter(tile_sizes).most_common(1)[0][0] if tile_sizes else 16,
        "floor_y": float(Counter(floor_ys).most_common(1)[0][0]) if floor_ys else 208.0,
        "body_width": float(Counter(body_ws).most_common(1)[0][0]) if body_ws else 12.0,
        "body_height": float(Counter(body_hs).most_common(1)[0][0]) if body_hs else 16.0,
    }
    return params, geom


def _extract_motifs_from_observations(
    solid_rects: Sequence[Tuple[float, float, float, float, str]],
    enemy_spawns: Sequence[Tuple[float, float, float, float, float, str, bool]],
    *,
    tile_size: int = 16,
    floor_y: float = 208.0,
) -> Tuple[List[SMBMotif], List[int]]:
    """Segment observed terrain rectangles and enemy sightings into a library
    of short, local, reusable structural motifs (2..10 tiles wide) plus the
    empirical inter-motif floor spacing distribution — never storing a whole
    level layout."""
    ts = float(tile_size)
    if not solid_rects:
        return [], [3, 4, 5]

    min_x = min(r[0] for r in solid_rects)
    max_x = max(r[2] for r in solid_rects)
    n_cols = int(max(1, (max_x - min_x) // ts)) + 1

    # Mark columns that have ground vs non-ground features or enemies.
    has_ground = [False] * n_cols
    col_solids: List[List[Tuple[float, float, float, float, str]]] = [[] for _ in range(n_cols)]
    col_enemies: List[List[Tuple[float, float, float, float, float, str, bool]]] = [
        [] for _ in range(n_cols)
    ]

    for x0, top, x1, bottom, kind in solid_rects:
        c0 = max(0, int((x0 - min_x) // ts))
        c1 = min(n_cols - 1, int(max(c0, (x1 - 1.0 - min_x) // ts)))
        if kind == "ground" and abs(top - floor_y) <= 4.0:
            for c in range(c0, c1 + 1):
                has_ground[c] = True
        else:
            col_solids[c0].append((x0, top, x1, bottom, kind))

    for ex, ey, ew, eh, evx, etype, stomp in enemy_spawns:
        c = int((ex - min_x) // ts)
        if 0 <= c < n_cols:
            col_enemies[c].append((ex, ey, ew, eh, evx, etype, stomp))

    # A column is "interesting" if it lacks ground (pit) or carries any above-ground solid or enemy.
    interesting = [
        (not has_ground[c]) or bool(col_solids[c]) or bool(col_enemies[c]) for c in range(n_cols)
    ]

    # Segment contiguous interesting spans (merging 1-tile flat gaps inside a motif).
    motifs: List[SMBMotif] = []
    gaps: List[int] = []
    seen_sigs = set()

    c = 0
    # Skip leading/trailing unvisited cols with no ground.
    while c < n_cols and not has_ground[c]:
        c += 1
    last_end = c
    while c < n_cols:
        if not interesting[c]:
            c += 1
            continue
        start = c
        end = c
        while end < n_cols:
            if interesting[end]:
                end += 1
            elif end + 1 < n_cols and interesting[end + 1] and (end - start) < 9:
                end += 1
            else:
                break
        width_cols = end - start
        if 1 <= width_cols <= 10:
            if start > last_end and 2 <= (start - last_end) <= 8:
                gaps.append(start - last_end)
            origin_x = min_x + start * ts
            # Extract relative solids (deduplicated & snapped to tile_size).
            m_solids: List[MotifSolid] = []
            seen_s = set()
            for cc in range(start, end):
                for x0, top, x1, bottom, kind in col_solids[cc]:
                    rx0 = round((x0 - origin_x) / ts) * ts
                    rx1 = max(rx0 + ts, round((x1 - origin_x) / ts) * ts)
                    rtop = round(top / ts) * ts
                    rbot = max(rtop + ts, round(bottom / ts) * ts)
                    if rtop >= floor_y:
                        continue
                    key = (rx0, rtop, rx1, rbot, kind)
                    if key not in seen_s:
                        seen_s.add(key)
                        m_solids.append(MotifSolid(rx0, rtop, rx1, rbot, kind))

            # Pit span if any columns inside [start, end) lack ground.
            pit_cols = [cc for cc in range(start, end) if not has_ground[cc]]
            has_pit = bool(pit_cols)
            pit_x0 = float((min(pit_cols) - start) * ts) if has_pit else 0.0
            pit_x1 = float((max(pit_cols) - start + 1) * ts) if has_pit else 0.0

            # Relative enemy spawns.
            m_enemies: List[MotifEnemy] = []
            seen_e = set()
            for cc in range(start, end):
                for ex, ey, ew, eh, evx, etype, stomp in col_enemies[cc]:
                    rx = round((ex - origin_x) / 8.0) * 8.0
                    ry = round(ey / 4.0) * 4.0
                    ekey = (rx, ry, etype)
                    if ekey not in seen_e:
                        seen_e.add(ekey)
                        m_enemies.append(MotifEnemy(rx, ry, ew, eh, evx, etype, stomp))

            tags: List[str] = []
            if has_pit:
                tags.append("pit")
            if any(
                s.kind == "pipe" or (s.bottom >= floor_y - 2 and (s.bottom - s.top) >= 2 * ts)
                for s in m_solids
            ):
                tags.append("pipe")
            if any(
                s.kind in ("block", "question", "used") and s.bottom < floor_y - ts
                for s in m_solids
            ):
                tags.append("blocks")
            if len({s.top for s in m_solids if s.bottom >= floor_y - 2}) >= 2:
                tags.append("stairs")
            if m_enemies:
                tags.append("enemy")
            if not tags:
                tags.append("terrain")

            width_px = float(max(2, width_cols) * ts)
            sig = (
                width_px,
                has_pit,
                pit_x0,
                pit_x1,
                tuple(
                    (s.x0, s.top, s.x1, s.bottom, s.kind)
                    for s in sorted(m_solids, key=lambda s: (s.x0, s.top))
                ),
                len(m_enemies),
            )
            if sig not in seen_sigs and (has_pit or m_solids or m_enemies):
                seen_sigs.add(sig)
                motifs.append(
                    SMBMotif(
                        width=width_px,
                        has_pit=has_pit,
                        pit_x0=pit_x0,
                        pit_x1=pit_x1,
                        solids=m_solids,
                        enemies=m_enemies,
                        tags=tags,
                    )
                )
            last_end = end
        c = end

    return motifs, (gaps or [3, 4, 5, 6])


def _explore_building_levels(
    levels: Sequence[str] = BUILDING_LEVELS,
    frames_per_level: int = 2400,
    tile_size: int = 16,
    floor_y: float = 208.0,
) -> Tuple[ObservedDynamics, List[SMBMotif], List[int]]:
    """Run bounded exploratory play on allowed building levels (2-1, 3-1, 5-1)
    to identify enemy dynamics and extract local structural motifs."""
    from retroagi.domains.smb.domain import DOMAIN
    from retroagi.framework.agent import Agent

    dyn = ObservedDynamics(
        gravity=0.20,
        fastest=3.25,
        reach=8.0,
        wall_depth=2.0,
        ignored=("edge",),
        uncertainty_pad=True,
    )
    all_motifs: List[SMBMotif] = []
    all_gaps: List[int] = []

    for level in levels:
        world = DOMAIN.real_world(level)
        source = DOMAIN.source("memory", level)
        # Use the hand-written scripted explorer just to traverse terrain cleanly
        # during bounded Stage 1 interaction (zero policy training here).
        agent = Agent(source, DOMAIN.behaviour, DOMAIN.controller, DOMAIN.idle)
        world.reset()
        agent.reset(0, DOMAIN.modes[0])

        seen_solids: Dict[tuple, Tuple[float, float, float, float, str]] = {}
        seen_enemies: Dict[tuple, Tuple[float, float, float, float, float, str, bool]] = {}

        for _ in range(frames_per_level):
            st = source.read(world)
            if st is not None:
                dyn.observe(st.enemies + st.items, st.solids)
                for s in st.solids:
                    if s.kind == "edge":
                        continue
                    key = (
                        round(s.x0 / 4.0),
                        round(s.top / 4.0),
                        round(s.x1 / 4.0),
                        round(s.bottom / 4.0),
                        s.kind,
                    )
                    if key not in seen_solids:
                        seen_solids[key] = (
                            float(s.x0),
                            float(s.top),
                            float(s.x1),
                            float(s.bottom),
                            str(s.kind),
                        )
                for e in st.enemies:
                    if e.ref not in seen_enemies:
                        w = max(8.0, float(e.box[2] - e.box[0]))
                        h = max(8.0, float(e.box[3] - e.box[1]))
                        vx = float(e.vx) if abs(e.vx) >= 0.1 else -0.5
                        etype = str(e.type)
                        seen_enemies[e.ref] = (
                            float(e.box[0]),
                            float(e.box[1]),
                            w,
                            h,
                            vx,
                            etype,
                            bool(e.stompable),
                        )
            step = world.step(agent.step(st))
            if step.over:
                break
        world.close()
        dyn.came_out.clear()
        dyn.inside.clear()
        dyn.heading.clear()
        dyn.was_resting.clear()
        dyn._preds.clear()

        motifs, gaps = _extract_motifs_from_observations(
            list(seen_solids.values()),
            list(seen_enemies.values()),
            tile_size=tile_size,
            floor_y=floor_y,
        )
        all_motifs.extend(motifs)
        all_gaps.extend(gaps)

    return dyn, all_motifs, all_gaps


def distill_smb_world(
    levels: Sequence[str] = BUILDING_LEVELS,
    frames_per_level: int = 2400,
) -> DistilledSMBModel:
    """Run full Stage 1 AI world distillation for SMB from bounded interaction
    on ``levels`` (default: Worlds 2-1, 3-1, 5-1 only)."""
    self_motion, geom = _probe_self_motion_from_real_smb(levels[0])
    dyn, motifs, gaps = _explore_building_levels(
        levels=levels,
        frames_per_level=frames_per_level,
        tile_size=geom["tile_size"],
        floor_y=geom["floor_y"],
    )

    entity_dynamics = {str(k): asdict(v) for k, v in dyn.seen.items()}
    # Ensure a generic walker fallback exists for enemy spawns.
    if "walker" not in entity_dynamics:
        entity_dynamics["walker"] = (
            asdict(
                next(iter(dyn.seen.values()))
                if dyn.seen
                else ObservedDynamics().seen.setdefault("walker", None)
            )
            if dyn.seen
            else {"gravity": 0.20, "fastest": 3.25, "feet": 4.0}
        )

    return DistilledSMBModel(
        tile_size=int(geom["tile_size"]),
        floor_y=float(geom["floor_y"]),
        pit_y=240.0,
        body_width=float(geom["body_width"]),
        body_height=float(geom["body_height"]),
        self_motion=self_motion,
        entity_dynamics=entity_dynamics,
        motifs=motifs,
        gap_tiles=gaps[:32] if gaps else [3, 4, 5, 6],
    )


def verify_distilled_smb(model: DistilledSMBModel, level: str = "Level2-1") -> dict:
    """Measure 16-frame body-motion rollout agreement against real NES SMB
    (on allowed building level ``level``) and single-core simulation throughput."""
    from retroagi.domains.smb.domain import DOMAIN
    from retroagi.framework.self_motion import IdentifiedMotion

    world = DOMAIN.real_world(level)
    source = DOMAIN.source("memory", level)
    world.reset()
    source.reset()

    # Roll a 120-frame run + jump + land sequence in real NES SMB and compare
    # 16-frame open-loop predictions from IdentifiedMotion(model.self_motion).
    sched = [1] * 40 + [2] * 20 + [1] * 35 + [0] * 25
    real_states = []
    for act in sched:
        st = source.read(world)
        if st is None:
            world.step(0)
            continue
        real_states.append(
            (
                st.body[0],
                st.body[1],
                bool(st.grounded),
                st.motion.x_speed / 16.0,
                st.motion.y_speed + st.motion.y_force / 256.0,
                act,
            )
        )
        step = world.step(act)
        source.acted(act)
        if step.over:
            break
    world.close()

    errs_16 = []
    for start in range(5, max(6, len(real_states) - 17), 4):
        rx0, ry0, gr0, vx0, vy0, _ = real_states[start]
        prev_jump = real_states[start - 1][5] in (2, 4, 5)
        im = IdentifiedMotion(params=model.self_motion)
        im.sync(vx0, vy0, previous_jump=prev_jump, origin_y=ry0 + 20.0)
        px, py, pgr = rx0, ry0, gr0
        for k in range(16):
            direction, jump, run = ACTION_MAP[real_states[start + k][5]]
            dx, dy, jumped = im.advance(direction=direction, jump=jump, grounded=pgr, y=py, run=run)
            if jumped:
                pgr = False
            px += dx
            py += dy
            if py + model.body_height >= model.floor_y:
                py = model.floor_y - model.body_height
                pgr = True
                im.vertical_contact()
        tx, ty = real_states[start + 16][0], real_states[start + 16][1]
        errs_16.append(float(np.hypot(px - tx, py - ty)))

    # Throughput benchmark of compiled DistilledSMBWorld on one CPU core.
    sc = model.generate_level(0, "level")
    dw = DistilledSMBWorld(model, sc)
    t0 = time.perf_counter()
    n_steps = 50_000
    for i in range(n_steps):
        if dw.step(1 if (i % 45) < 35 else 2).over:
            dw.reset()
    dt = time.perf_counter() - t0
    fps = n_steps / max(dt, 1e-9)

    return {
        "rollouts": len(errs_16),
        "err16_mean_px": float(np.mean(errs_16)) if errs_16 else 0.0,
        "err16_within_4px": float(np.mean([e <= 4.0 for e in errs_16])) if errs_16 else 0.0,
        "fps": fps,
        "realtime_x": fps / 60.0,
    }


def distill_smb_fast_skill(
    n_levels: int = 160,
    dagger_levels: int = 100,
    hidden: int = 128,
    steps: int = 5500,
    seed: int = 7,
    vision_dr: bool = False,
) -> tuple:
    """Distill SMB's search-based jump planner (``planner.py``) purely inside
    Block SMB (with an on-policy DAgger round on states visited by the compiled
    skill itself) into a tiny pure-NumPy ``CompiledSkillPolicy`` predicting
    ``[feasible, pre_run, hold, direction]`` in a single O(1) pass from a 46-D
    local tile/pit/wall/enemy clearance strip (<0.03 ms/jump, zero search
    rollouts, zero PyTorch)."""
    from retroagi.framework.fast_skill import distill_fast_skill

    from .controller import Controller, smb_skill_features
    from .domain import DOMAIN

    rng = np.random.default_rng(seed)
    dom = DOMAIN.using(controller="search")
    X_rows = []
    Y_rows = []

    def _encode_plan(plan) -> list:
        if plan is None:
            return [-1.0, -0.8, 0.0, 1.0]
        pre_run = float(plan.pre_run)
        rest = plan.buttons[plan.pre_run :]
        hold = float(next((k for k, b in enumerate(rest) if b not in (2, 4, 5)), len(rest)))
        return [
            1.0,
            float(np.clip(pre_run / 14.0 - 1.0, -1.0, 1.0)),
            float(np.clip(hold / 11.0 - 1.0, -1.0, 1.0)),
            1.0 if plan.direction >= 0 else -1.0,
        ]

    def _collect(num_levels: int, seed_offset: int, roll_policy=None) -> None:
        for ep in range(num_levels):
            world = dom.practice((ep + seed_offset) * 17 + seed, "level")
            world.reset()
            src = dom.truth_source()
            chooser = dom.behaviour("speed_run" if ep % 2 == 0 else "max_points")
            if hasattr(chooser, "reset"):
                chooser.reset(ep + seed + seed_offset)
            ctrl = Controller(fast_skill=roll_policy)
            state = src.read(world)
            for _ in range(48):
                if state is None:
                    break
                cands = dom.space.candidates(state)
                jump_cands = [c.choice for c in cands if c.choice.verb == "jump"]
                if jump_cands:
                    sample_idx = rng.choice(
                        len(jump_cands), size=min(8, len(jump_cands)), replace=False
                    )
                    for j_i in sample_idx:
                        jc = jump_cands[int(j_i)]
                        probe = Controller()
                        probe.start(jc, state)
                        feat = smb_skill_features(state, jc, 0)
                        tgt = _encode_plan(probe.plan)
                        X_rows.append(feat)
                        Y_rows.append(tgt)
                        if vision_dr:
                            # Synthetic vision-DR copy: box jitter (~±2 px), velocity jitter,
                            # and occasional transient enemy feature dropout so fast_skill generalizes to --source vision!
                            noisy = feat.copy()
                            noisy += rng.normal(0.0, 0.035, size=feat.shape).astype(np.float32)
                            if rng.random() < 0.12:
                                noisy[16:22] = 0.0
                            X_rows.append(noisy)
                            Y_rows.append(tgt)

                choice = chooser.decide(state, ctrl.event, ctrl.choice)
                if choice is None:
                    break
                ctrl.start(choice, state)
                if ctrl.event is not None:
                    continue
                for _ in range(60):
                    action = ctrl.press(state)
                    if ctrl.event is not None:
                        break
                    step = world.step(action)
                    state = src.read(world)
                    if step.over:
                        break
                if step.over:
                    break

    # Round 1: expert search rollouts across speed_run + max_points.
    _collect(n_levels, seed_offset=0, roll_policy=None)

    def _fit(n_steps: int):
        X = np.asarray(X_rows, dtype=np.float32)
        Y = np.asarray(Y_rows, dtype=np.float32)
        return distill_fast_skill(
            X,
            Y,
            mode="continuous",
            hidden=hidden,
            steps=n_steps,
            batch_size=256,
            lr=3e-3,
            out_scale=1.0,
            seed=seed,
        )

    t0 = time.perf_counter()
    policy = _fit(max(2000, steps // 2))
    # Round 2 (DAgger): execute the compiled fast skill on fresh Block SMB levels,
    # query the exact search planner on every visited state, and refit!
    if dagger_levels > 0:
        _collect(dagger_levels, seed_offset=n_levels + 50, roll_policy=policy)
        policy = _fit(steps)
    train_s = time.perf_counter() - t0
    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.float32)
    pred = policy.forward(X)
    feas_acc = float(np.mean((pred[:, 0] >= -0.10) == (Y[:, 0] >= 0.0)))
    feas_mask = Y[:, 0] > 0.0
    pre_mae = (
        float(np.mean(np.abs((pred[feas_mask, 1] - Y[feas_mask, 1]) * 14.0)))
        if feas_mask.any()
        else 0.0
    )
    hold_mae = (
        float(np.mean(np.abs((pred[feas_mask, 2] - Y[feas_mask, 2]) * 11.0)))
        if feas_mask.any()
        else 0.0
    )
    sample = X[0]
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return policy, {
        "train_s": train_s,
        "samples": len(X),
        "feas_acc": feas_acc,
        "pre_run_mae_frames": pre_mae,
        "hold_mae_frames": hold_mae,
        "ms_per_step": ms_per_step,
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Distill a fast Block SMB world from bounded interaction on building levels"
    )
    parser.add_argument("--levels", nargs="+", default=list(BUILDING_LEVELS))
    parser.add_argument("--frames", type=int, default=2400)
    parser.add_argument("--output", default="artifacts/smb/distilled_world.json")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model = distill_smb_world(levels=args.levels, frames_per_level=args.frames)
    model.save(args.output)
    dt = time.perf_counter() - t0

    sm = model.self_motion
    print(f"Distilled Block SMB ({args.levels}, {dt:.1f}s) -> {args.output}")
    print(
        f"  Geometry: tile={model.tile_size} floor_y={model.floor_y} body=({model.body_width}x{model.body_height})"
    )
    print(
        f"  Self-motion: max_walk={sm.max_walk:.2f} max_run={sm.max_run:.2f} "
        f"accel_run={sm.accel_run:.4f} max_fall={sm.max_fall:.2f} regimes={len(sm.jump_regimes)}"
    )
    print(
        f"  Entity dynamics identified: {len(model.entity_dynamics)} types ({sorted(model.entity_dynamics)})"
    )
    print(
        f"  Extracted procedural motifs: {len(model.motifs)} local motifs, gap_tiles={sorted(set(model.gap_tiles))}"
    )

    stats = verify_distilled_smb(model, level=args.levels[0])
    print(
        f"  16-frame real-NES rollout verification ({stats['rollouts']} windows): "
        f"mean_err={stats['err16_mean_px']:.2f} px, within_4px={stats['err16_within_4px']*100:.1f}%"
    )
    print(
        f"  Compiled Distilled Block SMB speed: {stats['fps']:,.0f} fps ({stats['realtime_x']:,.0f}x real-time)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
