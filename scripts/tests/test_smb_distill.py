"""Tests for Phase 4 SMB AI World Distillation (distill.py & distilled_world.py)
and learned self-motion wiring (--use world=distilled --use motion=learned)."""

from pathlib import Path
import time

from retroagi.domains.smb.distill import BUILDING_LEVELS, verify_distilled_smb
from retroagi.domains.smb.distilled_world import DistilledSMBModel, DistilledSMBSource, DistilledSMBWorld
from retroagi.framework import registry
from retroagi.framework.interfaces import Practice, Step

DISTILLED_PATH = Path("artifacts/smb/distilled_world.json")


def test_distilled_smb_artifact_recovers_kinematics_motifs_and_speed(tmp_path: Path):
    assert DISTILLED_PATH.exists(), "Run `python -m retroagi.domains.smb.distill` first"
    model = DistilledSMBModel.load(DISTILLED_PATH)

    assert model.tile_size == 16
    assert model.floor_y == 208.0
    assert abs(model.self_motion.max_walk - 1.5) < 0.1
    assert abs(model.self_motion.max_run - 2.5) < 0.1
    assert len(model.motifs) >= 5
    # Every motif is strictly a short local piece (<= 10 tiles), never a whole real level.
    assert all(m.width <= 10 * model.tile_size for m in model.motifs)
    # Only building levels are used for distillation (never 1-1, 4-1, 6-1, 7-1, 8-1).
    assert set(BUILDING_LEVELS) == {"Level2-1", "Level3-1", "Level5-1"}

    # Procedural recombination produces distinct random levels per seed.
    sc0 = model.generate_level(0, "level")
    sc1 = model.generate_level(1, "level")
    assert sc0["solids"] != sc1["solids"]

    # Save / reload round-trip.
    out = tmp_path / "distilled_smb.json"
    model.save(out)
    assert DistilledSMBModel.load(out).to_dict() == model.to_dict()

    # Compiled DistilledBlockSMB runs well over 6,000 fps (> 100x real-time even under load).
    world = DistilledSMBWorld(model, sc0)
    t0 = time.perf_counter()
    for i in range(10_000):
        if world.step(1 if (i % 45) < 35 else 2).over:
            world.reset()
    fps = 10_000 / max(time.perf_counter() - t0, 1e-9)
    assert fps > 6_000, f"too slow: {fps:.0f} fps"


def test_distilled_smb_matches_real_nes_within_4px_over_16_frames():
    model = DistilledSMBModel.load(DISTILLED_PATH)
    stats = verify_distilled_smb(model, level="Level2-1")
    assert stats["rollouts"] >= 10
    assert stats["err16_mean_px"] < 2.5
    assert stats["err16_within_4px"] >= 0.90


def test_smb_domain_supports_distilled_world_and_learned_motion():
    domain = registry.load("smb").using(world="distilled", dynamics="learned", motion="learned")
    assert domain.chosen["world"] == "distilled"
    assert domain.chosen["motion"] == "learned"

    world = domain.practice(7, "level")
    assert isinstance(world, DistilledSMBWorld) and isinstance(world, Practice)
    source = domain.truth_source()
    assert isinstance(source, DistilledSMBSource)

    world.reset()
    state = source.read(world)
    assert state.decidable
    options = domain.space.candidates(state)
    assert options

    ctrl = domain.controller()
    assert ctrl.motion_table is not None and len(ctrl.motion_table) == 22
    ctrl.start(options[0].choice, state)
    saved = world.snapshot()
    assert isinstance(world.step(ctrl.press(state)), Step)
    world.restore(saved)
    assert source.read(world).body == state.body


def test_distilled_smb_noisy_vision_dr_is_snapshot_safe():
    domain = registry.load("smb").using(world="distilled", sim="noisy")
    world = domain.practice(11, "level")
    source = domain.truth_source()
    assert isinstance(source, DistilledSMBSource) and source.noisy is True

    world.reset()
    s0 = source.read(world)
    saved = world.snapshot()
    world.step(1)
    world.restore(saved)
    # Deterministic per-(world.seed, world.frame) noise makes snapshot/restore exact.
    assert source.read(world).body == s0.body
