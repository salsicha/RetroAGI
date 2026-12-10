"""Tests for zero-code camera-to-ODE onboarding (Track 1), lifelong visual
rule refinement (Track 2), cross-domain multi-world OutcomeNetwork pretraining
& trunk transfer (Track 3), and framework CLI smoke checks (Track 4)."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np

from retroagi.framework.lifelong import VisualSurpriseMonitor, refine_interaction_world
from retroagi.framework.outcome_network import FIRST_PREDICTIONS, OutcomeConfig, OutcomeNetwork
from retroagi.framework.pretrain import load_pretrained_trunk, pretrain_shared_trunk
from retroagi.framework.world_distill import InteractionRuleSpec


def test_pretrain_module_has_zero_domain_imports():
    src = Path("retroagi/framework/pretrain.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "domains" not in alias.name, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "domains" not in node.module, f"Forbidden from-import {node.module}"


def test_zero_code_camera_onboarding_cartpole(tmp_path):
    from retroagi.framework.onboard import onboard_env

    rep = onboard_env(
        "CartPole-v1",
        steps=260,
        seed=0,
        out_path=tmp_path / "cartpole_cam.json",
        camera=True,
        train_stage2=True,
        train_steps=150,
        real_runs=2,
    )
    assert rep["modality"] == "camera_rgb_ode"
    assert rep["visual_kind"] == "cart_pole"
    assert rep["compiled_fps"] > 50_000.0
    # Synthesized LQR gain must have negative angle and angular velocity signs (push toward tilt).
    assert rep["lqr_gain"][2] < 0.0 and rep["lqr_gain"][3] < 0.0
    assert rep["stage2_zero_code"]["real_mean_score"] >= 200.0


def test_visual_surprise_monitor_and_rule_refinement():
    base = InteractionRuleSpec(
        background=np.zeros((210, 160, 3), dtype=np.uint8),
        lane_bands=[(24 + i * 20, 40 + i * 20) for i in range(8)],
        lane_speeds=[2.0] * 8,
        play_x_min=10,
        play_x_max=150,
        agent_rgb=(182.0, 182.0, 42.0),
        agent_speed_x=4.0,
        hazard_rgbs=[(210.0, 60.0, 60.0)],
        collectible_rgbs=[(60.0, 200.0, 60.0)],
        reward_value=50.0,
        object_width=10.0,
    )
    mon = VisualSurpriseMonitor(min_contradictions=3)
    # Normal contact matching rule does not trigger.
    assert not mon.observe_contact((60.0, 200.0, 60.0), predicted_kind=1, reward=50.0, died=False)
    assert mon.contradictions == 0
    # Polarity flip + novel cyan hazard triggers refinement cleanly.
    mon.observe_contact((60.0, 200.0, 60.0), predicted_kind=1, reward=0.0, died=True)
    mon.observe_contact((210.0, 60.0, 60.0), predicted_kind=-1, reward=50.0, died=False)
    trig = mon.observe_contact((40.0, 210.0, 220.0), predicted_kind=0, reward=0.0, died=True)
    assert trig and mon.contradictions == 3

    refined, stats = refine_interaction_world(base, list(mon.events))
    assert stats["flipped_to_hazard"] == 1
    assert stats["flipped_to_collectible"] == 1
    assert stats["added_novel"] == 1
    assert len(refined.hazard_rgbs) == 2
    assert len(refined.collectible_rgbs) == 1


def test_multi_world_shared_trunk_pretrain_and_cross_spec_load(tmp_path):
    from retroagi.framework import registry
    from retroagi.framework.sampling import sample as sample_one

    # Generate tiny synthetic shards for two domains with different ChoiceSpecs (pendulum & mountain_car).
    src_dirs = {}
    for dname in ("mountain_car", "pendulum"):
        dom = registry.load(dname)
        ddir = tmp_path / dname
        ddir.mkdir()
        for s in range(3):
            shard = sample_one(dom, s, dom.modes[0], kind=dom.practices[0], then=0)
            np.savez_compressed(ddir / f"s_{s:03d}.npz", **shard)
        src_dirs[dname] = str(ddir)

    cfg = OutcomeConfig(width=32, layers=2, heads=4, outputs=FIRST_PREDICTIONS)
    trunk_path = tmp_path / "shared_trunk.pt"
    info = pretrain_shared_trunk(src_dirs, config=cfg, steps=20, batch=64, out_path=trunk_path, seed=0)
    assert trunk_path.exists()
    assert set(info["source_domains"]) == {"mountain_car", "pendulum"}

    # Load shared trunk cleanly into a THIRD unseen domain with a completely different ChoiceSpec (reacher!).
    reacher = registry.load("reacher")
    target_model = OutcomeNetwork(reacher.space.spec, cfg)
    n_loaded = load_pretrained_trunk(target_model, trunk_path, device="cpu")
    assert n_loaded > 0


def test_framework_cli_help_smoke():
    for mod in ("onboard", "pipeline", "scorecard", "pretrain", "play", "practice", "sampling", "training"):
        res = subprocess.run(
            [sys.executable, "-m", f"retroagi.framework.{mod}", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{mod} --help failed: {res.stderr}"
