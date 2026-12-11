"""Unified domain-agnostic benchmark scorecard (zero domain imports).

Dynamically loads any registered domains through ``retroagi.framework.registry``,
measures Stage 1 compiled block-world throughput (FPS & real-time factor),
compiled pure-NumPy fast-skill latency (ms/step), and optional Stage 2 zero-shot
real-environment transfer across both default and distilled fast-skill
controllers, and writes a reproducible JSON + Markdown summary."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import registry
from .agent import Agent, play
from .chooser import network_choosers

# Default real-time simulation rates (Hz), evaluation levels, sources, frame budgets,
# and known local outcome-network checkpoints (all optional; missing checkpoints or
# optional simulators are skipped cleanly with zero domain imports).
DOMAIN_DEFAULTS: Dict[str, dict] = {
    "mountain_car": {
        "hz": 60.0,
        "level": "Standard",
        "source": "memory",
        "frames": 200,
        "model": "artifacts/block_mountain_car/outcome_mc_2/outcome.pt",
        "fast_skill": "artifacts/mountain_car/fast_skill.json",
    },
    "pendulum": {
        "hz": 20.0,
        "level": "Standard",
        "source": "memory",
        "frames": 210,
        "model": "artifacts/block_pendulum/outcome_pend_1_1/outcome.pt",
        "fast_skill": "artifacts/pendulum/fast_skill.json",
    },
    "reacher": {
        "hz": 50.0,
        "level": "Standard",
        "source": "memory",
        "frames": 60,
        "model": "artifacts/block_reacher/outcome_reach_1_1/outcome.pt",
        "fast_skill": "artifacts/reacher/fast_skill.json",
    },
    "hopper": {
        "hz": 125.0,
        "level": "Standard",
        "source": "memory",
        "frames": 300,
        "model": "artifacts/block_hopper/outcome_hop_1_1/outcome.pt",
        "fast_skill": "artifacts/hopper/fast_skill.json",
    },
    "half_cheetah": {
        "hz": 20.0,
        "level": "Standard",
        "source": "memory",
        "frames": 250,
        "model": "artifacts/block_half_cheetah/outcome_cheetah_3_1/outcome.pt",
        "fast_skill": "artifacts/half_cheetah/fast_skill.json",
    },
    "walker2d": {
        "hz": 125.0,
        "level": "Standard",
        "source": "memory",
        "frames": 300,
        "model": "artifacts/block_walker2d/outcome_walk_1_1/outcome.pt",
        "fast_skill": "artifacts/walker2d/fast_skill.json",
    },
    "ant": {
        "hz": 20.0,
        "level": "Standard",
        "source": "memory",
        "frames": 500,
        "model": "artifacts/block_ant/outcome_ant_1_1/outcome.pt",
        "fast_skill": "artifacts/ant/fast_skill.json",
    },
    "humanoid": {
        "hz": 66.7,
        "level": "Standard",
        "source": "memory",
        "frames": 500,
        "model": "artifacts/block_humanoid/outcome_hum_1_1/outcome.pt",
        "fast_skill": "artifacts/humanoid/fast_skill.json",
    },
    "pusher": {
        "hz": 20.0,
        "level": "Standard",
        "source": "memory",
        "frames": 100,
        "model": "artifacts/block_pusher/outcome_push_1_1/outcome.pt",
        "fast_skill": "artifacts/pusher/fast_skill.json",
    },
    "franka_panda": {
        "hz": 50.0,
        "level": "Standard",
        "source": "memory",
        "frames": 100,
        "model": "artifacts/block_franka_panda/outcome_franka_1_2/outcome.pt",
        "fast_skill": "artifacts/franka_panda/fast_skill.json",
    },
    "unitree_go2": {
        "hz": 50.0,
        "level": "Standard",
        "source": "memory",
        "frames": 250,
        "model": "artifacts/block_unitree_go2/outcome_go2_1_2/outcome.pt",
        "fast_skill": "artifacts/unitree_go2/fast_skill.json",
    },
    "bimanual_franka": {
        "hz": 50.0,
        "level": "Handover",
        "source": "memory",
        "frames": 400,
        "model": "artifacts/block_bimanual_franka/outcome_bimanual_2_2/outcome.pt",
        "fast_skill": "artifacts/bimanual_franka/pick_skill.json",
    },
    "mobile_manipulator": {
        "hz": 50.0,
        "level": "FetchDeliver",
        "source": "memory",
        "frames": 440,
        "model": "artifacts/block_mobile_manipulator/outcome_mobmanip_5_2/outcome.pt",
        "fast_skill": "artifacts/bimanual_franka/pick_skill.json",
    },
    "breakout": {
        "hz": 30.0,
        "level": "Start",
        "source": "pixels",
        "frames": 4000,
        "wait_step": 3,
        "model": "artifacts/block_breakout/outcome_brk_1_1/outcome.pt",
        "fast_skill": "artifacts/breakout/fast_skill.json",
    },
    "freeway": {
        "hz": 30.0,
        "level": "Start",
        "source": "pixels",
        "frames": 4096,
        "wait_step": 3,
        "model": "artifacts/block_freeway/outcome_frw_1_1/outcome.pt",
        "fast_skill": "artifacts/freeway/fast_skill.json",
    },
    "space_invaders": {
        "hz": 15.0,
        "level": "Start",
        "source": "pixels",
        "frames": 2000,
        "wait_step": 5,
        "model": "artifacts/block_space_invaders/outcome_si_2_1/outcome.pt",
        "fast_skill": "artifacts/space_invaders/fast_skill.json",
    },
    "ms_pacman": {
        "hz": 15.0,
        "level": "Start",
        "source": "pixels",
        "frames": 1500,
        "wait_base": 68,
        "wait_step": 5,
        "model": "artifacts/block_ms_pacman/outcome_pac_1_1/outcome.pt",
        "fast_skill": "artifacts/ms_pacman/fast_skill.json",
    },
    "asterix": {
        "hz": 15.0,
        "level": "Start",
        "source": "pixels",
        "frames": 1500,
        "wait_step": 7,
        "model": "artifacts/block_asterix/outcome_ast_1_1/outcome.pt",
        "fast_skill": "artifacts/asterix/fast_skill.json",
    },
    "riverraid": {
        "hz": 15.0,
        "level": "Start",
        "source": "pixels",
        "frames": 1500,
        "wait_step": 5,
        "model": "artifacts/block_riverraid/outcome_rr_1_1/outcome.pt",
        "fast_skill": "artifacts/riverraid/fast_skill.json",
    },
    "pong": {
        "hz": 60.0,
        "level": "Start",
        "source": "pixels",
        "frames": 9500,
        "model": "data/outcome/outcome_pong1.pt",
        "fast_skill": "artifacts/pong/fast_skill.json",
        "use": ["world=distilled"],
    },
    "smb": {
        "hz": 60.0,
        "level": "Level1-1",
        "source": "memory",
        "frames": 4000,
        "model": "data/outcome/outcome_sided_20261117.pt",
        "fast_skill": "artifacts/smb/fast_skill.json",
    },
}


def benchmark_block_world(domain, n_steps: int = 10_000) -> float:
    """Measure compiled practice-world throughput in frames/second on 1 CPU core."""
    w = domain.practice(0, domain.practices[0])
    w.reset()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        if w.step(domain.idle).over:
            w.reset()
    dt = max(time.perf_counter() - t0, 1e-9)
    w.close()
    return float(n_steps / dt)


def benchmark_fast_skill(path: str, n_calls: int = 10_000) -> Optional[float]:
    """Measure pure-NumPy CompiledSkillPolicy single-step latency in ms/step."""
    from .fast_skill import CompiledSkillPolicy

    p = Path(path)
    if not p.exists():
        return None
    pol = CompiledSkillPolicy.load(p)
    x = np.zeros_like(pol.x_mean, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(n_calls):
        pol.act(x)
    return float((time.perf_counter() - t0) * 1000.0 / n_calls)


def eval_real(
    domain,
    model_path: str,
    level: str,
    source_kind: str,
    mode: str,
    runs: int,
    frames: int,
    wait_base: int = 0,
    wait_step: int = 0,
) -> dict:
    """Run ``runs`` zero-shot real-environment episodes (with optional
    non-aliased per-run start waits) and return mean ± std summary stats."""
    mc = network_choosers(domain, model_path)
    src = domain.source(source_kind, level)
    finished, scores, progresses, lens = 0, [], [], []
    for r in range(runs):
        w = domain.real_world(level)
        ag = Agent(src, mc, domain.controller, domain.idle)
        ag.reset(r, mode)
        wait = int(wait_base + r * wait_step)
        res = play(w, ag, frames, wait)
        finished += int(res["end"] == "finished")
        scores.append(float(w.score))
        progresses.append(float(w.progress))
        lens.append(int(res["frames"]))
        w.close()
    return {
        "runs": runs,
        "finished": finished,
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "max_score": float(np.max(scores)),
        "mean_progress": float(np.mean(progresses)),
        "mean_frames": float(np.mean(lens)),
    }


def run_scorecard(
    domains: List[str],
    *,
    runs: int = 4,
    block_steps: int = 10_000,
    eval_real_envs: bool = True,
) -> List[dict]:
    rows = []
    for name in domains:
        cfg = DOMAIN_DEFAULTS.get(name, {})
        base_use = list(cfg.get("use", []))
        domain = registry.load(name, base_use or None)
        hz = float(cfg.get("hz", 60.0))
        fps = benchmark_block_world(domain, n_steps=block_steps)
        skill_ms = benchmark_fast_skill(cfg["fast_skill"]) if "fast_skill" in cfg else None

        row = {
            "domain": name,
            "block_fps": round(fps, 1),
            "realtime_x": round(fps / hz, 1),
            "fast_skill_ms": round(skill_ms, 4) if skill_ms is not None else None,
            "real_default": None,
            "real_distilled_skill": None,
        }

        model_path = cfg.get("model")
        mode = cfg.get("mode") or domain.modes[0]
        w_base = int(cfg.get("wait_base", 0))
        w_step = int(cfg.get("wait_step", 0))
        if eval_real_envs and model_path and Path(model_path).exists():
            try:
                row["real_default"] = eval_real(
                    domain,
                    model_path,
                    cfg["level"],
                    cfg["source"],
                    mode,
                    runs,
                    int(cfg["frames"]),
                    wait_base=w_base,
                    wait_step=w_step,
                )
                if "controller" in domain.parts and "distilled" in domain.parts["controller"]:
                    dom_d = domain.using(controller="distilled")
                    d_model = cfg.get("distilled_model")
                    d_path = d_model if (d_model and Path(d_model).exists()) else model_path
                    row["real_distilled_skill"] = eval_real(
                        dom_d,
                        d_path,
                        cfg["level"],
                        cfg["source"],
                        mode,
                        runs,
                        int(cfg["frames"]),
                        wait_base=w_base,
                        wait_step=w_step,
                    )
            except Exception as exc:
                row["real_error"] = str(exc)
        rows.append(row)
    return rows


def format_markdown(rows: List[dict]) -> str:
    lines = [
        "| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        ms = f"`{r['fast_skill_ms']:.4f}`" if r["fast_skill_ms"] is not None else "—"

        def _fmt(d):
            if not d:
                return "—"
            std = d.get("std_score")
            sc = (
                f"{d['mean_score']:.1f}±{std:.1f}"
                if (std is not None and d["runs"] > 1)
                else f"{d['mean_score']:.1f}"
            )
            return f"fin `{d['finished']}/{d['runs']}` · score `{sc}` · `{d['mean_frames']:.0f}f`"

        lines.append(
            f"| `{r['domain']}` | `{r['block_fps']:,.0f}` | `{r['realtime_x']:,.0f}×` | {ms} | {_fmt(r['real_default'])} | {_fmt(r['real_distilled_skill'])} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unified multi-domain RetroAGI benchmark scorecard"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(DOMAIN_DEFAULTS.keys()),
    )
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--block-steps", type=int, default=10_000)
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = parser.parse_args(argv)

    rows = run_scorecard(
        args.domains,
        runs=args.runs,
        block_steps=args.block_steps,
        eval_real_envs=not args.skip_real,
    )
    print(format_markdown(rows))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
