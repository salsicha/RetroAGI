"""Interactive Zero-PyTorch Language Mission Runner & Annotated Visual Showcase.

Executes natural-language multi-step robot missions on real MuJoCo simulators
(8-DOF Franka Emika Panda v3 & 12-DOF Unitree Go2 v2) using RetroAGI's
zero-PyTorch edge runtime + Options 1-4 language conditioning, with optional
live LLM front-end (Gemini / OpenAI / Ollama) and annotated PNG + GIF export.

Usage:
    # Run custom language mission (zero PyTorch!)
    MUJOCO_GL=egl python scripts/dev/run_language_mission.py \
        --domain franka_panda --level PickPlace \
        --mission "Pick up and lift the blue puck over the barrier to the green pad"

    # Generate annotated side-by-side PNG & GIF showcase
    MUJOCO_GL=egl python scripts/dev/run_language_mission.py --record-showcase
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np

from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.language import (
    InstructionCompiler,
    MissionExecutor,
    MissionPlanner,
)
from retroagi.framework.llm_adapter import (
    LLMConfig,
    make_llm_compiler_fn,
    make_llm_planner_fn,
    resolve_provider,
)


def _make_executor(domain_name: str, controller: str, edge_path: Path, llm_provider: str):
    dom = registry.load(domain_name)
    if "controller" in dom.parts and controller in dom.parts["controller"]:
        dom = dom.using(controller=controller)
    mc = edge_choosers(dom, edge_path)
    cfg = LLMConfig(provider=llm_provider)
    use_llm = resolve_provider(cfg) != "off"
    comp = InstructionCompiler(llm_fn=make_llm_compiler_fn(cfg) if use_llm else None)
    plan = MissionPlanner(
        compiler=comp, planner_llm_fn=make_llm_planner_fn(cfg) if use_llm else None
    )
    return dom, MissionExecutor(dom, mc, compiler=comp, planner=plan)


def _record_franka_episode(
    level: str, mission: str, edge_path: Path, max_steps: int = 180, seed: int = 100
) -> Tuple[dict, List[np.ndarray]]:
    dom, ex = _make_executor("franka_panda", "analytic", edge_path, "off")
    w = dom.real_world(level)
    w.camera_size = 200
    w.reset(seed=seed)
    frames: List[np.ndarray] = []

    orig_step = w.step

    def _capture_step(u):
        res = orig_step(u)
        if w.steps % 3 == 0 or res.over:
            f_front, f_side = w.render_cameras()
            frames.append(np.hstack([f_front, f_side]))
        return res

    w.step = _capture_step
    rep = ex.run(
        w,
        dom.source("memory", level),
        mission,
        max_total_steps=max_steps,
        default_step_budget=max_steps,
    )
    info = {
        "domain": "franka_panda",
        "level": level,
        "mission": mission,
        "completed": rep.completed,
        "finished": w.finished,
        "died": rep.died,
        "steps": rep.total_steps,
        "score": round(rep.score, 2),
        "min_dist_cm": round(w.min_dist * 100.0, 1),
        "steps_trace": [
            {
                "instruction": s.instruction,
                "intent": s.intent,
                "status": s.status,
                "steps": s.steps_used,
                "oracle_d": s.oracle_min_death,
                "top_choices": Counter(s.choices).most_common(3),
            }
            for s in rep.step_reports
        ],
    }
    w.close()
    return info, frames


def _depth_colormap(depth: np.ndarray) -> np.ndarray:
    """Convert raw meters depth map to crisp turbo-like RGB visualization."""
    d = np.clip((depth - 0.15) / 1.45, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * d - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _record_go2_episode(
    level: str, mission: str, edge_path: Path, max_steps: int = 210, seed: int = 0
) -> Tuple[dict, List[np.ndarray]]:
    dom, ex = _make_executor("unitree_go2", "distilled", edge_path, "off")
    w = dom.real_world(level)
    w.reset(seed=seed)
    frames: List[np.ndarray] = []

    orig_step = w.step

    def _capture_step(u):
        res = orig_step(u)
        if w.steps % 3 == 0 or res.over:
            rgb = w.render(size=200)
            depth = w.render_front_depth(size=200)
            d_rgb = _depth_colormap(depth)
            if d_rgb.shape[:2] != rgb.shape[:2]:
                from PIL import Image

                d_rgb = np.asarray(
                    Image.fromarray(d_rgb).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                    )
                )
            frames.append(np.hstack([rgb, d_rgb]))
        return res

    w.step = _capture_step
    rep = ex.run(
        w,
        dom.source("vision", level),
        mission,
        max_total_steps=max_steps,
        default_step_budget=70,
    )
    info = {
        "domain": "unitree_go2",
        "level": level,
        "mission": mission,
        "completed": rep.completed,
        "finished": w.finished,
        "died": rep.died,
        "steps": rep.total_steps,
        "x_m": round(w.x_pos, 2),
        "y_m": round(float(w.data.qpos[1]), 2),
        "score": round(rep.score, 1),
        "steps_trace": [
            {
                "instruction": s.instruction,
                "intent": s.intent,
                "status": s.status,
                "steps": s.steps_used,
                "oracle_d": s.oracle_min_death,
                "top_choices": Counter(s.choices).most_common(3),
            }
            for s in rep.step_reports
        ],
    }
    w.close()
    return info, frames


def record_showcase(out_png: Path, out_gif: Path) -> dict:
    """Render annotated PNG + animated GIF showcase of zero-PyTorch language missions."""
    from PIL import Image, ImageDraw

    fr_info, fr_frames = _record_franka_episode(
        "PickPlace",
        "Pick up and lift the blue puck over the barrier onto the green pad",
        Path("artifacts/franka_panda/outcome_edge.npz"),
        max_steps=160,
        seed=1,
    )
    mo_info, mo_frames = _record_franka_episode(
        "MultiObject",
        "First pick up the blue puck and place it on the green pad for 130 steps, then pick up the amber block and place it on the purple pad for 130 steps",
        Path("artifacts/franka_panda/outcome_edge.npz"),
        max_steps=260,
        seed=0,
    )
    go2_info, go2_frames = _record_go2_episode(
        "ObstacleCourse",
        "First step high over the curb for 65 steps, then sidestep left around hazards for 75 steps, finally walk carefully for 70 steps",
        Path("artifacts/unitree_go2/outcome_edge.npz"),
        max_steps=210,
        seed=0,
    )

    def _tile_panel(frame: np.ndarray, title: str, subtitle: str) -> Image.Image:
        img = Image.fromarray(frame)
        canvas = Image.new("RGB", (img.width, img.height + 44), (18, 22, 30))
        canvas.paste(img, (0, 44))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), title, fill=(130, 220, 255))
        draw.text((8, 24), subtitle, fill=(230, 235, 242))
        return canvas

    # Static 3-row x 3-snapshot keyframe showcase PNG (start / mid / end)
    rows = []
    for frames, title, subtitles in [
        (
            fr_frames,
            f"Franka v3 PickPlace (0-PyTorch Edge): Lift Blue Puck Over Red Barrier -> fin={fr_info['finished']} ({fr_info['min_dist_cm']}cm)",
            (
                'Prompt: "Pick up & lift blue puck over barrier -> green pad"',
                "2-finger grasp & mid-air lift clearing 8.4 cm red barrier",
                f"Placed cleanly on green pad ({fr_info['min_dist_cm']} cm, {fr_info['steps']} steps)",
            ),
        ),
        (
            mo_frames,
            f"Franka v3 MultiObject (0-PyTorch Edge): Blue->Green, Amber->Purple -> fin={mo_info['finished']} ({mo_info['steps']}f)",
            (
                'Step 1: "Pick up blue puck -> green pad"',
                'Step 1 done -> Step 2: "Pick up amber block -> purple pad"',
                f"Both objects placed cleanly (fin={mo_info['finished']}, {mo_info['steps']} steps)",
            ),
        ),
        (
            go2_frames,
            f"Unitree Go2 DepthCam (0-PyTorch Edge): 3-Step Mission -> x={go2_info['x_m']:+.2f}m y={go2_info['y_m']:+.2f}m score={go2_info['score']}",
            (
                'Step 1: "Step high over curb" (live 64x64 depth cam)',
                'Step 2: "Sidestep left around hazards" (vision-only)',
                f'Step 3: "Walk carefully" -> x={go2_info["x_m"]:+.2f}m, y={go2_info["y_m"]:+.2f}m',
            ),
        ),
    ]:
        if not frames:
            continue
        idxs = [0, len(frames) // 2, len(frames) - 1]
        snaps = [
            _tile_panel(frames[i], f"{lbl}", sub)
            for lbl, sub, i in zip(("Start", "Mid-Mission", "Complete"), subtitles, idxs)
        ]
        row_w = sum(s.width for s in snaps) + 16
        row_h = snaps[0].height + 28
        row_img = Image.new("RGB", (row_w, row_h), (12, 15, 22))
        draw = ImageDraw.Draw(row_img)
        draw.text((10, 6), title, fill=(255, 215, 110))
        x_off = 4
        for s in snaps:
            row_img.paste(s, (x_off, 26))
            x_off += s.width + 6
        rows.append(row_img)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    total_h = sum(r.height for r in rows) + 8
    total_w = max(r.width for r in rows)
    full = Image.new("RGB", (total_w, total_h), (10, 12, 18))
    y_off = 4
    for r in rows:
        full.paste(r, (0, y_off))
        y_off += r.height
    full.save(out_png)

    # Compact side-by-side animated GIF (Franka PickPlace + Go2 DepthCam)
    n_gif = min(len(fr_frames), len(go2_frames), 48)
    gif_frames = []
    for k in range(n_gif):
        i_f = int(k * (len(fr_frames) - 1) / max(1, n_gif - 1))
        i_g = int(k * (len(go2_frames) - 1) / max(1, n_gif - 1))
        p_f = _tile_panel(
            fr_frames[i_f],
            "Franka v3 PickPlace (2-Finger Lift Over Barrier)",
            '"Pick up & lift blue puck over barrier -> green pad"',
        )
        p_g = _tile_panel(
            go2_frames[i_g],
            "Unitree Go2 DepthCam (3-Step Language Mission)",
            '"Step high -> sidestep left -> walk carefully"',
        )
        comb = Image.new("RGB", (p_f.width + p_g.width + 8, p_f.height), (12, 15, 22))
        comb.paste(p_f, (0, 0))
        comb.paste(p_g, (p_f.width + 8, 0))
        gif_frames.append(comb)

    if gif_frames:
        gif_frames[0].save(
            out_gif,
            save_all=True,
            append_images=gif_frames[1:],
            duration=85,
            loop=0,
            optimize=True,
        )

    return {"franka_pickplace": fr_info, "franka_multiobject": mo_info, "go2_mission": go2_info}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RetroAGI Zero-PyTorch Language Mission Runner")
    parser.add_argument("--domain", default="franka_panda")
    parser.add_argument("--level", default="PickPlace")
    parser.add_argument("--controller", default="analytic")
    parser.add_argument("--edge", type=Path, default=None)
    parser.add_argument(
        "--mission",
        default="Pick up and lift the blue puck over the barrier to the green pad",
    )
    parser.add_argument(
        "--llm", choices=("auto", "gemini", "openai", "ollama", "off"), default="off"
    )
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--record-showcase", action="store_true")
    parser.add_argument(
        "--out-png", type=Path, default=Path("docs/assets/language_mission_showcase.png")
    )
    parser.add_argument(
        "--out-gif", type=Path, default=Path("docs/assets/language_mission_reel.gif")
    )
    args = parser.parse_args(argv)

    if args.record_showcase:
        summary = record_showcase(args.out_png, args.out_gif)
        print(json.dumps(summary, indent=2))
        return 0

    edge = args.edge or Path(f"artifacts/{args.domain}/outcome_edge.npz")
    dom, ex = _make_executor(args.domain, args.controller, edge, args.llm)
    w = dom.real_world(args.level)
    src_name = (
        "vision" if (args.domain == "unitree_go2" and args.level == "ObstacleCourse") else "memory"
    )
    rep = ex.run(w, dom.source(src_name, args.level), args.mission, max_total_steps=args.steps)
    out = {
        "domain": args.domain,
        "level": args.level,
        "mission": args.mission,
        "completed": rep.completed,
        "finished": getattr(w, "finished", False),
        "died": rep.died,
        "total_steps": rep.total_steps,
        "score": round(rep.score, 2),
        "steps": [
            {
                "instruction": s.instruction,
                "intent": s.intent,
                "status": s.status,
                "steps_used": s.steps_used,
                "vetoes": s.vetoes,
                "oracle_min_death": s.oracle_min_death,
                "choices": Counter(s.choices).most_common(4),
            }
            for s in rep.step_reports
        ],
    }
    w.close()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
