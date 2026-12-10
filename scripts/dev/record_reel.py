"""Record side-by-side zero-shot visual demo clips (raw environment vs
discovered platonic state overlay) across RetroAGI domains.

Usage:
    python scripts/dev/record_reel.py --domains breakout freeway space_invaders --frames 300 --out-dir artifacts/reel
"""

import argparse
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np

from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.chooser import network_choosers
from retroagi.framework.scorecard import DOMAIN_DEFAULTS


def _draw_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, rgb) -> None:
    h, w, _ = img.shape
    x0, x1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
    y0, y1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = rgb


def _render_platonic(domain_name: str, state, h: int, w: int) -> np.ndarray:
    """Render a clean pure-NumPy platonic block-world visualization of ``state``."""
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    if state is None:
        return canvas

    if domain_name == "breakout":
        # Draw playfield border, surviving 6x18 brick grid, paddle, and ball.
        _draw_rect(canvas, 0, 28, w, 32, (120, 120, 120))
        _draw_rect(canvas, 0, 28, 8, h, (120, 120, 120))
        _draw_rect(canvas, w - 8, 28, w, h, (120, 120, 120))
        colors = [(220, 70, 70), (220, 120, 50), (210, 165, 45), (170, 190, 50), (70, 180, 90), (70, 100, 220)]
        rows, cols = state.bricks.shape
        for r in range(rows):
            for c in range(cols):
                if state.bricks[r, c]:
                    x0 = 8 + int(c * (w - 16) / cols)
                    x1 = 8 + int((c + 1) * (w - 16) / cols) - 1
                    y0 = 57 + r * 6
                    _draw_rect(canvas, x0, y0, x1, y0 + 5, colors[r % len(colors)])
        px, pw = int(state.paddle_x), int(state.paddle_w)
        _draw_rect(canvas, px - pw // 2, 188, px + pw // 2, 193, (70, 220, 255))
        if state.ball_active:
            bx, by = int(state.ball_x), int(state.ball_y)
            _draw_rect(canvas, bx - 2, by - 2, bx + 3, by + 3, (255, 255, 255))
    elif domain_name == "freeway":
        # Draw 10 traffic lanes, every discovered vehicle, and the chicken.
        for li, cars in enumerate(state.lane_cars):
            ly = 27 + li * 16
            _draw_rect(canvas, 0, ly + 10, w, ly + 11, (45, 45, 55))
            col = (230, 90, 90) if li < 5 else (90, 170, 240)
            for cx, cw in cars:
                _draw_rect(canvas, int(cx - cw / 2), ly, int(cx + cw / 2), ly + 9, col)
        ay = int(state.agent_y)
        _draw_rect(canvas, 44, ay - 3, 50, ay + 4, (252, 252, 84))
    elif domain_name == "space_invaders":
        _draw_rect(canvas, 0, 195, w, 199, (80, 140, 60))
        for ax, ay in state.aliens:
            _draw_rect(canvas, int(ax) - 4, int(ay) - 3, int(ax) + 4, int(ay) + 3, (170, 200, 50))
        for bx, by in state.enemy_bullets:
            _draw_rect(canvas, int(bx) - 1, int(by) - 3, int(bx) + 2, int(by) + 4, (255, 80, 80))
        if state.player_bullet is not None:
            bx, by = state.player_bullet
            _draw_rect(canvas, int(bx) - 1, int(by) - 4, int(bx) + 2, int(by) + 4, (255, 255, 255))
        px = int(state.player_x)
        _draw_rect(canvas, px - 6, 186, px + 6, 193, (70, 220, 100))
    elif domain_name == "ms_pacman":
        # Draw surviving pellets (grid), 4 ghosts, and Ms. Pac-Man.
        gh, gw = state.pellets.shape
        cw = max(1, w // gw)
        ch = max(1, 172 // gh)
        _draw_rect(canvas, 0, 0, w, 172, (28, 22, 65))
        for r in range(gh):
            for c in range(gw):
                if state.pellets[r, c]:
                    cx = int((c + 0.5) * w / gw)
                    cy = int((r + 0.5) * 172 / gh)
                    _draw_rect(canvas, cx - 1, cy - 1, cx + 1, cy + 1, (235, 150, 140))
        ghost_cols = [(220, 60, 60), (230, 110, 210), (80, 200, 180), (235, 150, 60)]
        for idx, (gx, gy) in enumerate(state.ghosts):
            col = ghost_cols[idx % len(ghost_cols)]
            _draw_rect(canvas, int(gx) - 3, int(gy) - 4, int(gx) + 4, int(gy) + 4, col)
        ax, ay = int(state.agent_x), int(state.agent_y)
        _draw_rect(canvas, ax - 4, ay - 4, ax + 4, ay + 4, (245, 210, 60))
    elif domain_name == "asterix":
        # Draw 8 horizontal lanes, red hazards, silver/gold collectibles, and Asterix.
        n_lanes = len(state.lane_objs)
        for li, objs in enumerate(state.lane_objs):
            ly = 29 + li * 16
            _draw_rect(canvas, 0, ly + 8, w, ly + 9, (45, 45, 65))
            for ox, okind in objs:
                col = (230, 80, 80) if okind < 0 else (210, 220, 235)
                _draw_rect(canvas, int(ox) - 4, ly, int(ox) + 4, ly + 7, col)
        ay = 29 + state.agent_lane * 16
        ax = int(state.agent_x)
        _draw_rect(canvas, ax - 4, ay, ax + 4, ay + 7, (245, 215, 60))
    elif domain_name == "riverraid":
        # Draw scrolling green riverbanks, blue river channel, fuel depots, enemies, and yellow jet.
        _draw_rect(canvas, 0, 10, w, 163, (80, 130, 50))
        slices = state.corridor
        for si, (lx, rx) in enumerate(slices):
            y1 = int(150 - si * 34)
            y0 = max(10, y1 - 36)
            _draw_rect(canvas, int(lx), y0, int(rx), y1, (36, 65, 175))
        for ox, oy, okind in state.objects:
            col = (230, 80, 80) if okind > 0 else (235, 200, 70)
            _draw_rect(canvas, int(ox) - 4, int(oy) - 4, int(ox) + 4, int(oy) + 4, col)
        ax = int(state.agent_x)
        _draw_rect(canvas, ax - 4, 146, ax + 4, 156, (250, 240, 80))
    else:
        # Generic 1-D bar chart of numeric state vector for continuous control / robotics domains.
        vec = getattr(state, "obs", None)
        if vec is not None:
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            n = max(1, len(v))
            bar_w = max(4, (w - 20) // n)
            mid = h // 2
            _draw_rect(canvas, 8, mid, w - 8, mid + 1, (80, 80, 90))
            for i, val in enumerate(v):
                bh = int(np.clip(val * 25.0, -mid + 12, mid - 12))
                x0 = 10 + i * bar_w
                if bh >= 0:
                    _draw_rect(canvas, x0, mid - bh, x0 + bar_w - 2, mid, (70, 210, 160))
                else:
                    _draw_rect(canvas, x0, mid, x0 + bar_w - 2, mid - bh, (230, 110, 80))
    return canvas


def record_domain(
    name: str,
    *,
    frames: int = 300,
    stride: int = 2,
    controller: str = "distilled",
    out_dir: Path = Path("artifacts/reel"),
) -> Path:
    cfg = DOMAIN_DEFAULTS[name]
    use = list(cfg.get("use", []))
    dom = registry.load(name, use or None)
    if "controller" in dom.parts and controller in dom.parts["controller"]:
        dom = dom.using(controller=controller)
    model_path = cfg["model"]
    mc = network_choosers(dom, model_path) if Path(model_path).exists() else dom.behaviour
    src = dom.source(cfg["source"], cfg["level"])
    w = dom.real_world(cfg["level"])
    ag = Agent(src, mc, dom.controller, dom.idle)
    w.reset()
    src.reset()
    ag.reset(0, dom.modes[0])

    imgs = []
    t0 = time.perf_counter()
    for t in range(frames):
        st = src.read(w)
        act = ag.step(st)
        step = w.step(act)
        raw = getattr(w, "screen", None)
        if raw is None and hasattr(w, "env"):
            try:
                raw = w.env.render()
            except Exception:
                raw = None
        if t % stride == 0:
            if raw is not None and isinstance(raw, np.ndarray) and raw.ndim == 3:
                h, ww, _ = raw.shape
                plat = _render_platonic(name, st, h, ww)
                sep = np.full((h, 4, 3), 240, dtype=np.uint8)
                imgs.append(np.concatenate([raw.astype(np.uint8), sep, plat], axis=1))
            else:
                imgs.append(_render_platonic(name, st, 210, 160))
        if step.over:
            break
    score = w.score
    w.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_{controller}.gif"
    imageio.mimsave(out_path, imgs, duration=0.05, loop=0)
    print(f"Recorded {out_path} ({len(imgs)} frames, score={score:.1f}, {time.perf_counter() - t0:.1f}s)")
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record side-by-side raw vs platonic zero-shot demo GIFs")
    parser.add_argument("--domains", nargs="+", default=["breakout", "freeway", "space_invaders"])
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--controller", default="distilled")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/reel"))
    args = parser.parse_args(argv)
    for d in args.domains:
        record_domain(d, frames=args.frames, stride=args.stride, controller=args.controller, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
