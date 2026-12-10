"""Generate a compact side-by-side raw-vs-platonic visual showcase strip
(docs/assets/platonic_showcase.png) across zero-RAM Atari domains."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.chooser import network_choosers
from retroagi.framework.scorecard import DOMAIN_DEFAULTS
from scripts.dev.record_reel import _render_platonic


def capture_pair(domain_name: str, target_frame: int = 120) -> np.ndarray:
    cfg = DOMAIN_DEFAULTS[domain_name]
    use = list(cfg.get("use", []))
    dom = registry.load(domain_name, use or None)
    if "controller" in dom.parts and "distilled" in dom.parts["controller"]:
        dom = dom.using(controller="distilled")
    model_path = cfg["model"]
    mc = network_choosers(dom, model_path) if Path(model_path).exists() else dom.behaviour
    src = dom.source(cfg["source"], cfg["level"])
    w = dom.real_world(cfg["level"])
    ag = Agent(src, mc, dom.controller, dom.idle)
    w.reset()
    src.reset()
    ag.reset(0, dom.modes[0])
    last_raw, last_st = None, None
    for t in range(target_frame):
        st = src.read(w)
        act = ag.step(st)
        step = w.step(act)
        if getattr(w, "screen", None) is not None:
            last_raw = w.screen.copy()
            last_st = st
        if step.over:
            break
    w.close()
    h, ww, _ = last_raw.shape
    plat = _render_platonic(domain_name, last_st, h, ww)
    sep = np.full((3, ww, 3), 235, dtype=np.uint8)
    # Stack vertically: top = raw RGB real game, bottom = discovered platonic world.
    return np.concatenate([last_raw.astype(np.uint8), sep, plat], axis=0)


def main() -> int:
    domains = [
        ("breakout", 150),
        ("freeway", 160),
        ("space_invaders", 140),
        ("ms_pacman", 180),
        ("asterix", 140),
        ("riverraid", 85),
    ]
    tiles = [capture_pair(d, f) for d, f in domains]
    h = tiles[0].shape[0]
    vsep = np.full((h, 4, 3), 235, dtype=np.uint8)
    cols = []
    for i, tile in enumerate(tiles):
        if i > 0:
            cols.append(vsep)
        cols.append(tile)
    strip = np.concatenate(cols, axis=1)
    out = Path("docs/assets/platonic_showcase.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out, strip)
    print(f"Wrote {out} ({strip.shape[1]}x{strip.shape[0]}, {out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
