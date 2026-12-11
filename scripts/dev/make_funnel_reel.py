"""Generate a publication-grade multi-panel 3-Layer Error Rejection Funnel
visual showcase (``docs/assets/robotics_funnel_showcase.png``) and animated GIF
(``artifacts/reel/robotics_funnel.gif``) combining:
  - Panel 1: 7-DOF Franka Emika Panda front camera + self-supervised 2D keypoints
  - Panel 2: 7-DOF Franka Emika Panda side camera + 3D triangulated TCP/puck/goal
  - Panel 3: 12-DOF Unitree Go2 quadruped under SlipperyPush (22 N kicks + 20 ms delay)
  - Panel 4: Live Layer 2 macro-gait / Layer 3 SafetyShield & RLS torque-gain bars
"""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from retroagi.domains.franka_panda.domain import DOMAIN as FRANKA_DOMAIN
from retroagi.domains.unitree_go2.domain import DOMAIN as GO2_DOMAIN
from retroagi.framework.agent import Agent
from retroagi.framework.chooser import network_choosers


def _draw_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, rgb) -> None:
    h, w, _ = img.shape
    x0, x1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
    y0, y1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = rgb


def _upsample(img: np.ndarray, size: int = 160) -> np.ndarray:
    h, w = img.shape[:2]
    if h == size and w == size:
        return img.copy()
    ys = np.linspace(0, h - 1, size).astype(np.int32)
    xs = np.linspace(0, w - 1, size).astype(np.int32)
    return img[np.ix_(ys, xs)].copy()


def _render_telemetry_panel(
    h: int,
    w: int,
    franka_scales: np.ndarray,
    go2_scales: np.ndarray,
    franka_dist_cm: float,
    go2_x_m: float,
    estop_ok: bool,
) -> np.ndarray:
    canvas = np.full((h, w, 3), 20, dtype=np.uint8)
    # Top half: 7-ch Franka RLS scales around 1.0
    mid1 = h // 4
    _draw_rect(canvas, 6, mid1, w - 6, mid1 + 1, (70, 75, 90))
    bw1 = max(6, (w - 20) // max(1, len(franka_scales)))
    for i, sc in enumerate(franka_scales):
        bh = int(np.clip((sc - 0.5) * 45.0, 2, h // 2 - 14))
        x0 = 10 + i * bw1
        _draw_rect(canvas, x0, h // 2 - 8 - bh, x0 + bw1 - 3, h // 2 - 8, (70, 200, 240))

    # Bottom half: 12-ch Go2 RLS scales around 1.0
    mid2 = (3 * h) // 4
    _draw_rect(canvas, 6, mid2, w - 6, mid2 + 1, (70, 75, 90))
    bw2 = max(4, (w - 20) // max(1, len(go2_scales)))
    for i, sc in enumerate(go2_scales):
        bh = int(np.clip((sc - 0.5) * 45.0, 2, h // 2 - 14))
        x0 = 10 + i * bw2
        _draw_rect(canvas, x0, h - 8 - bh, x0 + bw2 - 2, h - 8, (90, 225, 145))

    # Top status badge (green = SafetyShield nominal, red = E-stop)
    badge = (55, 220, 110) if estop_ok else (235, 65, 65)
    _draw_rect(canvas, 6, 6, w - 6, 12, badge)
    # Progress indicator bars along right margin
    p_f = int(np.clip((25.0 - franka_dist_cm) / 20.0, 0.05, 1.0) * (h // 2 - 20))
    _draw_rect(canvas, w - 8, h // 2 - 8 - p_f, w - 3, h // 2 - 8, (250, 185, 65))
    p_g = int(np.clip(go2_x_m / 2.5, 0.05, 1.0) * (h // 2 - 20))
    _draw_rect(canvas, w - 8, h - 8 - p_g, w - 3, h - 8, (250, 185, 65))
    return canvas


def main() -> int:
    sz = 160
    sep = np.full((sz, 4, 3), 235, dtype=np.uint8)

    dom_f = FRANKA_DOMAIN.using(controller="analytic")
    mc_f = network_choosers(dom_f, "artifacts/block_franka_panda/outcome_franka_1_1/outcome.pt")
    wf = dom_f.real_world("HardwareReal")
    wf.camera_size = sz
    wf.reset(seed=500)
    src_f = dom_f.source("memory")
    ag_f = Agent(src_f, mc_f, dom_f.controller, dom_f.idle)
    ag_f.reset(0, "push")

    dom_g = GO2_DOMAIN.using(controller="distilled")
    mc_g = network_choosers(dom_g, "artifacts/block_unitree_go2/outcome_go2_1_1/outcome.pt")
    wg = dom_g.real_world("SlipperyPush")
    wg.reset(seed=600)
    src_g = dom_g.source("memory")
    ag_g = Agent(src_g, mc_g, dom_g.controller, dom_g.idle)
    ag_g.reset(0, "trot")

    frames = []
    for t in range(90):
        if not wf.over:
            uf = ag_f.step(src_f.read(wf))
            wf.step(uf)
        if not wg.over:
            ug = ag_g.step(src_g.read(wg))
            wg.step(ug)
        if t % 2 == 0:
            f_front, f_side = wf.render_cameras()
            g_cam = wg.render(size=sz)
            f_sc = np.asarray(
                ag_f.controller.online.b_scales if ag_f.controller.online else np.ones(7),
                dtype=np.float64,
            )
            g_sc = np.asarray(
                ag_g.controller.online.b_scales if ag_g.controller.online else np.ones(12),
                dtype=np.float64,
            )
            tel = _render_telemetry_panel(
                sz,
                sz,
                f_sc,
                g_sc,
                wf.min_dist * 100.0,
                wg.x_pos,
                not (wf.shield.stats.estop_latched or wg.shield.stats.estop_latched),
            )
            row = np.concatenate(
                [
                    _upsample(f_front, sz),
                    sep,
                    _upsample(f_side, sz),
                    sep,
                    _upsample(g_cam, sz),
                    sep,
                    tel,
                ],
                axis=1,
            )
            frames.append(row)

    wf.close()
    wg.close()

    gif_path = Path("artifacts/reel/robotics_funnel.gif")
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(gif_path, frames, duration=0.06, loop=0)

    # Save a 2-row keyframe PNG strip (early vs mid-execution) into docs/assets/
    png_path = Path("docs/assets/robotics_funnel_showcase.png")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    hsep = np.full((4, frames[0].shape[1], 3), 235, dtype=np.uint8)
    strip = np.concatenate([frames[2], hsep, frames[min(len(frames) - 1, 28)]], axis=0)
    imageio.imwrite(png_path, strip)
    print(f"Saved {gif_path} ({len(frames)} frames) and {png_path} ({strip.shape})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
