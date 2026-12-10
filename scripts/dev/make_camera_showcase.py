"""Generate docs/assets/camera_physics_showcase.png: a side-by-side 3-panel
visual showcase of camera-only pixel-to-platonic continuous control across
Pendulum-v1, MuJoCo Reacher-v5 (overhead), and CartPole-v1.

Top row: live rendered RGB camera frames from the real environments.
Bottom row: discovered platonic kinematics extracted strictly from those raw
RGB pixels via framework/world_distill.py (zero CNNs, zero obs vector reads).
"""

import math
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from retroagi.domains.reacher.real import OVERHEAD_CAMERA_CONFIG
from retroagi.framework.world_distill import discover_visual_kinematics, extract_visual_kinematics

FONT = {
    "A": ["0110", "1001", "1111", "1001", "1001"],
    "B": ["1110", "1001", "1110", "1001", "1110"],
    "C": ["0111", "1000", "1000", "1000", "0111"],
    "D": ["1110", "1001", "1001", "1001", "1110"],
    "E": ["1111", "1000", "1110", "1000", "1111"],
    "F": ["1111", "1000", "1110", "1000", "1000"],
    "G": ["0111", "1000", "1011", "1001", "0111"],
    "H": ["1001", "1001", "1111", "1001", "1001"],
    "I": ["111", "010", "010", "010", "111"],
    "J": ["0011", "0001", "0001", "1001", "0110"],
    "K": ["1001", "1010", "1100", "1010", "1001"],
    "L": ["1000", "1000", "1000", "1000", "1111"],
    "M": ["10001", "11011", "10101", "10001", "10001"],
    "N": ["1001", "1101", "1011", "1001", "1001"],
    "O": ["0110", "1001", "1001", "1001", "0110"],
    "P": ["1110", "1001", "1110", "1000", "1000"],
    "Q": ["0110", "1001", "1001", "1011", "0111"],
    "R": ["1110", "1001", "1110", "1010", "1001"],
    "S": ["0111", "1000", "0110", "0001", "1110"],
    "T": ["111", "010", "010", "010", "010"],
    "U": ["1001", "1001", "1001", "1001", "0110"],
    "V": ["1001", "1001", "1001", "0110", "0110"],
    "W": ["10001", "10001", "10101", "11011", "10001"],
    "X": ["1001", "1001", "0110", "1001", "1001"],
    "Y": ["1001", "1001", "0110", "0010", "0010"],
    "Z": ["1111", "0001", "0110", "1000", "1111"],
    "=": ["000", "111", "000", "111", "000"],
    "/": ["001", "001", "010", "100", "100"],
    "0": ["0110", "1001", "1001", "1001", "0110"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["1110", "0001", "0110", "1000", "1111"],
    "3": ["1110", "0001", "0110", "0001", "1110"],
    "4": ["1001", "1001", "1111", "0001", "0001"],
    "5": ["1111", "1000", "1110", "0001", "1110"],
    "6": ["0111", "1000", "1110", "1001", "0110"],
    "7": ["1111", "0001", "0010", "0100", "0100"],
    "8": ["0110", "1001", "0110", "1001", "0110"],
    "9": ["0110", "1001", "0111", "0001", "1110"],
    "-": ["000", "000", "111", "000", "000"],
    ".": ["0", "0", "0", "0", "1"],
    " ": ["00", "00", "00", "00", "00"],
    "(": ["01", "10", "10", "10", "01"],
    ")": ["10", "01", "01", "01", "10"],
    ":": ["0", "1", "0", "1", "0"],
    "+": ["000", "010", "111", "010", "000"],
}


def draw_text(img: np.ndarray, text: str, x: int, y: int, color=(235, 240, 250), scale: int = 2) -> None:
    cx = x
    for ch in text.upper():
        glyph = FONT.get(ch, FONT[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    img[y + ry * scale : y + (ry + 1) * scale, cx + rx * scale : cx + (rx + 1) * scale] = color
        cx += (len(glyph[0]) + 1) * scale


def resize_nn(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    ys = np.linspace(0, img.shape[0] - 1, out_h).astype(np.int32)
    xs = np.linspace(0, img.shape[1] - 1, out_w).astype(np.int32)
    return img[np.ix_(ys, xs)]


def draw_line(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float, color, thickness: int = 3) -> None:
    h, w, _ = canvas.shape
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
    for i in range(steps + 1):
        t = i / steps
        x = int(round(x0 + t * (x1 - x0)))
        y = int(round(y0 + t * (y1 - y0)))
        r = thickness // 2
        y_lo, y_hi = max(0, y - r), min(h, y + r + 1)
        x_lo, x_hi = max(0, x - r), min(w, x + r + 1)
        canvas[y_lo:y_hi, x_lo:x_hi] = color


def draw_circle(canvas: np.ndarray, cx: float, cy: float, radius: int, color) -> None:
    h, w, _ = canvas.shape
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    canvas[mask] = color


def _platonic_bg(h: int, w: int) -> np.ndarray:
    c = np.full((h, w, 3), (14, 18, 28), dtype=np.uint8)
    # Subtle coordinate grid
    for gx in range(0, w, 24):
        c[:, gx] = (24, 30, 44)
    for gy in range(0, h, 24):
        c[gy, :] = (24, 30, 44)
    return c


def capture_pendulum(pw: int, ph: int):
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    frames = []
    env.reset(seed=3)
    for t in range(28):
        frames.append(env.render())
        env.step(np.array([1.8 if t < 14 else -1.8], dtype=np.float32))
    spec = discover_visual_kinematics(frames, kind="rotary_1link")
    env.reset(seed=7)
    for _ in range(10):
        env.step(np.array([1.5], dtype=np.float32))
    raw = np.asarray(env.render(), dtype=np.uint8)
    env.close()

    kin = extract_visual_kinematics(raw, spec)
    th = kin["theta"]
    plat = _platonic_bg(ph, pw)
    cx, cy = pw * 0.5, ph * 0.5
    L = min(pw, ph) * 0.36
    # Draw dashed upright reference axis
    draw_line(plat, cx, cy, cx, cy - L * 1.1, (60, 75, 100), thickness=1)
    # Draw discovered rod (theta=0 is UP, CCW positive -> x = cx - L*sin(th), y = cy - L*cos(th))
    ex = cx - L * math.sin(th)
    ey = cy - L * math.cos(th)
    draw_line(plat, cx, cy, ex, ey, (240, 88, 92), thickness=6)
    draw_circle(plat, cx, cy, 7, (230, 235, 245))
    draw_circle(plat, ex, ey, 6, (255, 200, 90))
    draw_text(plat, f"TH={th:+.2f} RAD", 10, ph - 20, (170, 230, 255), scale=2)
    return "PENDULUM-V1", resize_nn(raw, ph, pw), plat


def capture_reacher(pw: int, ph: int):
    env = gym.make("Reacher-v5", render_mode="rgb_array", default_camera_config=OVERHEAD_CAMERA_CONFIG)
    frames = []
    for ep in range(4):
        env.reset(seed=ep * 11 + 3)
        for t in range(18):
            frames.append(env.render())
            env.step(np.array([1.0 if ep % 2 == 0 else -1.0, 0.5 * math.sin(t * 0.3)], dtype=np.float32))
    spec = discover_visual_kinematics(frames, kind="arm_2link", link_lengths=(0.10, 0.11))
    env.reset(seed=21)
    for _ in range(12):
        env.step(np.array([0.7, -0.5], dtype=np.float32))
    raw = np.asarray(env.render(), dtype=np.uint8)
    env.close()

    kin = extract_visual_kinematics(raw, spec)
    q1, q2 = kin["theta1"], kin["theta2"]
    tx, ty = kin["target_x"], kin["target_y"]
    l1, l2 = 0.10, 0.11
    plat = _platonic_bg(ph, pw)
    cx, cy = pw * 0.5, ph * 0.5
    sc = min(pw, ph) * 0.40 / 0.21
    # Workspace ring
    for a in range(0, 360, 6):
        ra = math.radians(a)
        px = int(cx + 0.21 * sc * math.cos(ra))
        py = int(cy - 0.21 * sc * math.sin(ra))
        if 0 <= px < pw and 0 <= py < ph:
            plat[py, px] = (50, 65, 90)
    ex = cx + l1 * sc * math.cos(q1)
    ey = cy - l1 * sc * math.sin(q1)
    fx = ex + l2 * sc * math.cos(q1 + q2)
    fy = ey - l2 * sc * math.sin(q1 + q2)
    gtx = cx + tx * sc
    gty = cy - ty * sc
    draw_line(plat, cx, cy, ex, ey, (65, 195, 235), thickness=6)
    draw_line(plat, ex, ey, fx, fy, (95, 235, 195), thickness=5)
    draw_circle(plat, cx, cy, 6, (230, 235, 245))
    draw_circle(plat, ex, ey, 5, (230, 235, 245))
    draw_circle(plat, fx, fy, 6, (255, 215, 80))
    draw_circle(plat, gtx, gty, 7, (245, 75, 95))
    dist_mm = math.hypot(kin["tip_x"] - tx, kin["tip_y"] - ty) * 1000.0
    draw_text(plat, f"D={dist_mm:.0f}MM", 10, ph - 20, (170, 230, 255), scale=2)
    return "MUJOCO REACHER-V5", resize_nn(raw, ph, pw), plat


def capture_cartpole(pw: int, ph: int):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    frames = []
    env.reset(seed=4)
    for t in range(25):
        frames.append(env.render())
        _, _, tm, tr, _ = env.step(1 if t < 12 else 0)
        if tm or tr:
            env.reset(seed=5)
    spec = discover_visual_kinematics(frames, kind="cart_pole")
    env.reset(seed=9)
    for _ in range(7):
        env.step(1)
    raw = np.asarray(env.render(), dtype=np.uint8)
    env.close()

    kin = extract_visual_kinematics(raw, spec)
    x_m, th = kin["x"], kin["theta"]
    plat = _platonic_bg(ph, pw)
    track_y = int(ph * 0.72)
    draw_line(plat, 16, track_y, pw - 16, track_y, (75, 90, 115), thickness=2)
    cart_x = pw * 0.5 + x_m * (pw / 4.8)
    c_x0, c_x1 = int(cart_x - 22), int(cart_x + 22)
    plat[track_y - 12 : track_y + 12, max(0, c_x0) : min(pw, c_x1)] = (90, 165, 250)
    L = ph * 0.44
    px = cart_x + L * math.sin(th)
    py = track_y - L * math.cos(th)
    draw_line(plat, cart_x, track_y, px, py, (245, 185, 95), thickness=6)
    draw_circle(plat, cart_x, track_y, 6, (235, 240, 250))
    draw_circle(plat, px, py, 5, (245, 95, 95))
    draw_text(plat, f"X={x_m:+.2f} TH={th:+.2f}", 10, ph - 20, (170, 230, 255), scale=2)
    return "CARTPOLE-V1", resize_nn(raw, ph, pw), plat


def main() -> int:
    pw, ph = 240, 200
    pad = 14
    header_h = 34
    row_label_w = 24
    panels = [capture_pendulum(pw, ph), capture_reacher(pw, ph), capture_cartpole(pw, ph)]
    n = len(panels)
    W = row_label_w + pad + n * (pw + pad)
    H = header_h + 2 * ph + 3 * pad + 18
    canvas = np.full((H, W, 3), (10, 13, 20), dtype=np.uint8)

    for i, (title, raw_img, plat_img) in enumerate(panels):
        x0 = row_label_w + pad + i * (pw + pad)
        draw_text(canvas, title, x0 + 6, 10, (235, 242, 255), scale=2)
        y_top = header_h
        y_bot = header_h + ph + pad
        canvas[y_top : y_top + ph, x0 : x0 + pw] = raw_img
        canvas[y_bot : y_bot + ph, x0 : x0 + pw] = plat_img

    draw_text(canvas, "RAW CAMERA RGB (TOP) VS DISCOVERED PLATONIC KINEMATICS (BOTTOM) - ZERO CNN / ZERO OBS", 18, H - 16, (150, 175, 210), scale=1)

    out = Path("docs/assets/camera_physics_showcase.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out, canvas)
    print(f"Wrote {out} ({canvas.shape[1]}x{canvas.shape[0]}, {out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
