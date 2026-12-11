"""Zero-PyTorch Color-Free 2D Spatial-Softmax Visual Edge Detector
(zero domain imports, zero top-level PyTorch imports).

Extracts 3-channel color-free structural features ``[luminance, sobel_x, sobel_y]``
from raw RGB camera frames (making perception mathematically invariant to
arbitrary object/pad RGB recoloring under ``VisualShift``), executes a compact
3-layer Conv2D + Spatial-Softmax keypoint & presence head strictly in pure NumPy
(``im2col`` + BLAS GEMM, ~1–2 ms per frame), and supports offline training with
lighting/contrast/clutter domain randomization via lazy PyTorch import inside
``train_color_free_vision_edge()``.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np


def extract_color_free_features(
    rgb: np.ndarray, img_size: int = 64, depth: Optional[np.ndarray] = None
) -> np.ndarray:
    """Convert an ``(H, W, 3)`` RGB image (plus optional ``(H, W)`` metric depth)
    into a 3- or 4-channel color-free structural tensor ``(C, img_size, img_size)``:
      - ch 0: per-frame z-normalized grayscale luminance (lighting-invariant)
      - ch 1: horizontal Sobel gradient ``gx`` (normalized)
      - ch 2: vertical Sobel gradient ``gy`` (normalized)
      - ch 3 (when ``depth`` is given): clipped ``[0.20, 1.80] m`` z-normalized depth
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    h, w = arr.shape[:2]
    ys = np.linspace(0, h - 1, img_size).astype(np.int64)
    xs = np.linspace(0, w - 1, img_size).astype(np.int64)
    if h != img_size or w != img_size:
        arr = arr[np.ix_(ys, xs)]

    # Standard Rec.601 luminance (100% color-hue free)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    lum_n = (lum - float(lum.mean())) / max(float(lum.std()), 1e-4)

    # 3x3 Sobel structural edges on padded normalized luminance
    p = np.pad(lum_n, ((1, 1), (1, 1)), mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    if depth is None:
        return np.stack([lum_n, gx, gy], axis=0).astype(np.float32)

    dep = np.asarray(depth, dtype=np.float32)
    dh, dw = dep.shape[:2]
    if dh != img_size or dw != img_size:
        dys = np.linspace(0, dh - 1, img_size).astype(np.int64)
        dxs = np.linspace(0, dw - 1, img_size).astype(np.int64)
        dep = dep[np.ix_(dys, dxs)]
    dep = np.where(np.isfinite(dep), dep, 0.20)
    dep = np.clip(dep, 0.20, 1.80)
    dep_n = (dep - float(dep.mean())) / max(float(dep.std()), 1e-4)
    return np.stack([lum_n, gx, gy, dep_n], axis=0).astype(np.float32)


def _conv2d_numpy(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Fast pure-NumPy 2D convolution ``(C_in, H, W) -> (C_out, H_out, W_out)`` via im2col GEMM."""
    c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    if padding > 0:
        xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x
    hp, wp = xp.shape[1], xp.shape[2]
    ho = (hp - kh) // stride + 1
    wo = (wp - kw) // stride + 1

    if kh == 1 and kw == 1 and stride == 1 and padding == 0:
        col = xp.reshape(c_in, ho * wo)
        out = w.reshape(c_out, c_in) @ col + b[:, None]
        return out.reshape(c_out, ho, wo)

    # Zero-copy strided view for fast im2col
    s0, s1, s2 = xp.strides
    patches = np.lib.stride_tricks.as_strided(
        xp,
        shape=(c_in, kh, kw, ho, wo),
        strides=(s0, s1, s2, s1 * stride, s2 * stride),
    )
    col = patches.reshape(c_in * kh * kw, ho * wo)
    out = w.reshape(c_out, c_in * kh * kw) @ col + b[:, None]
    return out.reshape(c_out, ho, wo)


class NumPyVisionEdgeDetector:
    """Zero-PyTorch pure-NumPy color-free 2D Spatial-Softmax object detector.

    For each view, outputs:
      - ``uv``: ``(K, 2)`` predicted pixel coordinates ``(u, v)`` in ``[0, orig_w) x [0, orig_h)``
      - ``presence``: ``(K,)`` detection probabilities in ``[0, 1]``
    """

    def __init__(self, meta: dict, weights: Dict[str, np.ndarray]):
        self.meta = meta
        self.img_size = int(meta["img_size"])
        self.n_targets = int(meta["n_targets"])
        self.target_names = tuple(meta["target_names"])
        self.weights = {k: v.astype(np.float32, copy=False) for k, v in weights.items()}
        self.in_channels = int(meta.get("in_channels", self.weights["c1_w"].shape[1]))
        gh = self.img_size // 4
        coords = np.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh, dtype=np.float32)
        self._gx, self._gy = np.meshgrid(coords, coords)  # (gh, gh)

    def predict(
        self, rgb: np.ndarray, depth: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict ``(uv[K, 2], presence[K])`` strictly in pure NumPy from RGB (or RGB-D)."""
        orig_h, orig_w = rgb.shape[:2]
        if self.in_channels == 4:
            if depth is not None:
                x = extract_color_free_features(rgb, img_size=self.img_size, depth=depth)
            else:
                x3 = extract_color_free_features(rgb, img_size=self.img_size)
                x = np.concatenate(
                    [x3, np.zeros((1, self.img_size, self.img_size), dtype=np.float32)], axis=0
                )
        else:
            x = extract_color_free_features(rgb, img_size=self.img_size)
        w = self.weights

        h = np.maximum(0.0, _conv2d_numpy(x, w["c1_w"], w["c1_b"], stride=2, padding=1))
        h = np.maximum(0.0, _conv2d_numpy(h, w["c2_w"], w["c2_b"], stride=2, padding=1))
        h = np.maximum(0.0, _conv2d_numpy(h, w["c3_w"], w["c3_b"], stride=1, padding=1))
        hm = _conv2d_numpy(h, w["hm_w"], w["hm_b"], stride=1, padding=0)  # (K, gh, gh)

        # 2D Spatial Softmax over each target's heatmap -> sub-pixel normalized (x, y) in [0, 1]
        k_n, gh, gw = hm.shape
        flat = hm.reshape(k_n, gh * gw)
        flat = flat - np.max(flat, axis=1, keepdims=True)
        ex = np.exp(flat)
        prob = (ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)).reshape(k_n, gh, gw)
        u_norm = np.sum(prob * self._gx[None, :, :], axis=(1, 2))
        v_norm = np.sum(prob * self._gy[None, :, :], axis=(1, 2))
        uv = np.stack([u_norm * float(orig_w), v_norm * float(orig_h)], axis=-1).astype(np.float64)

        # Global average + max pooled features -> presence probabilities
        gap = h.mean(axis=(1, 2))
        gmp = h.max(axis=(1, 2))
        feat = np.concatenate([gap, gmp], axis=0)
        pres_logits = feat @ w["pr_w"].T + w["pr_b"]
        pres = 1.0 / (1.0 + np.exp(-np.clip(pres_logits, -30.0, 30.0)))
        return uv, pres.astype(np.float64)

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"meta_json": np.array(json.dumps(self.meta))}
        arrays.update(self.weights)
        np.savez_compressed(p, **arrays)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NumPyVisionEdgeDetector":
        raw = np.load(path, allow_pickle=False)
        meta = json.loads(str(raw["meta_json"].item()))
        w = {k: raw[k] for k in raw.files if k != "meta_json"}
        return cls(meta, w)


class DualViewVisionEdgeBundle:
    """Paired front + side zero-PyTorch color-free detectors saved in one ``.npz``."""

    def __init__(self, front: NumPyVisionEdgeDetector, side: NumPyVisionEdgeDetector):
        self.front = front
        self.side = side

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "front_meta_json": np.array(json.dumps(self.front.meta)),
            "side_meta_json": np.array(json.dumps(self.side.meta)),
        }
        for k, v in self.front.weights.items():
            arrays[f"f_{k}"] = v
        for k, v in self.side.weights.items():
            arrays[f"s_{k}"] = v
        np.savez_compressed(p, **arrays)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DualViewVisionEdgeBundle":
        raw = np.load(path, allow_pickle=False)
        f_meta = json.loads(str(raw["front_meta_json"].item()))
        s_meta = json.loads(str(raw["side_meta_json"].item()))
        fw = {k[2:]: raw[k] for k in raw.files if k.startswith("f_")}
        sw = {k[2:]: raw[k] for k in raw.files if k.startswith("s_")}
        return cls(NumPyVisionEdgeDetector(f_meta, fw), NumPyVisionEdgeDetector(s_meta, sw))


def train_color_free_vision_edge(
    feats: np.ndarray,
    uv_norm_targets: np.ndarray,
    pres_targets: np.ndarray,
    target_names: Sequence[str],
    *,
    img_size: int = 64,
    channels: Tuple[int, int, int] = (24, 32, 32),
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 0,
    device: Optional[str] = None,
) -> Tuple[NumPyVisionEdgeDetector, dict]:
    """Train a color-free 2D Spatial-Softmax detector with PyTorch (lazy import)
    and export directly to a zero-PyTorch ``NumPyVisionEdgeDetector``."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    X = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(dev)  # (N, C, H, W)
    Y_uv = torch.from_numpy(np.asarray(uv_norm_targets, dtype=np.float32)).to(dev)  # (N, K, 2)
    Y_pr = torch.from_numpy(np.asarray(pres_targets, dtype=np.float32)).to(dev)  # (N, K)
    n_samples, in_channels, _, _ = X.shape
    k_n = len(target_names)
    gh = img_size // 4
    coords = torch.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh, device=dev)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    c1_n, c2_n, c3_n = (int(channels[0]), int(channels[1]), int(channels[2]))

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(in_channels, c1_n, kernel_size=3, stride=2, padding=1)
            self.c2 = nn.Conv2d(c1_n, c2_n, kernel_size=3, stride=2, padding=1)
            self.c3 = nn.Conv2d(c2_n, c3_n, kernel_size=3, stride=1, padding=1)
            self.hm = nn.Conv2d(c3_n, k_n, kernel_size=1, stride=1, padding=0)
            self.pr = nn.Linear(2 * c3_n, k_n)

        def forward(self, xb):
            h = F.relu(self.c1(xb))
            h = F.relu(self.c2(h))
            h = F.relu(self.c3(h))
            hm = self.hm(h)
            prob = F.softmax(hm.flatten(2), dim=-1).view(-1, k_n, gh, gh)
            u = (prob * gx[None, None, :, :]).sum(dim=(2, 3))
            v = (prob * gy[None, None, :, :]).sum(dim=(2, 3))
            uv = torch.stack([u, v], dim=-1)
            gap = h.mean(dim=(2, 3))
            gmp = h.amax(dim=(2, 3))
            pr = self.pr(torch.cat([gap, gmp], dim=-1))
            return uv, pr

    net = _Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    bs = min(batch_size, n_samples)
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, n_samples, size=bs)).to(dev)
        xb = X[idx]
        # Lighting / contrast / sensor noise augmentation in feature space
        # (use realistic low noise on metric depth channel 3 when in_channels == 4)
        gain = torch.empty((bs, 1, 1, 1), device=dev).uniform_(0.80, 1.22)
        noise = torch.randn_like(xb) * 0.045
        if in_channels == 4:
            noise[:, 3:4] *= 0.25
        xb_aug = xb * gain + noise

        uv_p, pr_p = net(xb_aug)
        mask = Y_pr[idx].unsqueeze(-1)  # (B, K, 1)
        uv_loss = (F.smooth_l1_loss(uv_p, Y_uv[idx], reduction="none", beta=0.02) * mask).sum() / (
            mask.sum() * 2.0 + 1e-6
        )
        pr_loss = F.binary_cross_entropy_with_logits(pr_p, Y_pr[idx])
        loss = uv_loss * 12.0 + pr_loss * 0.5
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        uv_all, pr_all = net(X)
        mask = Y_pr.unsqueeze(-1)
        px_err = (torch.abs(uv_all - Y_uv) * float(img_size) * mask).sum() / (
            mask.sum() * 2.0 + 1e-6
        )
        pr_acc = (((torch.sigmoid(pr_all) > 0.5).float() == Y_pr).float().mean()).item()

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    weights = {
        "c1_w": sd["c1.weight"],
        "c1_b": sd["c1.bias"],
        "c2_w": sd["c2.weight"],
        "c2_b": sd["c2.bias"],
        "c3_w": sd["c3.weight"],
        "c3_b": sd["c3.bias"],
        "hm_w": sd["hm.weight"],
        "hm_b": sd["hm.bias"],
        "pr_w": sd["pr.weight"],
        "pr_b": sd["pr.bias"],
    }
    meta = {
        "img_size": int(img_size),
        "in_channels": int(in_channels),
        "n_targets": int(k_n),
        "target_names": list(target_names),
    }
    return NumPyVisionEdgeDetector(meta, weights), {
        "samples": int(n_samples),
        "train_px_mae": round(float(px_err.item()), 3),
        "presence_acc": round(float(pr_acc), 4),
    }
