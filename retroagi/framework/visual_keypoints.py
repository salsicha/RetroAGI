"""Self-supervised Spatial-Softmax Visual Keypoint Distiller (domain-agnostic,
zero domain imports).

Learns ``K`` 2D geometric keypoints ``kp_t in [-1, 1]^{K x 2}`` strictly from
unlabeled RGB video transition pairs ``(frame_t, frame_{t+1})`` via a
Transporter-style masked-source + target-keypoint-heatmap reconstruction
objective — ZERO state labels, ZERO simulator ``obs`` reads, ZERO hand-coded
color thresholds.

Once trained, the keypoint coordinates + finite-difference velocities
``z_t = [kp_t, (kp_t - kp_{t-1})/dt]`` feed directly into
``framework/world_distill.distill_hybrid_ode()`` to compile a >50,000 fps
pure-NumPy keypoint-space block world for arbitrary side-view/textured robots.
"""

import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .devices import select_device
from .world_distill import HybridODEModel, distill_hybrid_ode


def _resize_rgb(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """Fast pure-NumPy resize [H, W, 3] uint8 -> [3, size, size] float32 in [0, 1]."""
    arr = np.asarray(frame, dtype=np.float32)
    h, w = arr.shape[:2]
    if h != size or w != size:
        ys = np.linspace(0, h - 1, size).astype(np.int32)
        xs = np.linspace(0, w - 1, size).astype(np.int32)
        arr = arr[np.ix_(ys, xs)]
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def _spatial_softmax(heatmaps: torch.Tensor) -> torch.Tensor:
    """Differentiable 2D Spatial Softmax: [B, K, H, W] -> [B, K, 2] in [-1, 1]."""
    b, k, h, w = heatmaps.shape
    probs = F.softmax(heatmaps.reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
    xs = torch.linspace(-1.0, 1.0, w, device=heatmaps.device).view(1, 1, 1, w)
    ys = torch.linspace(-1.0, 1.0, h, device=heatmaps.device).view(1, 1, h, 1)
    ex = (probs * xs).sum(dim=(2, 3))
    ey = (probs * ys).sum(dim=(2, 3))
    return torch.stack([ex, ey], dim=-1)


def _gaussian_maps(kps: torch.Tensor, h: int, w: int, std: float = 0.12) -> torch.Tensor:
    """Render isotropic 2D Gaussian blobs at keypoints [B, K, 2] -> [B, K, H, W]."""
    xs = torch.linspace(-1.0, 1.0, w, device=kps.device).view(1, 1, 1, w)
    ys = torch.linspace(-1.0, 1.0, h, device=kps.device).view(1, 1, h, 1)
    dx = xs - kps[:, :, 0:1, None]
    dy = ys - kps[:, :, 1:2, None]
    return torch.exp(-(dx * dx + dy * dy) / (2.0 * std * std))


class SpatialKeypointNet(nn.Module):
    """Lightweight Transporter-style self-supervised keypoint encoder + decoder."""

    def __init__(self, n_keypoints: int = 8, img_size: int = 64, feat_ch: int = 32):
        super().__init__()
        self.n_keypoints = int(n_keypoints)
        self.img_size = int(img_size)
        self.feat_size = img_size // 4

        # Feature encoder (64 -> 32 -> 16)
        self.feat_enc = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, feat_ch, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(feat_ch, feat_ch, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        # Keypoint detector head (predicts K spatial heatmaps at 16x16)
        self.kp_head = nn.Sequential(
            nn.Conv2d(feat_ch, 24, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, n_keypoints, kernel_size=1),
        )
        # Target appearance transport decoder: takes source features masked around kp_src & kp_tgt + target gaussians
        self.decoder = nn.Sequential(
            nn.Conv2d(feat_ch + n_keypoints, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 24, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(24, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def detect(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(keypoints [B, K, 2], features [B, C, H/4, W/4])``."""
        feat = self.feat_enc(x)
        hm = self.kp_head(feat)
        kps = _spatial_softmax(hm)
        return kps, feat

    def forward_transport(
        self, x_src: torch.Tensor, x_tgt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct ``x_tgt`` from source background ``x_src`` + discovered target keypoints ``kp_tgt``."""
        kp_src, f_src = self.detect(x_src)
        kp_tgt, f_tgt = self.detect(x_tgt)
        g_src = _gaussian_maps(kp_src, self.feat_size, self.feat_size)
        g_tgt = _gaussian_maps(kp_tgt, self.feat_size, self.feat_size)
        # Erase source foreground around kp_src and paste target foreground features ONLY at kp_tgt!
        mask_src = g_src.max(dim=1, keepdim=True).values
        mask_tgt = g_tgt.max(dim=1, keepdim=True).values
        transported = f_src * (1.0 - mask_src) * (1.0 - mask_tgt) + f_tgt * mask_tgt
        recon = self.decoder(torch.cat([transported, g_tgt], dim=1))
        return recon, kp_src, kp_tgt

    @torch.no_grad()
    def extract_np(self, frame: np.ndarray, device: torch.device | str = "cpu") -> np.ndarray:
        """Extract flat ``[2*K]`` float32 keypoint coordinates from one raw RGB frame."""
        x = torch.from_numpy(_resize_rgb(frame, self.img_size))[None].to(device)
        kps, _ = self.detect(x)
        return kps[0].reshape(-1).cpu().numpy().astype(np.float32)


def distill_visual_keypoints(
    episodes_frames: Sequence[Sequence[np.ndarray]],
    *,
    n_keypoints: int = 8,
    img_size: int = 64,
    steps: int = 600,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 0,
    save_path: Path | None = None,
) -> Tuple[SpatialKeypointNet, dict]:
    """Train a self-supervised ``SpatialKeypointNet`` strictly from unlabeled
    camera video episodes (zero state labels!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device()
    t0 = time.perf_counter()

    # Build (source, target) pairs from within-episode transitions (delta in [1, 8] steps).
    src_list, tgt_list = [], []
    for ep in episodes_frames:
        resized = [_resize_rgb(f, img_size) for f in ep]
        n = len(resized)
        for i in range(n - 1):
            for lag in (1, 3, 6):
                if i + lag < n:
                    src_list.append(resized[i])
                    tgt_list.append(resized[i + lag])
    X_src = torch.from_numpy(np.stack(src_list, axis=0)).to(device)
    X_tgt = torch.from_numpy(np.stack(tgt_list, axis=0)).to(device)
    N = len(X_src)

    net = SpatialKeypointNet(n_keypoints=n_keypoints, img_size=img_size).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    last_recon = 0.0
    for step in range(steps):
        idx = torch.randint(0, N, (min(batch_size, N),), device=device)
        xs, xt = X_src[idx], X_tgt[idx]
        recon, kp_s, kp_t = net.forward_transport(xs, xt)
        # Pixel reconstruction loss weighted slightly higher on moving foreground pixels!
        fg_w = 1.0 + 4.0 * (xt - xs).abs().mean(dim=1, keepdim=True)
        recon_loss = ((recon - xt).abs() * fg_w).mean()

        # Separation penalty: keep the K keypoints distinct across different body parts.
        diff = kp_t[:, :, None, :] - kp_t[:, None, :, :]
        dist2 = (diff * diff).sum(dim=-1) + torch.eye(n_keypoints, device=device)[None] * 10.0
        sep_loss = torch.exp(-dist2 / (2.0 * 0.14 * 0.14)).mean()

        loss = recon_loss + 0.04 * sep_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == steps - 1:
            last_recon = float(recon_loss.item())

    net.eval()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "n_keypoints": n_keypoints,
                "img_size": img_size,
                "state_dict": net.state_dict(),
            },
            save_path,
        )

    return net, {
        "n_keypoints": n_keypoints,
        "img_size": img_size,
        "n_pairs": N,
        "steps": steps,
        "final_recon_l1": round(last_recon, 5),
        "train_s": round(time.perf_counter() - t0, 2),
    }


def distill_keypoint_world(
    net: SpatialKeypointNet,
    episodes_frames: Sequence[Sequence[np.ndarray]],
    episodes_actions: Sequence[Sequence[np.ndarray]],
    *,
    dt: float = 0.008,
    device: torch.device | str | None = None,
) -> Tuple[HybridODEModel, dict]:
    """Compile a pure-NumPy keypoint-space ``HybridODEModel`` directly from
    unlabeled camera frames + actions (zero simulator ``obs`` reads!)."""
    dev = select_device() if device is None else torch.device(device)
    net.eval()
    net.to(dev)

    t0 = time.perf_counter()
    phi_rows, dy_rows, modes = [], [], []
    kp_dim = 2 * net.n_keypoints
    for ep_f, ep_a in zip(episodes_frames, episodes_actions):
        xs = torch.from_numpy(np.stack([_resize_rgb(f, net.img_size) for f in ep_f], axis=0)).to(
            dev
        )
        with torch.no_grad():
            kps, _ = net.detect(xs)
        kps_np = kps.reshape(len(ep_f), kp_dim).cpu().numpy().astype(np.float64)
        for t in range(1, min(len(ep_a), len(ep_f) - 1)):
            v_t = (kps_np[t] - kps_np[t - 1]) / max(dt, 1e-4)
            v_n = (kps_np[t + 1] - kps_np[t]) / max(dt, 1e-4)
            z_t = np.concatenate([kps_np[t], np.clip(v_t * dt, -0.5, 0.5)])
            z_n = np.concatenate([kps_np[t + 1], np.clip(v_n * dt, -0.5, 0.5)])
            u_t = np.asarray(ep_a[t], dtype=np.float64).reshape(-1)
            phi_rows.append(np.concatenate([z_t, u_t, np.array([1.0])]))
            dy_rows.append(z_n - z_t)
            # Mode 1 vs 0 based on mean vertical keypoint height (flight vs stance proxy!).
            mean_y = float(np.mean(kps_np[t, 1::2]))
            modes.append(1 if mean_y >= 0.0 else 0)

    Phi = np.asarray(phi_rows, dtype=np.float64)
    dY = np.asarray(dy_rows, dtype=np.float64)
    M = np.asarray(modes, dtype=np.int64)
    hybrid = distill_hybrid_ode(Phi, dY, M, reg=2e-2, threshold=1e-4)
    preds = np.stack(
        [
            hybrid.predict_delta(
                Phi[i], int(M[i]) if int(M[i]) in hybrid._W else next(iter(hybrid._W))
            )
            for i in range(len(Phi))
        ],
        axis=0,
    )
    err1 = float(np.mean(np.abs(preds - dY)))
    # Benchmark compiled pure-NumPy keypoint-world speed!
    p0 = Phi[0].copy()
    m0 = int(M[0]) if int(M[0]) in hybrid._W else next(iter(hybrid._W))
    tb = time.perf_counter()
    for _ in range(10_000):
        hybrid.predict_delta(p0, m0)
    fps = 10_000 / max(time.perf_counter() - tb, 1e-9)

    return hybrid, {
        "z_dim": 2 * kp_dim,
        "n_transitions": len(Phi),
        "err1_mae": round(err1, 5),
        "compiled_fps": round(fps, 1),
        "distill_s": round(time.perf_counter() - t0, 2),
    }


def probe_keypoint_kinematics_r2(
    net: SpatialKeypointNet,
    frames: Sequence[np.ndarray],
    true_states: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> Dict[str, float]:
    """Diagnostic-only measurement: linear R^2 from unsupervised keypoints to
    held-out true kinematics (never used during training!)."""
    dev = select_device() if device is None else torch.device(device)
    net.eval()
    net.to(dev)
    xs = torch.from_numpy(np.stack([_resize_rgb(f, net.img_size) for f in frames], axis=0)).to(dev)
    with torch.no_grad():
        kps, _ = net.detect(xs)
    Z = kps.reshape(len(frames), -1).cpu().numpy().astype(np.float64)
    Y = np.asarray(true_states, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_tr = max(20, int(0.75 * len(Z)))
    Z_tr = np.concatenate([Z[:n_tr], np.ones((n_tr, 1))], axis=1)
    Z_va = np.concatenate([Z[n_tr:], np.ones((len(Z) - n_tr, 1))], axis=1)
    W = np.linalg.solve(Z_tr.T @ Z_tr + 1e-3 * np.eye(Z_tr.shape[1]), Z_tr.T @ Y[:n_tr])
    Y_hat = Z_va @ W
    Y_va = Y[n_tr:]
    ss_res = np.sum((Y_va - Y_hat) ** 2, axis=0)
    ss_tot = np.maximum(np.sum((Y_va - Y_va.mean(axis=0)) ** 2, axis=0), 1e-9)
    r2s = 1.0 - ss_res / ss_tot
    return {
        "mean_r2": round(float(np.mean(r2s)), 4),
        "per_dim_r2": [round(float(v), 4) for v in r2s],
    }


def distill_multiview_keypoints(
    view_episodes: Sequence[Sequence[Sequence[np.ndarray]]],
    *,
    n_keypoints: int = 8,
    img_size: int = 64,
    steps: int = 500,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> Tuple[list, Dict[str, object]]:
    """Train one self-supervised ``SpatialKeypointNet`` per camera view
    (e.g., front + side RGB cameras on a 3D manipulator) with ZERO state labels
    and ZERO color thresholds."""
    t0 = time.perf_counter()
    nets = []
    view_stats = []
    for vi, ep_frames in enumerate(view_episodes):
        net, st = distill_visual_keypoints(
            ep_frames,
            n_keypoints=n_keypoints,
            img_size=img_size,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed + 17 * vi,
        )
        nets.append(net)
        view_stats.append(st)
    return nets, {
        "n_views": len(nets),
        "n_keypoints_per_view": int(n_keypoints),
        "total_kp_dim": int(len(nets) * n_keypoints * 2),
        "total_train_s": round(time.perf_counter() - t0, 2),
        "views": view_stats,
    }


def probe_multiview_kinematics_r2(
    nets: Sequence[SpatialKeypointNet],
    view_frames: Sequence[Sequence[np.ndarray]],
    true_3d_states: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> Dict[str, object]:
    """Diagnostic-only probe: held-out linear R^2 from concatenated multi-view
    unsupervised keypoints to ground-truth 3D Cartesian pose (never used in training!)."""
    dev = select_device() if device is None else torch.device(device)
    z_parts = []
    for net, frames in zip(nets, view_frames):
        net.eval()
        net.to(dev)
        xs = torch.from_numpy(np.stack([_resize_rgb(f, net.img_size) for f in frames], axis=0)).to(
            dev
        )
        with torch.no_grad():
            kps, _ = net.detect(xs)
        z_parts.append(kps.reshape(len(frames), -1).cpu().numpy().astype(np.float64))
    Z = np.concatenate(z_parts, axis=1)
    Y = np.asarray(true_3d_states, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_tr = max(20, int(0.75 * len(Z)))
    Z_tr = np.concatenate([Z[:n_tr], np.ones((n_tr, 1))], axis=1)
    Z_va = np.concatenate([Z[n_tr:], np.ones((len(Z) - n_tr, 1))], axis=1)
    W = np.linalg.solve(Z_tr.T @ Z_tr + 1e-2 * np.eye(Z_tr.shape[1]), Z_tr.T @ Y[:n_tr])
    Y_hat = Z_va @ W
    Y_va = Y[n_tr:]
    ss_res = np.sum((Y_va - Y_hat) ** 2, axis=0)
    ss_tot = np.maximum(np.sum((Y_va - Y_va.mean(axis=0)) ** 2, axis=0), 1e-9)
    r2s = 1.0 - ss_res / ss_tot
    mae_mm = np.mean(np.abs(Y_va - Y_hat), axis=0) * 1000.0
    return {
        "mean_r2": round(float(np.mean(r2s)), 4),
        "per_dim_r2": [round(float(v), 4) for v in r2s],
        "mean_mae_mm": round(float(np.mean(mae_mm)), 2),
        "per_dim_mae_mm": [round(float(v), 2) for v in mae_mm],
    }
