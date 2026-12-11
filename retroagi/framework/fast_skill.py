"""Distilled fast skills (Phase 3.3 / Track B): tiny goal-conditioned reactive
controllers compiled to pure NumPy arithmetic (<0.03 ms per step, zero
deep-learning libraries imported anywhere in this module).

Supports both:
- ``mode="continuous"``: outputs bounded continuous action vectors ``[-scale, +scale]``
- ``mode="discrete"``: outputs discrete integer action IDs via argmax logits

Includes a lightweight pure-NumPy Adam trainer so a domain can distill any
teacher, model-based planner, or trajectory library inside its fast block
world into a tiny JSON-serializable compiled controller in seconds.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np


@dataclass
class CompiledSkillPolicy:
    """Tiny 2-hidden-layer ReLU MLP executed in pure NumPy arithmetic."""

    mode: str  # "continuous" or "discrete"
    x_mean: np.ndarray
    x_std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    out_scale: float = 1.0
    activation: str = "relu"
    chunk_len: int = 1

    def forward(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.x_mean) / self.x_std
        if self.activation == "tanh":
            h1 = np.tanh(z @ self.w1 + self.b1)
            h2 = np.tanh(h1 @ self.w2 + self.b2) if self.w2.size else h1
        else:
            h1 = np.maximum(0.0, z @ self.w1 + self.b1)
            h2 = np.maximum(0.0, h1 @ self.w2 + self.b2) if self.w2.size else h1
        raw = h2 @ self.w3 + self.b3
        if self.mode == "continuous":
            return np.tanh(raw) * self.out_scale
        return raw

    def act(self, obs: Sequence[float]):
        """Fast single-step inference (<0.03 ms on one CPU core)."""
        x = np.asarray(obs, dtype=np.float32)
        out = self.forward(x)
        if self.mode == "continuous":
            return out.astype(np.float32)
        return int(np.argmax(out))

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "out_scale": float(self.out_scale),
            "activation": self.activation,
            "chunk_len": int(self.chunk_len),
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
            "w3": self.w3.tolist(),
            "b3": self.b3.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CompiledSkillPolicy":
        def f32(a):
            return np.asarray(a, dtype=np.float32)

        return cls(
            mode=str(d["mode"]),
            out_scale=float(d.get("out_scale", 1.0)),
            activation=str(d.get("activation", "relu")),
            chunk_len=int(d.get("chunk_len", 1)),
            x_mean=f32(d["x_mean"]),
            x_std=f32(d["x_std"]),
            w1=f32(d["w1"]),
            b1=f32(d["b1"]),
            w2=f32(d["w2"]),
            b2=f32(d["b2"]),
            w3=f32(d["w3"]),
            b3=f32(d["b3"]),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()) + "\n")

    @classmethod
    def load(cls, path) -> "CompiledSkillPolicy":
        return cls.from_dict(json.loads(Path(path).read_text()))


def distill_fast_skill(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    mode: str = "continuous",
    hidden: int = 32,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 4e-3,
    out_scale: float = 1.0,
    seed: int = 0,
) -> CompiledSkillPolicy:
    """Distill ``(obs, goal) -> action`` demonstrations into a tiny compiled
    pure-NumPy ``CompiledSkillPolicy`` using vectorized Adam (zero PyTorch)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float32)
    n, d_in = X.shape
    x_mean = X.mean(axis=0).astype(np.float32)
    x_std = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
    Xn = (X - x_mean) / x_std

    if mode == "continuous":
        Y_arr = np.asarray(Y, dtype=np.float32)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        d_out = Y_arr.shape[1]
        Y_tgt = np.clip(Y_arr / max(out_scale, 1e-6), -0.999, 0.999)
    elif mode == "discrete":
        Y_idx = np.asarray(Y, dtype=np.int64).reshape(-1)
        d_out = int(Y_idx.max()) + 1
    else:
        raise ValueError(f"Unknown mode {mode!r}: expected 'continuous' or 'discrete'")

    # He initialization for ReLU layers.
    w1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = (rng.standard_normal((hidden, hidden)) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(hidden, dtype=np.float32)
    w3 = (rng.standard_normal((hidden, d_out)) * np.sqrt(1.0 / hidden)).astype(np.float32)
    b3 = np.zeros(d_out, dtype=np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    bs = min(batch_size, n)
    for step in range(1, steps + 1):
        idx = rng.integers(0, n, size=bs)
        xb = Xn[idx]

        # Forward
        z1 = xb @ w1 + b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ w2 + b2
        h2 = np.maximum(0.0, z2)
        raw = h2 @ w3 + b3

        # Loss gradient wrt raw
        if mode == "continuous":
            pred = np.tanh(raw)
            diff = pred - Y_tgt[idx]
            d_raw = (2.0 / bs) * diff * (1.0 - pred * pred)
        else:
            shifted = raw - raw.max(axis=1, keepdims=True)
            ex = np.exp(shifted)
            probs = ex / ex.sum(axis=1, keepdims=True)
            d_raw = probs
            d_raw[np.arange(bs), Y_idx[idx]] -= 1.0
            d_raw /= bs

        # Backprop
        gw3 = h2.T @ d_raw
        gb3 = d_raw.sum(axis=0)
        dh2 = d_raw @ w3.T
        dz2 = dh2 * (z2 > 0.0)
        gw2 = h1.T @ dz2
        gb2 = dz2.sum(axis=0)
        dh1 = dz2 @ w2.T
        dz1 = dh1 * (z1 > 0.0)
        gw1 = xb.T @ dz1
        gb1 = dz1.sum(axis=0)

        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        # Cosine LR decay for clean convergence.
        lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
        bc1 = 1.0 - beta1**step
        bc2 = 1.0 - beta2**step
        for p, g, ma, va in zip(params, grads, m_adam, v_adam):
            ma[:] = beta1 * ma + (1.0 - beta1) * g
            va[:] = beta2 * va + (1.0 - beta2) * (g * g)
            p -= lr_t * (ma / bc1) / (np.sqrt(va / bc2) + eps)

    return CompiledSkillPolicy(
        mode=mode,
        x_mean=x_mean,
        x_std=x_std,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        w3=w3,
        b3=b3,
        out_scale=out_scale,
    )


class ActionChunkExecutor:
    """Pure-NumPy ACT-style temporal ensembling executor for chunked
    ``CompiledSkillPolicy`` (``chunk_len >= 1``, zero PyTorch).

    At each step ``t``, predicts ``K = policy.chunk_len`` future actions
    ``[a_{t|t}, a_{t+1|t}, ..., a_{t+K-1|t}]`` and executes an exponentially
    weighted blend of all active overlapping predictions for step ``t``
    (smoothing away single-step compounding jitter and actuator transport delay).
    """

    def __init__(self, policy: CompiledSkillPolicy, decay: float = 0.5):
        self.policy = policy
        self.chunk_len = max(1, int(getattr(policy, "chunk_len", 1)))
        self.act_dim = int(policy.b3.shape[0]) // self.chunk_len
        self.decay = float(decay)
        self._buf: List[np.ndarray] = []

    def reset(self) -> None:
        self._buf.clear()

    def act(self, obs: Sequence[float]) -> np.ndarray:
        raw = np.asarray(self.policy.act(obs), dtype=np.float32).reshape(
            self.chunk_len, self.act_dim
        )
        if self.chunk_len == 1:
            return raw[0]
        # Shift existing queued step slots left by 1, then blend in the new K-step chunk.
        self._buf.append(raw)
        if len(self._buf) > self.chunk_len:
            self._buf.pop(0)
        num = np.zeros(self.act_dim, dtype=np.float64)
        den = 0.0
        for age, chunk in enumerate(reversed(self._buf)):
            # chunk predicted `age` steps ago -> its slot for current step is `chunk[age]`
            w = float(np.exp(-self.decay * age))
            num += w * chunk[age]
            den += w
        return (num / max(den, 1e-9)).astype(np.float32)
