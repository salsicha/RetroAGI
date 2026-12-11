"""Zero-PyTorch pure-NumPy Edge Runtime for RetroAGI Stage 2 OutcomeNetworks
(zero PyTorch, zero domain imports, zero simulator dependencies).

Executes exported Transformer ``OutcomeNetwork`` (and heterogeneous ensembles)
bit-for-bit in pure NumPy with deterministic sub-millisecond inference and
zero framework cold-start jitter — ready for embedded robots (Jetson, Raspberry
Pi, Franka FCI, Unitree Go2 onboard compute).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .spec import AFTER, AMOUNTS, CHANCES, PREDICTIONS, SCALES


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.maximum(np.sum(ex, axis=axis, keepdims=True), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


class NumPyOutcomeModel:
    """Pure-NumPy single-member Transformer ``OutcomeNetwork``."""

    def __init__(self, meta: dict, weights: Dict[str, np.ndarray]):
        self.meta = meta
        self.groups = meta["spec"]["groups"]
        self.kinds = meta["spec"]["kinds"]
        cfg = meta["config"]
        self.width = int(cfg["width"])
        self.layers = int(cfg["layers"])
        self.heads = int(cfg["heads"])
        self.head_dim = self.width // self.heads
        self.norm_first = bool(cfg.get("norm_first", False))
        self.n = int(meta["n_outputs"])
        self.reads = tuple(int(r) for r in meta["reads"])
        self.scales = [
            np.asarray(g["scale"][: self.reads[k]], dtype=np.float32)
            for k, g in enumerate(self.groups)
        ]
        # Pre-transpose linear weights once at load time for fast BLAS matmul.
        self.in_w = [
            weights[f"in_w_{k}"].T.astype(np.float32, copy=False) for k in range(len(self.groups))
        ]
        self.in_b = [
            weights[f"in_b_{k}"].astype(np.float32, copy=False) for k in range(len(self.groups))
        ]
        self.kind_emb = weights["kind_emb"].astype(np.float32, copy=False)
        self.out_w = [
            weights[f"out_w_{k}"].T.astype(np.float32, copy=False) for k in range(len(self.groups))
        ]
        self.out_b = [
            weights[f"out_b_{k}"].astype(np.float32, copy=False) for k in range(len(self.groups))
        ]
        self.shared_w = (
            weights["shared_w"].T.astype(np.float32, copy=False) if "shared_w" in weights else None
        )
        self.shared_b = (
            weights["shared_b"].astype(np.float32, copy=False) if "shared_b" in weights else None
        )

        self.enc_layers = []
        for li in range(self.layers):
            p = f"l{li}_"
            self.enc_layers.append(
                {
                    "in_proj_w": weights[p + "in_proj_w"].T.astype(np.float32, copy=False),
                    "in_proj_b": weights[p + "in_proj_b"].astype(np.float32, copy=False),
                    "out_proj_w": weights[p + "out_proj_w"].T.astype(np.float32, copy=False),
                    "out_proj_b": weights[p + "out_proj_b"].astype(np.float32, copy=False),
                    "lin1_w": weights[p + "lin1_w"].T.astype(np.float32, copy=False),
                    "lin1_b": weights[p + "lin1_b"].astype(np.float32, copy=False),
                    "lin2_w": weights[p + "lin2_w"].T.astype(np.float32, copy=False),
                    "lin2_b": weights[p + "lin2_b"].astype(np.float32, copy=False),
                    "n1_w": weights[p + "n1_w"].astype(np.float32, copy=False),
                    "n1_b": weights[p + "n1_b"].astype(np.float32, copy=False),
                    "n2_w": weights[p + "n2_w"].astype(np.float32, copy=False),
                    "n2_b": weights[p + "n2_b"].astype(np.float32, copy=False),
                }
            )

        self._kind_group = np.array([int(k["group"]) for k in self.kinds], dtype=np.int64)
        self._kind_first = np.array([int(k["first"]) for k in self.kinds], dtype=np.int64)
        self._kind_last = np.array([int(k["modifiers"]) - 1 for k in self.kinds], dtype=np.int64)

    def _mha(self, x: np.ndarray, layer: dict, absent_mask: np.ndarray) -> np.ndarray:
        # x: [T, W], absent_mask: [T] bool
        T = x.shape[0]
        W = self.width
        H = self.heads
        D = self.head_dim
        qkv = x @ layer["in_proj_w"] + layer["in_proj_b"]  # [T, 3W]
        q = qkv[:, :W].reshape(T, H, D).transpose(1, 0, 2)  # [H, T, D]
        k = qkv[:, W : 2 * W].reshape(T, H, D).transpose(1, 0, 2)
        v = qkv[:, 2 * W :].reshape(T, H, D).transpose(1, 0, 2)

        scores = (q @ k.transpose(0, 2, 1)) * (1.0 / np.sqrt(float(D)))  # [H, T, T]
        if np.any(absent_mask):
            scores[:, :, absent_mask] = -1e9
        attn = _softmax(scores, axis=-1)
        ctx = (attn @ v).transpose(1, 0, 2).reshape(T, W)  # [T, W]
        return ctx @ layer["out_proj_w"] + layer["out_proj_b"]

    def _ffn(self, x: np.ndarray, layer: dict) -> np.ndarray:
        h = np.maximum(0.0, x @ layer["lin1_w"] + layer["lin1_b"])
        return h @ layer["lin2_w"] + layer["lin2_b"]

    def forward_single(self, tokens: Sequence[np.ndarray]) -> Tuple[np.ndarray, ...]:
        """Run one unbatched state forward pass in pure NumPy -> tuple of [slots_or_1, heads, n]."""
        embedded = []
        absent_list = []
        for k, (group, tok) in enumerate(zip(self.groups, tokens)):
            arr = np.asarray(tok, dtype=np.float32)
            slots = int(group["slots"])
            if slots == 0 and arr.ndim == 1:
                arr = arr[None, :]
            scaled = arr[:, : self.reads[k]] / self.scales[k]
            proj = scaled @ self.in_w[k] + self.in_b[k] + self.kind_emb[k]
            embedded.append(proj)
            pres = group.get("present")
            if pres is None:
                absent_list.append(np.zeros(arr.shape[0], dtype=np.bool_))
            else:
                first, last = int(pres[0]), int(pres[1])
                absent_list.append(np.sum(np.abs(arr[:, first:last]), axis=-1) == 0.0)

        h = np.concatenate(embedded, axis=0)  # [T, W]
        absent_all = np.concatenate(absent_list, axis=0)  # [T]

        for layer in self.enc_layers:
            if self.norm_first:
                h = h + self._mha(_layer_norm(h, layer["n1_w"], layer["n1_b"]), layer, absent_all)
                h = h + self._ffn(_layer_norm(h, layer["n2_w"], layer["n2_b"]), layer)
            else:
                h = _layer_norm(h + self._mha(h, layer, absent_all), layer["n1_w"], layer["n1_b"])
                h = _layer_norm(h + self._ffn(h, layer), layer["n2_w"], layer["n2_b"])

        out: List[np.ndarray] = []
        start = 0
        for k, group in enumerate(self.groups):
            count = int(group["slots"]) or 1
            n_heads = int(group["heads"])
            tok_h = h[start : start + count]
            raw = (tok_h @ self.out_w[k] + self.out_b[k]).reshape(count, n_heads, self.n)
            out.append(raw)
            start += count

        if self.n > AFTER and self.shared_w is not None and self.shared_b is not None:
            present_list = [(~a).astype(np.float32) for a in absent_list]
            w_all = np.concatenate(present_list, axis=0)[:, None]
            h_mean = np.sum(h * w_all, axis=0, keepdims=True) / max(float(np.sum(w_all)), 1.0)
            state_val = float((h_mean @ self.shared_w + self.shared_b)[0, 0])
            total = sum(
                float(np.sum(o[:, :, AFTER] * p[:, None])) for o, p in zip(out, present_list)
            )
            cells = sum(float(np.sum(p)) * o.shape[1] for o, p in zip(out, present_list))
            mean_val = total / max(cells, 1.0)
            shift = state_val - mean_val
            for o in out:
                o[:, :, AFTER] += shift

        return tuple(out)

    def predict_rows(
        self, tokens: Sequence[np.ndarray], choices: Sequence[Tuple[int, int, int]]
    ) -> np.ndarray:
        """Predict [N, 9] chances & amounts for candidate rows [(kind, slot, modifier)]."""
        outputs = self.forward_single(tokens)
        c = np.asarray(choices, dtype=np.int64).reshape(-1, 3)
        n_c = len(c)
        if n_c == 0:
            return np.zeros((0, len(PREDICTIONS)), dtype=np.float32)

        kind = c[:, 0]
        slot = c[:, 1]
        mod = c[:, 2]
        group = self._kind_group[kind]
        head = self._kind_first[kind] + np.minimum(np.maximum(mod, 0), self._kind_last[kind])

        picked = np.empty((n_c, self.n), dtype=np.float32)
        for g_idx, o in enumerate(outputs):
            mask = group == g_idx
            if np.any(mask):
                s_idx = np.clip(slot[mask], 0, o.shape[0] - 1)
                h_idx = np.minimum(head[mask], o.shape[1] - 1)
                picked[mask] = o[s_idx, h_idx]

        out = np.full((n_c, len(PREDICTIONS)), np.nan, dtype=np.float32)
        out[:, : self.n] = picked
        for k in CHANCES:
            if k < self.n:
                out[:, k] = _sigmoid(picked[:, k])
        for k, scale in zip(AMOUNTS, SCALES):
            if k < self.n:
                out[:, k] = picked[:, k] * np.float32(scale)
        return out


class NumPyOutcomePredictor:
    """Drop-in zero-PyTorch ``OutcomePredictor`` supporting both single models
    and ensembles (with ``risk_std`` tail-risk uncertainty penalty)."""

    def __init__(self, models: Sequence[NumPyOutcomeModel], space, risk_std: float = 0.0):
        self.models = list(models)
        self.space = space
        self.risk_std = float(risk_std)

    @classmethod
    def load(
        cls,
        edge_path: Union[str, Path],
        space,
        *,
        risk_std: Optional[float] = None,
    ) -> "NumPyOutcomePredictor":
        raw = np.load(edge_path, allow_pickle=False)
        manifest = json.loads(str(raw["manifest_json"].item()))
        n_members = int(manifest["n_members"])
        eff_risk = float(manifest.get("risk_std", 0.0)) if risk_std is None else float(risk_std)
        models = []
        for mi in range(n_members):
            prefix = f"m{mi}_"
            meta = manifest["members"][mi]
            w = {k[len(prefix) :]: raw[k] for k in raw.files if k.startswith(prefix)}
            models.append(NumPyOutcomeModel(meta, w))
        return cls(models, space, risk_std=eff_risk)

    def predict(self, state, candidates) -> np.ndarray:
        tokens, slots = self.space.tokens(state)
        rows = [
            (c.kind, slots.get(c.ref, -1) if c.ref is not None else -1, c.modifier)
            for c in candidates
        ]
        if len(self.models) == 1:
            return self.models[0].predict_rows(tokens, rows)
        stack = np.stack([m.predict_rows(tokens, rows) for m in self.models], axis=0)
        mean = np.mean(stack, axis=0)
        if self.risk_std > 0.0:
            mean[:, 0] = np.clip(
                mean[:, 0] + self.risk_std * np.std(stack[:, :, 0], axis=0), 0.0, 1.0
            )
        return mean


def edge_choosers(domain, edge_path: Union[str, Path], risk_std: Optional[float] = None):
    """Zero-PyTorch drop-in replacement for ``framework.chooser.network_choosers``."""
    raw = np.load(edge_path, allow_pickle=False)
    manifest = json.loads(str(raw["manifest_json"].item()))
    parts = manifest.get("parts") or {}
    if parts:
        domain = domain.using(**parts)
    predictor = NumPyOutcomePredictor.load(edge_path, domain.space, risk_std=risk_std)
    return lambda mode: domain.chooser(predictor, mode)
