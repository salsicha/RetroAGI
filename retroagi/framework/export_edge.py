"""Offline Exporter: compiles any PyTorch ``OutcomeNetwork`` (or ensemble)
checkpoint ``outcome.pt`` into a compact, zero-PyTorch pure-NumPy ``.npz`` edge
bundle executed by ``retroagi.framework.edge_runtime`` (zero domain imports).

Usage:
    python -m retroagi.framework.export_edge --model artifacts/block_franka_panda/outcome_franka_1_1/outcome.pt --output artifacts/franka_panda/outcome_edge.npz
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from .edge_runtime import NumPyOutcomeModel, NumPyOutcomePredictor


def _extract_model_weights(model) -> Tuple[dict, dict]:
    """Extract metadata and plain NumPy weights from one PyTorch ``OutcomeNetwork``."""
    meta = {
        "spec": asdict(model.spec),
        "config": asdict(model.config),
        "n_outputs": int(model.n),
        "reads": [int(r) for r in model.reads],
    }
    w = {}
    for k, lin in enumerate(model.inputs):
        w[f"in_w_{k}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        w[f"in_b_{k}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    w["kind_emb"] = model.kind.weight.detach().cpu().numpy().astype(np.float32)
    for k, lin in enumerate(model.outputs):
        w[f"out_w_{k}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        w[f"out_b_{k}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    if hasattr(model, "shared"):
        w["shared_w"] = model.shared.weight.detach().cpu().numpy().astype(np.float32)
        w["shared_b"] = model.shared.bias.detach().cpu().numpy().astype(np.float32)

    for li, layer in enumerate(model.encoder.layers):
        p = f"l{li}_"
        w[p + "in_proj_w"] = (
            layer.self_attn.in_proj_weight.detach().cpu().numpy().astype(np.float32)
        )
        w[p + "in_proj_b"] = layer.self_attn.in_proj_bias.detach().cpu().numpy().astype(np.float32)
        w[p + "out_proj_w"] = (
            layer.self_attn.out_proj.weight.detach().cpu().numpy().astype(np.float32)
        )
        w[p + "out_proj_b"] = (
            layer.self_attn.out_proj.bias.detach().cpu().numpy().astype(np.float32)
        )
        w[p + "lin1_w"] = layer.linear1.weight.detach().cpu().numpy().astype(np.float32)
        w[p + "lin1_b"] = layer.linear1.bias.detach().cpu().numpy().astype(np.float32)
        w[p + "lin2_w"] = layer.linear2.weight.detach().cpu().numpy().astype(np.float32)
        w[p + "lin2_b"] = layer.linear2.bias.detach().cpu().numpy().astype(np.float32)
        w[p + "n1_w"] = layer.norm1.weight.detach().cpu().numpy().astype(np.float32)
        w[p + "n1_b"] = layer.norm1.bias.detach().cpu().numpy().astype(np.float32)
        w[p + "n2_w"] = layer.norm2.weight.detach().cpu().numpy().astype(np.float32)
        w[p + "n2_b"] = layer.norm2.bias.detach().cpu().numpy().astype(np.float32)
    return meta, w


def export_outcome_to_edge(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    fp16: bool = False,
) -> dict:
    """Export a saved PyTorch ``outcome.pt`` (single network or ensemble) to a
    zero-PyTorch ``.npz`` edge bundle."""
    from .outcome_network import load_models

    src = Path(model_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    models, risk_std = load_models(str(src), device="cpu")
    parts = getattr(models[0], "parts", {}) if models else {}

    members_meta = []
    arrays = {}
    for mi, m in enumerate(models):
        m.eval()
        meta, weights = _extract_model_weights(m)
        members_meta.append(meta)
        for k, arr in weights.items():
            arrays[f"m{mi}_{k}"] = arr.astype(np.float16) if fp16 else arr

    manifest = {
        "format": "retroagi_edge_outcome_v1",
        "n_members": len(models),
        "risk_std": float(risk_std),
        "fp16": bool(fp16),
        "parts": dict(parts),
        "members": members_meta,
    }
    arrays["manifest_json"] = np.array(json.dumps(manifest))
    np.savez_compressed(out, **arrays)

    # Verify self-contained NumPy load & single-step latency
    loaded = np.load(out, allow_pickle=False)
    m0 = NumPyOutcomeModel(
        members_meta[0], {k[3:]: loaded[k] for k in loaded.files if k.startswith("m0_")}
    )
    dummy_tokens = [
        (
            np.zeros((g["slots"] or 1, g["width"]), dtype=np.float32)
            if g["slots"]
            else np.zeros((g["width"],), dtype=np.float32)
        )
        for g in m0.groups
    ]
    dummy_choices = [(0, 0, 0)]
    t0 = time.perf_counter()
    for _ in range(200):
        m0.predict_rows(dummy_tokens, dummy_choices)
    ms_per_pass = (time.perf_counter() - t0) * 1000.0 / 200.0

    return {
        "source": str(src),
        "output": str(out),
        "n_members": len(models),
        "fp16": bool(fp16),
        "size_kb": round(out.stat().st_size / 1024.0, 1),
        "numpy_ms_per_pass": round(ms_per_pass, 4),
    }


def verify_edge_parity(
    domain_name: str,
    model_path: Union[str, Path],
    edge_path: Union[str, Path],
    n_states: int = 8,
) -> dict:
    """Measure bit-exact numerical agreement and speedup of pure-NumPy edge
    runtime vs PyTorch ``OutcomeNetwork`` on real practice states."""
    from . import registry
    from .outcome_network import EnsemblePredictor, NetworkPredictor, load_models

    dom = registry.load(domain_name)
    models, risk_std = load_models(str(model_path), device="cpu")
    if len(models) == 1:
        pt_pred = NetworkPredictor(models[0], dom.space, device="cpu")
    else:
        pt_pred = EnsemblePredictor(models, dom.space, device="cpu", risk_std=risk_std)
    np_pred = NumPyOutcomePredictor.load(edge_path, dom.space)

    max_diff = 0.0
    pt_times, np_times = [], []
    w = dom.practice(0, dom.practices[0])
    w.reset()
    src = dom.truth_source()
    for _ in range(n_states):
        st = src.read(w)
        cands = dom.space.candidates(st)
        t0 = time.perf_counter()
        y_pt = pt_pred.predict(st, cands)
        pt_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        y_np = np_pred.predict(st, cands)
        np_times.append((time.perf_counter() - t0) * 1000.0)
        valid = np.isfinite(y_pt) & np.isfinite(y_np)
        if np.any(valid):
            max_diff = max(max_diff, float(np.max(np.abs(y_pt[valid] - y_np[valid]))))
        w.step(dom.idle)
    w.close()

    return {
        "domain": domain_name,
        "max_abs_diff": float(max_diff),
        "pytorch_mean_ms": round(float(np.mean(pt_times)), 4),
        "pytorch_max_ms": round(float(np.max(pt_times)), 4),
        "numpy_mean_ms": round(float(np.mean(np_times)), 4),
        "numpy_max_ms": round(float(np.max(np_times)), 4),
        "speedup": round(float(np.mean(pt_times) / max(np.mean(np_times), 1e-6)), 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Export PyTorch OutcomeNetwork to zero-PyTorch NumPy edge bundle"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--verify-domain", default=None)
    args = parser.parse_args(argv)

    rep = export_outcome_to_edge(args.model, args.output, fp16=args.fp16)
    print(json.dumps(rep, indent=2))
    if args.verify_domain:
        ver = verify_edge_parity(args.verify_domain, args.model, args.output)
        print(json.dumps(ver, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
