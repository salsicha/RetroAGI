"""Cross-domain multi-world OutcomeNetwork pretraining & few-shot transfer
(domain-agnostic, zero domain imports).

Every RetroAGI domain uses the same ``OutcomeNetwork`` architecture: thin
domain-specific input/output projections around a shared Transformer encoder
trunk (``encoder`` + ``shared``). This module jointly pretrains one shared
Transformer trunk across multiple compiled block worlds and evaluates few-shot
transfer onto held-out unseen domains against training from scratch.

Usage:
    python -m retroagi.framework.pretrain \
        --sources hopper=data/datasets/block_hopper/outcomes_hop_1_1 \
                  half_cheetah=data/datasets/block_half_cheetah/outcomes_cheetah_3_1 \
                  walker2d=data/datasets/block_walker2d/outcomes_walk_1_1 \
                  ant=data/datasets/block_ant/outcomes_ant_1_1 \
        --target humanoid \
        --target-data data/datasets/block_humanoid/outcomes_hum_1_1 \
        --target-fresh data/datasets/block_humanoid/outcomes_fresh_hum_1_1 \
        --out artifacts/pretrain/robotics_trunk.pt
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import registry
from .devices import select_device
from .outcome_network import FIRST_PREDICTIONS, OutcomeConfig, OutcomeNetwork
from .training import Data, loss_of, measure


def pretrain_shared_trunk(
    sources: Dict[str, str],
    *,
    config: Optional[OutcomeConfig] = None,
    steps: int = 2000,
    batch: int = 512,
    lr: float = 3e-4,
    out_path: Optional[Path] = None,
    seed: int = 0,
) -> dict:
    """Jointly pretrain ONE shared Transformer trunk (``encoder`` + ``shared``)
    across multiple source domains' compiled block-world datasets."""
    if not sources:
        raise ValueError("pretrain_shared_trunk requires at least one source domain")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device()
    cfg = config or OutcomeConfig(width=96, layers=2, heads=4, outputs=FIRST_PREDICTIONS)
    if cfg.outputs == 0:
        cfg = OutcomeConfig(**{**asdict(cfg), "outputs": FIRST_PREDICTIONS})

    t0 = time.perf_counter()
    models: Dict[str, OutcomeNetwork] = {}
    datasets: Dict[str, Data] = {}
    shared_encoder = None
    shared_head = None

    for name, folder in sources.items():
        dom = registry.load(name)
        data = Data(folder, dom.space.spec, dom.ends, device, pace=dom.pace, half_life=0.0)
        m = OutcomeNetwork(dom.space.spec, cfg).to(device)
        if shared_encoder is None:
            shared_encoder = m.encoder
            shared_head = getattr(m, "shared", None)
        else:
            m.encoder = shared_encoder
            if shared_head is not None and hasattr(m, "shared"):
                m.shared = shared_head
        models[name] = m
        datasets[name] = data

    # Deduplicate parameter tensors so shared trunk weights are updated cleanly once per step.
    seen_ids = set()
    params = []
    for m in models.values():
        for p in m.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                params.append(p)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    names = list(models.keys())
    losses: Dict[str, List[float]] = {n: [] for n in names}
    for step in range(steps):
        name = names[step % len(names)]
        m, d = models[name], datasets[name]
        bs = min(batch, len(d))
        rows = torch.randint(0, len(d), (bs,), device=device)
        pred, tgt = d.outputs(m, rows, ahead=None)
        loss = loss_of(pred, tgt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if step >= steps - len(names) * 10:
            losses[name].append(float(loss.item()))

    elapsed = time.perf_counter() - t0
    payload = {
        "config": asdict(cfg),
        "source_domains": names,
        "steps": steps,
        "encoder_state_dict": shared_encoder.state_dict(),
        "shared_state_dict": shared_head.state_dict() if shared_head is not None else None,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)

    return {
        "source_domains": names,
        "total_choices": {n: len(d) for n, d in datasets.items()},
        "steps": steps,
        "pretrain_s": round(elapsed, 2),
        "final_losses": {n: round(float(np.mean(v)), 4) for n, v in losses.items() if v},
        "trunk_path": str(out_path) if out_path is not None else None,
    }


def load_pretrained_trunk(model: OutcomeNetwork, trunk_path: str | Path, device="cpu") -> int:
    """Load pretrained shared Transformer trunk weights into ``model`` regardless
    of its domain-specific ``ChoiceSpec``. Returns the number of loaded tensors."""
    saved = torch.load(trunk_path, map_location=device, weights_only=False)
    loaded = 0
    enc_sd = saved.get("encoder_state_dict")
    if enc_sd is not None:
        model.encoder.load_state_dict(enc_sd)
        loaded += len(enc_sd)
    sh_sd = saved.get("shared_state_dict")
    if sh_sd is not None and hasattr(model, "shared"):
        model.shared.load_state_dict(sh_sd)
        loaded += len(sh_sd)
    return loaded


def benchmark_few_shot_transfer(
    target_domain: str,
    data_dir: str,
    fresh_dir: str,
    trunk_path: str | Path,
    *,
    config: Optional[OutcomeConfig] = None,
    train_fraction: float = 0.15,
    steps: int = 350,
    batch: int = 256,
    lr: float = 3e-4,
    seeds: Tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Seed-matched head-to-head comparison on a held-out unseen domain under a
    few-shot budget: training from scratch vs initializing from a multi-world
    pretrained shared trunk."""
    device = select_device()
    saved = torch.load(trunk_path, map_location=device, weights_only=False)
    cfg = config or OutcomeConfig(**saved["config"])

    dom = registry.load(target_domain)
    full_train = Data(data_dir, dom.space.spec, dom.ends, device, pace=dom.pace, half_life=0.0)
    fresh = Data(fresh_dir, dom.space.spec, dom.ends, device, pace=dom.pace, half_life=0.0)
    n_sub = max(64, int(round(len(full_train) * train_fraction)))

    def _run_one(seed: int, use_trunk: bool) -> dict:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed + 101)
        sub_idx = torch.as_tensor(
            rng.choice(len(full_train), size=n_sub, replace=False), dtype=torch.long, device=device
        )

        m = OutcomeNetwork(dom.space.spec, cfg).to(device)
        if use_trunk:
            load_pretrained_trunk(m, trunk_path, device=device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            pick_i = sub_idx[torch.randint(0, n_sub, (min(batch, n_sub),), device=device)]
            pred, tgt = full_train.outputs(m, pick_i, ahead=None)
            loss = loss_of(pred, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        return measure(m, fresh)["all"]

    scratch_runs = [_run_one(s, use_trunk=False) for s in seeds]
    transfer_runs = [_run_one(s, use_trunk=True) for s in seeds]

    def _agg(runs: List[dict]) -> dict:
        out = {}
        for k in ("death_auc", "death_bce", "chances_bce", "progress_error"):
            vals = [float(r[k]) for r in runs if r.get(k) is not None and np.isfinite(r[k])]
            if vals:
                out[k] = round(float(np.mean(vals)), 4)
                out[f"{k}_std"] = round(float(np.std(vals)), 4)
        return out

    s_agg = _agg(scratch_runs)
    t_agg = _agg(transfer_runs)
    return {
        "target_domain": target_domain,
        "source_domains": saved.get("source_domains", []),
        "few_shot_choices": n_sub,
        "train_fraction": train_fraction,
        "steps": steps,
        "seeds": list(seeds),
        "from_scratch": s_agg,
        "pretrained_trunk": t_agg,
        "chances_bce_delta": round(
            t_agg.get("chances_bce", 0.0) - s_agg.get("chances_bce", 0.0), 4
        ),
        "death_auc_delta": (
            round(t_agg.get("death_auc", 0.0) - s_agg.get("death_auc", 0.0), 4)
            if ("death_auc" in t_agg and "death_auc" in s_agg)
            else None
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Multi-world OutcomeNetwork pretraining & few-shot transfer"
    )
    parser.add_argument("--sources", nargs="+", required=True, help="Pairs of domain=dataset_dir")
    parser.add_argument("--target", required=True, help="Held-out target domain name")
    parser.add_argument("--target-data", required=True, help="Target domain train dataset folder")
    parser.add_argument(
        "--target-fresh", required=True, help="Target domain fresh validation dataset folder"
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/pretrain/shared_trunk.pt"))
    parser.add_argument("--pretrain-steps", type=int, default=2000)
    parser.add_argument("--transfer-steps", type=int, default=350)
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args(argv)

    src_map = dict(item.split("=", 1) for item in args.sources)
    cfg = OutcomeConfig(width=args.width, layers=args.layers, heads=4, outputs=FIRST_PREDICTIONS)
    pre = pretrain_shared_trunk(src_map, config=cfg, steps=args.pretrain_steps, out_path=args.out)
    xfer = benchmark_few_shot_transfer(
        args.target,
        args.target_data,
        args.target_fresh,
        args.out,
        config=cfg,
        train_fraction=args.fraction,
        steps=args.transfer_steps,
    )
    print(json.dumps({"pretrain": pre, "few_shot_transfer": xfer}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
