"""Unified domain-agnostic two-stage distillation pipeline CLI:

    python -m retroagi.framework.pipeline --domain NAME --name RUN \\
        [--use PART=NAME ...] [--distill] [--rounds 1] [--levels 200] [--scenes 200] \\
        [--steps 8000] [--real-level Standard --real-runs 10 --real-frames 200]

Runs Stage 1 world distillation (if ``--distill`` and the domain supplies a
``distill()`` hook), Stage 2 snapshot-and-branch sampling + supervised outcome
training + held-out practice exam inside the fast block world, and optional
zero-shot evaluation on the real environment. Imports zero domain code.
"""

import argparse
import time
from pathlib import Path

from . import play as play_cli
from . import practice as practice_cli
from . import registry
from . import sampling as sampling_cli
from . import training as training_cli


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Domain-agnostic RetroAGI Stage 1 + Stage 2 pipeline"
    )
    registry.arguments(parser)
    parser.add_argument(
        "--name", required=True, help="run name for dataset and artifact directories"
    )
    parser.add_argument(
        "--distill", action="store_true", help="run Stage 1 world distillation before Stage 2"
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--levels", type=int, default=200)
    parser.add_argument("--scenes", type=int, default=200)
    parser.add_argument("--fresh-levels", type=int, default=30)
    parser.add_argument("--fresh-scenes", type=int, default=30)
    parser.add_argument("--exam-levels", type=int, default=100)
    parser.add_argument("--exam-scenes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--then", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument(
        "--real-level", default=None, help="optional real environment level to evaluate zero-shot"
    )
    parser.add_argument("--real-source", default=None)
    parser.add_argument("--real-runs", type=int, default=4)
    parser.add_argument("--real-frames", type=int, default=8000)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    domain = registry.chosen(args)
    data_root = args.data_root or Path(f"data/datasets/block_{domain.name}")
    out_root = args.out_root or Path(f"artifacts/block_{domain.name}")
    use_args = ["--use", *args.use] if args.use else []

    if args.distill:
        if hasattr(domain, "distill"):
            print(f"[pipeline] Stage 1: distilling {domain.name}...", flush=True)
            domain.distill()
        else:
            print(
                f"[pipeline] Domain {domain.name!r} exposes no distill() hook; skipping Stage 1.",
                flush=True,
            )

    data_dirs = []
    driver = None
    last_model = None

    for r in range(1, args.rounds + 1):
        sampled = data_root / f"outcomes_{args.name}_{r}"
        fresh = data_root / f"outcomes_fresh_{args.name}_{r}"
        net_dir = out_root / f"outcome_{args.name}_{r}"
        model_path = net_dir / "outcome.pt"
        exam_path = net_dir / "exam.json"

        print(
            f"[pipeline] Round {r}/{args.rounds}: sampling ({args.levels} levels, {args.scenes} scenes)...",
            flush=True,
        )
        drv_args = ["--driver", str(driver)] if driver else []
        sampling_cli.main(
            [
                "--domain",
                domain.name,
                *use_args,
                "--levels",
                str(args.levels),
                "--scenes",
                str(args.scenes),
                "--first-seed",
                str(r * 10000),
                *drv_args,
                "--then",
                str(args.then),
                "--workers",
                str(args.workers),
                "--output",
                str(sampled),
            ]
        )
        sampling_cli.main(
            [
                "--domain",
                domain.name,
                *use_args,
                "--levels",
                str(args.fresh_levels),
                "--scenes",
                str(args.fresh_scenes),
                "--first-seed",
                "100000",
                *drv_args,
                "--then",
                str(args.then),
                "--workers",
                str(args.workers),
                "--output",
                str(fresh),
            ]
        )
        data_dirs.append(str(sampled))

        print(f"[pipeline] Round {r}/{args.rounds}: training ({args.steps} steps)...", flush=True)
        train_args = [
            "--domain",
            domain.name,
            *use_args,
            "--data",
            *data_dirs,
            "--fresh",
            str(fresh),
            "--steps",
            str(args.steps),
            "--width",
            str(args.width),
            "--layers",
            str(args.layers),
            "--heads",
            str(args.heads),
            "--output",
            str(net_dir),
        ]
        if args.then == 0:
            train_args.append("--no-ends")
        if args.amp:
            train_args.append("--amp")
        training_cli.main(train_args)

        print(f"[pipeline] Round {r}/{args.rounds}: practice exam...", flush=True)
        practice_cli.main(
            [
                "--domain",
                domain.name,
                *use_args,
                "--levels",
                str(args.exam_levels),
                "--scenes",
                str(args.exam_scenes),
                "--first-seed",
                "100000",
                "--model",
                str(model_path),
                "--output",
                str(exam_path),
            ]
        )
        driver = model_path
        last_model = model_path

    if args.real_level and last_model is not None:
        print(
            f"[pipeline] Zero-shot real evaluation: {args.real_level} ({args.real_runs} runs)...",
            flush=True,
        )
        play_args = [
            "--domain",
            domain.name,
            *use_args,
            "--level",
            args.real_level,
            "--model",
            str(last_model),
            "--runs",
            str(args.real_runs),
            "--frames",
            str(args.real_frames),
            "--output",
            str(last_model.parent / f"real_{args.real_level}.json"),
        ]
        if args.real_source:
            play_args.extend(["--source", args.real_source])
        play_cli.main(play_args)

    print(f"[pipeline] Done in {time.perf_counter() - t0:.1f}s -> {last_model}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
