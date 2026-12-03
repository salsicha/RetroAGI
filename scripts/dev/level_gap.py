"""What seeing costs on whole real levels: the agent's whole plays of a
level (as framework/play.py makes them: every mode, play ``seed`` waiting
agent.start_wait(seed) frames first) from game memory, from vision, or
from vision with some parts of its state taken from game memory instead
(scripts/dev/perception_parts.py: Mario's body, motion, whether he stands;
the solids; the enemies and items). For each play: how it ended, the
frames, the progress, and for a death the game's own account of it
(scripts/dev/bench_deaths.py: a fall, or the object that met Mario) and the
choice being carried out. Scoring only: nothing learns.

    python scripts/dev/level_gap.py --level Level1-1 --source vision [--true motion stands] \\
        --model OUTCOME.pt [--runs 16] [--output OUT.jsonl]
"""

import argparse
import json
from pathlib import Path

from bench_deaths import cause
from perception_parts import PARTS, MixedSource

from retroagi.domains.smb.nes.truth import true_frame
from retroagi.framework import registry
from retroagi.framework.agent import Agent, start_wait
from retroagi.framework.chooser import network_choosers


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    registry.arguments(parser)
    parser.add_argument("--level", required=True)
    parser.add_argument("--source", default="vision", choices=("memory", "vision"))
    parser.add_argument("--true", nargs="*", default=(), choices=PARTS, help="with vision: parts from game memory")
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--frames", type=int, default=8000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    domain = registry.chosen(args)
    if args.source == "vision" and args.true:
        source = MixedSource(domain.source("memory", args.level), domain.source("vision", args.level), args.true)
    else:
        source = domain.source(args.source, args.level)
    name = args.source + "".join(f"+{part}" for part in args.true)
    make_chooser = network_choosers(domain, args.model)
    out = args.output.open("w") if args.output else None
    for mode in domain.modes:
        for seed in range(args.runs):
            world = domain.real_world(args.level)
            agent = Agent(source, make_chooser, domain.controller, domain.idle)
            agent.reset(seed, mode)
            world.reset()
            for _ in range(start_wait(seed)):
                world.step(agent.idle)
            row = {"level": args.level, "source": name, "mode": mode, "seed": seed, "end": "timeout",
                   "frames": args.frames}
            for frame in range(args.frames):
                action = agent.act(world)
                before = true_frame(world.game.env.get_ram(), world.game.start)
                step = world.step(action)
                if step.over:
                    row.update(end="died" if step.died else "finished" if step.finished else "timeout", frames=frame + 1)
                    if step.died:
                        choice = agent.last_choice
                        row["cause"] = cause(before, true_frame(world.game.env.get_ram(), world.game.start))
                        row["doing"] = (choice.verb + (f" ({choice.goal.kind})" if choice.goal else "")) if choice else ""
                    break
            row.update(progress=world.progress, score=world.score)
            world.close()
            print(f"{args.level} {name} {mode} run {seed}: {row['end']} after {row['frames']} frames, progress "
                  f"{row['progress']}" + (f": {row['cause']}, during {row['doing']}" if "cause" in row else ""), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
