"""Outcome sampling: the outcome network's training data, measured, not
taught.

At a decision point in a practice world (a domain's Practice: a random
level) the world's state is saved and every candidate choice (the domain's
choice space) is played from it by the same controller the agent uses,
then the state is put back. Its outcome (outcome): how it ended (the
controller's event), whether the agent died during it, or after it, doing
nothing, until it has been settled WINDOW frames, with no probe choice from
where it ended saving it (the chooser's first rule: not dying soon after
either, when nothing can be done about it), how much progress it made and
in how many frames, the points it gained, whether it finished the task, and
whether it left the agent stuck: no probe choice from where it ended (the
domain's probes, the agent's speed kept) feasible, safe and getting it on
(one choice at a time, the chooser walked Mario into a valley between
staircases and waited there), and the frames it took to settle after it
ended. Where a choice leaves the agent alive, settled and not done, the
play goes on from there for THEN more choices, made by the chooser whose
play visits the states (below), and what they come to is kept: the choices
made, their frames and progress, and whether the agent died or finished in
them. Where they end at a decision, alive and not done, that state is kept
too, with the candidates open from it and the one the same chooser takes
there. How the task ends after the choice (docs/requirements.md, section 7)
is learned from both: what those choices really came to, and from the
state they reached, the network's own guess for the choice taken there
(training.py). (Learned from the network's guess for the best-looking
choice there, of some thirty, the guesses came out ever more hopeful: some
800 frames too hopeful at the very next state, docs/generalization.md,
2026-11-27, and running away when eight choices were played on first,
2026-11-29.)

The states come from play by the domain's behaviour chooser, which takes
the domain's own exploration when it offers one (in Super Mario Bros: a
question block to bump, an item to collect) and a random candidate (a kind
of choice at random, then one of that kind) EXPLORE of the time, so that
the states include what a careful player would not get into. Every decision
point is kept: the state as the choice space's tokens, each candidate as
(kind, the slot of its thing, modifier), each outcome as numbers
(OUTCOME_FIELDS), and for each choice the index of the state the THEN
choices after it reached (-1: none kept: dead, done, not carried out, or
not at a decision within LONGEST frames a choice), those states'
tokens and their candidates. The kept states are many (a few for every
decision point's choices) and are stored small: each token group's tokens
as half-precision numbers, only those not all zero (next_<group>, with each
one's slot next_<group>_slot and each state's count of them
next_<group>_count; a group of one token per state: all of them), and each
state's candidates as the network outputs they are read from, one bit each
(next_cells, outcome_network.cells_of), with the output of the
candidate the chooser took there (next_taken; -1: its choice was none of
the candidates, as the hand-written chooser's mostly are).

    python -m retroagi.framework.sampling --domain smb --levels 2000 --output FOLDER
"""

import copy
import random
from typing import Callable, Optional, Sequence

import numpy as np

from . import registry
from .agent import Agent
from .outcome_network import cell_count, cells_of

# Frames after a choice ends, the agent settled, in which a death still
# counts against it (a landing an enemy walks into at once was no good
# landing), after up to FALLING frames for it to settle (a run ended over a
# pit arrives with Mario still falling into it).
WINDOW = 16
FALLING = 64
# A choice lasts at most this many frames, unless its domain says otherwise
# (Domain.longest).
LONGEST = 240
# The share of decisions the player makes at random.
EXPLORE = 0.3
# After a choice, the agent is stuck when no probe from where it left it is
# feasible, safe and makes at least this much progress.
STUCK_PROGRESS = 16
# A sampled play is given up once its driver has got no further for this
# many frames (the obstacle bench's limit for one obstacle): a stalled play
# samples the same few situations over and over, minutes of work for
# nothing new (a play of a level where the hand-written chooser stalls took
# over four minutes to sample).
STALLED = 900
# Choices played on after a sampled choice before the network's guess of
# how the task ends takes over (a whole screen is crossed in about six:
# docs/requirements.md, section 7; each may take LONGEST frames). None for a
# network that does not learn how the task ends (--then 0): the play-on is
# then half the cost of sampling, for nothing.
THEN = 8
OUTCOME_FIELDS = (
    "died",
    "died_after",
    "frames",
    "progress",
    "points",
    "finished",
    "stuck",
    "end",
    "falling",
    "then_choices",
    "then_frames",
    "then_progress",
    "then_died",
    "then_finished",
)
END = OUTCOME_FIELDS.index("end")
# A choice whose shard was sampled before the states choices leave the
# agent in were kept (its "choice_next"; -1 is none kept).
UNRECORDED = -2


def outcome(
    world, source, domain, choice, probe: bool = True, controller=None, rest: Optional[dict] = None
) -> tuple:
    """``choice`` played by ``controller`` (a new one of the domain's if not
    given: one that has learned nothing) from the practice world's present
    state, then WINDOW frames settled: the OUTCOME_FIELDS (stuck only when
    ``probe``; a death counts as stuck). The world is left where the play
    ended: with ``probe``, and the agent alive and not done, settled where
    the choice left it (the next decision's state). ``rest``: a dict kept
    across the candidates of one decision, so that what follows choices
    that leave the world exactly alike (refused before it moved, as more
    than half the candidates are, or a run stopped at the same wall) is
    found once for them all, by the saved world and the controller that
    would go on from it (_alike): the result is the same."""
    ends = domain.ends
    state = source.read(world)
    start, points = world.progress, world.score
    controller = controller or domain.controller()
    controller.observe(state)
    controller.start(choice, state)
    frames, died, finished, end = 0, False, False, controller.event
    longest = getattr(domain, "longest", LONGEST)
    while end is None:
        if frames >= longest:
            end = "timeout"
            break
        action = controller.press(state)
        # The frame on which the choice ends is played too, with the action
        # it gives, as in play (agent.Agent): a run's "blocked" comes 2
        # pixels short of the wall, and that frame stops Mario against it.
        step = world.step(action)
        if controller.event is None or step.over:
            frames += 1
        if step.over:
            died, finished = step.died, step.finished
            end = "died" if died else "finished" if finished else "timeout"
            break
        if controller.event is not None:
            end = controller.event
            break
        state = source.read(world)
        controller.observe(state)
    progress = world.progress - start
    # A choice can end with the agent unsettled (a run off a ledge); nothing
    # is chosen until it settles, so it does nothing until then, as in play.
    # (Probed in mid-air, a "jump" seemed to save Mario from the Goomba below
    # 1-1's third pipe, and running off it looked safe.)
    falling = 0
    while not (died or finished or world.settled) and falling < FALLING:
        step = world.step(domain.idle)
        falling += 1
        if step.over:
            died, finished = step.died, step.finished
            end = "died" if died else "finished" if finished else end
    ended = world.snapshot() if probe else None  # where the probes start, the agent's speed kept
    key = (
        _alike(ended, controller) if probe and rest is not None and not (died or finished) else None
    )
    if key in (rest or {}):
        died_after, finished, stuck, scored = rest[key]
        return (
            0.0,
            float(died_after),
            float(frames),
            float(progress),
            float(world.score + scored - points),
            float(finished),
            float(stuck),
            float(ends.index(end)),
            float(falling),
        )
    at_end = world.score
    died_after = False
    if not (died or finished):
        settled = 0
        for _ in range(FALLING + WINDOW):
            step = world.step(domain.idle)
            if step.over:
                died_after = step.died
                finished = finished or step.finished
                break
            settled = settled + 1 if world.settled else 0
            if settled >= WINDOW:
                break
    stuck = died or died_after
    if probe and not (died or finished):
        # Probed from where the choice ended, not after the window: settled
        # there first, Mario slid to rest, and a landing on a step at speed,
        # a jump across ready, was taken for a dead end. A death in the
        # window counts only when no probe (an escape among them) from
        # there survives: landing at speed on 1-1's two-column staircase
        # top, he slid off it standing, though jumping on across was safe.
        stuck, saved = True, False
        world.restore(ended)
        state = source.read(world)
        for option in domain.probes(state) + (domain.escapes(state) if died_after else []):
            r = outcome(world, source, domain, option, probe=False, controller=controller.another())
            world.restore(ended)
            safe = r[2] > 0 and ends[int(r[END])] != "infeasible" and not (r[0] or r[1])
            saved = saved or safe
            if safe and r[3] >= STUCK_PROGRESS:
                stuck = False
            if saved and not stuck:
                break
        if died_after and saved:
            died_after = False
    if key is not None:
        rest[key] = (died_after, finished, stuck, world.score - at_end)
    return (
        float(died),
        float(died_after),
        float(frames),
        float(progress),
        float(world.score - points),
        float(finished),
        float(stuck),
        float(ends.index(end)),
        float(falling),
    )


def _alike(saved, controller) -> bytes:
    """A key that two saved worlds and controllers share only when every
    bit of them is the same (what follows them is then the same)."""
    import hashlib
    import pickle

    return hashlib.blake2b(
        pickle.dumps((saved, controller.another()), protocol=5), digest_size=16
    ).digest()


class _Stop(Exception):
    pass


class _Counted:
    """``inner``, stopping the play (_Stop) at the decision after its
    ``limit``-th, with the choice ``inner`` takes there (taken). A choice
    refused as it starts is answered within the same frame (agent.Agent):
    one decision."""

    def __init__(self, inner, limit: int):
        self.inner, self.limit, self.calls, self.frame, self.last_frame = inner, limit, 0, 0, None
        self.taken = None

    def decide(self, state, last_event=None, last=None):
        if self.frame != self.last_frame:
            if self.calls >= self.limit:
                self.taken = self.inner.decide(state, last_event, last)
                raise _Stop
            self.calls, self.last_frame = self.calls + 1, self.frame
        return self.inner.decide(state, last_event, last)


class Sampler:
    """The chooser of a sampling play: at each decision it plays every
    candidate from the saved state and keeps the outcomes, then explores or
    lets the domain's behaviour chooser decide. Each candidate is played by
    a controller that knows what the playing ``agent``'s has learned so far
    (set by sample: a controller's model may adapt to what it sees)."""

    def __init__(
        self,
        domain,
        world,
        source,
        mode: str,
        rng: random.Random,
        explore: float = EXPLORE,
        driver: Optional[Callable] = None,
        then: int = THEN,
    ):
        self.domain, self.world, self.source, self.rng, self.explore = (
            domain,
            world,
            source,
            rng,
            explore,
        )
        self.then_choices = then
        self.agent = None
        self.behaviour = (driver or domain.behaviour)(mode)
        self.tokens = [[] for _ in domain.space.spec.groups]
        self.rows, self.outcomes = [], []
        self.next_tokens = [[] for _ in domain.space.spec.groups]
        self.next_slots = [[] for _ in domain.space.spec.groups]
        self.next_counts = [[] for _ in domain.space.spec.groups]
        self.next_cells, self.next_taken, self.choice_next = [], [], []

    def decide(self, state, last_event, last_choice):
        domain, space, world = self.domain, self.domain.space, self.world
        tokens, slots = space.tokens(state)
        saved = world.snapshot()
        options = space.candidates(state)
        index = len(self.tokens[0])
        for kept, token in zip(self.tokens, tokens):
            kept.append(token)
        rest = {}  # what follows a choice refused where the agent stands, found once
        for c in options:
            r = outcome(
                world,
                self.source,
                domain,
                c.choice,
                controller=self.agent.controller.another(),
                rest=rest,
            )
            then, left = (0.0,) * 5, -1
            if self.then_choices and not (
                r[0] or r[1] or r[5] or r[2] == 0 or domain.ends[int(r[END])] == "infeasible"
            ):
                *then, at_decision, taken = self.then(self.then_choices)
                if at_decision:
                    left = self._left_in(taken)
            self.outcomes.append(tuple(r) + tuple(float(v) for v in then))
            self.rows.append(
                (index, c.kind, slots.get(c.ref, -1) if c.ref is not None else -1, c.modifier)
            )
            self.choice_next.append(left)
            world.restore(saved)
        explored = domain.explore(state, options, self.rng)
        if explored is not None:
            return explored
        if self.rng.random() < self.explore:
            # a kind of choice at random, then one of that kind: bumps and
            # collects, a few among thirty landings, were almost never
            # tried, and no state had a mushroom out or Mario big
            kind = self.rng.choice(sorted({c.kind for c in options}))
            return self.rng.choice([c for c in options if c.kind == kind]).choice
        return self.behaviour.decide(state, last_event, last_choice)

    def then(self, choices: int) -> tuple:
        """The play gone on from the world's present state for ``choices``
        choices by a copy of the behaviour chooser, as it stands now, and a
        controller that knows what the playing agent's has learned: the
        choices made, the frames and progress, whether the agent died or
        finished, whether the play stopped at a decision (alive, not done,
        within LONGEST frames a choice) and the choice the chooser took there (else
        None). The world is left where it stopped."""
        world = self.world
        shared = getattr(self.behaviour, "predictor", None)
        chooser = _Counted(
            copy.deepcopy(self.behaviour, {id(shared): shared} if shared is not None else None),
            choices,
        )
        agent = Agent(
            self.source, lambda _: chooser, self.agent.controller.another, self.domain.idle
        )
        agent.chooser, agent.controller = chooser, self.agent.controller.another()
        start, frames = world.progress, choices * LONGEST
        for frame in range(frames):
            chooser.frame = frame
            try:
                action = agent.act(world)
            except _Stop:
                return (
                    chooser.calls,
                    frame,
                    world.progress - start,
                    False,
                    False,
                    True,
                    chooser.taken,
                )
            step = world.step(action)
            if step.over:
                return (
                    chooser.calls,
                    frame + 1,
                    world.progress - start,
                    step.died,
                    step.finished,
                    False,
                    None,
                )
        return chooser.calls, frames, world.progress - start, False, False, False, None

    def _left_in(self, taken=None) -> int:
        """The state a choice just played left the agent in (the world is
        there) kept, with its candidates and which of them is ``taken``
        (the network output it is read from; -1: none is): its index."""
        space = self.domain.space
        spec = space.spec
        state = self.source.read(self.world)
        tokens, slots = space.tokens(state)
        index = len(self.next_cells)
        for g, (group, token) in enumerate(zip(spec.groups, tokens)):
            token = np.asarray(token, np.float16)
            if not group.slots:
                self.next_tokens[g].append(token)
                continue
            used = np.flatnonzero(np.abs(token).sum(-1) > 0)
            self.next_tokens[g].extend(token[used])
            self.next_slots[g].extend(used)
            self.next_counts[g].append(len(used))
        options = space.candidates(state)
        rows = [
            (c.kind, slots.get(c.ref, -1) if c.ref is not None else -1, c.modifier) for c in options
        ]
        cells = np.zeros(cell_count(spec), bool)
        taken_at = -1
        if rows:
            at = cells_of(spec, *np.array(rows).T)
            cells[at] = True
            hit = [k for k, c in enumerate(options) if taken is not None and c.choice == taken]
            taken_at = int(at[hit[0]]) if hit else -1
        self.next_cells.append(np.packbits(cells))
        self.next_taken.append(taken_at)
        return index


def sample(
    domain,
    seed: int,
    mode: str,
    *,
    kind: str = "level",
    driver: Optional[Callable] = None,
    explore: float = EXPLORE,
    rng: Optional[random.Random] = None,
    stalled: int = STALLED,
    then: int = THEN,
) -> dict:
    """Play the domain's practice world of ``kind`` and ``seed`` in ``mode``
    (a whole level, or a skill scene until it is passed), sampling every
    candidate's outcome at every decision point: a shard of arrays (see
    module notes). ``driver(mode)`` makes the chooser whose play, with
    ``explore`` of its decisions made at random, visits the states (the
    domain's behaviour chooser if None; an outcome network's, so that a
    policy learns from where its own play takes it). The play is given up
    after ``stalled`` frames without progress beyond its furthest; after
    each sampled choice ``then`` more are played on (module notes)."""
    world = domain.practice(seed, kind)
    world.reset()
    source = domain.truth_source()
    sampler = Sampler(
        domain, world, source, mode, rng or random.Random(seed), explore, driver, then
    )
    agent = Agent(source, lambda _: sampler, domain.controller, domain.idle)
    agent.reset(seed, mode)
    sampler.agent = agent
    furthest, since = world.progress, 0
    for _ in range(world.budget):
        if world.step(agent.act(world)).over or world.passed:
            break
        since = 0 if world.progress > furthest else since + 1
        furthest = max(furthest, world.progress)
        if since >= stalled:
            break
    groups = domain.space.spec.groups
    states = len(sampler.tokens[0])
    shard = {
        g.name: np.array(kept, np.float32).reshape(
            (-1, g.slots, g.width) if g.slots else (-1, g.width)
        )
        for g, kept in zip(groups, sampler.tokens)
    }
    shard["choices"] = np.array(sampler.rows, np.int32).reshape(
        -1, 4
    )  # state, kind, slot, modifier
    shard["outcomes"] = np.array(sampler.outcomes, np.float32).reshape(-1, len(OUTCOME_FIELDS))
    for g, kept, at, count in zip(
        groups, sampler.next_tokens, sampler.next_slots, sampler.next_counts
    ):
        shard[f"next_{g.name}"] = np.array(kept, np.float16).reshape(-1, g.width)
        if g.slots:
            shard[f"next_{g.name}_slot"] = np.array(at, np.uint8)
            shard[f"next_{g.name}_count"] = np.array(count, np.uint8)
    shard["next_cells"] = np.array(sampler.next_cells, np.uint8).reshape(
        -1, (cell_count(domain.space.spec) + 7) // 8
    )
    shard["next_taken"] = np.array(sampler.next_taken, np.int32)
    shard["choice_next"] = np.array(sampler.choice_next, np.int32)
    shard["seed"] = np.full(states, seed, np.int32)
    shard["mode"] = np.full(states, domain.modes.index(mode), np.int8)
    shard["kinds"] = np.array([kinds_of(domain.space.spec)])
    return shard


def kinds_of(spec) -> str:
    """The kinds of choice of a choice space (their names, token groups,
    heads and variants), as a sampled shard records them: what its rows'
    (kind, modifier) mean."""
    import json

    return json.dumps([[k.name, k.group, k.first, k.modifiers] for k in spec.kinds])


_DRIVERS: dict = {}  # (a worker process loads a driver's network once)


def _driver(domain, driver: Optional[str]):
    """``driver(mode)`` named on the command line: None for the domain's
    behaviour chooser, else the path of an outcome network."""
    if driver is None:
        return None
    if driver not in _DRIVERS:
        from .chooser import network_choosers

        _DRIVERS[driver] = network_choosers(domain, driver)
    return _DRIVERS[driver]


def _sample_one(job: tuple) -> tuple:
    name, use, kind, seed, mode, folder, driver, explore, then = job
    domain = registry.load(name, use)
    shard = sample(
        domain, seed, mode, kind=kind, driver=_driver(domain, driver), explore=explore, then=then
    )
    np.savez_compressed(f"{folder}/{kind}_{seed:06d}_{mode}.npz", **shard)
    return seed, mode, len(shard["seed"]), len(shard["choices"])


def collect(
    domain,
    seeds,
    folder: str,
    workers: int = 8,
    scenes: Sequence[int] = (),
    driver: Optional[str] = None,
    explore: float = EXPLORE,
    then: int = THEN,
) -> list:
    """sample on ``workers`` processes, one shard file each in ``folder``:
    a whole level for every seed of ``seeds`` in every mode, and a skill
    scene of every kind for every seed of ``scenes`` (in one mode, by
    turns: a scene's outcomes do not depend on it). (seed, mode, states,
    choices) per shard. ``driver``: the path of the outcome network whose
    play visits the states (the domain's behaviour chooser if None);
    ``then``: the choices played on after each sampled one."""
    import multiprocessing
    from pathlib import Path

    Path(folder).mkdir(parents=True, exist_ok=True)
    used, modes = registry.used(domain), domain.modes
    jobs = [
        (domain.name, used, "level", seed, mode, folder, driver, explore, then)
        for seed in seeds
        for mode in modes
    ]
    jobs += [
        (
            domain.name,
            used,
            kind,
            seed,
            modes[(seed + k) % len(modes)],
            folder,
            driver,
            explore,
            then,
        )
        for seed in scenes
        for k, kind in enumerate(domain.practices)
        if kind != "level"
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return list(pool.imap_unordered(_sample_one, jobs, chunksize=4))


def _joined(shards: list) -> dict:
    """Shards joined, each choice's state index made global. A token group
    sampled when it had fewer numbers (a kind of thing added to the domain
    since, whose number is appended at the end) is filled out with zeros:
    nothing then was of the new kind. "kinds" is the set of choice spaces
    the shards were sampled with (kinds_of; "" for a shard from before they
    were recorded)."""
    spaces = sorted({str(s.pop("kinds", [""])[0]) for s in shards})
    for s in shards:
        # (sampled before the choice taken at a kept state was: none known)
        if "next_cells" in s and "next_taken" not in s:
            s["next_taken"] = np.full(len(s["next_cells"]), -1, np.int32)
    kept = {k: v for s in shards for k, v in s.items() if k.startswith("next_")}
    for s in shards:
        # (a shard sampled before the states choices leave the agent in were
        # kept: none, and every choice UNRECORDED)
        if "choice_next" not in s:
            s["choice_next"] = np.full(len(s["choices"]), UNRECORDED, np.int32)
            for k, v in kept.items():
                s[k] = np.zeros((0,) + v.shape[1:], v.dtype)
    for key in shards[0]:
        widest = max(s[key].shape[-1] for s in shards)
        for s in shards:
            if s[key].ndim >= 2 and s[key].shape[-1] < widest:
                pad = [(0, 0)] * (s[key].ndim - 1) + [(0, widest - s[key].shape[-1])]
                s[key] = np.pad(s[key], pad)
    offset, choices, ahead, left = 0, [], 0, []
    for shard in shards:
        c = shard["choices"].copy()
        c[:, 0] += offset
        choices.append(c)
        offset += len(shard["seed"])
        n = shard["choice_next"].copy()
        n[n >= 0] += ahead
        left.append(n)
        ahead += len(shard.get("next_cells", ()))
    special = ("choices", "choice_next")
    out = {k: np.concatenate([s[k] for s in shards]) for k in shards[0] if k not in special}
    out["choices"] = np.concatenate(choices)
    out["choice_next"] = np.concatenate(left)
    out["kinds"] = spaces
    return out


def load(folder) -> dict:
    """Every shard in ``folder`` (or in each of several folders) joined."""
    from pathlib import Path

    folders = [folder] if isinstance(folder, (str, Path)) else list(folder)
    return _joined([dict(np.load(p)) for f in folders for p in sorted(Path(f).glob("*.npz"))])


def pack(folder: str, parts: int = 8) -> None:
    """The shard files in ``folder`` joined into ``parts`` larger ones
    (part_NN.npz; fewer files to keep), the shards removed."""
    from pathlib import Path

    files = sorted(p for p in Path(folder).glob("*.npz") if not p.name.startswith("part_"))
    for k in range(parts):
        group = files[k::parts]
        if not group:
            continue
        joined = _joined([dict(np.load(p)) for p in group])
        if len(joined["kinds"]) != 1:
            raise ValueError(
                f"shards in {folder} were sampled for different kinds of choice: {joined['kinds']}"
            )
        np.savez_compressed(
            Path(folder) / f"part_{k:02d}.npz", **{**joined, "kinds": np.array(joined["kinds"])}
        )
        for p in group:
            p.unlink()


def main(argv=None) -> int:
    import argparse
    import time

    parser = argparse.ArgumentParser(
        description="Sample every candidate choice's outcome in practice worlds"
    )
    registry.arguments(parser)
    parser.add_argument(
        "--levels", type=int, default=100, help="whole levels (seeds from --first-seed)"
    )
    parser.add_argument(
        "--scenes", type=int, default=0, help="skill scenes of each kind (seeds from --first-seed)"
    )
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument(
        "--driver",
        help="an outcome network whose play visits the states "
        "(the domain's behaviour chooser if not given)",
    )
    parser.add_argument(
        "--explore", type=float, default=EXPLORE, help="the share of decisions made at random"
    )
    parser.add_argument(
        "--then",
        type=int,
        default=THEN,
        help="choices played on after each sampled one, for how the task ends (0: none)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True, help="folder for the shard files")
    args = parser.parse_args(argv)
    domain = registry.chosen(args)
    if args.driver:
        from .outcome_network import parts_of

        wrong = {p: n for p, n in parts_of(args.driver).items() if domain.chosen.get(p) != n}
        if wrong:  # its choices would not be the ones recorded
            parser.error(
                f"the driver was made for {wrong}: sample with --use "
                + " ".join(f"{p}={n}" for p, n in wrong.items())
            )
    start = time.time()
    rows = collect(
        domain,
        range(args.first_seed, args.first_seed + args.levels),
        args.output,
        args.workers,
        scenes=range(args.first_seed, args.first_seed + args.scenes),
        driver=args.driver,
        explore=args.explore,
        then=args.then,
    )
    pack(args.output)
    seconds = time.time() - start
    states, choices = sum(r[2] for r in rows), sum(r[3] for r in rows)
    print(
        f"{len(rows)} plays: {states} states, {choices} choices in {seconds:.0f} s"
        f" ({choices / seconds * 3600 / 1e6:.2f} million choices an hour)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
