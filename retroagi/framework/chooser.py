"""The chooser: fixed priorities on predicted outcomes (user, 2026-11-07,
for Super Mario Bros: "1. Don't die, 2. Progress to the right, 3. get
coins and power-ups", in that order).

At a decision the predictor gives every candidate choice's outcome
(interfaces.OutcomePredictor; outcome_network.PREDICTIONS). Then:
1. don't die: of the choices the controller can carry out, keep those whose
   chance of death is at most SAFE, or within SLACK of the safest one when
   none is that safe; and of those, the ones not likely to leave the agent
   stuck (from where no choice gets it on: a valley between staircases,
   entered for its quick progress, held Mario there), if any;
2. progress: of those, the one bringing the most progress a frame (frames
   counted from MIN_FRAMES up, so a short wait is no free win), and above
   all one likely (at least an even chance) to finish the task (weighed by
   its chance, a 1% chance far from the flag outweighed a jump over 1-1's
   first Goomba and Mario ran back into it);
3. points: a point is worth ``point_value`` units of progress a frame, so
   gathering wins when it costs little progress (0: points are worth
   nothing).
Waiting and retreating come out of the rules: when every way on risks
death, a wait or a step back that does not is the one kept.

A network that also gives how the task ends after each choice (its chance
of being finished, "reach", and how long it takes: docs/requirements.md,
section 7) is chosen by that instead of rules 1 and 2: of the choices the
controller can carry out, those whose chance of finishing the task is
within REACH_SLACK (a share of it) of the best; of those, the one that
loses the fewest frames on the way to the end, a point worth
``point_value`` times TIME_UNIT frames (best_ends). The time to the end is given as
frames lost: the frames to the end less the progress still to make at the
domain's pace. What is still to make is the same whatever is chosen now,
so the fewest frames lost is the fewest frames to the end; but how far the
end is cannot be seen (a random level's length is not on the screen), and
the frames lost on the way can: a network asked for the frames to the end
guessed about the same for every choice, and the shortest, a wait, was
taken again and again (2026-11-23). A choice's frames lost are its own,
from its predicted frames and progress (frames_lost), and those the network
gives for after it ("lost"): asked for the whole, it guessed alike for a
run ahead and a run back, and Mario stepped back and forth until the time
ran out (2026-11-23). Rules 1 and 2 stay for a network trained before it
gave the end.

What was tried is remembered for a short while: a choice taken from a spot
(the choice space's place) is not taken from it again until the agent
reaches new ground (the space's new_ground beyond its furthest so far; then
all is forgotten), unless nothing else is left; waits while things move may
repeat, and forget what was tried from the spot (the things have moved on),
but not the choices about still things the controller could not carry out
from it, infeasible or blocked (by 1-1's third pipe Mario tried the pipe's
top, and ran into the pipe, after every wait). After MAX_WAITS waits at a
spot, waiting there counts as tried too: rule 1 then keeps the least risky
way on. One choice at a time the chooser had tried two failing landings by
turns, and gone round a staircase it could not climb: land on a step, back
down, run into it, land again. Without the forgetting, it waited beside the
third pipe, every way on tried, while a Goomba walked up from behind: the
jump back over it had been tried there before.
"""

from typing import Callable

import numpy as np

from .spec import PREDICTIONS

# The settings below were searched in Block SMB (seeds from 120000, the
# 800 plays to confirm: docs/generalization.md, 2026-12-02): none of the
# values tried did better than these.
SAFE = 0.05
# Waits at one spot after which waiting there counts as tried until new
# ground: before 1-1's second pipe every way on was a few points riskier
# than the 5% kept (a hidden plant in any pipe, the random levels taught),
# and Mario waited until the time ran out.
MAX_WAITS = 4
SLACK = 0.02
MIN_FRAMES = 8
# Choosing by the task's end: the choices kept, within this share of the
# best chance of finishing; and the frames a point's worth is counted in
# (point_value is progress a frame for rules 1 and 2).
REACH_SLACK = 0.02
TIME_UNIT = 64.0
DEATH, INFEASIBLE, FINISHED, STUCK, PROGRESS, FRAMES, POINTS, REACH, LOST = range(len(PREDICTIONS))
# The controller's events that say a choice could not be carried out.
REFUSED = ("infeasible", "blocked")


def frames_lost(frames, progress, after, pace: float):
    """A choice's frames lost to the task's end: its own (``frames`` less
    ``progress`` at ``pace``) and ``after`` it."""
    return frames - progress / pace + after


def best_ends(reach, lost, allowed, owner, groups: int, points=None, point_value: float = 0.0):
    """For choices in ``groups`` sets (``owner`` [N]: each choice's set),
    the one picked by the task's end (module notes) among those
    ``allowed``: [groups] indices into the N choices, -1 where a set has
    none allowed. Works on numpy arrays or torch tensors alike."""
    torch_like = not isinstance(reach, np.ndarray)
    if torch_like:
        import torch

        lib, inf = torch, torch.tensor(float("inf"), device=reach.device)
        neg = lambda x: torch.where(allowed, x, -inf)  # noqa: E731
        best = torch.full(
            (groups,), -float("inf"), dtype=reach.dtype, device=reach.device
        ).scatter_reduce(0, owner, neg(reach), "amax")
    else:
        lib, inf = np, np.inf
        neg = lambda x: np.where(allowed, x, -inf)  # noqa: E731
        best = np.full(groups, -inf)
        np.maximum.at(best, owner, neg(reach))
    kept = allowed & (reach >= best[owner] * (1 - REACH_SLACK))
    score = -lost / TIME_UNIT + (point_value * points if points is not None else 0.0)
    score = lib.where(kept, score, -inf)
    if torch_like:
        top = torch.full(
            (groups,), -float("inf"), dtype=reach.dtype, device=reach.device
        ).scatter_reduce(0, owner, score, "amax")
        index = torch.arange(len(score), device=reach.device)
        hit = kept & (score >= top[owner])
        picked = torch.full((groups,), -1, dtype=torch.long, device=reach.device).scatter_reduce(
            0, owner[hit], index[hit], "amax", include_self=True
        )
    else:
        top = np.full(groups, -inf)
        np.maximum.at(top, owner, score)
        picked = np.full(groups, -1)
        hit = np.flatnonzero(kept & (score >= top[owner]))
        np.maximum.at(picked, owner[hit], hit)
    return picked


class OutcomeChooser:
    def __init__(self, predictor, space, point_value: float = 0.0, pace: float = 1.0):
        self.predictor, self.space, self.point_value, self.pace = (
            predictor,
            space,
            point_value,
            pace,
        )
        self.last = None  # (candidates, predictions, picked index): for inspection
        self.tried: dict = {}  # spot -> the choices taken from it
        self.refused: dict = {}  # spot -> the choices about still things found impossible there
        self.waits: dict = {}  # spot -> waits taken there
        self.picked = None  # (spot, signature, candidate) of the last choice
        self.furthest = float("-inf")

    def decide(self, state, last_event=None, last=None):
        space = self.space
        options = space.candidates(state)
        p = self.predictor.predict(state, options)
        feasible = p[:, INFEASIBLE] < 0.5
        if last_event in REFUSED and self.picked is not None and space.still(self.picked[2]):
            self.refused.setdefault(self.picked[0], set()).add(self.picked[1])
        progress, spot = space.place(state)
        if progress >= self.furthest + space.new_ground:
            self.tried.clear()
            self.refused.clear()
            self.waits.clear()
        self.furthest = max(self.furthest, progress)
        signatures = [space.signature(o, state) for o in options]
        waited_out = self.waits.get(spot, 0) >= MAX_WAITS
        fresh = np.array(
            [
                sig not in self.tried.get(spot, ())
                and sig not in self.refused.get(spot, ())
                and not (waited_out and space.waits(o))
                for sig, o in zip(signatures, options)
            ]
        )
        if (feasible & fresh).any():
            feasible &= fresh
        if not feasible.any():
            feasible = np.ones(len(p), bool)
        if not np.isnan(p[:, REACH]).any():
            lost = frames_lost(p[:, FRAMES], p[:, PROGRESS], p[:, LOST], self.pace)
            best = int(
                best_ends(
                    p[:, REACH],
                    lost,
                    feasible,
                    np.zeros(len(p), int),
                    1,
                    p[:, POINTS],
                    self.point_value,
                )[0]
            )
        else:
            risk = np.where(feasible, p[:, DEATH], np.inf)
            allowed = risk <= max(SAFE, risk.min() + SLACK)
            if (allowed & (p[:, STUCK] < 0.5)).any():
                allowed &= p[:, STUCK] < 0.5
            value = (
                p[:, PROGRESS] / np.maximum(p[:, FRAMES], MIN_FRAMES)
                + self.point_value * p[:, POINTS]
                + (p[:, FINISHED] >= 0.5) * 100.0
            )
            best = int(np.argmax(np.where(allowed, value, -np.inf)))
        self.last = (options, p, best)
        self.picked = (spot, signatures[best], options[best])
        waiting = space.waits(options[best])
        if waiting:
            self.waits[spot] = self.waits.get(spot, 0) + 1
        if waiting and space.changing(state):
            self.tried.pop(spot, None)  # the things move on: what failed here may work after
        else:
            self.tried.setdefault(spot, set()).add(signatures[best])
        return options[best].choice


def network_choosers(domain, path: str, device=None, risk_std: float | None = None) -> Callable:
    """``make_chooser(mode)`` for ``domain`` on the outcome network (or
    ensemble of networks) saved at ``path``: the domain's chooser on that
    predictor's outputs, with the parts the network was made for."""
    from .devices import select_device
    from .outcome_network import EnsemblePredictor, NetworkPredictor, check, load_models

    device = device or select_device("auto")
    models, saved_risk_std = load_models(path, device)
    parts = models[0].parts
    if parts:
        domain = domain.using(**parts)
    for model in models:
        check(model, domain.space.spec)
    if len(models) == 1:
        predictor = NetworkPredictor(models[0], domain.space, device)
    else:
        predictor = EnsemblePredictor(
            models, domain.space, device, risk_std=saved_risk_std if risk_std is None else risk_std
        )
    return lambda mode: domain.chooser(predictor, mode)
