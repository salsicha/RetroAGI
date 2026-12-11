"""Train the outcome network (outcome_network.py) on sampled outcomes
(sampling.py) and measure it on outcomes sampled in fresh practice worlds.

Each step takes BATCH sampled choices at random, runs the network on their
states and compares its predictions for those choices with what happened:
the chances (death during the choice or after it, infeasible, finishing the
task, stuck) by cross-entropy, the amounts (progress, frames, points, at
the network's SCALES) by a Huber loss on choices the controller could carry
out. Half of each batch is drawn by how far off the network last was on
each choice's chances, each choice weighed by the inverse of its chance of
being drawn (Focus): the same is learned, with more of the learning where
the network is wrong.

How the task ends after each choice (the chance it is finished, "reach",
and the frames lost after it on the way, "lost": docs/requirements.md,
section 7, and chooser's module notes) is learned from what the choices
played on after it really came to (sampling.THEN of them) and, from the
state they reached, by bootstrapping. A choice that killed, or after which
the agent died in those choices, ends the task unfinished; one that
finished it, finished, with nothing lost after it; one after which those
choices finished it, finished, with their frames lost. Any other left the
agent, after those choices, in a state the sampling kept, with the
candidates open there and the one the same chooser took there; its frames
lost are those of the choices played on, and those after them: a copy of
the network (refreshed every TARGET_EVERY steps) says how the choice taken
there ends, and the choice's end is that: its chance, and its frames lost,
its own (from its predicted frames and progress at the domain's pace) and
those after it. Each refresh carries the guess THEN + 1 choices further
ahead, until it reaches the task's end. Where the choice taken there is
none of the candidates (the hand-written chooser's mostly are not), the
end is not bootstrapped. (Bootstrapped from the best-looking candidate
there instead, by the chooser's rule, the best of some thirty uncertain
guesses is too good and nothing bounds it: the guesses of frames lost ran
ever more hopeful, by thousands of frames, docs/generalization.md,
2026-11-29.) Outcomes sampled before such states were kept teach no end.
With --half-life H, the frames lost further on count for less: what the
network guesses from the state the choices played on reached is weighed
by a half for every H frames those choices took (their own frames lost
count in full). Counted in full (H 0), a guess leans on the guess after it
for 93% of the choices it is learned from and on a real end for 7%, and
the network cannot see how far the end is: the guesses settled near 1,900
frames, twice what a whole level can cost (docs/generalization.md,
2026-12-02). What lies screens ahead in a level drawn at random is the
same whatever is chosen now, so it tells the choices apart no better for
being counted in full.

A network trained with --no-ends gives only the predictions before the
end's (outcome_network.FIRST_PREDICTIONS), and the chooser picks among its
choices by the priorities (chooser.py): for outcomes sampled with no
choices played on (sampling --then 0).

The measures, per kind of choice: how well the death chance ranks deaths
first (the area under the ROC curve), its mean error, how often
"infeasible" and "stuck" are called right, the progress error, and on all
choices the end's errors against its bootstrapped targets (by the network
measured).

    python -m retroagi.framework.training --domain smb --data FOLDER --fresh FOLDER --output FOLDER
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import registry
from .chooser import frames_lost
from .devices import select_device
from .outcome_network import (
    AMOUNTS,
    CHANCES,
    FIRST_PREDICTIONS,
    PREDICTIONS,
    SCALES,
    ChoiceSpec,
    OutcomeConfig,
    OutcomeNetwork,
    TokenGroup,
    all_cells,
    cell_count,
    pick,
    save,
)
from .sampling import OUTCOME_FIELDS, kinds_of, load

BATCH = 2048
# (the larger network went on learning to 40,000: outcome_network.OutcomeConfig)
STEPS = 40_000
LEARNING_RATE = 3e-4
# Steps between refreshes of the copy of the network the ends are
# bootstrapped from.
TARGET_EVERY = 500
# The share of each batch drawn by how far off the network is (Focus).
FOCUS = 0.5
DEATH_, INFEASIBLE_, FINISHED_, STUCK_, PROGRESS_, FRAMES_ = range(6)
REACH, LOST = PREDICTIONS.index("reach"), PREDICTIONS.index("lost")


def targets(outcomes: np.ndarray, ends: tuple, pace: float = 1.0) -> np.ndarray:
    """[N, PREDICTIONS] from the sampled OUTCOME_FIELDS: death (during or
    after), infeasible (the controller ended it before its first frame:
    found infeasible, or blocked at once; a blocked run counted as feasible
    was picked again and again against a wall), finished, stuck, then
    progress, frames and points at the network's SCALES; then the task's end
    where the choice, or the choices played on after it, settle it (reach:
    0 if the agent died, 1 if it finished; lost after it: 0 if the choice
    finished it, the frames those choices lost at ``pace`` if they did), NaN
    where it is bootstrapped (Data.aim)."""
    f = fields(outcomes)
    nothing = (f["frames"] == 0) & (f["died"] == 0) & (f["finished"] == 0)
    died = np.maximum(f["died"], f["died_after"])
    done = (died == 0) & (f["finished"] > 0)
    dead = np.maximum(died, f["then_died"]) > 0
    then = ~dead & ~done & (f["then_finished"] > 0)
    return np.stack(
        [
            died,
            ((f["end"] == ends.index("infeasible")) | nothing).astype(np.float32),
            f["finished"],
            f["stuck"],
            f["progress"] / SCALES[0],
            f["frames"] / SCALES[1],
            f["points"] / SCALES[2],
            np.where(dead, 0.0, np.where(done | then, 1.0, np.nan)),
            np.where(done, 0.0, np.where(then, then_lost(f, pace), np.nan)) / SCALES[3],
        ],
        axis=1,
    ).astype(np.float32)


def fields(outcomes: np.ndarray) -> dict:
    """The sampled OUTCOME_FIELDS by name; those sampled before a field was
    added are zeros (no choices were played on after each choice)."""
    outcomes = np.pad(outcomes, [(0, 0), (0, len(OUTCOME_FIELDS) - outcomes.shape[1])])
    return {name: outcomes[:, k] for k, name in enumerate(OUTCOME_FIELDS)}


def then_lost(f: dict, pace: float) -> np.ndarray:
    """The frames lost by the choices played on after each choice (the
    OUTCOME_FIELDS ``f``): their frames less their progress at ``pace``."""
    return f["then_frames"] - f["then_progress"] / pace


class Data:
    """A folder of shards on ``device``: the states' tokens (one tensor per
    token group of ``spec``), the choices (state, kind, slot, modifier) and
    their targets."""

    def __init__(
        self,
        folder: str,
        spec: ChoiceSpec,
        ends: tuple,
        device,
        pace: float = 1.0,
        half_life: float = 0.0,
    ):
        d = load(folder)  # (one folder, or several: their shards together)
        if d["kinds"] != [kinds_of(spec)]:
            raise ValueError(
                f"outcomes in {folder} were sampled for other kinds of choice than the domain's "
                f"(a row's kind and modifier would mean another choice): {d['kinds']}"
            )
        self.spec = spec
        self.widths = tuple(d[g.name].shape[-1] for g in spec.groups)
        # (sampled when a group had fewer numbers: zeros for those added since, sampling._joined)
        self.tokens = [
            torch.as_tensor(
                np.pad(
                    d[g.name],
                    [(0, 0)] * (d[g.name].ndim - 1) + [(0, g.width - d[g.name].shape[-1])],
                ),
                device=device,
            )
            for g in spec.groups
        ]
        self.choices = torch.as_tensor(d["choices"].astype(np.int64), device=device)
        self.targets = torch.as_tensor(targets(d["outcomes"], ends, pace), device=device)
        self.pace = pace
        self.then_lost = torch.as_tensor(then_lost(fields(d["outcomes"]), pace), device=device)
        # What the guess after the choices played on counts for (module notes).
        frames = fields(d["outcomes"])["then_frames"]
        self.then_weight = torch.as_tensor(
            0.5 ** (frames / half_life) if half_life else np.ones_like(frames), device=device
        )
        # The states choices left the agent in, stored small (sampling's
        # module notes): each group's tokens not all zero, their slots, and
        # each state's count of them, from next_start; each state's
        # candidates as one bit for each network output.
        self.left_in = torch.as_tensor(d["choice_next"].astype(np.int64), device=device)
        self.next_cells = torch.as_tensor(
            d.get("next_cells", np.zeros((0, (cell_count(spec) + 7) // 8), np.uint8)), device=device
        )
        self.next_taken = torch.as_tensor(
            d.get("next_taken", np.full(len(self.next_cells), -1)).astype(np.int64), device=device
        )
        self.next_tokens, self.next_slot, self.next_start, self.next_count = [], [], [], []
        for g in spec.groups:
            k = d.get(f"next_{g.name}", np.zeros((0, g.width), np.float16))
            self.next_tokens.append(
                torch.as_tensor(np.pad(k, [(0, 0), (0, g.width - k.shape[-1])]), device=device)
            )
            if g.slots:
                count = torch.as_tensor(
                    d.get(f"next_{g.name}_count", np.zeros(0, np.uint8)).astype(np.int64),
                    device=device,
                )
                self.next_count.append(count)
                self.next_start.append(torch.cumsum(count, 0) - count)
                self.next_slot.append(
                    torch.as_tensor(
                        d.get(f"next_{g.name}_slot", np.zeros(0, np.uint8)), device=device
                    )
                )
            else:
                self.next_count.append(None)
                self.next_start.append(None)
                self.next_slot.append(None)

    def __len__(self):
        return len(self.choices)

    def outputs(self, model, rows, ahead=None):
        """The predictions for the choices ``rows`` and their targets, the
        ends bootstrapped from the network ``ahead`` (none: those not
        settled by the choice itself are NaN)."""
        c = self.choices[rows]
        out = model(*(t[c[:, 0]] for t in self.tokens))
        target = self.targets[rows]
        if ahead is not None:
            target = self.aim(ahead, rows, target)
        return pick(self.spec, out, c[:, 1], c[:, 2], c[:, 3]), target

    def aim(self, ahead, rows, target):
        """``target`` with the ends of the choices ``rows`` that left the
        agent in a kept state bootstrapped from the network ``ahead``, by
        the choice taken there (module notes)."""
        left = self.left_in[rows]
        has = left >= 0
        if not has.any():
            return target
        reach, lost = self.ends_from(ahead, left[has])
        target = target.clone()
        aimed = target[has]
        aimed[:, REACH] = reach
        aimed[:, LOST] = (self.then_lost[rows][has] + self.then_weight[rows][has] * lost) / SCALES[
            3
        ]
        target[has] = aimed
        return target

    def frames_lost(self, p):
        """The frames each choice of the network's outputs ``p`` [N, P]
        loses to the task's end, its own and after it."""
        return frames_lost(
            p[:, FRAMES_] * SCALES[1],
            p[:, PROGRESS_] * SCALES[0],
            p[:, LOST] * SCALES[3],
            self.pace,
        )

    def end_tokens(self, states):
        """The kept states ``states`` [B]: their tokens, one tensor per
        group as forward reads them."""
        tokens = []
        for g, kept, slot, start, count in zip(
            self.spec.groups, self.next_tokens, self.next_slot, self.next_start, self.next_count
        ):
            if not g.slots:
                tokens.append(kept[states].float())
                continue
            n = count[states]
            owner = torch.repeat_interleave(torch.arange(len(states), device=states.device), n)
            first = torch.cumsum(n, 0) - n
            rows = (
                start[states][owner] + torch.arange(len(owner), device=states.device) - first[owner]
            )
            dense = torch.zeros(len(states), g.slots, g.width, device=states.device)
            dense[owner, slot[rows].long()] = kept[rows, : g.width].float()
            tokens.append(dense)
        return tokens

    def ends_from(self, ahead, states):
        """From each kept state ``states`` [B]: the chance the network
        ``ahead`` gives the choice taken there of finishing the task, and
        the frames it loses to the end, its own and after it (NaN both
        where the choice taken there is none of the candidates)."""
        with torch.no_grad():
            p = all_cells(ahead(*self.end_tokens(states)))
            taken = self.next_taken[states]
            found = taken >= 0
            p = p[torch.arange(len(states), device=states.device), taken.clamp(min=0)]
            reach, lost = torch.sigmoid(p[:, REACH]), self.frames_lost(p)
            nan = torch.full_like(reach, float("nan"))
            return torch.where(found, reach, nan), torch.where(found, lost, nan)


def _fit_spec(spec: ChoiceSpec, widths: tuple) -> ChoiceSpec:
    """Trim token groups in ``spec`` to the widths actually present in the
    sampled shards, so appended features absent from older shards are never
    left with untrained weights or unmasked phantom tokens."""
    groups = []
    for g, w in zip(spec.groups, widths):
        if w < g.width:
            present = (g.present[0], min(g.present[1], w)) if g.present is not None else None
            groups.append(TokenGroup(g.name, g.slots, w, g.heads, g.scale[:w], present))
        else:
            groups.append(g)
    return ChoiceSpec(tuple(groups), spec.kinds)


def loss_of(predicted, target, weight=None, feasible_chances: bool = False):
    """Cross-entropy on the chances, a Huber loss on the amounts, both only
    where the choice could be carried out and the target is known (the
    first four chances: always, or with ``feasible_chances=True`` only
    ``infeasible`` on all rows and ``death``/``finished``/``stuck`` on
    feasible choices); each choice counted by its ``weight`` (all alike if
    None)."""
    first, amounts_now = list(CHANCES[:4]), list(AMOUNTS[:3])
    weight = torch.ones(len(target), device=target.device) if weight is None else weight

    def mean(each, rows):  # each choice's loss, its weight its share
        w = weight[rows]
        return (each.reshape(len(w), -1).mean(1) * w).sum() / w.sum()

    every = torch.ones(len(target), dtype=torch.bool, device=target.device)
    feasible = target[:, INFEASIBLE_] < 0.5
    if feasible_chances:
        loss = mean(
            nn.functional.binary_cross_entropy_with_logits(
                predicted[:, INFEASIBLE_], target[:, INFEASIBLE_], reduction="none"
            ),
            every,
        )
        cond = [DEATH_, FINISHED_, STUCK_]
        if feasible.any():
            loss = loss + mean(
                nn.functional.binary_cross_entropy_with_logits(
                    predicted[feasible][:, cond], target[feasible][:, cond], reduction="none"
                ),
                feasible,
            )
    else:
        loss = mean(
            nn.functional.binary_cross_entropy_with_logits(
                predicted[:, first], target[:, first], reduction="none"
            ),
            every,
        )
    if feasible.any():
        loss = loss + mean(
            nn.functional.smooth_l1_loss(
                predicted[feasible][:, amounts_now],
                target[feasible][:, amounts_now],
                reduction="none",
            ),
            feasible,
        )
    for k, chance in ((REACH, True), (LOST, False)):
        if k >= predicted.shape[1]:  # (a network that does not give the end)
            break
        known = feasible & torch.isfinite(target[:, k])
        if known.any():
            each = (
                nn.functional.binary_cross_entropy_with_logits
                if chance
                else nn.functional.smooth_l1_loss
            )(predicted[known, k], target[known, k], reduction="none")
            loss = loss + mean(each, known)
    return loss


def chances_missed(predicted, target):
    """How far off each choice's first four chances are (their
    cross-entropies, summed): how much it has left to teach."""
    first = list(CHANCES[:4])
    return nn.functional.binary_cross_entropy_with_logits(
        predicted[:, first].detach(), target[:, first], reduction="none"
    ).sum(1)


class Focus:
    """Which sampled choices a batch is drawn from: a share ``focus`` of it
    by how far off the network last was on each choice's chances
    (chances_missed; a choice not yet drawn counts as far off), the rest
    alike, and each choice's weight in the loss the inverse of its chance
    of being drawn, so that what is learned is the same as from choices
    drawn alike, but more of the learning goes where the network is wrong.
    Of the choices the kept network gave between 5% and 50% of not being
    carried out, half could not be (docs/generalization.md, 2026-12-03),
    and every choice of every sampled state is drawn alike otherwise,
    though most are long since learned. The draw by how far off is from a
    copy of those amounts refreshed every EVERY steps."""

    EVERY = 50

    def __init__(self, count: int, focus: float, device):
        self.count, self.focus, self.device = count, focus, device
        self.missed = torch.ones(count, device=device)
        self.steps = 0
        self._refresh()

    def _refresh(self):
        self.drawn_by = self.missed.clone()
        self.total = float(self.drawn_by.double().sum())
        self.cumulative = torch.cumsum(self.drawn_by.double(), 0)

    def draw(self, batch: int):
        """(rows, their weights in the loss)."""
        if self.steps % self.EVERY == 0:
            self._refresh()
        self.steps += 1
        focused = int(round(batch * self.focus))
        alike = torch.randint(0, self.count, (batch - focused,), device=self.device)
        if focused:
            at = torch.rand(focused, device=self.device, dtype=torch.float64) * self.total
            by = torch.searchsorted(self.cumulative, at).clamp_(max=self.count - 1)
            rows = torch.cat([alike, by])
        else:
            rows = alike
        chance = (1 - self.focus) / self.count + self.focus * self.drawn_by[rows] / self.total
        return rows, (1.0 / (self.count * chance)).float()

    def learned(self, rows, missed):
        self.missed[rows] = missed


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    positives, negatives = label.sum(), len(label) - label.sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = np.empty(len(score))
    ranks[np.argsort(score)] = np.arange(1, len(score) + 1)
    return float(
        (ranks[label > 0.5].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    )


def measure(model, data: Data, batch: int = 8192) -> dict:
    """The measures on every choice of ``data``, overall and per kind."""
    model.eval()
    predicted, target = [], []
    with torch.no_grad():
        for start in range(0, len(data), batch):
            rows = torch.arange(start, min(start + batch, len(data)), device=data.choices.device)
            p, t = data.outputs(model, rows, ahead=model if model.n > REACH else None)
            predicted.append(p.cpu())
            target.append(t.cpu())
    model.train()
    p, t = torch.cat(predicted).numpy(), torch.cat(target).numpy()
    kinds = data.choices[:, 1].cpu().numpy()
    chance = 1 / (1 + np.exp(-np.clip(p[:, [k for k in CHANCES if k < p.shape[1]]], -80.0, 80.0)))
    first_bce = nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(p[:, list(CHANCES[:4])]),
        torch.as_tensor(t[:, list(CHANCES[:4])]),
        reduction="none",
    ).numpy()
    out = {}
    names = data.spec.kind_names()
    for name, sel in [("all", np.ones(len(p), bool))] + [
        (k, kinds == i) for i, k in enumerate(names)
    ]:
        if not sel.any():
            continue
        feasible = sel & (t[:, 1] < 0.5)
        out[name] = {
            "choices": int(sel.sum()),
            "deaths": float(t[sel, 0].mean()),
            "death_auc": _auc(chance[sel, 0], t[sel, 0]),
            "death_bce": float(first_bce[sel, 0].mean()),
            "feasible_death_auc": (
                _auc(chance[feasible, 0], t[feasible, 0]) if feasible.any() else float("nan")
            ),
            "feasible_death_bce": (
                float(first_bce[feasible, 0].mean()) if feasible.any() else float("nan")
            ),
            "chances_bce": float(first_bce[sel].mean()),
            "death_error": float(np.abs(chance[sel, 0] - t[sel, 0]).mean()),
            "infeasible_right": float(((chance[sel, 1] > 0.5) == (t[sel, 1] > 0.5)).mean()),
            "stuck_right": float(((chance[sel, 3] > 0.5) == (t[sel, 3] > 0.5)).mean()),
            "progress_error": (
                float(np.abs(p[feasible, 4] - t[feasible, 4]).mean() * SCALES[0])
                if feasible.any()
                else None
            ),
        }
        if p.shape[1] <= REACH:
            continue
        known = feasible & np.isfinite(t[:, REACH])
        if known.any():
            out[name]["reach_error"] = float(
                np.abs(1 / (1 + np.exp(-p[known, REACH])) - t[known, REACH]).mean()
            )
            out[name]["reach"] = float(t[known, REACH].mean())
        known = feasible & np.isfinite(t[:, LOST])
        if known.any():
            out[name]["lost_error"] = float(
                np.abs(p[known, LOST] - t[known, LOST]).mean() * SCALES[3]
            )
    return out


def _warm_start(model: OutcomeNetwork, path: str, device: torch.device) -> None:
    """Copy weights from a saved single-model checkpoint into ``model``,
    zero-initializing any newly appended input feature columns (e.g. enemy
    track/throws features) so predictions at step 0 match the source model."""
    from .outcome_network import load_models

    src_models, _ = load_models(path, device)
    src = src_models[0].state_dict()
    dst = model.state_dict()
    for k, v in dst.items():
        if k not in src:
            continue
        s = src[k]
        if s.shape == v.shape:
            dst[k] = s.to(v.dtype)
        elif (
            k.startswith("encoders.")
            and k.endswith(".weight")
            and s.shape[0] == v.shape[0]
            and s.shape[1] < v.shape[1]
        ):
            w = torch.zeros_like(v)
            w[:, : s.shape[1]] = s.to(v.dtype)
            dst[k] = w
        elif (
            k.startswith("heads.")
            and s.ndim == v.ndim
            and all(a >= b for a, b in zip(s.shape, v.shape))
        ):
            slices = tuple(slice(0, b) for b in v.shape)
            dst[k] = s[slices].to(v.dtype)
    model.load_state_dict(dst)


def _folder_info(folders, spec: ChoiceSpec) -> tuple[tuple, list]:
    """Per-folder row counts and minimum group widths across ``folders``."""
    from pathlib import Path

    folder_list = [folders] if isinstance(folders, (str, Path)) else list(folders)
    widths = [g.width for g in spec.groups]
    counts = []
    for folder in folder_list:
        total = 0
        for p in sorted(Path(folder).glob("*.npz")):
            with np.load(p) as shard:
                total += len(shard["choices"])
                for i, g in enumerate(spec.groups):
                    if g.name in shard:
                        widths[i] = min(widths[i], shard[g.name].shape[-1])
        counts.append(total)
    return tuple(widths), counts


class _WeightedDraw:
    """Draw each batch from multiple data folders in fixed ``shares`` without
    duplicating shards in memory."""

    def __init__(self, counts: list, shares: list, device):
        if len(counts) != len(shares):
            raise ValueError(
                f"--data-shares length ({len(shares)}) must match --data folders ({len(counts)})"
            )
        total = sum(shares)
        if total <= 0 or any(s < 0 for s in shares):
            raise ValueError(f"--data-shares must be non-negative and sum > 0: {shares}")
        self.spans = []
        offset = 0
        for c in counts:
            self.spans.append((offset, offset + c))
            offset += c
        self.shares = [s / total for s in shares]
        self.device = device

    def draw(self, batch: int):
        parts, remaining = [], batch
        for i, ((lo, hi), share) in enumerate(zip(self.spans, self.shares)):
            n = remaining if i == len(self.spans) - 1 else int(round(batch * share))
            n = min(n, remaining)
            remaining -= n
            if n > 0 and hi > lo:
                parts.append(torch.randint(lo, hi, (n,), device=self.device))
        rows = torch.cat(parts)
        return rows, torch.ones(len(rows), device=self.device)

    def learned(self, rows, missed):
        pass


def train(
    domain,
    data_folder: str,
    eval_folder: str,
    output: str,
    steps: int = STEPS,
    batch: int = BATCH,
    seed: int = 0,
    config: OutcomeConfig = OutcomeConfig(),
    half_life: float = 0.0,
    focus: float = FOCUS,
    weight_decay: float = 0.01,
    amp: bool = False,
    eval_every: int = 0,
    grad_clip: float = 0.0,
    feasible_chances: bool = False,
    init: str | None = None,
    lr: float = LEARNING_RATE,
    common_widths: bool = False,
    data_shares: list | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = select_device("auto")
    spec = domain.space.spec
    min_widths, folder_counts = _folder_info(data_folder, spec)
    data, fresh = (
        Data(folder, spec, domain.ends, device, domain.pace, half_life)
        for folder in (data_folder, eval_folder)
    )
    use_widths = min_widths if common_widths else data.widths
    fit = _fit_spec(spec, use_widths)
    if fit != spec:
        config = copy.copy(config)
        config.reads = use_widths
        data.spec = fresh.spec = fit
        data.tokens = [t[..., :w] for t, w in zip(data.tokens, use_widths)]
        fresh.tokens = [t[..., :w] for t, w in zip(fresh.tokens, use_widths)]
    model = OutcomeNetwork(fit, config).to(device)
    if init:
        _warm_start(model, init, device)
    ahead = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    Path(output).mkdir(parents=True, exist_ok=True)
    log = []
    drawn = (
        _WeightedDraw(folder_counts, data_shares, device)
        if data_shares
        else Focus(len(data), focus, device)
    )
    best_bce = float("inf")
    period = eval_every if eval_every > 0 else max(1, steps // 10)
    parts = {part: domain.chosen[part] for part in domain.network_parts}
    for step in range(1, steps + 1):
        if step % TARGET_EVERY == 0:
            ahead.load_state_dict(model.state_dict())
        rows, weight = drawn.draw(batch)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            predicted, target = data.outputs(model, rows, ahead=ahead if model.n > REACH else None)
            loss = loss_of(predicted, target, weight, feasible_chances=feasible_chances)
        drawn.learned(rows, chances_missed(predicted.float(), target.float()))
        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        schedule.step()
        if step % period == 0 or step == steps:
            measures = measure(model, fresh)
            log.append({"step": step, "loss": float(loss), "fresh": measures})
            a = measures["all"]
            score_bce = a["feasible_death_bce"] if feasible_chances else a["chances_bce"]
            if score_bce < best_bce:
                best_bce = score_bce
                save(model, f"{output}/best.pt", log, parts)
            print(
                f"step {step} loss {float(loss):.4f} fresh: death auc {a['death_auc']:.3f} "
                f"feas_auc {a['feasible_death_auc']:.3f} feas_bce {a['feasible_death_bce']:.4f} "
                f"error {a['death_error']:.3f} infeasible right {a['infeasible_right']:.3f} "
                f"stuck right {a['stuck_right']:.3f} "
                f"progress {a['progress_error']:.1f} reach error {a.get('reach_error', float('nan')):.3f} "
                f"lost {a.get('lost_error', float('nan')):.0f}",
                flush=True,
            )
    save(model, f"{output}/outcome.pt", log, parts)
    Path(f"{output}/measures.json").write_text(json.dumps(log[-1], indent=1))
    return log[-1]


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train the outcome network on sampled outcomes")
    registry.arguments(parser)
    parser.add_argument(
        "--data",
        required=True,
        nargs="+",
        help="one or more folders of sampled outcomes (trained on together)",
    )
    parser.add_argument(
        "--fresh", required=True, help="outcomes sampled in practice worlds not trained on"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    defaults = OutcomeConfig()
    parser.add_argument(
        "--width", type=int, default=defaults.width, help="numbers per token inside the network"
    )
    parser.add_argument("--layers", type=int, default=defaults.layers, help="transformer layers")
    parser.add_argument("--heads", type=int, default=defaults.heads, help="attention heads a layer")
    parser.add_argument(
        "--dropout", type=float, default=defaults.dropout, help="transformer dropout"
    )
    parser.add_argument("--norm-first", action="store_true", help="use Pre-LN transformer layers")
    parser.add_argument(
        "--grad-clip", type=float, default=0.0, help="clip gradient norm (0: disabled)"
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--amp", action="store_true", help="use fp16 mixed precision on CUDA")
    parser.add_argument(
        "--eval-every", type=int, default=0, help="steps between fresh evaluations (0: steps // 10)"
    )
    parser.add_argument(
        "--half-life",
        type=float,
        default=0.0,
        help="frames over which what is lost further on counts for half as much (0: in full)",
    )
    parser.add_argument(
        "--focus",
        type=float,
        default=FOCUS,
        help="the share of each batch drawn by how far off the network is on it (0: all alike)",
    )
    parser.add_argument(
        "--no-ends",
        action="store_true",
        help="do not learn how the task ends (outcomes sampled with --then 0)",
    )
    parser.add_argument(
        "--feasible-chances",
        action="store_true",
        help="train death, finished and stuck only on feasible choices (infeasible on all)",
    )
    parser.add_argument(
        "--init",
        default=None,
        help="optional saved checkpoint to warm-start weights from (zero-pads new input features)",
    )
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="peak AdamW learning rate")
    parser.add_argument(
        "--common-widths",
        action="store_true",
        help="trim token groups to the minimum width shared across all --data folders (prevents source leakage)",
    )
    parser.add_argument(
        "--data-shares",
        type=float,
        nargs="+",
        default=None,
        help="per-folder sampling shares matching --data (e.g. 0.4 0.2 0.2 0.2)",
    )
    args = parser.parse_args(argv)
    config = OutcomeConfig(
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        norm_first=args.norm_first,
        outputs=FIRST_PREDICTIONS if args.no_ends else 0,
    )
    final = train(
        registry.chosen(args),
        args.data,
        args.fresh,
        args.output,
        args.steps,
        args.batch,
        seed=args.seed,
        config=config,
        half_life=args.half_life,
        focus=args.focus,
        weight_decay=args.weight_decay,
        amp=args.amp,
        eval_every=args.eval_every,
        grad_clip=args.grad_clip,
        feasible_chances=args.feasible_chances,
        init=args.init,
        lr=args.lr,
        common_widths=args.common_widths,
        data_shares=args.data_shares,
    )
    print(json.dumps(final["fresh"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
