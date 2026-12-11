"""Domain-agnostic Language Conditioning for RetroAGI (zero domain imports,
zero PyTorch imports — compatible with zero-PyTorch hard real-time edge runtime).

Implements all three architectural layers of language conditioning:

1. **Option 1 — Language-to-Objective / Constraint Compiler (Layer 0):**
   ``InstructionCompiler`` + ``TaskDirective`` + ``LanguageGuidedChooser`` compile
   natural-language commands (via zero-dependency NLU or a pluggable LLM callback)
   into risk/pace adjustments, preferred/forbidden macro masks, and waypoint/goal
   overrides consumed by any ``OutcomeChooser`` — with zero retraining and while
   preserving Layer 2's safety veto.
2. **Option 2 — Language-Conditioned OutcomeNetwork Tokens (Layer 2):**
   ``encode_instruction(text)`` maps any instruction to a deterministic ``16-D``
   pure-NumPy vector (semantic intent axes + hashed lexical n-grams) fed into an
   ``instruction`` ``TokenGroup`` inside ``OutcomeNetwork`` and ``edge_runtime.py``.
3. **Option 3 — Hierarchical Multi-Step Mission Planner + Safety Oracle:**
   ``MissionPlanner`` decomposes multi-stage natural-language missions into
   ordered ``MissionStep`` sub-goals, and ``MissionExecutor`` queries the Stage 2
   ``OutcomeNetwork`` (or zero-PyTorch ``NumPyOutcomePredictor``) as a learned
   physical risk/feasibility oracle to verify, execute, or safely veto/replan
   each step in closed loop.
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chooser import (
    DEATH,
    FINISHED,
    FRAMES,
    INFEASIBLE,
    LOST,
    MIN_FRAMES,
    POINTS,
    PROGRESS,
    REACH,
    SAFE,
    SLACK,
    STUCK,
    best_ends,
    frames_lost,
)

INSTR_WIDTH = 16
STYLE_WIDTH = 3  # (speed_gain in [0.6, 1.4], softness in [0, 1], clearance in [0, 1])
DEFAULT_STYLE: Tuple[float, float, float] = (1.0, 0.2, 0.0)

# Canonical high-level semantic intents (8 axes in the instruction embedding)
SEMANTIC_INTENTS: Tuple[str, ...] = (
    "fast",  # 0: speed / sprint / aggressive progress
    "cautious",  # 1: gentle / safe / careful / slow / survive
    "left",  # 2: route left / sidestep left / steer left
    "right",  # 3: route right / sidestep right / steer right
    "high_step",  # 4: step high / climb / clear curb / jump
    "grasp",  # 5: grasp / grip / pinch / carry / pick
    "hold",  # 6: hold / brace / stop / stabilize / recover
    "push",  # 7: push / approach / advance / direct goal
)

_LEXICON: Dict[str, Tuple[str, ...]] = {
    "fast": ("fast", "quick", "quickly", "sprint", "hurry", "rush", "aggressiv", "speed", "rapid"),
    "cautious": (
        "careful",
        "carefully",
        "cautious",
        "cautiously",
        "gentle",
        "gently",
        "soft",
        "softly",
        "safe",
        "safely",
        "slow",
        "slowly",
        "fine",
        "precise",
        "surviv",
    ),
    "left": ("left", "port", "counterclockwise", "+y", "leftward"),
    "right": ("right", "starboard", "clockwise", "-y", "rightward"),
    "high_step": ("high", "curb", "step over", "climb", "lift", "tall step", "clear"),
    "grasp": ("grasp", "grip", "pinch", "carry", "pick", "clamp", "grab"),
    "hold": ("hold", "brace", "stop", "stay", "freeze", "stabiliz", "recover", "steady", "wait"),
    "push": (
        "push",
        "straight",
        "direct",
        "forward",
        "advance",
        "deliver",
        "goal",
        "target",
        "trot",
    ),
}

_NEGATION_RE = re.compile(
    r"\b(?:do not|don't|dont|never|avoid|without|no|not)\s+([a-z0-9_\- ]{2,28})"
)
_COORD_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
_STEP_SPLIT_RE = re.compile(
    r"\s*(?:;\s*|\bthen\b|\band then\b|\bafter that\b|\bfinally\b|\bnext\b)\s*,?\s*",
    flags=re.IGNORECASE,
)


def _hashed_ngram_vec(text: str, dim: int = 8) -> np.ndarray:
    """Deterministic pure-NumPy 8-D signed feature hashing over word & 3-char n-grams."""
    vec = np.zeros(dim, dtype=np.float32)
    clean = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    if not clean:
        return vec
    tokens = clean.split()
    grams: List[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                grams.append(tok[i : i + 3])
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest()
        idx = h[0] % dim
        sgn = 1.0 if (h[1] & 1) == 0 else -1.0
        vec[idx] += sgn
    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-6:
        vec /= nrm
    return vec


def encode_instruction(text: str) -> np.ndarray:
    """Encode any natural-language instruction into a deterministic ``16-D``
    ``float32`` vector (8 semantic intent axes + 8 normalized lexical n-gram
    features) for Option 2 language-conditioned ``OutcomeNetwork`` inference."""
    low = (text or "").lower().strip()
    if not low:
        return np.zeros(INSTR_WIDTH, dtype=np.float32)

    sem = np.zeros(len(SEMANTIC_INTENTS), dtype=np.float32)
    # Remove negated clauses when scoring positive semantic intent
    pos_text = _NEGATION_RE.sub(" ", low)
    for i, intent in enumerate(SEMANTIC_INTENTS):
        for kw in _LEXICON[intent]:
            if kw in pos_text:
                sem[i] = 1.0
                break
    # Mark explicitly negated intents with -1.0 so the network sees prohibitions!
    for m in _NEGATION_RE.finditer(low):
        clause = m.group(1)
        for i, intent in enumerate(SEMANTIC_INTENTS):
            for kw in _LEXICON[intent]:
                if kw in clause:
                    sem[i] = -1.0
                    break
    lex = _hashed_ngram_vec(low, dim=INSTR_WIDTH - len(SEMANTIC_INTENTS))
    return np.concatenate([sem, lex]).astype(np.float32)


def encode_motor_style(text: str) -> Tuple[float, float, float]:
    """Option 4 continuous motor-style vector ``(speed_gain, softness, clearance)``
    extracted deterministically from natural language for Layer 3 fast skills.

    - ``speed_gain`` in ``[0.65, 1.35]``: scales motor drive / stride speed.
    - ``softness`` in ``[0.0, 1.0]``: increases joint velocity damping & gentle contact.
    - ``clearance`` in ``[0.0, 1.0]``: elevates swing foot / TCP lift height.
    """
    low = (text or "").lower().strip()
    if not low:
        return DEFAULT_STYLE
    pos = _NEGATION_RE.sub(" ", low)
    speed_gain = 1.0
    softness = 0.2
    clearance = 0.0
    if any(w in pos for w in ("fast", "quick", "sprint", "rapid", "hurry", "hard", "firm")):
        speed_gain = 1.28
        softness = 0.05
    if any(
        w in pos for w in ("gentl", "soft", "careful", "cautious", "slow", "delicate", "precise")
    ):
        speed_gain = 0.76
        softness = 0.85
    if any(w in pos for w in ("high", "lift", "over", "curb", "climb", "clear", "pick")):
        clearance = 0.90
    return (float(speed_gain), float(softness), float(clearance))


@dataclass(frozen=True)
class TaskDirective:
    """Structured Layer-0 command compiled from natural language."""

    text: str
    intent: str = "default"
    embedding: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * INSTR_WIDTH)
    style: Tuple[float, float, float] = DEFAULT_STYLE
    risk_scale: float = 1.0  # <1 = safer/stricter risk gate; >1 = bolder
    pace_scale: float = 1.0
    prefer_kinds: Tuple[str, ...] = ()
    forbid_kinds: Tuple[str, ...] = ()
    preference_weight: float = 0.65
    goal_xy: Optional[Tuple[float, float]] = None
    target_object: Optional[str] = None
    target_pad: Optional[str] = None
    stop_condition: str = "steps"  # "steps", "reached", "cleared_obstacle", "held"
    max_steps: int = 80

    @property
    def vector(self) -> np.ndarray:
        return np.asarray(self.embedding, dtype=np.float32)


# Domain-agnostic mapping from semantic keywords -> candidate choice kind names
_INTENT_TO_KINDS: Dict[str, Tuple[str, ...]] = {
    "fast": ("sprint", "push", "run", "dash"),
    "cautious": ("fine", "brace", "recover", "careful"),
    "left": ("route_left", "sidestep_left", "left"),
    "right": ("route_right", "sidestep_right", "right"),
    "high_step": ("high_step", "lift_over", "arm_a_handover", "jump", "leap"),
    "grasp": (
        "lift_over",
        "grasp_carry",
        "arm_a_handover",
        "arm_b_deliver",
        "pick_payload",
        "grasp",
        "pick",
    ),
    "hold": ("hold", "hold_safe", "retract_both", "brace", "recover", "wait"),
    "push": ("push", "trot", "approach", "drive_pickup", "drive_dropoff"),
}


class InstructionCompiler:
    """Compiles natural language into a validated ``TaskDirective`` (Option 1).

    Runs locally in pure Python/NumPy (<0.05 ms, zero external dependencies),
    with an optional pluggable ``llm_fn(text, available_kinds) -> dict`` hook
    for arbitrary cloud or local LLMs.
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[str, Sequence[str]], dict]] = None,
    ):
        self.llm_fn = llm_fn

    def compile(
        self,
        text: str,
        available_kinds: Sequence[str] = (),
        default_max_steps: int = 80,
    ) -> TaskDirective:
        raw = (text or "").strip()
        emb = tuple(float(v) for v in encode_instruction(raw))
        style = encode_motor_style(raw)
        if not raw:
            return TaskDirective(
                text="",
                intent="default",
                embedding=emb,
                style=style,
                max_steps=default_max_steps,
            )

        avail_set = set(available_kinds)

        # Optional LLM front-end hook (validated safely against available_kinds)
        if self.llm_fn is not None:
            try:
                spec = self.llm_fn(raw, list(available_kinds))
                if isinstance(spec, dict):
                    pref = tuple(
                        k for k in spec.get("prefer_kinds", ()) if (not avail_set or k in avail_set)
                    )
                    forb = tuple(
                        k for k in spec.get("forbid_kinds", ()) if (not avail_set or k in avail_set)
                    )
                    g_xy = spec.get("goal_xy")
                    goal_t = (float(g_xy[0]), float(g_xy[1])) if g_xy is not None else None
                    st_raw = spec.get("style")
                    st_t = (
                        (
                            float(np.clip(st_raw[0], 0.6, 1.4)),
                            float(np.clip(st_raw[1], 0.0, 1.0)),
                            float(np.clip(st_raw[2], 0.0, 1.0)),
                        )
                        if isinstance(st_raw, (list, tuple)) and len(st_raw) == 3
                        else style
                    )
                    return TaskDirective(
                        text=raw,
                        intent=str(spec.get("intent", "custom")),
                        embedding=emb,
                        style=st_t,
                        risk_scale=float(np.clip(spec.get("risk_scale", 1.0), 0.15, 3.0)),
                        pace_scale=float(np.clip(spec.get("pace_scale", 1.0), 0.3, 2.5)),
                        prefer_kinds=pref,
                        forbid_kinds=forb,
                        preference_weight=float(
                            np.clip(spec.get("preference_weight", 0.65), 0.0, 3.0)
                        ),
                        goal_xy=goal_t,
                        target_object=(
                            str(spec["target_object"]) if spec.get("target_object") else None
                        ),
                        target_pad=(str(spec["target_pad"]) if spec.get("target_pad") else None),
                        stop_condition=str(spec.get("stop_condition", "steps")),
                        max_steps=int(spec.get("max_steps", default_max_steps)),
                    )
            except Exception:
                pass  # Always fall back cleanly to deterministic local compiler

        low = raw.lower()
        pos_text = _NEGATION_RE.sub(" ", low)

        # 1. Extract negated constraints ("don't sprint", "avoid straight push", "no hold")
        forbid: List[str] = []
        for m in _NEGATION_RE.finditer(low):
            clause = m.group(1)
            for intent_name, kws in _LEXICON.items():
                if any(kw in clause for kw in kws):
                    for k in _INTENT_TO_KINDS.get(intent_name, ()):
                        if (not avail_set or k in avail_set) and k not in forbid:
                            forbid.append(k)
            for k in available_kinds:
                if k.replace("_", " ") in clause or k in clause:
                    if k not in forbid:
                        forbid.append(k)

        # 2. Extract positive intents & preferred macro kinds
        matched_intents: List[str] = []
        prefer: List[str] = []
        # Priority order: explicit directional/tactical intents before generic "push"
        priority = ("left", "right", "high_step", "grasp", "hold", "cautious", "fast", "push")
        for intent_name in priority:
            if any(kw in pos_text for kw in _LEXICON[intent_name]):
                matched_intents.append(intent_name)
                for k in _INTENT_TO_KINDS.get(intent_name, ()):
                    if (not avail_set or k in avail_set) and k not in prefer and k not in forbid:
                        prefer.append(k)
        # Also match exact kind names & cooperative/mobile role aliases mentioned verbatim
        _ROLE_ALIASES = (
            ("arm a", "arm_a_handover"),
            ("handover", "arm_a_handover"),
            ("arm b", "arm_b_deliver"),
            ("deliver", "arm_b_deliver"),
            ("retract", "retract_both"),
            ("drive to pickup", "drive_pickup"),
            ("drive to drop", "drive_dropoff"),
            ("place payload", "place_payload"),
        )
        for phrase, target_kind in _ROLE_ALIASES:
            if phrase in pos_text and target_kind in avail_set and target_kind not in forbid:
                if target_kind not in prefer:
                    prefer.insert(0, target_kind)
        for k in available_kinds:
            if (k.replace("_", " ") in pos_text or k in pos_text) and k not in forbid:
                if k not in prefer:
                    prefer.insert(0, k)

        # 3. Risk & pace modulation
        risk_scale = 1.0
        pace_scale = 1.0
        if "cautious" in matched_intents or "hold" in matched_intents:
            risk_scale = 0.40
            pace_scale = 0.70
        elif "fast" in matched_intents:
            risk_scale = 1.65
            pace_scale = 1.40

        # 4. Explicit coordinate target "(x, y)" and semantic object / target-pad grounding
        goal_xy: Optional[Tuple[float, float]] = None
        cm = _COORD_RE.search(raw)
        if cm is not None:
            goal_xy = (float(cm.group(1)), float(cm.group(2)))

        target_object: Optional[str] = None
        if any(w in pos_text for w in ("amber", "gold", "yellow", "cube", "block")):
            target_object = "block"
        elif any(w in pos_text for w in ("blue", "puck", "cylinder", "disc")):
            target_object = "puck"

        target_pad: Optional[str] = None
        if any(w in pos_text for w in ("purple", "violet", "magenta", "alt pad", "second pad")):
            target_pad = "purple"
        elif any(w in pos_text for w in ("green", "primary pad", "first pad")):
            target_pad = "green"

        # 5. Stop condition inference for multi-step missions
        stop_cond = "steps"
        if any(
            w in pos_text
            for w in ("reach", "deliver", "place", "into the goal", "to the goal", "pad")
        ):
            stop_cond = "reached"
        elif any(w in pos_text for w in ("around", "past", "clear", "over the curb", "bypass")):
            stop_cond = "cleared_obstacle"
        elif any(w in pos_text for w in ("hold", "stop", "freeze", "brace")):
            stop_cond = "held"

        # Optional explicit step count ("for 40 steps")
        max_steps = int(default_max_steps)
        sm = re.search(r"\bfor\s+(\d+)\s+steps?\b", low)
        if sm is not None:
            max_steps = max(10, min(500, int(sm.group(1))))

        primary = matched_intents[0] if matched_intents else "default"
        return TaskDirective(
            text=raw,
            intent=primary,
            embedding=emb,
            style=style,
            risk_scale=risk_scale,
            pace_scale=pace_scale,
            prefer_kinds=tuple(prefer),
            forbid_kinds=tuple(forbid),
            goal_xy=goal_xy,
            target_object=target_object,
            target_pad=target_pad,
            stop_condition=stop_cond,
            max_steps=max_steps,
        )


def _choice_kind(candidate) -> str:
    ch = getattr(candidate, "choice", candidate)
    return str(getattr(ch, "kind", ch))


class LanguageGuidedChooser:
    """Option 1 Layer-0 wrapper around any ``OutcomeChooser`` (PyTorch or Edge).

    Applies a ``TaskDirective``'s risk tolerance, forbidden-choice constraints,
    and soft macro preferences strictly *inside* Layer 2's safety envelope — so
    unsafe or infeasible moves are still rejected even if requested by language.
    """

    def __init__(self, base_chooser, directive: Optional[TaskDirective] = None):
        self.base = base_chooser
        self.directive = directive or TaskDirective(text="")
        self.last = None
        self.vetoes = 0

    def set_directive(self, directive: TaskDirective) -> None:
        self.directive = directive
        # Reset anti-loop memory on new user instruction so fresh tactics are allowed immediately
        if hasattr(self.base, "tried"):
            self.base.tried.clear()
        if hasattr(self.base, "refused"):
            self.base.refused.clear()
        if hasattr(self.base, "waits"):
            self.base.waits.clear()

    def assess_safety(self, state) -> dict:
        """Query the underlying Stage 2 OutcomeNetwork / Edge predictor as a
        physical risk & feasibility oracle (used by Option 3 MissionExecutor)."""
        space = self.base.space
        options = space.candidates(state)
        p = self.base.predictor.predict(state, options)
        kinds = [_choice_kind(o) for o in options]
        forb = set(self.directive.forbid_kinds)
        pref = set(self.directive.prefer_kinds)

        allowed_mask = np.array([k not in forb for k in kinds], dtype=bool)
        if not allowed_mask.any():
            allowed_mask = np.ones(len(options), dtype=bool)
        feas_mask = (p[:, INFEASIBLE] < 0.5) & allowed_mask

        pref_mask = np.array([k in pref for k in kinds], dtype=bool) & feas_mask
        min_death_all = float(np.min(p[feas_mask, DEATH])) if feas_mask.any() else 1.0
        min_death_pref = float(np.min(p[pref_mask, DEATH])) if pref_mask.any() else min_death_all
        best_prog = float(np.max(p[feas_mask, PROGRESS])) if feas_mask.any() else 0.0
        return {
            "n_candidates": len(options),
            "n_feasible": int(np.count_nonzero(feas_mask)),
            "min_death_risk": min_death_all,
            "preferred_death_risk": min_death_pref,
            "best_progress": best_prog,
            "kinds": kinds,
            "predictions": p,
        }

    def decide(self, state, last_event=None, last=None):
        space = self.base.space
        options = space.candidates(state)
        p = self.base.predictor.predict(state, options)
        d = self.directive

        feasible = p[:, INFEASIBLE] < 0.5
        kinds = [_choice_kind(o) for o in options]

        # Apply forbidden macro constraint if at least one safe feasible choice remains
        if d.forbid_kinds:
            not_forb = np.array([k not in d.forbid_kinds for k in kinds], dtype=bool)
            if (feasible & not_forb).any():
                feasible = feasible & not_forb

        if not feasible.any():
            feasible = np.ones(len(p), dtype=bool)

        # Compute safety-filtered allowed set (Layer 2 safety gate CANNOT be bypassed!)
        safe_thresh = max(0.01, SAFE * d.risk_scale)
        risk = np.where(feasible, p[:, DEATH], np.inf)
        min_risk = float(risk.min())
        allowed = risk <= max(safe_thresh, min_risk + SLACK)
        if (allowed & (p[:, STUCK] < 0.5)).any():
            allowed = allowed & (p[:, STUCK] < 0.5)

        # Check if a preferred choice was vetoed by the safety gate
        pref_mask = np.array([k in d.prefer_kinds for k in kinds], dtype=bool)
        if pref_mask.any() and not (allowed & pref_mask).any():
            self.vetoes += 1

        # Score allowed choices: predicted progress/reach + rank-weighted bounded preference bonus
        pref_ranks = {k: i for i, k in enumerate(d.prefer_kinds)}
        pref_bonus = np.array(
            [
                (
                    d.preference_weight * (1.45 if pref_ranks[k] == 0 else 0.70)
                    if k in pref_ranks
                    else 0.0
                )
                for k in kinds
            ],
            dtype=np.float64,
        )
        if not np.isnan(p[:, REACH]).any():
            eff_pace = max(0.05, self.base.pace * d.pace_scale)
            lost = frames_lost(p[:, FRAMES], p[:, PROGRESS], p[:, LOST], eff_pace)
            best = int(
                best_ends(
                    p[:, REACH],
                    lost - pref_bonus * 24.0,
                    allowed,
                    np.zeros(len(p), int),
                    1,
                    p[:, POINTS],
                    self.base.point_value,
                )[0]
            )
        else:
            base_val = (
                (p[:, PROGRESS] / np.maximum(p[:, FRAMES], MIN_FRAMES)) * d.pace_scale
                + self.base.point_value * p[:, POINTS]
                + (p[:, FINISHED] >= 0.5) * 100.0
            )
            fin_mask = p[:, FINISHED] >= 0.5
            non_fin = allowed & ~fin_mask
            span = max(1.0, float(np.ptp(base_val[non_fin]))) if non_fin.any() else 1.0
            value = base_val + pref_bonus * span
            best = int(np.argmax(np.where(allowed, value, -np.inf)))

        self.last = (options, p, best)
        self.base.last = self.last
        return options[best].choice


@dataclass
class MissionStep:
    """Single sub-goal inside an Option 3 multi-step natural-language mission."""

    index: int
    instruction: str
    directive: TaskDirective
    max_steps: int = 80
    fallback_instruction: Optional[str] = None


@dataclass
class MissionStepReport:
    index: int
    instruction: str
    intent: str
    status: str  # "completed", "replanned", "vetoed", "timeout", "died"
    steps_used: int
    vetoes: int
    oracle_min_death: float
    choices: List[str] = field(default_factory=list)


@dataclass
class MissionReport:
    mission_text: str
    completed: bool
    died: bool
    total_steps: int
    score: float
    step_reports: List[MissionStepReport] = field(default_factory=list)


class MissionPlanner:
    """Option 3 hierarchical mission planner decomposing multi-clause language
    instructions into ordered ``MissionStep`` sub-goals (with optional LLM hook)."""

    def __init__(
        self,
        compiler: Optional[InstructionCompiler] = None,
        planner_llm_fn: Optional[Callable[[str, Sequence[str]], List[str]]] = None,
    ):
        self.compiler = compiler or InstructionCompiler()
        self.planner_llm_fn = planner_llm_fn

    def plan(
        self,
        mission_text: str,
        available_kinds: Sequence[str] = (),
        default_step_budget: int = 75,
    ) -> List[MissionStep]:
        clauses: List[str] = []
        if self.planner_llm_fn is not None:
            try:
                out = self.planner_llm_fn(mission_text, list(available_kinds))
                if isinstance(out, (list, tuple)) and out:
                    clauses = [str(c).strip() for c in out if str(c).strip()]
            except Exception:
                clauses = []

        if not clauses:
            # Strip leading ordering adverbs ("First, ...") cleanly and split clauses
            parts = [
                p.strip(" ,.") for p in _STEP_SPLIT_RE.split(mission_text.strip()) if p.strip()
            ]
            clauses = [
                re.sub(r"^(?:first|second|third|lastly)\s*,?\s*", "", p, flags=re.I) for p in parts
            ]
            clauses = [c for c in clauses if c]

        if not clauses:
            clauses = [mission_text.strip() or "proceed safely"]

        steps: List[MissionStep] = []
        for idx, cl in enumerate(clauses):
            d = self.compiler.compile(
                cl, available_kinds=available_kinds, default_max_steps=default_step_budget
            )
            # Construct automatic safe opposite-side / cautious fallback for oracle replanning
            fb = None
            if d.intent == "left":
                fb = "route right carefully"
            elif d.intent == "right":
                fb = "route left carefully"
            elif d.intent == "fast":
                fb = "proceed cautiously"
            steps.append(
                MissionStep(
                    index=idx,
                    instruction=cl,
                    directive=d,
                    max_steps=d.max_steps,
                    fallback_instruction=fb,
                )
            )
        return steps


def _default_step_done(world, state, step: MissionStep, elapsed: int) -> bool:
    """Domain-agnostic completion predicate for Option 3 MissionSteps."""
    cond = step.directive.stop_condition
    if getattr(world, "finished", False):
        return True
    if cond == "reached":
        # Bimanual handover sub-goal when clause explicitly asks for handover / Arm A
        if hasattr(state, "handover") and any(
            w in step.directive.text.lower() for w in ("handover", "arm a", "arm_a")
        ):
            d_ho = float(np.linalg.norm(state.obj[:2] - state.handover[:2]))
            z_ok = float(state.obj[2]) < 0.068
            g_open = float(getattr(state, "gripper_a", 0.054)) > 0.042
            return (d_ho < 0.072 and z_ok and g_open) or bool(
                getattr(world, "handover_reached", False)
            )
        # Check object->goal distance (and tabletop placement height for 3D pick-and-place)
        if hasattr(state, "obj") and hasattr(state, "goal"):
            d_xy = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
            z_ok = float(state.obj[2]) < 0.063 if len(state.obj) >= 3 else True
            return d_xy < 0.062 and z_ok
        return bool(getattr(world, "finished", False))
    if cond == "cleared_obstacle":
        if hasattr(state, "obstacle") and len(state.obstacle) >= 4 and state.obstacle[3] > 0.5:
            mx, my, hy = state.obstacle[0], state.obstacle[1], state.obstacle[2]
            if hasattr(state, "obj"):
                # Cleared if puck passed obstacle x OR cleared laterally past wall edge
                return float(state.obj[0]) > mx + 0.03 or abs(float(state.obj[1]) - my) > hy + 0.055
        if hasattr(state, "terrain") and len(state.terrain) >= 4:
            return elapsed >= 20 and state.terrain[3] > 0.70
        return elapsed >= max(24, step.max_steps // 2)
    if cond == "held":
        return elapsed >= min(24, step.max_steps)
    return elapsed >= step.max_steps


def _inject_instruction(
    state, embedding: Tuple[float, ...], style: Optional[Tuple[float, float, float]] = None
):
    """Attach language embedding (Option 2) and continuous motor style (Option 4)
    onto any state dataclass declaring them, leaving other domains untouched."""
    if not hasattr(state, "__dataclass_fields__"):
        return state
    from dataclasses import replace

    updates = {}
    if hasattr(state, "instruction"):
        updates["instruction"] = embedding
    if style is not None and hasattr(state, "style"):
        updates["style"] = style
    return replace(state, **updates) if updates else state


class MissionExecutor:
    """Option 3 closed-loop multi-step mission executor backed by RetroAGI's
    Stage 2 OutcomeNetwork (PyTorch or Zero-PyTorch Edge) as a safety oracle."""

    def __init__(
        self,
        domain,
        make_chooser: Callable,
        *,
        mode: Optional[str] = None,
        safety_veto_risk: float = 0.45,
        compiler: Optional[InstructionCompiler] = None,
        planner: Optional[MissionPlanner] = None,
    ):
        self.domain = domain
        self.make_chooser = make_chooser
        self.mode = mode or domain.modes[0]
        self.safety_veto_risk = float(safety_veto_risk)
        self.compiler = compiler or InstructionCompiler()
        self.planner = planner or MissionPlanner(compiler=self.compiler)

    def available_kinds(self, sample_state) -> Tuple[str, ...]:
        cands = self.domain.space.candidates(sample_state)
        seen: List[str] = []
        for c in cands:
            k = _choice_kind(c)
            if k not in seen:
                seen.append(k)
        return tuple(seen)

    def run(
        self,
        world,
        source,
        mission_text: str,
        *,
        max_total_steps: int = 250,
        default_step_budget: int = 75,
        step_done_fn: Optional[Callable] = None,
    ) -> MissionReport:
        """Execute a multi-step natural-language mission on ``world`` with live
        Stage 2 OutcomeNetwork oracle verification and safe replanning."""
        source.reset()
        ctrl = self.domain.controller()
        base_ch = self.make_chooser(self.mode)
        guided = LanguageGuidedChooser(base_ch)

        st0 = source.read(world)
        avail = self.available_kinds(st0)
        plan = self.planner.plan(
            mission_text, available_kinds=avail, default_step_budget=default_step_budget
        )
        check_done = step_done_fn or _default_step_done

        total_steps = 0
        reports: List[MissionStepReport] = []
        all_done = True

        for mstep in plan:
            if getattr(world, "over", False) or total_steps >= max_total_steps:
                all_done = False
                break

            active_dir = mstep.directive
            # Multi-object & target-pad grounding before reading state / querying oracle!
            if (
                active_dir.target_object is not None or active_dir.target_pad is not None
            ) and hasattr(world, "select_target"):
                world.select_target(active_dir.target_object, active_dir.target_pad)

            # Apply explicit coordinate goal override if requested in language
            if active_dir.goal_xy is not None and hasattr(world, "goal_xyz"):
                gx, gy = active_dir.goal_xy
                world.goal_xyz = np.array([gx, gy, float(world.goal_xyz[2])], dtype=np.float64)
                if hasattr(world, "model") and hasattr(world, "goal_body_id"):
                    world.model.body_pos[world.goal_body_id] = [gx, gy, 0.003]
                if hasattr(world, "_read_obs"):
                    world.obs = world._read_obs()

            guided.set_directive(active_dir)
            st = _inject_instruction(source.read(world), active_dir.embedding, active_dir.style)

            # Query Stage 2 OutcomeNetwork / Edge predictor as physical safety oracle!
            oracle = guided.assess_safety(st)
            status = "completed"
            step_vetoes = 0

            if oracle["preferred_death_risk"] > self.safety_veto_risk:
                step_vetoes += 1
                if mstep.fallback_instruction is not None:
                    active_dir = self.compiler.compile(
                        mstep.fallback_instruction,
                        available_kinds=avail,
                        default_max_steps=mstep.max_steps,
                    )
                    guided.set_directive(active_dir)
                    st = _inject_instruction(
                        source.read(world), active_dir.embedding, active_dir.style
                    )
                    oracle = guided.assess_safety(st)
                    status = "replanned"
                else:
                    # Relax preferences to let Layer 2 choose the safest feasible move
                    active_dir = TaskDirective(
                        text=mstep.instruction,
                        intent="cautious",
                        embedding=tuple(float(v) for v in encode_instruction("proceed cautiously")),
                        style=encode_motor_style("proceed cautiously"),
                        risk_scale=0.35,
                        pace_scale=0.70,
                        max_steps=mstep.max_steps,
                    )
                    guided.set_directive(active_dir)
                    status = "vetoed"

            ctrl.choice = None
            ctrl.event = None
            if hasattr(ctrl, "_pick_exec") and ctrl._pick_exec is not None:
                ctrl._pick_exec.reset()
            elapsed = 0
            taken: List[str] = []
            prev_vetoes = guided.vetoes

            while elapsed < mstep.max_steps and total_steps < max_total_steps:
                st = _inject_instruction(source.read(world), active_dir.embedding, active_dir.style)
                if hasattr(ctrl, "observe"):
                    ctrl.observe(st)
                if ctrl.choice is None or ctrl.event is not None:
                    c = guided.decide(st, ctrl.event)
                    taken.append(str(getattr(c, "kind", c)))
                    ctrl.start(c, st)
                u = ctrl.press(st)
                source.acted(u)
                step_res = world.step(u)
                elapsed += 1
                total_steps += 1
                if step_res.died:
                    status = "died"
                    all_done = False
                    break
                st_post = _inject_instruction(
                    source.read(world), active_dir.embedding, active_dir.style
                )
                if check_done(world, st_post, mstep, elapsed):
                    st = st_post
                    break
                if step_res.over:
                    st = st_post
                    break
                st = st_post

            step_vetoes += guided.vetoes - prev_vetoes
            if status == "completed" and not check_done(world, st, mstep, elapsed):
                status = "timeout"

            reports.append(
                MissionStepReport(
                    index=mstep.index,
                    instruction=mstep.instruction,
                    intent=active_dir.intent,
                    status=status,
                    steps_used=elapsed,
                    vetoes=step_vetoes,
                    oracle_min_death=round(float(oracle["min_death_risk"]), 4),
                    choices=taken,
                )
            )
            if getattr(world, "died", False):
                break

        return MissionReport(
            mission_text=mission_text,
            completed=bool(all_done and not getattr(world, "died", False)),
            died=bool(getattr(world, "died", False)),
            total_steps=total_steps,
            score=float(getattr(world, "score", 0.0)),
            step_reports=reports,
        )
