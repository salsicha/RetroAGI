"""Tests for Options 1, 2, and 3 of RetroAGI Language Conditioning:

- Option 1: InstructionCompiler (negation, risk/pace scaling, coordinate targets,
  pluggable LLM callback) + LanguageGuidedChooser safety-preserving preference/masking.
- Option 2: 16-D pure-NumPy encode_instruction() + 4-group ChoiceSpec (`instruction`
  TokenGroup) on Unitree Go2 and Franka Panda + zero-PyTorch edge export parity.
- Option 3: Hierarchical multi-step MissionPlanner + MissionExecutor with Stage 2
  OutcomeNetwork / Edge physical safety oracle veto and automatic replanning.
"""

import subprocess
import sys

import numpy as np

from retroagi.framework import registry
from retroagi.framework.export_edge import export_outcome_to_edge
from retroagi.framework.language import (
    INSTR_WIDTH,
    InstructionCompiler,
    LanguageGuidedChooser,
    MissionExecutor,
    MissionPlanner,
)
from retroagi.framework.outcome_network import OutcomeConfig, OutcomeNetwork, save


def test_option1_instruction_compiler_negation_coords_and_llm_hook():
    comp = InstructionCompiler()
    kinds = ("push", "route_left", "route_right", "grasp_carry", "approach", "fine", "hold")

    # Directional + negation parsing
    d1 = comp.compile("route around the left side carefully, do not push straight", kinds)
    assert d1.intent == "left"
    assert "route_left" in d1.prefer_kinds
    assert "push" in d1.forbid_kinds
    assert d1.risk_scale < 0.6
    assert d1.vector.shape == (INSTR_WIDTH,)
    assert d1.vector[2] == 1.0  # positive 'left' axis
    assert d1.vector[7] == -1.0  # negated 'push' axis

    # Coordinate target + duration parsing
    d2 = comp.compile("deliver puck to (0.64, -0.08) for 45 steps", kinds)
    assert d2.goal_xy == (0.64, -0.08)
    assert d2.max_steps == 45
    assert d2.stop_condition == "reached"

    # Pluggable LLM callback hook with strict validation against available_kinds
    def _mock_llm(text, avail):
        return {
            "intent": "grasp",
            "prefer_kinds": ["grasp_carry", "nonexistent_skill"],
            "forbid_kinds": ["hold"],
            "risk_scale": 0.5,
            "goal_xy": [0.62, 0.05],
        }

    comp_llm = InstructionCompiler(llm_fn=_mock_llm)
    d3 = comp_llm.compile("pick up the blue puck", kinds)
    assert d3.prefer_kinds == ("grasp_carry",)
    assert d3.forbid_kinds == ("hold",)
    assert d3.goal_xy == (0.62, 0.05)


def test_option1_guided_chooser_never_bypasses_layer2_safety_gate():
    """Even if natural language requests a dangerous macro ('sprint'), Layer 2's
    safety gate vetoes it when predicted death risk is high."""

    class _FakeCand:
        def __init__(self, kind):
            self.choice = type("C", (), {"kind": kind, "hold": 12})()

    class _FakeSpace:
        def candidates(self, state):
            return [_FakeCand("sprint"), _FakeCand("brace"), _FakeCand("recover")]

    class _FakePredictor:
        def predict(self, state, options):
            # Columns: death, infeasible, finished, stuck, progress, frames, points, reach, lost
            p = np.full((3, 9), np.nan, dtype=np.float32)
            p[:, :7] = [
                [0.92, 0.0, 0.0, 0.0, 18.0, 12.0, 0.0],  # sprint: fatal!
                [0.02, 0.0, 0.0, 0.0, 5.0, 12.0, 0.0],  # brace: safe
                [0.01, 0.0, 0.0, 0.0, 3.0, 10.0, 0.0],  # recover: safe
            ]
            return p

    base = type(
        "Base",
        (),
        {
            "space": _FakeSpace(),
            "predictor": _FakePredictor(),
            "pace": 0.25,
            "point_value": 0.0,
            "last": None,
        },
    )()
    d = InstructionCompiler().compile("sprint forward fast", ("sprint", "brace", "recover"))
    guided = LanguageGuidedChooser(base, d)
    chosen = guided.decide(state=None)
    # Layer 2 MUST veto fatal 'sprint' and choose safe 'brace'!
    assert chosen.kind == "brace"
    assert guided.vetoes == 1


def test_option2_language_tokens_and_edge_zero_torch_execution(tmp_path):
    for dom_name, level in (("unitree_go2", "instructed"), ("franka_panda", "instructed")):
        dom = registry.load(dom_name)
        assert "instructed" in dom.practices
        bw = dom.practice(7, level)
        assert bw.instruction_text != ""
        st = dom.truth_source().read(bw)
        toks, _ = dom.space.tokens(st)
        assert len(toks) == 4  # includes 16-D instruction TokenGroup
        assert toks[-1].shape == (INSTR_WIDTH,)
        assert np.linalg.norm(toks[-1]) > 0.0

        # Snapshot/restore preserves instruction state cleanly
        snap = bw.snapshot()
        bw.step(dom.idle)
        bw.restore(snap)
        assert bw.steps == 0 and bw.instruction_text != ""

    # Verify Option 1 + 2 + 3 run with ZERO PyTorch imported via edge_runtime!
    dom = registry.load("unitree_go2")
    cfg = OutcomeConfig(width=32, layers=1, heads=2)
    m = OutcomeNetwork(dom.space.spec, cfg)
    pt = tmp_path / "go2_lang.pt"
    npz = tmp_path / "go2_lang.npz"
    save(m, str(pt))
    export_outcome_to_edge(pt, npz)

    code = f"""
import sys
from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.language import MissionExecutor

dom = registry.load("unitree_go2").using(controller="distilled")
mc = edge_choosers(dom, {str(npz)!r})
ex = MissionExecutor(dom, mc)
bw = dom.practice(1, "obstacles")
rep = ex.run(
    bw,
    dom.truth_source(),
    "First step high over the curb for 18 steps, then sidestep left for 18 steps",
    max_total_steps=40,
)
assert "torch" not in sys.modules, "PyTorch leaked into language mission runtime!"
assert len(rep.step_reports) == 2
assert rep.total_steps > 0
print("OK_LANG_ZERO_TORCH")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK_LANG_ZERO_TORCH" in proc.stdout


def test_option3_mission_planner_and_safety_oracle_replanning():
    planner = MissionPlanner()
    kinds = ("push", "route_left", "route_right", "grasp_carry", "fine", "hold")
    plan = planner.plan(
        "First route around the left side of the barrier, then push gently into the goal, finally hold the puck",
        available_kinds=kinds,
    )
    assert len(plan) == 3
    assert plan[0].directive.intent == "left"
    assert plan[0].fallback_instruction == "route right carefully"
    assert plan[1].directive.stop_condition == "reached"
    assert plan[2].directive.intent == "hold"

    # Verify MissionExecutor queries Stage 2 oracle and automatically replans when preferred choice is lethal!
    dom = registry.load("franka_panda").using(controller="analytic")

    class _HazardousLeftPredictor:
        def predict(self, state, options):
            p = np.full((len(options), 9), np.nan, dtype=np.float32)
            for i, o in enumerate(options):
                k = o.choice.kind
                if k == "route_left":
                    p[i, :7] = [0.95, 0.0, 0.0, 0.0, 2.0, 14.0, 0.0]  # lethal left route!
                elif k == "route_right":
                    p[i, :7] = [0.02, 0.0, 0.0, 0.0, 12.0, 14.0, 0.0]  # safe right route!
                else:
                    p[i, :7] = [0.05, 0.0, 0.0, 0.0, 4.0, 12.0, 0.0]
            return p

    mc = lambda mode: dom.chooser(_HazardousLeftPredictor(), mode)  # noqa: E731
    ex = MissionExecutor(dom, mc, safety_veto_risk=0.40)
    bw = dom.practice(2, "obstacle")
    rep = ex.run(
        bw,
        dom.truth_source(),
        "First route around the left side for 20 steps, then push to the goal for 20 steps",
        max_total_steps=45,
    )
    assert len(rep.step_reports) == 2
    assert rep.step_reports[0].status == "replanned"
    assert rep.step_reports[0].intent == "right"
    assert rep.step_reports[0].vetoes >= 1
    assert "route_right" in rep.step_reports[0].choices
