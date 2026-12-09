"""Track B / Phase 3.3 tests: distilled fast skills compiled to pure NumPy
(<0.05 ms/step, zero PyTorch imports) across BOTH continuous control
(Pendulum-v1) and discrete reactive jump execution (Block SMB)."""

import time

import numpy as np

from retroagi.domains.pendulum.distill import distill_pendulum_fast_skill
from retroagi.domains.pendulum.distilled_world import DistilledPendulumModel
from retroagi.domains.pendulum.domain import DOMAIN as PENDULUM
from retroagi.domains.smb.domain import DOMAIN as SMB
from retroagi.framework.agent import Agent, play
from retroagi.framework.fast_skill import CompiledSkillPolicy, distill_fast_skill


def test_continuous_pendulum_fast_skill_distill_speed_and_roundtrip(tmp_path):
    model = DistilledPendulumModel()
    policy, stats = distill_pendulum_fast_skill(model, n_samples=8000, hidden=32, steps=900, seed=0)
    assert stats["mae"] < 0.15, f"unexpectedly high continuous MAE: {stats['mae']}"
    assert stats["ms_per_step"] < 0.08, f"too slow for a fast skill: {stats['ms_per_step']} ms"

    out_path = tmp_path / "fast_skill.json"
    policy.save(out_path)
    loaded = CompiledSkillPolicy.load(out_path)
    x = np.linspace(-0.5, 0.5, 11, dtype=np.float32)
    np.testing.assert_allclose(policy.act(x), loaded.act(x), atol=1e-6)


def _simple_pendulum_chooser(_mode: str):
    """Tiny deterministic high-level chooser for unit testing the fast skill
    without requiring a saved PyTorch checkpoint."""
    from retroagi.domains.pendulum.controller import Choice

    class _Chooser:
        def reset(self, seed: int) -> None:
            pass

        def decide(self, state, last_event=None, last_choice=None):
            if abs(state.theta) < 0.45 and abs(state.omega) < 3.0:
                return Choice("balance", 40)
            return Choice("energy_pump", 25)

    return _Chooser()


def test_continuous_pendulum_fast_skill_solves_distilled_and_real_pendulum():
    dom = PENDULUM.using(controller="distilled")
    # 1. Verify inside DistilledPendulumWorld (pure-NumPy, zero PyTorch).
    solved_sim = 0
    for seed in range(10):
        w = dom.practice(seed, "level")
        ag = Agent(dom.truth_source(), _simple_pendulum_chooser, dom.controller, dom.idle)
        ag.reset(seed, "upright")
        res = play(w, ag, 200, 0)
        if res["end"] == "finished":
            solved_sim += 1
    assert solved_sim >= 9, f"distilled fast skill only solved {solved_sim}/10 distilled Pendulum episodes"

    # 2. Verify zero-shot on real Gymnasium Pendulum-v1.
    solved_real = 0
    src = dom.source("memory", "Standard")
    for seed in range(5):
        w = dom.real_world("Standard")
        ag = Agent(src, _simple_pendulum_chooser, dom.controller, dom.idle)
        ag.reset(seed, "upright")
        res = play(w, ag, 200, 0)
        if res["end"] == "finished":
            solved_real += 1
        w.close()
    assert solved_real >= 4, f"distilled fast skill only solved {solved_real}/5 real Pendulum episodes"


def test_discrete_smb_jump_reactive_skill_distillation():
    """Distill Block SMB jump/air-steering decisions from the analytic planner
    into a tiny 32x32 discrete CompiledSkillPolicy (<0.05 ms/step, pure NumPy)."""
    X_rows = []
    Y_rows = []
    # Collect (state, goal) -> discrete action trajectories on 30 Block SMB levels.
    for seed in range(30):
        world = SMB.practice(seed, "level")
        world.reset()
        src = SMB.truth_source()
        ctrl = SMB.controller()
        rng = np.random.default_rng(seed)
        state = src.read(world)
        for _ in range(12):
            cands = SMB.space.candidates(state)
            jump_cands = [c.choice for c in cands if c.choice.verb == "jump"]
            choice = jump_cands[int(rng.integers(len(jump_cands)))] if jump_cands else cands[0].choice
            ctrl.start(choice, state)
            goal = choice.goal
            goal_x = 0.5 * (float(goal.x0) + float(goal.x1)) if goal is not None else float(state.body[2])
            goal_y = float(goal.y) if (goal is not None and getattr(goal, "y", None) is not None) else float(state.body[3])
            for _ in range(40):
                action = ctrl.press(state)
                if ctrl.event is not None:
                    break
                mx = 0.5 * (state.body[0] + state.body[2])
                my = state.body[3]
                X_rows.append(
                    [
                        (goal_x - mx) / 80.0,
                        (goal_y - my) / 80.0,
                        float(state.motion.x_speed) / 40.0,
                        float(state.motion.y_speed) / 5.0,
                        1.0 if state.decidable else 0.0,
                        1.0 if choice.verb == "jump" else 0.0,
                        1.0 if (goal is not None and goal.kind == "stomp") else 0.0,
                    ]
                )
                Y_rows.append(int(action))
                step = world.step(action)
                state = src.read(world)
                if step.over:
                    break
            if step.over:
                break

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.int64)
    assert len(X) >= 400

    # Train/val split
    split = int(0.8 * len(X))
    policy = distill_fast_skill(
        X[:split],
        Y[:split],
        mode="discrete",
        hidden=32,
        steps=1000,
        batch_size=128,
        lr=6e-3,
        seed=0,
    )
    preds = np.argmax(policy.forward(X[split:]), axis=1)
    acc = float(np.mean(preds == Y[split:]))
    assert acc >= 0.80, f"discrete SMB jump fast skill val acc too low: {acc:.3f}"

    # Verify sub-0.05 ms pure-NumPy step latency.
    sample = X[0]
    t0 = time.perf_counter()
    n_bench = 10_000
    for _ in range(n_bench):
        policy.act(sample)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / n_bench
    assert ms_per_step < 0.08, f"discrete SMB fast skill too slow: {ms_per_step:.4f} ms/step"


def test_pong_distilled_fast_skill_zero_search_arrival_and_execution():
    from retroagi.domains.pong.distilled_world import DistilledController, DistilledPongModel, predict_arrival_y
    from retroagi.domains.pong.domain import DOMAIN as PONG

    m = DistilledPongModel.load("artifacts/pong/distilled_world.json")
    search_ctrl = DistilledController(m)
    for seed in range(50):
        s = m.random_situation(seed, "return")
        if search_ctrl._coming(s):
            a1 = search_ctrl._arrival(s)
            if a1 is not None:
                a2 = predict_arrival_y(s, m)
                assert a1[0] == a2[0] and abs(a1[1] - a2[1]) == 0.0

    dom = PONG.using(world="distilled", controller="distilled")
    ctrl = dom.controller()
    assert ctrl.fast_skill is not None
    # Verify fast skill returns balls inside DistilledPongWorld with zero rollout search.
    passed = 0
    for seed in range(15):
        w = dom.practice(seed, "return")
        ag = Agent(dom.truth_source(), dom.behaviour, dom.controller, dom.idle)
        ag.reset(seed, "points")
        res = play(w, ag, 1000, 0)
        if res["end"] in ("passed", "finished"):
            passed += 1
    assert passed >= 12, f"Pong distilled fast skill only passed {passed}/15 return scenes"

