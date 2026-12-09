"""Fast plain-arithmetic 2-DOF continuous-torque robot arm controller for
MuJoCo Reacher-v5 (zero MuJoCo, zero deep-learning imports), paired with
passive per-joint 2x2 RLS online dynamics ID and optional pure-NumPy
``CompiledSkillPolicy`` execution (``--use controller=distilled``)."""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import (
    SOLVE_DIST,
    SOLVE_HOLD_STEPS,
    DistilledReacherModel,
    OnlineReacherDynamics,
    ReacherState,
    _wrap_angle,
)

KINDS = ("reach_up", "reach_down", "fine_hold", "brake")

CHOICES = (
    ("reach_up", 10),
    ("reach_up", 20),
    ("reach_down", 10),
    ("reach_down", 20),
    ("fine_hold", 12),
    ("fine_hold", 25),
    ("brake", 6),
)


def reacher_skill_features(
    state: ReacherState, kind: str, model: DistilledReacherModel
) -> np.ndarray:
    """Compact 16-D pure-NumPy observation vector for Reacher's compiled
    2-DOF fast skill (includes online-identified joint torque gains)."""
    elbow = -1 if kind == "reach_down" else 1
    if kind == "fine_hold":
        # Pick the closer IK branch to current elbow sign.
        q1_u, q2_u = model.ik(state.tx, state.ty, elbow=1)
        q1_d, q2_d = model.ik(state.tx, state.ty, elbow=-1)
        du = abs(_wrap_angle(q1_u - state.q1)) + abs(_wrap_angle(q2_u - state.q2))
        dd = abs(_wrap_angle(q1_d - state.q1)) + abs(_wrap_angle(q2_d - state.q2))
        q1_t, q2_t = (q1_u, q2_u) if du <= dd else (q1_d, q2_d)
    else:
        q1_t, q2_t = model.ik(state.tx, state.ty, elbow=elbow)

    e1 = _wrap_angle(q1_t - state.q1)
    e2 = _wrap_angle(q2_t - state.q2)
    tip_x, tip_y = state.tip()
    return np.array(
        [
            e1 / math.pi,
            e2 / math.pi,
            state.dq1 / 10.0,
            state.dq2 / 10.0,
            math.cos(state.q2),
            math.sin(state.q2),
            (state.tx - tip_x) / 0.25,
            (state.ty - tip_y) / 0.25,
            state.b1_scale,
            state.b2_scale,
            state.d1_scale,
            state.d2_scale,
            1.0 if kind == "reach_up" else 0.0,
            1.0 if kind == "reach_down" else 0.0,
            1.0 if kind == "fine_hold" else 0.0,
            1.0 if kind == "brake" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 12


class Controller:
    """2-DOF continuous-torque controller returning ``np.ndarray([u1, u2], float32)``."""

    def __init__(
        self,
        model: DistilledReacherModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.online = OnlineReacherDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: ReacherState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(self.model, online_id=self.online_id, fast_skill=self.fast_skill)
        if self.online is not None and ctrl.online is not None:
            ctrl.online.theta = [t.copy() for t in self.online.theta]
            ctrl.online.P = [p.copy() for p in self.online.P]
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: ReacherState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: ReacherState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(2, dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        if self.fast_skill is not None:
            out = self.fast_skill.act(reacher_skill_features(state, kind, self.model))
            u1, u2 = float(out[0]), float(out[1])
        else:
            # Analytic inverse-kinematics + online-adapted PD joint torque control.
            b1 = max(self.model.b1_nom * state.b1_scale, 0.5)
            b2 = max(self.model.b2_nom * state.b2_scale, 0.5)
            if kind == "brake":
                u1 = -0.35 * state.dq1 / (b1 / 4.0)
                u2 = -0.35 * state.dq2 / (b2 / 4.0)
            else:
                if kind == "fine_hold":
                    q1_u, q2_u = self.model.ik(state.tx, state.ty, elbow=1)
                    q1_d, q2_d = self.model.ik(state.tx, state.ty, elbow=-1)
                    du = abs(_wrap_angle(q1_u - state.q1)) + abs(_wrap_angle(q2_u - state.q2))
                    dd = abs(_wrap_angle(q1_d - state.q1)) + abs(_wrap_angle(q2_d - state.q2))
                    q1_t, q2_t = (q1_u, q2_u) if du <= dd else (q1_d, q2_d)
                    kp, kd = 2.6, 0.28
                else:
                    elbow = 1 if kind == "reach_up" else -1
                    q1_t, q2_t = self.model.ik(state.tx, state.ty, elbow=elbow)
                    kp, kd = 4.2, 0.32
                e1 = _wrap_angle(q1_t - state.q1)
                e2 = _wrap_angle(q2_t - state.q2)
                # Scale torque inversely with online-identified effective torque gain (adapts to heavier links!).
                u1 = (kp * e1 - kd * state.dq1) * (self.model.b1_nom / b1)
                u2 = (kp * e2 - kd * state.dq2) * (self.model.b2_nom / b2)

        u1 = max(-u_max, min(u_max, u1))
        u2 = max(-u_max, min(u_max, u2))
        action = np.array([u1, u2], dtype=np.float32)

        d = state.dist()
        if state.hold_steps >= SOLVE_HOLD_STEPS:
            self.event = "held"
        elif kind in ("reach_up", "reach_down") and d < SOLVE_DIST * 1.4 and self.frame >= 3:
            self.event = "reached"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, action)
        return action
