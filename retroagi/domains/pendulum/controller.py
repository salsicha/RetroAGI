"""Fast plain-arithmetic continuous-torque controller for Pendulum-v1 (zero
deep learning, zero gymnasium imports), paired with passive 2x2 RLS online
dynamics identification (OnlinePendulumDynamics).

Every continuous control law (energy pumping, upright feedback stabilization,
damping) is parameterized directly from the distilled/online-adapted ODE
``(a_grav, b_ctrl, dt, u_max)``."""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import DistilledPendulumModel, OnlinePendulumDynamics, PendulumState

KINDS = ("energy_pump", "balance", "push_pos", "push_neg", "brake")

CHOICES = (
    ("energy_pump", 12),
    ("energy_pump", 25),
    ("push_pos", 10),
    ("push_neg", 10),
    ("balance", 20),
    ("balance", 40),
    ("brake", 10),
)


def skill_features(state: PendulumState, kind: str, model: DistilledPendulumModel) -> np.ndarray:
    """Compact 11-D goal-conditioned observation vector for compiled fast-skill
    execution (includes online-identified ``a_grav`` and ``b_ctrl``)."""
    return np.array(
        [
            math.sin(state.theta),
            math.cos(state.theta),
            state.theta / math.pi,
            state.omega / max(model.w_max, 1.0),
            model.a_grav,
            model.b_ctrl,
            1.0 if kind == "energy_pump" else 0.0,
            1.0 if kind == "balance" else 0.0,
            1.0 if kind == "push_pos" else 0.0,
            1.0 if kind == "push_neg" else 0.0,
            1.0 if kind == "brake" else 0.0,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 15


class Controller:
    """Continuous-torque reactive controller returning ``np.ndarray([u], float32)``.
    When ``fast_skill`` is provided, continuous torque is produced by a tiny
    compiled pure-NumPy MLP (<0.03 ms/step, zero deep-learning imports)."""

    def __init__(
        self,
        model: DistilledPendulumModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.base_model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.online = OnlinePendulumDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def _active_model(self) -> DistilledPendulumModel:
        return self.online.model if self.online is not None else self.base_model

    def observe(self, state: PendulumState) -> None:
        if self.online is not None:
            self.online.observe(state)
            state.grav_est = self.online.model.a_grav
            state.ctrl_est = self.online.model.b_ctrl

    def another(self) -> "Controller":
        ctrl = Controller(self.base_model, online_id=self.online_id, fast_skill=self.fast_skill)
        if self.online is not None and ctrl.online is not None:
            ctrl.online.model = DistilledPendulumModel.from_dict(self.online.model.to_dict())
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: PendulumState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: PendulumState) -> np.ndarray:
        m = self._active_model()
        if self.choice is None or self.event is not None:
            return np.array([0.0], dtype=np.float32)

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        theta, omega = state.theta, state.omega
        u_max = m.u_max

        if self.fast_skill is not None:
            u = float(self.fast_skill.act(skill_features(state, kind, m))[0])
            if kind == "energy_pump":
                if abs(theta) < 0.45 and abs(omega) < 3.0 and self.frame >= 3:
                    self.event = "captured"
                elif self.frame >= hold:
                    self.event = "done"
            elif kind == "balance":
                if state.upright_steps >= 35:
                    self.event = "balanced"
                elif self.frame >= hold:
                    self.event = "done"
            elif self.frame >= hold:
                self.event = "done"
        elif kind == "energy_pump":
            # Energy-shaping swing-up derived directly from distilled Hamiltonian E(theta, omega).
            e_err = m.energy_error(theta, omega)
            # Push with velocity when energy is low (e_err < 0), brake when energy overshoots.
            sign_w = 1.0 if omega >= 0.0 else -1.0
            if abs(omega) < 0.15 and abs(theta) > 2.5:
                # Break symmetry at bottom dead center.
                u = u_max if theta >= 0.0 else -u_max
            else:
                u = -0.35 * e_err * sign_w / max(m.b_ctrl, 0.05)
            # End early once inside the upright capture basin so chooser can switch to balance!
            if abs(theta) < 0.45 and abs(omega) < 3.0 and self.frame >= 3:
                self.event = "captured"
            elif self.frame >= hold:
                self.event = "done"
        elif kind == "balance":
            # Model-based feedback linearization + PD stabilization from distilled (a_grav, b_ctrl).
            g_acc = m.a_grav / max(m.dt, 1e-4)
            b_acc = m.b_ctrl / max(m.dt, 1e-4)
            # Desired angular acceleration: cancel gravity + critically damped spring-damper to (0, 0).
            des_acc = -g_acc * math.sin(theta) - 24.0 * theta - 9.0 * omega
            u = des_acc / max(b_acc, 0.5)
            if state.upright_steps >= 35:
                self.event = "balanced"
            elif self.frame >= hold:
                self.event = "done"
        elif kind == "push_pos":
            u = u_max
            if self.frame >= hold:
                self.event = "done"
        elif kind == "push_neg":
            u = -u_max
            if self.frame >= hold:
                self.event = "done"
        else:  # brake
            u = -0.8 * omega
            if self.frame >= hold:
                self.event = "done"

        u = max(-u_max, min(u_max, float(u)))
        action = np.array([u], dtype=np.float32)
        if self.online is not None:
            self.online.record_action(state, action)
        return action
