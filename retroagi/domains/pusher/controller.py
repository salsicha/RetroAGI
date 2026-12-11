"""Pure-NumPy 7-DOF 3D tabletop manipulation controller & compiled fast skill
for MuJoCo Pusher-v5 (zero PyTorch, zero MuJoCo imports) with passive 7-channel
MultiChannelRLS online torque-gain identification."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import CompiledSkillPolicy

from .distilled_world import ACT_DIM, OBS_DIM, DistilledPusherModel, PusherState, make_rls

KINDS = ("push", "approach", "fine", "hold")
CHOICES = (
    ("push", 10),
    ("push", 18),
    ("approach", 10),
    ("fine", 12),
    ("hold", 8),
)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 10


def pusher_skill_features(obs: np.ndarray, kind: str, b_scales: np.ndarray) -> np.ndarray:
    """Compact 40-D pure-NumPy feature vector: 23-D obs + 3D (tip-obj) +
    3D (obj-goal) + 7-D RLS scales + 4-D macro-skill one-hot."""
    o = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
    tip_obj = o[14:17] - o[17:20]
    obj_goal = o[17:20] - o[20:23]
    sc = np.asarray(b_scales, dtype=np.float32).reshape(ACT_DIM)
    oh = np.array([1.0 if kind == k else 0.0 for k in KINDS], dtype=np.float32)
    return np.concatenate([o, tip_obj, obj_goal, sc, oh])


class Controller:
    def __init__(
        self,
        model: DistilledPusherModel,
        push_skill: Optional[CompiledSkillPolicy] = None,
        *,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.push_skill = push_skill
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.rls = make_rls()
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0
        self._prev_obs: Optional[np.ndarray] = None
        self._prev_u: Optional[np.ndarray] = None

    def observe(self, state: PusherState) -> None:
        if self.online_id and self._prev_obs is not None and self._prev_u is not None:
            mode = self.model.mode_of(self._prev_obs)
            if mode in self.model.hybrid._W:
                from .distilled_world import _phi

                d_pass = self.model.hybrid.predict_delta(
                    _phi(self._prev_obs, np.zeros(ACT_DIM)), mode
                )
                d_full = self.model.hybrid.predict_delta(_phi(self._prev_obs, self._prev_u), mode)
                d_ctrl = d_full - d_pass
                d_obs = state.obs - self._prev_obs
                for j in range(ACT_DIM):
                    self.rls.channels[j].update(
                        np.array([float(d_ctrl[7 + j])]), float(d_obs[7 + j] - d_pass[7 + j])
                    )
        self._prev_obs = state.obs.copy()

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model, self.push_skill, online_id=self.online_id, fast_skill=self.fast_skill
        )
        ctrl.rls = self.rls.copy()
        return ctrl

    def start(self, choice: Choice, state: PusherState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def analytic_action(self, obs: np.ndarray, kind: str, b_scales: np.ndarray) -> np.ndarray:
        if self.push_skill is not None:
            u_base = np.asarray(
                self.push_skill.act(obs.astype(np.float32)), dtype=np.float64
            ).reshape(ACT_DIM)
        else:
            u_base = np.zeros(ACT_DIM, dtype=np.float64)
        if kind == "push":
            u = u_base
        elif kind == "approach":
            u = 1.15 * u_base
        elif kind == "fine":
            u = 0.65 * u_base - 0.15 * obs[7:14]
        else:
            u = 0.25 * u_base - 0.25 * obs[7:14]
        # Passive RLS torque-gain compensation: boost channels with measured damping/mass drop.
        comp = np.clip(1.0 / np.maximum(b_scales, 0.55), 0.70, 1.50)
        return np.clip(u * comp, -self.model.u_max, self.model.u_max).astype(np.float32)

    def press(self, state: PusherState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            return np.zeros(ACT_DIM, dtype=np.float32)
        self.frame += 1
        b_scales = (
            np.array([float(ch.theta[0]) for ch in self.rls.channels], dtype=np.float64)
            if self.online_id
            else np.ones(ACT_DIM)
        )
        if self.fast_skill is not None:
            feat = pusher_skill_features(state.obs, self.choice.kind, b_scales)
            u = np.asarray(self.fast_skill.act(feat), dtype=np.float32).reshape(ACT_DIM)
            u = np.clip(u, -self.model.u_max, self.model.u_max)
        else:
            u = self.analytic_action(state.obs, self.choice.kind, b_scales)
        self._prev_u = u.astype(np.float64).copy()
        if self.frame >= self.choice.hold:
            self.event = "done"
        return u
