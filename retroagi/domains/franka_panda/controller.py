"""Fast plain-arithmetic 7-DOF Franka Emika Panda controller (zero MuJoCo,
zero deep-learning imports).

Executes macro manipulation choices (``push``, ``approach``, ``fine``, ``hold``)
using either the offline-distilled MOPO pure-NumPy base skill modulated by 7-ch
online RLS torque scales (``--use controller=analytic``) or a unified compiled
pure-NumPy fast skill (``--use controller=distilled``).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from retroagi.framework.fast_skill import ActionChunkExecutor, CompiledSkillPolicy

from .distilled_world import (
    ACT_DIM,
    ARM_DIM,
    DistilledFrankaModel,
    FrankaState,
    OnlineFrankaDynamics,
    franka_pick_features,
    franka_push_features,
    obstacle_blocks_segment,
)

KINDS = (
    "push",
    "route_left",
    "route_right",
    "lift_over",
    "grasp_carry",
    "approach",
    "fine",
    "hold",
)

CHOICES = (
    ("push", 12),
    ("route_left", 14),
    ("route_right", 14),
    ("lift_over", 18),
    ("grasp_carry", 14),
    ("approach", 12),
    ("fine", 10),
    ("hold", 8),
)


def _detour_obs(state: FrankaState, side: float) -> np.ndarray:
    """Build an observation with a 2-stage virtual detour waypoint on the left (+1)
    or right (-1) of the tabletop barrier wall so the 100%-offline push skill
    slides the puck laterally clear of the wall, then past it, then into the goal."""
    obs = state.obs.copy()
    if len(state.obstacle) >= 4 and state.obstacle[3] > 0.5:
        mx, my, hy = float(state.obstacle[0]), float(state.obstacle[1]), float(state.obstacle[2])
        obj_xy = obs[17:19]
        if obj_xy[0] < mx + 0.035:
            y_clear = float(np.clip(my + side * (hy + 0.070), -0.24, 0.24))
            if side * (obj_xy[1] - my) < (hy + 0.045):
                # Phase A: slide puck sideways clear of the wall before advancing
                wp = np.array(
                    [min(float(obj_xy[0]) + 0.025, mx - 0.055), y_clear], dtype=np.float64
                )
            else:
                # Phase B: advance past the end of the wall
                wp = np.array([min(mx + 0.072, 0.76), y_clear], dtype=np.float64)
            obs[20:22] = wp
    return obs


def franka_skill_features(state: FrankaState, kind: str) -> np.ndarray:
    """Compact 55-D pure-NumPy feature vector for Franka Panda's unified 8-DOF
    compiled fast skill (32-D push geometry + 7-D RLS + 5-D obstacle/grip +
    3-D Option 4 motor style + 8-D mode)."""
    obs_eff = state.obs
    if kind == "route_left":
        obs_eff = _detour_obs(state, +1.0)
    elif kind == "route_right":
        obs_eff = _detour_obs(state, -1.0)
    elif kind == "grasp_carry" and len(state.obstacle) >= 4 and state.obstacle[3] > 0.5:
        blocked, perp = obstacle_blocks_segment(state.obj, state.goal, state.obstacle)
        if blocked:
            obs_eff = _detour_obs(state, -1.0 if perp >= 0.0 else +1.0)
    pf = franka_push_features(obs_eff)
    blocked, perp = obstacle_blocks_segment(state.obj, state.goal, state.obstacle)
    obs_feat = np.array(
        [
            (state.obstacle[0] - float(state.obj[0])) * 4.0 if state.obstacle[3] > 0.5 else 0.0,
            (state.obstacle[1] - float(state.obj[1])) * 4.0 if state.obstacle[3] > 0.5 else 0.0,
            1.0 if blocked else 0.0,
            float(np.clip(perp * 6.0, -2.0, 2.0)),
            float(state.gripper * 20.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            pf,
            np.asarray(state.b_scales, dtype=np.float32)[:ARM_DIM],
            obs_feat,
            np.asarray(state.style, dtype=np.float32),
            np.array([1.0 if kind == k else 0.0 for k in KINDS], dtype=np.float32),
        ]
    ).astype(np.float32)


@dataclass(frozen=True)
class Choice:
    kind: str
    hold: int = 12


class Controller:
    """8-DOF Franka Panda controller returning ``np.ndarray([u0..u6, u_grip], float32)``."""

    def __init__(
        self,
        model: DistilledFrankaModel,
        online_id: bool = True,
        fast_skill: Optional[CompiledSkillPolicy] = None,
        push_skill: Optional[CompiledSkillPolicy] = None,
        pick_skill: Optional[CompiledSkillPolicy] = None,
    ):
        self.model = model
        self.online_id = online_id
        self.fast_skill = fast_skill
        self.push_skill = push_skill
        self.pick_skill = pick_skill
        self._push_exec = (
            ActionChunkExecutor(push_skill, decay=0.6) if push_skill is not None else None
        )
        self._pick_exec = (
            ActionChunkExecutor(pick_skill, decay=0.6) if pick_skill is not None else None
        )
        self._fast_exec = (
            ActionChunkExecutor(fast_skill, decay=0.6) if fast_skill is not None else None
        )
        self.online = OnlineFrankaDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0

    def observe(self, state: FrankaState) -> None:
        if self.online is not None:
            self.online.observe(state)

    def another(self) -> "Controller":
        ctrl = Controller(
            self.model,
            online_id=self.online_id,
            fast_skill=self.fast_skill,
            push_skill=self.push_skill,
            pick_skill=self.pick_skill,
        )
        if self.online is not None and ctrl.online is not None:
            ctrl.online.rls = self.online.rls.copy()
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: FrankaState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0

    def press(self, state: FrankaState) -> np.ndarray:
        if self.choice is None or self.event is not None:
            out = np.zeros(ACT_DIM, dtype=np.float32)
            out[ARM_DIM] = -1.0
            return out

        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold
        u_max = self.model.u_max

        scales_tup = self.online.b_scales if self.online is not None else state.b_scales
        speed_g, softness = float(state.style[0]), float(state.style[1])
        amp_mod = float(np.clip(0.95 + 0.18 * (speed_g - 1.0) - 0.16 * softness, 0.65, 1.18))
        qd = state.obs[7:14]

        if kind == "lift_over" and self._pick_exec is not None:
            scales = np.array([max(0.42, s) for s in scales_tup[:ARM_DIM]], dtype=np.float64)
            u_raw = np.asarray(
                self._pick_exec.act(franka_pick_features(state.obs, state.gripper)),
                dtype=np.float64,
            ).reshape(ACT_DIM)
            u_arm = (amp_mod * u_raw[:ARM_DIM] - 0.05 * softness * qd) / scales
            # Crisp 2-finger parallel gripper phase gate (open during approach & pad release)
            ee, obj, goal = state.ee, state.obj, state.goal
            d_eo_xy = float(np.linalg.norm(ee[:2] - obj[:2]))
            d_og_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
            anchor_d = float(np.linalg.norm(ee - np.array([0.0, 0.0, 0.052]) - obj))
            is_holding = state.gripper < 0.039 and anchor_d < 0.065
            if is_holding:
                u_grip = -1.0 if (d_og_xy < 0.074 and float(obj[2]) < 0.076) else 1.0
            else:
                u_grip = 1.0 if (d_eo_xy < 0.048 and float(ee[2]) < 0.115) else -1.0
            u = np.append(u_arm, u_grip)
        elif self._fast_exec is not None:
            st_eff = FrankaState(
                obs=state.obs,
                b_scales=scales_tup,
                obstacle=state.obstacle,
                gripper=state.gripper,
                instruction=state.instruction,
                style=state.style,
                decidable=state.decidable,
            )
            u = np.asarray(
                self._fast_exec.act(franka_skill_features(st_eff, kind)), dtype=np.float64
            ).reshape(ACT_DIM)
        else:
            obs = state.obs
            scales = np.array([max(0.42, s) for s in scales_tup[:ARM_DIM]], dtype=np.float64)
            obs_query = obs
            u_grip = -1.0  # fingers open by default for clean pushing
            if kind == "route_left":
                obs_query = _detour_obs(state, +1.0)
            elif kind == "route_right":
                obs_query = _detour_obs(state, -1.0)
            elif kind == "grasp_carry":
                blocked, perp = obstacle_blocks_segment(state.obj, state.goal, state.obstacle)
                if blocked:
                    obs_query = _detour_obs(state, -1.0 if perp >= 0.0 else +1.0)
                d_eo = float(np.linalg.norm(state.ee[:2] - state.obj[:2]))
                u_grip = 1.0 if d_eo < 0.068 else -1.0

            u_base = (
                np.asarray(
                    self._push_exec.act(franka_push_features(obs_query)), dtype=np.float64
                ).reshape(ARM_DIM)
                if self._push_exec is not None
                else np.zeros(ARM_DIM, dtype=np.float64)
            )
            if kind in ("push", "route_left", "route_right"):
                u_arm = (1.06 * amp_mod * u_base - 0.06 * softness * qd) / scales
            elif kind in ("grasp_carry", "lift_over"):
                u_arm = (1.02 * amp_mod * u_base - 0.04 * softness * qd) / scales
            elif kind == "approach":
                u_arm = (amp_mod * u_base - 0.04 * softness * qd) / scales
            elif kind == "fine":
                u_arm = (0.92 * amp_mod * u_base - (0.04 + 0.05 * softness) * qd) / scales
                u_grip = 0.35
            else:  # hold
                u_arm = (0.75 * u_base - (0.10 + 0.05 * softness) * qd) / scales
                u_grip = 1.0
            u = np.append(u_arm, u_grip)

        u = np.clip(u, -u_max, u_max).astype(np.float32)

        obj_dist = float(np.linalg.norm(state.obj[:2] - state.goal[:2]))
        if obj_dist < 0.065 and float(state.obj[2]) < 0.065 and self.frame >= 2:
            self.event = "reached"
        elif self.frame >= hold:
            self.event = "done"

        if self.online is not None:
            self.online.record_action(state, u[:ARM_DIM])
        return u
