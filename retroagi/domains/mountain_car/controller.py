"""Fast low-level controller for MountainCar: executes macro-skills in plain
arithmetic (<0.01 ms/step, zero deep learning, zero hand-coded physics),
with optional passive online residual adaptation (OnlineCarDynamics).

Macro-skills (Choice):
- ``("push_left", hold)``: push left until reaching left apex (v crosses >= 0
  after moving left) or for ``hold`` steps.
- ``("push_right", hold)``: push right until reaching right apex (v crosses <= 0
  after moving right) or goal, or for ``hold`` steps.
- ``("coast", hold)``: coast for ``hold`` steps.
"""

from dataclasses import dataclass
from typing import Optional

from .distilled_world import COAST, LEFT, RIGHT, DistilledMountainCarModel, MountainCarState, OnlineCarDynamics

CHOICES = (
    ("push_left", 15),
    ("push_left", 45),
    ("push_right", 15),
    ("push_right", 45),
    ("push_right", 80),
    ("coast", 10),
)


@dataclass(frozen=True)
class Choice:
    kind: str  # "push_left", "push_right", "coast"
    hold: int = 15


class Controller:
    """Plain-arithmetic reactive controller with passive online dynamics ID."""

    def __init__(self, model: DistilledMountainCarModel, online_id: bool = True):
        self.base_model = model
        self.online_id = online_id
        self.online = OnlineCarDynamics(model) if online_id else None
        self.choice: Optional[Choice] = None
        self.event: Optional[str] = None
        self.frame = 0
        self.moved_dir = False

    def observe(self, state: MountainCarState) -> None:
        if self.online is not None:
            self.online.observe(state)
            state.force_est = self.online.model.force
            state.grav_est = self.online.model.grav_cos

    def another(self) -> "Controller":
        ctrl = Controller(self.base_model, online_id=self.online_id)
        if self.online is not None and ctrl.online is not None:
            ctrl.online.model = DistilledMountainCarModel.from_dict(self.online.model.to_dict())
            ctrl.online.updates = self.online.updates
        return ctrl

    def start(self, choice: Choice, state: MountainCarState) -> None:
        self.choice = choice
        self.event = None
        self.frame = 0
        self.moved_dir = False

    def press(self, state: MountainCarState) -> int:
        if self.choice is None or self.event is not None:
            return COAST
        self.frame += 1
        kind, hold = self.choice.kind, self.choice.hold

        if kind == "push_left":
            if state.v < -1e-4:
                self.moved_dir = True
            if self.frame >= hold or (self.moved_dir and state.v >= 0.0 and self.frame >= 4):
                self.event = "apex" if (self.moved_dir and state.v >= 0.0) else "done"
            action = LEFT
        elif kind == "push_right":
            if state.v > 1e-4:
                self.moved_dir = True
            if state.x >= state.goal_x:
                self.event = "reached"
            elif self.frame >= hold or (self.moved_dir and state.v <= 0.0 and self.frame >= 4):
                self.event = "apex" if (self.moved_dir and state.v <= 0.0) else "done"
            action = RIGHT
        else:
            if self.frame >= hold:
                self.event = "done"
            action = COAST

        if self.online is not None:
            self.online.record_action(state, action)
        return action
