"""Real MountainCar-v0 environment wrapper (Gymnasium) for Stage 1 distillation
and zero-shot deployment/scoring, including a ``Perturbed`` level (+25% real
gravity, -10% real motor force) and a ``noisy`` sensor source to test the
error-rejection funnel under real-world shift."""

import random

from retroagi.framework.interfaces import Step

from .distilled_world import DistilledMountainCarModel, MountainCarState


class RealMountainCarWorld:
    """Real Gymnasium ``MountainCar-v0`` episode."""

    settled = True
    _next_seed = 0

    def __init__(self, level: str = "Standard", start_state=None):
        import gymnasium as gym

        self.level = level
        self.env = gym.make("MountainCar-v0")
        if level == "Perturbed":
            # Shift real-world physics (+25% gravity, -10% motor force) to
            # verify domain randomization + online adaptation robustness.
            self.env.unwrapped.gravity *= 1.25
            self.env.unwrapped.force *= 0.90
        self.obs = None
        self.steps = 0
        self.max_x = -1.2
        self.finished = False
        self._seed = RealMountainCarWorld._next_seed
        RealMountainCarWorld._next_seed += 1

    def reset(self) -> None:
        self._seed += 1
        obs, _ = self.env.reset(seed=self._seed * 17 + 3)
        self.obs = (float(obs[0]), float(obs[1]))
        self.steps = 0
        self.max_x = self.obs[0]
        self.finished = False

    def step(self, action: int) -> Step:
        obs, _, terminated, truncated, _ = self.env.step(int(action))
        self.obs = (float(obs[0]), float(obs[1]))
        self.steps += 1
        self.max_x = max(self.max_x, self.obs[0])
        if terminated:
            self.finished = True
            return Step(over=True, died=False, finished=True)
        if truncated:
            return Step(over=True, died=True, finished=False)
        return Step()

    @property
    def progress(self) -> float:
        return (self.obs[0] + 1.2) * 50.0 + (100.0 if self.finished else 0.0)

    @property
    def furthest(self) -> float:
        return (self.max_x + 1.2) * 50.0 + (100.0 if self.finished else 0.0)

    @property
    def score(self) -> float:
        return float(-self.steps) if self.finished else -200.0

    def close(self) -> None:
        self.env.close()


class SensorSource:
    """Reads continuous state from ``RealMountainCarWorld``, optionally adding
    synthetic sensor noise (``noisy=True``)."""

    def __init__(self, model: DistilledMountainCarModel, noisy: bool = False):
        self.model = model
        self.noisy = noisy
        self.rng = random.Random(0)

    def reset(self) -> None:
        self.rng = random.Random(12345)

    def read(self, world: RealMountainCarWorld) -> MountainCarState:
        x, v = world.obs
        if self.noisy:
            x += self.rng.gauss(0.0, 0.008)
            v += self.rng.gauss(0.0, 0.001)
        return MountainCarState(
            x=x,
            v=v,
            step_count=world.steps,
            goal_x=self.model.goal_x,
            x_min=self.model.x_min,
            v_max=self.model.v_max,
            force_est=self.model.force,
            grav_est=self.model.grav_cos,
        )

    def acted(self, action: int) -> None:
        pass
