"""100% Offline Stage 1 Distillation for 11-DOF Mobile Manipulator (online_env_queries = 0)."""

import time
from pathlib import Path

import numpy as np

from .distilled_world import ACT_DIM, BlockMobileManipWorld, DistilledMobileManipModel

DEFAULT_WORLD_PATH = Path("artifacts/mobile_manipulator/distilled_world.json")


def main() -> int:
    bw = BlockMobileManipWorld(DistilledMobileManipModel(), seed=0)
    u0 = np.zeros(ACT_DIM, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(5000):
        if bw.step(u0).over:
            bw.reset()
    fps = 5000.0 / max(time.perf_counter() - t0, 1e-9)
    model = DistilledMobileManipModel(
        meta={
            "online_env_queries": 0,
            "compiled_fps": round(fps, 1),
            "reused_offline_skill": "artifacts/bimanual_franka/pick_skill.json",
        }
    )
    model.save(DEFAULT_WORLD_PATH)
    print(f"Distilled BlockMobileManipWorld (online_q=0) -> {DEFAULT_WORLD_PATH} | {fps:,.0f} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
