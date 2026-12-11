# 11-DOF Mobile Manipulator Whole-Body Fetch & Deliver (`mobile_manipulator`)

`mobile_manipulator` is RetroAGI's **21st registered domain** and first **unified locomotion + manipulation** benchmark: a 3-DOF holonomic mobile base carrying a 7-DOF Franka Emika Panda arm + actuated 2-finger parallel gripper (**11-DOF actuated**: `[vx, vy, vyaw, tau_1..7, grip]`) navigating around a solid crimson floor pillar (`r = 0.18 m`) across a `2.6 m × 1.8 m` room to fetch a blue puck from a gold pickup station and deliver it to a remote green drop-off pad (`x ~ 2.2 m`) physically unreachable without whole-body mobile navigation.

![11-DOF Mobile Manipulator Whole-Body Fetch & Deliver](assets/mobile_manipulator_showcase.png)

## 100% Offline Whole-Body Two-Stage Distillation (`online_env_queries = 0`)

1. **Stage 1 — Base-Local Skill Reuse & Block World (`retroagi/domains/mobile_manipulator/distill.py`):**
   - Transforms 3D world targets into the mobile chassis's local frame (`world_to_base_local`), symmetrically reusing the 100%-offline pure-NumPy 24-D 3D pick-lift-place skill (`online_env_queries = 0`, `0.0194 ms/step`) for both pickup and remote placement while coordinating segment-to-circle pillar-avoiding base steering.
   - Pure-NumPy `BlockMobileManipWorld` compiles at **`29,842–44,147 fps` (`597×–883×` real-time)** with exact `snapshot()`/`restore()` and zero MuJoCo or PyTorch imports.
2. **Stage 2 — Whole-Body `OutcomeNetwork` & Zero-PyTorch / C99 Deployment:**
   - Trained strictly inside `BlockMobileManipWorld` (`sim=noisy`, `0` MuJoCo queries) across 5 whole-body macros (`drive_pickup`, `pick_payload`, `drive_dropoff`, `place_payload`, `hold_safe`) with `infeasible_right = 98.4%` and `stuck_right = 97.9%`.
   - Exported to zero-PyTorch `outcome_edge.npz` (`845.1 KB`, `2.29e-5` parity vs PyTorch, `0.26 ms/pass`) and native C99 `retroagi_edge.h` (`2.48e-5` parity, **`61.9 µs` L2 Transformer**).

## Zero-Shot, Zero-PyTorch Real 11-DOF MuJoCo Results

Evaluated in a clean subprocess (`"torch" not in sys.modules`) with `SafetyShield` active and zero online MuJoCo fine-tuning:

| Level | Online Queries | Pickups | Full Deliveries | Pillar Collisions | Mean Steps (Finished) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FetchDeliver`** (10 seeds, 20 ms delay) | `0` | **`8/10` (80%)** | **`3/10` (30%)** | **`0/10`** | `272.7` |
| **`HardwareReal`** (5 seeds, 20 ms delay + floor slip + torque droop) | `0` | **`4/5` (80%)** | **`3/5` (60%)** | **`0/5`** | `273.0` |

## Commands

```bash
# Stage 1: compile BlockMobileManipWorld (online_env_queries = 0)
PYTHONPATH=$PWD python -m retroagi.domains.mobile_manipulator.distill

# Stage 2: train whole-body OutcomeNetwork strictly inside BlockMobileManipWorld
PYTHONPATH=$PWD python -m retroagi.framework.pipeline \
  --domain mobile_manipulator --use sim=noisy --rounds 2 --name mobmanip_5 \
  --levels 24 --scenes 24 --steps 900 --width 96 --layers 2 --heads 4

# Export zero-PyTorch edge bundle & verify parity
PYTHONPATH=$PWD python -m retroagi.framework.export_edge \
  --model artifacts/block_mobile_manipulator/outcome_mobmanip_5_2/outcome.pt \
  --output artifacts/mobile_manipulator/outcome_edge.npz --verify-domain mobile_manipulator
```
