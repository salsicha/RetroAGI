# 16-DOF Bimanual Dual-Franka Cooperative Handover (`bimanual_franka`)

`bimanual_franka` is RetroAGI's **20th domain** and first **multi-robot bimanual manipulation** benchmark: two opposing 7-DOF Franka Emika Panda arms + parallel 2-finger grippers (**16-DOF total**) across a `1.24 m` workbench executing a collision-free cooperative handover over a solid `8.4 cm` tabletop barrier to a far goal pad outside Arm A's kinematic reach.

![16-DOF Bimanual Dual-Franka Cooperative Handover](assets/bimanual_handover_showcase.png)

## Task & Workspace Geometry

- **Arm A (left, base at `x = 0.00 m`, facing `+X`):** reaches `x <= 0.68 m`. Picks the blue puck (`x ~ 0.42 m`), lifts it cleanly over the solid `8.4 cm` red barrier (`x = 0.52 m`), and sets it onto the center gold handover pad (`x ~ 0.62 m`).
- **Arm B (right, base at `x = 1.24 m`, rotated `180°` facing `-X`):** reaches `x >= 0.56 m`. Waits for Arm A to clear the shared handover zone (`ee_a[0] <= 0.54 m`), picks the puck from the gold handover pad, and delivers it to the far green goal pad (`x ~ 0.81 m`, physically unreachable by Arm A).
- **Hardware realism:** Dual per-arm `SafetyShield` enforcement (torque bounds, slew rate, joint/velocity/workspace limits), `20 ms` command latency, inter-arm collision exclusion (`||ee_a - ee_b|| < 0.075 m`), and `HardwareReal` friction/actuator mismatch + encoder noise.

## 100% Offline Two-Stage Distillation (`online_env_queries = 0`)

1. **Stage 1 — Bidirectional Skill & Block World (`retroagi/domains/bimanual_franka/distill.py`):**
   - Because Arm A carries outward (`+X` in its base frame) while Arm B carries inward (`-X` in its `180°`-rotated local frame `world_to_arm_b_local`), a single 24-D 3D pick-lift-place skill (`artifacts/bimanual_franka/pick_skill.json`) is distilled 100% offline (`online_env_queries = 0`, `240` episodes / `20,861` transitions, `98.3%` offline log success, `actor_mse = 0.00137`, `0.0208 ms/step`) across both outward and inward trajectories and reused symmetrically by both arms.
   - Pure-NumPy `BlockBimanualWorld` runs at **`66,558 fps` (`1,331×` real-time)** with exact `snapshot()`/`restore()` and zero MuJoCo or PyTorch imports.
2. **Stage 2 — Cooperative `OutcomeNetwork` & Zero-PyTorch / C99 Deployment:**
   - Trained strictly inside `BlockBimanualWorld` (`sim=noisy`, `0` MuJoCo queries, `41.9 s` total) across 4 cooperative macros (`arm_a_handover`, `arm_b_deliver`, `retract_both`, `hold_safe`) with `196/200 (98.0%)` block-world practice exam pass rate.
   - Exported to zero-PyTorch `outcome_edge.npz` (`850.3 KB`, `1.43e-5` parity vs PyTorch, `0.28 ms/pass`) and C99 `retroagi_edge.h` (`2.81e-5` parity, **`87.1 µs` L2 Transformer**, **`8.20 µs` L3 bidirectional pick skill**).

## Zero-Shot, Zero-PyTorch Real 16-DOF MuJoCo Results

Evaluated in a clean subprocess (`"torch" not in sys.modules`) with zero online MuJoCo fine-tuning:

| Level | Online Queries | Handovers | Full Deliveries | Inter-Arm Collisions | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Handover`** (10 seeds) | `0` | **`10/10` (100%)** | **`9/10` (90%)** | **`0/10`** | `311.2` |
| **`HardwareReal`** (5 seeds, 20 ms latency + mismatch) | `0` | **`5/5` (100%)** | **`5/5` (100%)** | **`0/5`** | `350.8` |
| **Native C99 Closed-Loop `Handover`** (5 seeds, `COutcomePredictor` + dual `CSkillRunner`) | `0` | **`5/5` (100%)** | **`5/5` (100%)** | **`0/5`** | — |
| **Vision-Only RGB-D + Language (`--source vision_edge`, Option 3+4 gentle style)** | `0` | **`5/5` (100%)** | **`3/5` (60%)** | **`0/5`** | — |

## Vision-Only RGB-D (`--source vision_edge`), Language Missions & Live Console (`v1.7`)

- **Stereo 4-ch RGB-D `VisionEdge` (`artifacts/bimanual_franka/vision_edge.npz`, `269.7 KB`):** Trained on 4,000 `cam_overview` + `cam_top` RGB-D pairs (`0.169 px` / `0.220 px` MAE, `5.72e-6 px` C99 parity) paired with exact dual-arm analytical FK (`0.0000 m` error) and forearm-occlusion belief gating (`1.3 mm` tabletop puck lock, zero simulator object/pad/barrier reads).
- **Natural-language cooperative missions + live web console:** Wired into `InstructionCompiler` / `MissionExecutor` (*"First carefully lift the puck over the barrier with Arm A to the handover pad, then gently deliver it to the green pad with Arm B"*) and `scripts/dev/mission_console.py` (live dual overview/top viewport, Stage 2 risk oracle bars, Arm B fault injector, and dual-shield E-STOP).

## Commands

```bash
# Stage 1: 100%-offline bidirectional skill + BlockBimanualWorld (online_env_queries = 0)
PYTHONPATH=$PWD python -m retroagi.domains.bimanual_franka.distill

# Stage 2: Train cooperative OutcomeNetwork strictly inside BlockBimanualWorld
PYTHONPATH=$PWD python -m retroagi.framework.pipeline \
  --domain bimanual_franka --use sim=noisy --rounds 2 --name bimanual_2 \
  --levels 24 --scenes 24 --steps 900 --width 96 --layers 2 --heads 4

# Export zero-PyTorch edge bundle & verify parity
PYTHONPATH=$PWD python -m retroagi.framework.export_edge \
  --model artifacts/block_bimanual_franka/outcome_bimanual_2_2/outcome.pt \
  --output artifacts/bimanual_franka/outcome_edge.npz --verify-domain bimanual_franka
```
