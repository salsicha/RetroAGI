# Franka Emika Panda: 100% Offline Distillation, Hardware Safety Shield & 3D Multi-View Vision

Franka Emika Panda (`franka_panda`) is the **eighteenth registered domain** in
RetroAGI, closing all three remaining gaps between simulated benchmarks and a
realistic, hardware-ready robotics pipeline:

1. **100% Offline Stage 1 Distillation (`online_env_queries = 0`):** Both the
   pure-NumPy 2-regime contact-switched `BlockFrankaWorld` and the base 7-DOF
   manipulation skill (`push_skill.json`) are distilled strictly from a fixed
   offline dataset (`offline_dataset.npz`, `26,357` logged transitions) via
   [offline_distill.py](../retroagi/framework/offline_distill.py) (return- &
   advantage-weighted **AWAC-MOPO**) — **zero online RL queries to the target
   robot simulator**.
2. **Hardware-Grade Realism & Safety Deployment (`framework/robot_bridge.py`):**
   Authentic 7-DOF Franka Emika Panda kinematics, link masses/inertias, joint
   stops, Coulomb dry friction, viscous damping, **`40 ms` actuator transport
   latency** (`LatencyActionBuffer`), heavy-payload perturbations (`+50%` puck
   mass, `+20%` arm mass, `+45%` damping, `-15%` droop), real-time
   `SafetyShield` (joint-stop braking, velocity/torque/slew-rate clamping,
   workspace barrier, NaN/E-stop latch), and live TCP `RobotBridgeServer` /
   `RobotBridgeClient` control (`0.50 ms` mean loop latency, `0` deadline misses
   at 50 Hz).
3. **3D Multi-View Visual Perception (`--source pixels` & `visual_keypoints.py`):**
   Dual calibrated RGB cameras (`cam_front` + `cam_side`, `64×64×3`) support
   both zero-ground-truth 3D stereo triangulation (`4.6 mm` puck / `3.8 mm` goal
   precision) for closed-loop control (`--source pixels`) and label-free
   self-supervised 3D spatial-softmax keypoint discovery
   (`distill_multiview_keypoints`, **`mean R² = 0.8533`**, **`3.9–7.1 mm`** 3D
   TCP MAE, **`488,839 fps`** keypoint-space ODE).

## Stage 1: 100% Offline World & AWAC-MOPO Skill Distillation (`online_env_queries = 0`)

`retroagi/domains/franka_panda/distill.py` records (or loads) a fixed offline
transition log (`offline_dataset.npz`), closes MuJoCo completely, and runs
strictly offline:

1. **`distill_franka_world_offline()` (`0.78–1.45s`, `online_queries = 0`):**
   discovers separate free-space (`mode=0`) and pushing-contact (`mode=1`,
   `||ee - obj|| <= 0.11 m`) 23-D dynamics matrices, compiling to pure-NumPy
   `artifacts/franka_panda/distilled_world.json` (zero `mujoco` or PyTorch
   imports) at **`24,550 fps` (`491×` real-time at 50 Hz)**.
2. **`framework/offline_distill.distill_offline_mopo_skill()` (`20–52s`,
   `online_queries = 0`):** trains a 7-model probabilistic Gaussian ensemble
   (top-5 elites, `val_mse = 0.16432`) and conservative return-weighted
   AWAC-MOPO (`bc_coef=20.0, penalty=0.35, real_ratio=0.50`), exporting the
   7-DOF deterministic actor bit-for-bit to pure-NumPy
   `artifacts/franka_panda/push_skill.json` (**`0.0157 ms/step`**).
3. **Unified 7-DOF Compiled Fast Skill (`artifacts/franka_panda/fast_skill.json`):**
   compiles all 4 macro-skills (`push`, `approach`, `fine`, `hold`) + 7-D RLS
   scales + synthetic `0–40 ms` latency & `8 mm` camera noise DR in `1.15s`
   (`MAE = 0.0278`, **`0.0145 ms/step`**).

## Stage 2: Zero-Shot Hardware, Heavy-Payload, Dual-Camera & TCP Bridge Deployment

Running `retroagi/framework/pipeline.py` inside randomized `BlockFrankaWorld`
(`--use sim=noisy`, `1.54M choices/hr`) trains `OutcomeNetwork` (`franka_1`,
`63.7s`) to **`infeasible_right = 1.000`**, **`stuck_right = 0.923`**,
**`progress_error = 1.01`**, and `55/100` `close_push` practice scenes (`0`
deaths).

Evaluated zero-shot across 10 real 7-DOF MuJoCo Franka Emika Panda episodes per
condition with `SafetyShield` active (`0` E-stops across all 80 runs):

| Realistic Franka Panda condition (`10` eps, `SafetyShield` active) | Analytic (`--use controller=analytic`) | Unified 7-DOF fast skill (`--use controller=distilled`, `0.0145 ms/step`) |
|---|---|---|
| Random torque baseline (`Standard`) | `0/10` · `-62.0 ± 11.2` · `16.8 cm` | — |
| Standalone offline AWAC-MOPO (`Standard` / `HardwareReal` / `HeavyPayload`) | `-35.7` (`13.6 cm`) / **`-30.2`** (`10.8 cm`, `3/10`) / `-45.7` | — |
| `Standard` (`--source memory`) | `1/10` · `-38.9 ± 15.5` · `14.6 cm` | **`3/10`** · **`-35.2 ± 15.3`** · **`11.7 cm`** |
| `HardwareReal` (`40 ms` latency, `+50%` friction, `-10%` droop + 7-ch RLS) | `2/10` · `-38.1 ± 14.0` · `13.6 cm` | `1/10` · **`-37.6 ± 15.3`** · `13.9 cm` |
| `HeavyPayload` (`+50%` puck / `+20%` arm mass, `+45%` damp, `40 ms` delay) | `1/10` · `-36.8 ± 6.3` · `15.0 cm` | **`-31.8 ± 11.5`** (**+30%** over standalone `-45.7`) |
| **`Standard` (`--source pixels`, dual-camera 3D RGB triangulation)** | `1/10` · `-41.3 ± 24.1` · `14.7 cm` | **`-36.2 ± 16.2`** · **`12.3 cm`** (matches memory!) |
| **Live TCP `RobotBridgeServer` (`HardwareReal` + `SafetyShield`, 50 Hz)** | — | **`0.50 ms` mean** · **`2.01 ms` p99** · **`0` deadline misses** · `0` E-stops |

## Label-Free 3D Multi-View Self-Supervised Visual Keypoints

Running `scripts/dev/bench_franka_multiview_keypoints.py` on unlabeled dual
`64×64` RGB camera streams (`cam_front` + `cam_side`, `1,713` frames, `14.1s`
training, **zero state labels, zero color thresholds**):

| Held-out 3D Cartesian coordinate | Linear probe `R²` | Held-out `MAE (mm)` |
|---|---:|---:|
| `ee_x` (TCP X) | **`+0.9221`** | **`7.1 mm`** |
| `ee_y` (TCP Y) | **`+0.9961`** | **`3.9 mm`** |
| `ee_z` (TCP Z) | **`+0.9356`** | **`4.1 mm`** |
| `obj_x` (Puck X) | `+0.7721` | `15.8 mm` |
| `obj_y` (Puck Y) | `+0.6405` | `32.5 mm` |
| **Mean across all 5 3D coords** | **`+0.8533`** | **`12.7 mm`** |

Compiled pure-NumPy keypoint-space `HybridODEModel`: **`488,839 fps`** (`0.00118`
1-step keypoint MAE, `0.34s` distillation).

## Commands

```bash
# Stage 1 (100% offline after recording dataset; pass --skip-collect to train with zero simulator access)
python -m retroagi.domains.franka_panda.distill --collect-episodes 320 --rounds 12 --penalty 0.35 --bc-coef 20.0

# Stage 2: train OutcomeNetwork strictly inside randomized pure-NumPy Block Franka
python -m retroagi.framework.pipeline --domain franka_panda --use sim=noisy --name franka_1 --rounds 1 --levels 120 --scenes 120 --steps 2500 --real-runs 0

# Label-free 3D multi-view self-supervised visual keypoints benchmark
MUJOCO_GL=egl python scripts/dev/bench_franka_multiview_keypoints.py --episodes 36 --steps-per-ep 50 --keypoints 10 --train-steps 550
```
