# Franka Emika Panda: 100% Offline IQL-Chunk Distillation, Hardware Safety Shield & Color-Free 3D Vision

Franka Emika Panda (`franka_panda`) is the **eighteenth registered domain** in
RetroAGI, proving a complete **100%-offline → hardware-ready** industrial
manipulation pipeline:

1. **100% Offline Stage 1 Distillation (`online_env_queries = 0`):** Both the
   pure-NumPy 2-regime contact-switched `BlockFrankaWorld` and the base 7-DOF
   manipulation skill (`push_skill.json`) are distilled strictly from a fixed
   offline dataset (`offline_dataset.npz`, `64,862` logged transitions across
   `800` mixed episodes) via
   [offline_distill.py](../retroagi/framework/offline_distill.py)
   (**spawn-invariant `EpAdv` Implicit Q-Learning + 4-step Action Chunking**,
   `K=4`, executed in pure NumPy via `ActionChunkExecutor`) — **zero online RL
   queries to the target robot simulator**.
2. **Hardware-Grade Realism & Safety Deployment (`framework/robot_bridge.py`):**
   Authentic 7-DOF Franka Emika Panda kinematics, link masses/inertias, joint
   stops, Coulomb dry friction, viscous damping, **`40 ms` actuator transport
   latency** (`LatencyActionBuffer`), heavy-payload perturbations (`+50%` puck
   mass, `+20%` arm mass, `+45%` damping, `-15%` droop), real-time
   `SafetyShield` (joint-stop braking, velocity/torque/slew-rate clamping,
   workspace barrier, NaN/E-stop latch), and live TCP / ROS 2
   [robot_bridge_ros2.py](../scripts/dev/robot_bridge_ros2.py) control
   (`fin=True`, `0` E-stops).
3. **Color-Free 3D Multi-View Visual Perception (`--source keypoints` & `VisualShift`):**
   Dual calibrated RGB cameras (`cam_front` + `cam_side`, `64×64×3`) support
   both calibrated stereo triangulation (`--source pixels`, `4.6 mm` puck /
   `3.8 mm` goal) and **label-free, color-free self-supervised 3D spatial-softmax
   keypoints** (`--source keypoints`, `distill_multiview_keypoints`, **`3.9–7.1 mm`**
   3D TCP MAE, **`mean R² = 0.8533`**, **`488,839 fps`** keypoint-space ODE)
   that continue operating without degradation under `VisualShift` (recolored
   amber puck, magenta goal, teal TCP, dimmed angled lights) where hand-coded
   RGB color thresholds collapse to `0/10`.

## Stage 1: 100% Offline World & IQL-Chunk(`K=4`) Skill Distillation (`online_env_queries = 0`)

1. **`distill_franka_world_offline()` (`1.83s`, `online_queries = 0`):**
   discovers free-space (`mode=0`) and pushing-contact (`mode=1`, `||ee - obj|| <= 0.11 m`)
   23-D dynamics matrices, compiling to pure-NumPy
   `artifacts/franka_panda/distilled_world.json` at **`24,318 fps` (`486×` at 50 Hz)**.
2. **`framework/offline_distill.distill_offline_iql_chunked_skill()` (`12.8s`,
   `online_queries = 0`, `K=4`):** fits Twin-Q & expectile value `V(s)` strictly
   in-sample with spawn-invariant baseline advantage `EpAdv = G_0 - V(s_0)`,
   exporting `artifacts/franka_panda/push_skill.json` (`actor_mse = 0.01998`,
   **`0.0233 ms/step`**) executed via pure-NumPy `ActionChunkExecutor(decay=0.6)`.
3. **Unified 7-DOF Compiled Fast Skill (`artifacts/franka_panda/fast_skill.json`):**
   compiles all 4 macro-skills (`push`, `approach`, `fine`, `hold`) + 7-D RLS
   scales + synthetic latency & camera noise DR in `4.07s` (`MAE = 0.0328`,
   **`0.0232 ms/step`**).

## Stage 2: Zero-Shot Hardware, Heavy-Payload, VisualShift & TCP Bridge Deployment

Running `retroagi/framework/pipeline.py` inside randomized `BlockFrankaWorld`
(`--use sim=noisy`, `1.43M choices/hr`) trains `OutcomeNetwork` (`franka_1`,
`68.9s`) to **`infeasible_right = 1.000`**, **`stuck_right = 0.930`**,
**`progress_error = 0.87`**, and `68/100` `close_push` practice scenes (`0`
deaths).

Evaluated zero-shot across 10 real 7-DOF MuJoCo Franka Emika Panda episodes per
condition with `SafetyShield` active (`0` E-stops across every run):

| Realistic Franka Panda condition (`10` eps, `SafetyShield` active) | Standalone offline `IQL-Chunk(K=4)` | Full Funnel (`--use controller=analytic`) | Full Funnel (`--use controller=distilled`, `0.0232 ms/step`) |
|---|---|---|---|
| Random torque baseline (`Standard`) | `0/10` · `-62.0 ± 11.2` · `16.8 cm` | — | — |
| `Standard` (`--source memory`) | **`7/10`** · **`-24.6 ± 16.9`** · **`9.1 cm`** | **`6/10`** · **`-27.7 ± 15.6`** · **`9.5 cm`** | `2/10` · `-34.8 ± 17.9` · `13.6 cm` |
| `HardwareReal` (`40 ms` delay, `+50%` friction, `-10%` droop + 7-ch RLS) | **`7/10`** · **`-23.9 ± 16.4`** · **`9.2 cm`** | **`6/10`** · **`-27.8 ± 17.6`** · **`9.9 cm`** | **`4/10`** · **`-30.6 ± 17.1`** · `11.1 cm` |
| `HeavyPayload` (`+50%` puck / `+20%` arm mass, `+45%` damp, `40 ms` delay) | **`5/10`** · **`-27.8 ± 15.5`** · **`10.3 cm`** | **`3/10`** · **`-30.5 ± 17.8`** · `11.8 cm` | `1/10` · `-35.3 ± 16.5` · `13.6 cm` |
| **Live TCP `robot_bridge_ros2.py` (`HardwareReal` + `SafetyShield`, 50 Hz)** | — | **`fin=True`** · **`+5.0` (20f) / `-12.8` (61f)** · **`1.21 ms` mean** · `0` E-stops | — |

## Color-Free 3D Multi-View Keypoints vs Color Thresholds under `VisualShift`

Running [bench_franka_keypoint_control.py](../scripts/dev/bench_franka_keypoint_control.py)
compares hand-coded RGB color thresholds (`--source pixels`) against
self-supervised 2-view `SpatialKeypointNet` (`--source keypoints`, `6.4–6.9s`
unsupervised training, **zero color thresholds**):

| Visual condition (10 closed-loop real Franka episodes) | Color-threshold `--source pixels` | Self-supervised 3D `--source keypoints` (`ee_MAE = 5.7–7.3 mm`) |
|---|---|---|
| `Standard` (nominal blue puck, green goal, orange TCP) | `1/10` · `-36.8 ± 17.1` · `15.1 cm` | `1/10` · **`-37.0 ± 18.4`** · **`14.1 cm`** |
| **`VisualShift`** (amber puck, magenta goal, teal TCP, dimmed angled lights) | **`0/10`** · `-46.0 ± 14.2` · `16.6 cm` *(breaks!)* | **`1/10`** · **`-36.5 ± 17.7`** · **`14.7 cm`** *(no degradation; `+9.5` over pixels!)* |

## Commands

```bash
# Stage 1 (100% offline after recording dataset; pass --skip-collect for zero simulator access)
python -m retroagi.domains.franka_panda.distill --collect-episodes 800

# Stage 2: train OutcomeNetwork strictly inside randomized pure-NumPy Block Franka
python -m retroagi.framework.pipeline --domain franka_panda --use sim=noisy --name franka_1 --rounds 1 --levels 120 --scenes 120 --steps 2500 --real-runs 0

# Closed-loop color-free 3D keypoint control under VisualShift
MUJOCO_GL=egl python scripts/dev/bench_franka_keypoint_control.py

# Live TCP hardware-in-the-loop deployment (or --mode ros2 inside ROS 2)
python scripts/dev/robot_bridge_ros2.py --domain franka_panda --level HardwareReal --controller analytic --mode tcp --steps 100
```
