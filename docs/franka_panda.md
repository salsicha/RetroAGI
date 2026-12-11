# Franka Emika Panda: 100% Offline 8-DOF Manipulation, 2-Finger Gripper, Tabletop Obstacle Avoidance & Zero-PyTorch Edge Runtime

Franka Emika Panda (`franka_panda`) is the **eighteenth registered domain** in
RetroAGI, proving a complete **100%-offline → zero-PyTorch edge hardware**
industrial manipulation pipeline:

1. **100% Offline Omnidirectional Stage 1 Distillation (`online_env_queries = 0`):**
   Both the pure-NumPy 2-regime contact-switched `BlockFrankaWorld` and the base
   7-DOF omnidirectional manipulation skill (`push_skill.json`) are distilled
   strictly from a fixed offline dataset (`offline_dataset.npz`, `36,613` logged
   transitions across `500` mixed forward + omnidirectional episodes) via
   [offline_distill.py](../retroagi/framework/offline_distill.py)
   (**spawn-invariant `EpAdv` Implicit Q-Learning + 4-step Action Chunking**,
   `K=4`, executed in pure NumPy via `ActionChunkExecutor`) — **zero online RL
   queries to the target robot simulator**.
2. **Actuated 2-Finger Parallel Gripper, 3D Pick-and-Lift-Over-Barrier (`PickPlace`) & Multi-Object Grounding (`MultiObject`):**
   Mounts an actuated 2-finger parallel gripper (`finger_left_j` + `finger_right_j`
   high-friction slide pads with compliant 2-finger pinch physics, `ACT_DIM = 8`:
   7 arm torques + 1 parallel gripper command opening `54 mm → 28 mm`), a solid
   colliding `8.4 cm` red tabletop barrier wall (`ObstacleAvoid`, `PickPlace`),
   and dual tabletop objects + target pads (`puck` blue cylinder → `green` pad;
   `block` amber cube → `purple` pad, bound semantically via `select_target()`
   on `MultiObject`). Stage 2 `OutcomeNetwork` receives 4 token groups (`arm`,
   `task`, `obstacle`, 16-D `instruction`) and selects among 8 macros (`push`,
   `route_left`, `route_right`, `lift_over`, `grasp_carry`, `approach`, `fine`,
   `hold`), executing a 100%-offline pure-NumPy 3D grasp-and-lift skill
   (`pick_skill.json`, `online_env_queries = 0`, `0.0189 ms/step`) for
   `lift_over` and Option 4 continuous motor-style modulation (`speed_gain`,
   `softness`, `clearance`).
3. **Zero-PyTorch Edge Runtime & Hardware Safety Deployment (`edge_runtime.py`, `robot_bridge.py`):**
   Authentic 7-DOF Franka Emika Panda kinematics, `40 ms` actuator transport
   latency (`LatencyActionBuffer`), heavy-payload perturbations (`+50%` puck
   mass, `+20%` arm mass, `+45%` damping, `-15%` droop), real-time
   `SafetyShield` (joint-stop braking, velocity/torque/slew-rate clamping,
   workspace barrier, NaN/E-stop latch), and live zero-PyTorch TCP / ROS 2
   [robot_bridge_ros2.py](../scripts/dev/robot_bridge_ros2.py) deployment
   (**`0.73 ms` mean / `1.62 ms` max**, **`0` deadline misses**, **`"torch" not in sys.modules`**).
4. **Color-Free 3D Multi-View Visual Perception (`--source keypoints` & `VisualShift`):**
   Dual calibrated RGB cameras (`cam_front` + `cam_side`, `64×64×3`) support
   both calibrated stereo triangulation (`--source pixels`, `4.6 mm` puck /
   `3.8 mm` goal) and **label-free, color-free self-supervised 3D spatial-softmax
   keypoints** (`--source keypoints`, `distill_multiview_keypoints`, **`3.9–7.1 mm`**
   3D TCP MAE, **`mean R² = 0.8533`**, **`488,839 fps`** keypoint-space ODE)
   that continue operating without degradation under `VisualShift` where
   hand-coded RGB color thresholds collapse to `0/10`.

## Stage 1: 100% Offline World & IQL-Chunk(`K=4`) Skill Distillation (`online_env_queries = 0`)

1. **`distill_franka_world_offline()` (`1.10s`, `online_queries = 0`):**
   discovers free-space (`mode=0`) and pushing-contact (`mode=1`, `||ee - obj|| <= 0.11 m`)
   23-D dynamics matrices, plus procedural `obstacle` barrier scenes and 2-finger
   gripper kinematics, compiling to pure-NumPy
   `artifacts/franka_panda/distilled_world.json` at **`27,156 fps` (`543×` at 50 Hz)**.
2. **`framework/offline_distill.distill_offline_iql_chunked_skill()` (`11.4s`,
   `online_queries = 0`, `K=4`):** fits Twin-Q & expectile value `V(s)` strictly
   in-sample with spawn-invariant baseline advantage `EpAdv = G_0 - V(s_0)`,
   exporting omnidirectional `artifacts/franka_panda/push_skill.json`
   (`actor_mse = 0.02253`, **`0.0175 ms/step`**) executed via pure-NumPy
   `ActionChunkExecutor(decay=0.6)`.
3. **Unified 8-DOF Compiled Fast Skill (`artifacts/franka_panda/fast_skill.json`):**
   compiles all 7 manipulation macros + 7-D RLS scales + obstacle/gripper
   features + synthetic latency & camera noise DR in `3.45s` (`MAE = 0.0306`,
   **`0.0221 ms/step`**).

## Stage 2: Zero-Shot Hardware, Heavy-Payload, Tabletop Obstacle Avoidance & Zero-PyTorch Edge

Running `retroagi/framework/pipeline.py` inside randomized `BlockFrankaWorld`
(`--use sim=noisy`, including `close_push` and `obstacle` scenes, `1.31M
choices/hr`) trains `OutcomeNetwork` (`franka_1`, `73.0s`) to
**`infeasible_right = 1.000`**, **`stuck_right = 0.914`**, and `10/16`
`close_push` scenes (`0` deaths). Exporting via `export_edge.py` yields a
`1,479.8 KB` zero-PyTorch pure-NumPy bundle (`max_abs_diff = 2.31e-5`,
**`0.344 ms/pass`**).

Evaluated zero-shot across 10 real 8-DOF MuJoCo Franka Emika Panda episodes per
condition with `SafetyShield` active (`0` E-stops across every run):

| Realistic 8-DOF Franka Panda condition (`10` eps, `SafetyShield` active) | Blind offline `IQL-Chunk(K=4)` | Full Funnel (`analytic`, zero-PyTorch edge) | Full Funnel (`distilled`, zero-PyTorch edge) |
|---|---|---|---|
| `Standard` (`--source memory`) | `5/10` · `-24.2` · `7.7 cm` | **`7/10` (`70%`)** · **`-18.8`** · **`7.2 cm`** | `3/10` · `-36.3` · `13.1 cm` |
| **`HardwareReal`** (`40 ms` delay, `+50%` friction, `-10%` droop + 7-ch RLS) | `9/10` · `-13.7` · `6.3 cm` | **`10/10` (`100%`)** · **`-13.2`** · **`6.3 cm`** | `6/10` · `-27.5` · `8.9 cm` |
| **`HeavyPayload`** (`+50%` puck / `+20%` arm mass, `+45%` damp, `40 ms` delay) | `9/10` · `-13.9` · `6.4 cm` | **`9/10` (`90%`)** · **`-14.5`** · **`6.7 cm`** | `4/10` · `-30.7` · `10.0 cm` |
| **`ObstacleAvoid`** (`20 ms` delay + `9.6 cm` solid tabletop barrier wall) | **`1/10`** · `-97.3` · `15.9 cm` | **`4/10` (`4×` higher!)** · **`-96.9`** · **`14.2 cm`** | `0/10` · `-97.7` · `18.5 cm` |
| **`PickPlace` v3** (`8.4 cm` solid red barrier, 2-finger 3D grasp-and-lift, `online_q=0`) | `1/10` (push) / `9/10` (standalone `pick_skill`) | **`10/10` (`100%`)** · **`19.0 cm` peak height** · **`3.9 cm`** | **`10/10` (`100%`)** · **`19.0 cm` peak** · **`3.9 cm`** *(0-PyTorch Edge Mission)* |
| **`PickPlace` v3 — Vision-Only (`--source pixels`, dual RGB + FK)** | — | — | **`10/10` (`100%`)** · **`18.9 cm` peak** · **`5.1 cm`** *(0 ground-truth obj/pad/barrier reads, 0-PyTorch!)* |
| **`MultiObject` v3** (2-step language mission: blue puck → green pad, amber block → purple pad, 5 eps) | — | **`5/5` BOTH (`100%`)** · `156–186` steps | **`5/5` BOTH (`100%`)** · `puck 5/5`, `block 5/5` *(0-PyTorch Edge Mission)* |
| **`MultiObject` v3 — Vision-Only (`--source pixels`, dual RGB + FK)** | — | — | **`5/5` BOTH (`100%`)** · `puck 5/5`, `block 5/5`, `fin=True` (`133–227f`, automatic visual re-grasp!) |
| **`PickPlace` v3 — 4-ch RGB-D VisionEdge v2 (`--source vision_edge`, `271 KB`, `1.46 ms` C99)** | — | — | **`9/10`** Nominal (`19.2 cm` / `4.9 cm`) · **`8/10` (`4×`) `VisualShift`** vs `2/10` RGB · **`10/10` (`100%`, `10×`!) `VisualShift + Clutter`** vs `1/10` RGB *(0-PyTorch!)* |
| **`MultiObject` v3 — 4-ch RGB-D VisionEdge v2 (`--source vision_edge`, `VisualShift + Clutter`)** | — | — | **`3/5` BOTH (`4/5` puck, `3/5` block)** vs **`0/5`** (`0/5`, `0/5`) RGB color masks! (`3.81e-6 px` C99 parity!) |
| **1000 Hz C99 Header-Only Runtime (`retroagi_edge.h`, zero Python/GC)** | — | — | **`10/10` (`100%`, `3.94 cm`)** · **`4.50 µs` L3** (`0/10k` misses at 1 kHz) · **`125 µs` L2** |
| **Live TCP `robot_bridge_ros2.py --edge` (`HardwareReal`, 50 Hz, 0-PyTorch)** | — | **`fin=True` (22f)** · **`+4.55`** · **`0.73 ms` mean / `1.62 ms` max** · **`0` deadline misses** | **`fin=True`** · `+2.47` · **`0.72 ms` mean / `1.61 ms` max** · **`0` misses** |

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
python -m retroagi.domains.franka_panda.distill --collect-episodes 500

# Stage 2: train obstacle-aware OutcomeNetwork strictly inside randomized pure-NumPy Block Franka
python -m retroagi.framework.pipeline --domain franka_panda --use sim=noisy --rounds 2 --name franka_1 --levels 24 --scenes 24 --steps 1200 --width 128 --layers 2 --heads 4

# Export zero-PyTorch pure-NumPy edge bundle
python -m retroagi.framework.export_edge --model artifacts/block_franka_panda/outcome_franka_1_2/outcome.pt --output artifacts/franka_panda/outcome_edge.npz --verify-domain franka_panda

# Live zero-PyTorch hard real-time TCP deployment (0 deadline misses, zero torch imported)
python scripts/dev/robot_bridge_ros2.py --domain franka_panda --level HardwareReal --controller analytic --edge artifacts/franka_panda/outcome_edge.npz --mode tcp --steps 100
```
