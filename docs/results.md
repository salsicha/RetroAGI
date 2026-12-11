# Cross-Domain Empirical Synthesis & Ablations

RetroAGI validates a single **two-stage distillation and three-layer error
rejection funnel** across **19 registered domains** plus **7 unseen zero-code
auto-onboarded environments** (26 total — 2 continuous MuJoCo: `InvertedDoublePendulum-v5`,
`Swimmer-v5`; 3 raw-RGB Atari: `ALE/DemonAttack-v5`, `ALE/Phoenix-v5`,
`ALE/Galaxian-v5`; 2 camera-only physics: `CartPole-v1 --camera`, `Pendulum-v1 --camera`
— trained end-to-end with zero files under `retroagi/domains/`, see [paper.md](paper.md))
— all sharing one domain-agnostic core (`retroagi/framework/`, zero domain
imports, enforced by [test_architecture.py](../scripts/tests/test_architecture.py)).

## Visual Distillation Showcase (Zero RAM, Zero Vision CNN)

Top row: real Atari 2600 RGB screens (`Breakout`, `Freeway`, `Space Invaders`,
`Ms. Pac-Man`, `Asterix`, `Riverraid`). Bottom row: live platonic block state
extracted strictly from raw RGB pixels via
[world_distill.py](../retroagi/framework/world_distill.py) (`discover_pixel_world`,
`discover_pixel_interactions`, and `discover_scrolling_world`) — **zero RAM
reads and zero trained vision CNNs**:

![Raw RGB environments vs unsupervised discovered platonic block worlds](assets/platonic_showcase.png)

Camera-only pixel-to-platonic continuous kinematics (top: rendered RGB camera
frames for `Pendulum-v1`, overhead MuJoCo `Reacher-v5`, and `CartPole-v1`;
bottom: discovered platonic link/joint kinematics extracted strictly from raw
camera pixels — **zero CNNs, zero simulator `obs` reads**):

![Raw RGB camera frames vs discovered platonic continuous kinematics](assets/camera_physics_showcase.png)

## Key Empirical Findings

### 1. Stage 1 Block-World Compilation Speedup (`200×` to `63,000×` real-time)

| Domain family | Stage 1 distiller (`framework/world_distill.py`) | Typical Stage 1 time | Compiled 1-core speed | Real-time factor |
|---|---|---:|---:|---:|
| Low-D nonlinear ODEs (`MountainCar`, `Pendulum`) | Sparse SINDy (`distill_sparse_ode`) | `0.06–1.1s` | `550k–1.27M fps` | **`12,000×–63,000×`** |
| Multi-DOF planar & 3D MuJoCo (`Reacher` → 17-DOF `Humanoid`) | 2-regime `distill_hybrid_ode` + SAC-MBPO `skill_distill` | `0.2–3.8s` (ODE) | `38k–235k fps` | **`320×–4,700×`** |
| Static-camera Atari (`Pong`, `Breakout`, `Freeway`, `Space Invaders`, `Ms. Pac-Man`) | Unified `discover_pixel_world()` | `0.4–1.0s` | `48k–613k fps` | **`3,200×–20,400×`** |
| Zero-code-physics Atari (`Asterix`, scrolling `Riverraid`) | `discover_pixel_interactions()` / `discover_scrolling_world()` | `1.4–5.9s` | `60k–315k fps` | **`3,975×–21,000×`** |
| Scrolling platformer (`Super Mario Bros`) | `self_motion` + `observed_dynamics` + local motif extraction | `~15s` | `131,935 fps` | **`2,199×`** |

### 2. Probabilistic Gaussian Ensemble + SAC MBPO vs Deterministic TD3 (`skill_distill.py`)

Upgrading [skill_distill.py](../retroagi/framework/skill_distill.py) from
deterministic TD3 to a **7-model probabilistic Gaussian dynamics ensemble
(top-5 elites by validation NLL) + entropy-regularized SAC** while keeping
bit-for-bit pure-NumPy export (`< 0.03 ms/step`, zero PyTorch at runtime):

| Domain | Old TD3-MBPO | **Upgraded SAC-MBPO (pure NumPy)** | Relative gain |
|---|---:|---:|---:|
| `Hopper-v5` standalone `leap_skill.json` | `233.6` | **`415.6`** (max `417.7`, `0.0057 ms/step`) | **`+78%`** |
| `HalfCheetah-v5` standalone `sprint_skill.json` | `+410.5` | **`+636.4`** (max `+697.4`, `0.0058 ms/step`) | **`+55%`** |
| `HalfCheetah-v5` Stage 2 zero-shot (Standard / Noisy / Perturbed) | `+112.6 / +106.6 / +77.5` | **`+475.0 / +495.8 / +398.0`** | **`4×–5×`** |
| `Walker2d-v5` (6-DOF unstable biped, 10 eps) | — | **`371.5`** (max `407.0`; `5/10` full 300f distilled) | New |
| `Ant-v5` (3D 8-DOF quadruped, 500f, 10 eps) | — | **`+349.8` (`8/10`) Std / `+377.1` (`9/10`) Noisy / `+367.7` (`9/10`) Pert** (`best_eval=486.8`, **`+95%`**) | `4×–6×` |
| `Humanoid-v5` (3D 17-DOF biped, `H=3`, 10 eps) | — | **`519.0 ± 51.3`** (max `604.5`) analytic / **`414.0`** (max **`622.2`**) distilled (`best_eval=503.1`, **`+68%`**) | `+68%` |
| `Pusher-v5` (3D 7-DOF tabletop manipulation, 10 eps) | — | **`-33.8 ± 4.2`** Std / **`-38.6`** Noisy / **`-37.0`** Pert (+17% over standalone `-40.5`) | New |

### 3. Pure-NumPy Compiled Fast Skills vs Analytic / Search Controllers

Every domain compiles its low-level controller into a tiny pure-NumPy MLP
([fast_skill.py](../retroagi/framework/fast_skill.py), `0.005–0.030 ms/step`,
**zero PyTorch imports at runtime**):

- **Matches or beats analytic controllers zero-shot** on `HalfCheetah`
  (`+494.3` vs `+444.8`), `Ant` (`+56.8` vs `+42.7`; `+145.4` vs `+47.1`
  Perturbed), `Humanoid` (`365.3` vs `356.3`), `Ms. Pac-Man` (`603.3` vs
  `426.7`), `Asterix` (`566.7` vs `366.7`), `Riverraid` (`966.7` vs `633.3`),
  `Freeway`, and `Pong` (`21–0`).
- On **Super Mario Bros**, combining a 46-D local tile/pit/enemy feature strip,
  on-policy DAgger (`94,464` samples, `98.63%` feasibility accuracy), and O(1)
  airborne pit-clearance / descending enemy-avoidance guards finishes real NES
  **World 1-1 `4/4` (100%)** (`3,161 px`, **`score 1,500`**, `3,670f`) with
  **zero rollout search** in the low-level controller (and real-screen
  `--source vision` with `planner` finishes both `Level1-1` `3,161 px` and
  held-out `Level4-1` `3,593 px` while reaching `4,963 px` on `Level8-1`).
  *(Negative ablation: adding naive isotropic `±0.035` Gaussian jitter + 12%
  enemy dropout `vision_dr=True` to the 46-D jump regressor degrades takeoff
  timing to `2.14f` MAE and regresses both `memory` `3,161 → 2,468 px` and
  `vision` `1,051 → 572 px` mean across 5 levels, confirming that pixel
  robustness in platformers requires structured perception tracking rather than
  blind feature noise.)*

### 4. Passive Online System Identification (`framework/online_id.py`)

Under unmodeled real-world physical perturbations (`+20–50%` body mass,
`+30–40%` joint damping, `+25–30%` gravity, zero policy weight updates),
passive `RecursiveLeastSquares` and `MultiChannelRLS` (1 to 17 simultaneous
torque channels) maintain zero-shot transfer across `MountainCar` (`50/50`),
`Pendulum` (`50/50`), `Reacher` (`50/50`, `4.8 mm`), `Hopper` (`316.0`),
`HalfCheetah` (`+398.0`), `Walker2d` (`344.8`), `Ant` (`+145.4`, `7/10`
finished), and 17-DOF `Humanoid` (`363.7`).

### 5. Zero-Code End-to-End Auto-Onboarding (`AutoContinuousDomain` + `AutoPixelDomain`, `onboard.py --train`)

Running `python -m retroagi.framework.onboard --env <ID> --train` with **zero
files under `retroagi/domains/`** automatically compiles either an in-memory
`AutoContinuousDomain` (MuJoCo/Gym) or `AutoPixelDomain` (raw-RGB Atari via
`CompiledCombatWorld` / `CompiledInteractionWorld` / `CompiledScrollingWorld`),
compiles a pure-NumPy fast skill, trains a Stage 2 `OutcomeNetwork`, and deploys
zero-shot to completely unseen environments:

| Unseen environment (zero files in `retroagi/domains/`) | Modality | Stage 1 speed | Stage 2 time | Zero-shot real result (5 eps) |
|---|---|---:|---:|---|
| `InvertedDoublePendulum-v5` | Continuous vector | `1,183,333 fps` | `7.1s` | mean **`129.1 ± 31.4`** · max **`185.3`** |
| `Swimmer-v5` | Continuous vector | `1,128,448 fps` | `7.8s` | **`5/5` fin** · mean **`29.4 ± 1.3`** · max **`30.6`** |
| `ALE/DemonAttack-v5` | **Raw RGB pixels** (zero RAM/CNN) | `552,779 fps` | `19.3s` | **`5/5` fin (600f)** · mean **`102.0 ± 36.6`** · max **`150.0`** |
| `ALE/Phoenix-v5` | **Raw RGB pixels** (zero RAM/CNN) | `412,786 fps` | `27.3s` | **`5/5` fin (600f)** · mean **`606.0 ± 334.6`** · max **`1,270.0`** |
| `ALE/Galaxian-v5` | **Raw RGB pixels** (zero RAM/CNN) | `532,984 fps` | `17.2s` | **`4/5` fin (586f)** · mean **`792.0 ± 166.1`** · max **`1,080.0`** |
| `CartPole-v1` (`--camera --train`) | **Camera RGB → ODE** (zero `obs`/CNN) | `370,013 fps` | `7.7s` | **`5/5` fin (500f)** · **`500.0 ± 0.0`** (LQR synthesized from camera ODE) |
| `Pendulum-v1` (`--camera --train`) | **Camera RGB → ODE** (zero `obs`/CNN) | `154,865 fps` | `7.1s` | **`5/5` fin (76.6f)** · **`-215.0 ± 93.7`** (`dy0 = +0.153*u0 + 0.754*sin(x0)`) |

*(Validated on the scrolling path too: zero-code `AutoPixelDomain` on
`ALE/Riverraid-v5` scores **`1,330.0 ± 480.8`**, max **`1,670.0`**, `88,754 fps`
using zero files from `domains/riverraid/`.)*

### 6. Camera-Only Pixel-to-Platonic Continuous Control (`--source pixels` on `Pendulum-v1` & MuJoCo `Reacher-v5`)

Bridging raw-RGB perception and continuous-torque physics with **zero CNNs** and
**zero ground-truth `obs` reads** via `discover_visual_kinematics()` /
`extract_visual_kinematics()` ([world_distill.py](../retroagi/framework/world_distill.py)):

- **Camera-only Stage 1 ODE discovery (`Pendulum-v1`):** strictly from
  `(500, 500, 3)` rendered RGB camera frames, `distill_pendulum_world_from_pixels()`
  recovers **`dy0 = +0.15126*u0 + 0.755352*sin(1*x0)`** (exact truth:
  `+0.15*u0 + 0.75*sin(theta)` — `0.7%` error, zero state labels).
- **Camera-only zero-shot real deployment (`--source pixels`, zero `obs` reads):**

| Environment & condition (camera RGB only) | Analytic controller | Compiled pure-NumPy fast skill (`--use controller=distilled`) |
|---|---|---|
| `Pendulum-v1` Standard (15 eps) | **`15/15` (`100%`)** · score `-88.3` · `52.3f` | **`15/15` (`100%`)** · score `-155.4` · `69.3f` |
| `Pendulum-v1` Perturbed (`+30%` g, `+18%` m + RLS, 10 eps) | **`10/10` (`100%`)** · score `-199.5` · `71.4f` | — |
| MuJoCo `Reacher-v5` Standard overhead camera (15 eps) | **`13/15`** · **`min_dist = 4.0 mm`** | **`14/15` (`93.3%`)** · **`min_dist = 4.9 mm`** |
| MuJoCo `Reacher-v5` Perturbed (`+50%` m, `+40%` damp + RLS, 10 eps) | **`10/10` (`100%`)** · **`min_dist = 4.4 mm`** | — |

### 7. Closed-Loop Lifelong Refinement (`framework/lifelong.py`)

When an environment undergoes a severe unmodeled regime shift,
`SurpriseMonitor` triggers incremental Stage 1 re-distillation
(`refine_sparse_ode` / `refine_hybrid_ode`) and fast skill re-compilation
([bench_lifelong.py](../scripts/dev/bench_lifelong.py)):

| Real-world regime shift | Before (frozen offline agent) | Surprise trigger | Incremental Stage 1 refine | After (re-deployed) |
|---|---|---|---|---|
| `Pendulum-v1` **actuator polarity reversal (`u -> -0.85*u`) + `1.4×` gravity** | **`0/10`** fin · score `-1,524.1` | Step `40` (`err 0.782` vs `0.005`) | `0.012s`: **`dy0 = -0.1275*u0 + 1.05*sin(1*x0)`** (**`8.18M×`** error cut) | **`10/10` (`100%`)** analytic & distilled (`-139.5`) in **`0.70s`** total |
| MuJoCo `HalfCheetah-v5` **mechanical damage (`+80%` m, `+120%` damp, `-40%` rear leg)** | 17-D held-out MAE `0.937` | Step `160` (`err 1.056` vs `0.543`) | `3.2 ms` (`refine_hybrid_ode`) | Held-out 17-D MAE **`0.148`** (**`6.33×`** error cut) |
| **Raw-RGB 8-lane visual rule polarity flip + novel cyan hazard** | Mean score `15.0` · `7.5f` survival | Contact `3` (`VisualSurpriseMonitor`) | **`0.047 ms`** (`refine_interaction_world`: 2 flips + 1 novel) | Mean score **`2,795.0`** (**`186×`**) · **`101.9f`** (**`13.6×`**) with zero weight updates |

### 8. Cross-Domain Multi-World `OutcomeNetwork` Pretraining & Few-Shot Transfer (`framework/pretrain.py`)

Pretraining one shared Transformer trunk (`encoder` + `shared`) across
multiple compiled block worlds (`6.6s–9.3s` on GPU) and loading it cleanly into
held-out unseen domains with different `ChoiceSpec` token dimensions (3 seeds):

| Pretrain source worlds | Held-out unseen target | Few-shot budget | From scratch (`death_bce` / `chances_bce` / `death_auc`) | Pretrained shared trunk |
|---|---|---|---|---|
| 4 robots (`hopper`, `half_cheetah`, `walker2d`, `ant`, `87k` choices) | 17-DOF `humanoid` | `5%` (`336` choices, `100` steps) | `0.4035` / `0.2658` / `0.8972` | **`0.3795`** (`-0.024`) / **`0.2475`** (`-0.018`) / `0.8952` |
| 4 robots (`hopper`, `half_cheetah`, `walker2d`, `ant`) | 17-DOF `humanoid` | `15%` (`1,008` choices, `300` steps) | `0.3229` / `0.1962` / `0.9143` | **`0.3196`** / **`0.1957`** / **`0.9172`** |
| 5 Atari (`breakout`, `freeway`, `space_invaders`, `ms_pacman`, `asterix`, `132k` choices) | scrolling `riverraid` | `5%` (`822` choices, `100` steps) | `0.6603` / `0.3999` / `0.6405` (`prog 30.33`) | `0.6603` / **`0.3972`** / `0.6367` (**`prog 29.34`**) |

### 9. Self-Supervised Spatial-Softmax Visual Keypoint Distillation (`framework/visual_keypoints.py`)

For side-view articulated robots without color thresholds or state labels,
`SpatialKeypointNet` ([visual_keypoints.py](../retroagi/framework/visual_keypoints.py))
learns robot body keypoints purely via Transporter-style masked source-to-target
RGB frame transport (`5–9s` on GPU) and feeds directly into `distill_hybrid_ode()`:

| Side-view `64×64` MuJoCo camera (zero state labels) | Self-sup train | Held-out kinematics probe (`R²`) | Keypoint ODE speed | Camera-only closed-loop control |
|---|---:|---|---:|---|
| `Hopper-v5` (12 keypoints) | `9.3s` | **`mean R² = 0.8568`** (`torso_z = 0.9643`, `thigh = 0.9438`, `leg = 0.8530`, `foot = 0.8456`, `pitch = 0.7826`) | **`374k–432k fps`** (`0.00091` MAE) | **`51.4 ± 35.7`** mean · max **`150.0`** (8 kp) / **`111.3`** (12 kp), zero `qpos`/`qvel` |
| `HalfCheetah-v5` (10 keypoints) | `6.5s` | `torso_z R² = 0.818` | **`412k–426k fps`** | — |
| **Franka Emika Panda (2-view 3D, 10 kp/view)** | `14.1s` | **`mean R² = 0.8533`** (`ee_x=7.1 mm / R²=0.922`, **`ee_y=3.9 mm / R²=0.996`**, **`ee_z=4.1 mm / R²=0.936`**) | **`488,839 fps`** (`0.00118` MAE) | Dual-camera `--source pixels` zero-shot: `-36.2` (`12.3 cm`), `0` E-stops |

### 10. 100% Offline Robotics, Zero-PyTorch Edge Runtime & Obstacle-Aware Deployment (`edge_runtime.py`, `offline_distill.py`, `robot_bridge.py`, `franka_panda`, `unitree_go2`)

![Hardware-grade 3-Layer Error Rejection Funnel: Franka Panda dual cameras + Unitree Go2 SlipperyPush + RLS & SafetyShield telemetry](assets/robotics_funnel_showcase.png)

- **Zero-PyTorch Pure-NumPy Edge Runtime ([edge_runtime.py](../retroagi/framework/edge_runtime.py) & [export_edge.py](../retroagi/framework/export_edge.py)):** Exports any Stage 2 Transformer `OutcomeNetwork` (single or uncertainty ensemble with `risk_std`) to a self-contained `.npz` edge bundle with **`max_abs_diff = 2.3e-5–6.1e-5`**, **`1.4×–4.4×` faster mean inference**, **`9.5×–68×` lower worst-case cold-start latency** (`1.62–3.74 ms` max vs `114–152 ms` PyTorch, **`0` deadline misses** at 50 Hz over live TCP `robot_bridge_ros2.py --edge`), and **`"torch" not in sys.modules`** verified in clean subprocesses.
- **8-DOF Franka Emika Panda v2 ([franka_panda.md](franka_panda.md)):** `online_env_queries = 0` from `36,613` omnidirectional offline transitions (`27,156 fps` Block Franka), actuated 2-finger parallel gripper (`54 mm → 28 mm`), and tabletop barrier avoidance. Zero-PyTorch edge funnel achieves **`10/10` (`100%`, `-13.2`, `6.3 cm`)** on `HardwareReal` (`40 ms` delay), **`9/10` (`-14.5`, `6.7 cm`)** on `HeavyPayload`, **`7/10` (`-18.8`)** on `Standard`, **`4/10` vs `1/10` blind** (`4×` higher) on `ObstacleAvoid`, live TCP `--edge` **`fin=True` (`+4.55`, `0.73 ms` mean / `1.62 ms` max, `0` misses)**, and color-free 3D keypoints hold **`-36.5`** under `VisualShift` vs `0/10` (`-46.0`) color thresholds.
- **12-DOF Unitree Go2 Quadruped v2 ([unitree_go2.md](unitree_go2.md)):** `online_env_queries = 0` from `15,753` noisy offline transitions (`16.9%` log finish rate) → `33,496 fps` (`670×`) Block Go2 (`death_auc = 0.994`), 7 macro-gaits (`trot`, `sprint`, `high_step`, `sidestep_left`, `sidestep_right`, `brace`, `recover`), and onboard `64×64` color-free depth-camera elevation projection (`3 mm` height / `1 mm` range accuracy). Zero-PyTorch edge funnel achieves **`10/10` (`100%`, `288.5`, `+1.02 m` vs `4/10` blind)** on `HardwareReal`, **`9/10` (`198.7`, `+0.40 m` vs `0/10` blind)** on `SlipperyPush` (`0.45` ice + `+25%` payload + `22 N` kicks), **`8/10` (`200.7`, `+0.45 m` vs `5/10` blind)** on `ObstacleCourse` (**`6/10`, `176.1`** strictly from onboard depth camera `--source vision`), and live TCP `--edge` **`fin=True` (`+208.8`, `0.81 ms` mean / `3.74 ms` max, `0` misses)**.
- **Four-Layer Language Conditioning, Vision-Only 3D Pick-and-Place, Live Lifelong Fault Recovery, HIL Stress Suite & Operator Console ([language.md](language.md), [hardware_readiness.md](hardware_readiness.md), `framework/language.py`, `framework/llm_adapter.py`, `framework/hardware_adapters.py`):** Zero-PyTorch Layer-0 compiler + safety-preserving `LanguageGuidedChooser` (Option 1), 16-D `instruction` token group inside `OutcomeNetwork` / `edge_runtime.py` trained 100% inside block worlds (Option 2, `max_abs_diff = 2.67e-5`), multi-step `MissionPlanner` + `MissionExecutor` backed by Stage 2's learned risk oracle (Option 3), continuous 3-D motor-style conditioning `(speed_gain, softness, clearance)` directly inside Layer 3 `fast_skill.json` (Option 4), and stdlib-only Gemini/OpenAI/Ollama adapter. Verified zero-PyTorch (`"torch" not in sys.modules`) on real MuJoCo:
  - **Vision-Only 3D Pick-and-Place (`--source pixels`, dual calibrated RGB + analytical FK `1.12e-16 m`, partial-occlusion belief gating & visual re-grasp):** **Franka v3 `PickPlace`** hits **`10/10` (`100%`)** both memory (`19.0 cm` / `3.9 cm`) and **vision-only (`18.9 cm` peak, `5.1 cm`)**; **Franka v3 `MultiObject`** hits **`5/5` BOTH (`100%`)** both memory and **vision-only (`133–227` steps, `puck 5/5`, `block 5/5`)**.
  - **Live Zero-PyTorch Lifelong Fault Recovery (`EdgeLifelongAdapter`, `scripts/dev/bench_robotics_lifelong.py`):** Mid-episode faults cut 1-step dynamics MAE **`3.37×` in `0.96 ms`** on Go2 (**`+122%`** forward progress `0.077 → 0.171 m`, score `145.2 → 156.9`, `10/10` survival under `-28%` droop + `0.45` ice + `20 N` gusts) and **`4.04×` in `0.66 ms`** on Franka (**`2×` completion `3/10 → 6/10`**, `min_d 11.23 → 9.59 cm`, score `-47.08 → -35.42` under `-42%` torque droop + `1.9×` joint drag).
  - **HIL Stress Suite & Hardware Adapters (`FrankaFCIAdapter`, `UnitreeGo2SDK2Adapter`, `HILFaultChannel`, `scripts/dev/bench_hil_stress.py`):** Under **`15%` packet loss + `20–80 ms` variable jitter + `10%` sensor freezes + `0.015 rad` bias**, Franka `PickPlace` holds **`5/5` (`100%`, `4.4 cm`, `p99 = 0.61 ms`)** and Go2 holds **`5/5` (`100%`) survival**; catastrophic link loss latches passive damped E-stop on both adapters at **drop #3**.
  - **Zero-PyTorch Color-Free 3D Vision (`framework/vision_edge.py`, `FrankaVisionEdgeSource`, `131 KB` `.npz`, `1.83 ms/stereo-pair`):** Extracts hue-free `[luminance, sobel_x, sobel_y]` features + pure-NumPy Spatial-Softmax Conv2D (`"torch" not in sys.modules`). Holds **`10/10` (`100%`)** Nominal `PickPlace`, **`8/10` (`4×` vs `2/10` RGB!)** under severe **`VisualShift`** `PickPlace`, and **`3/5` BOTH (`4/5` puck, `4/5` block)** under **`VisualShift` `MultiObject`** where RGB color masks collapse completely to **`0/5`** (`0/5` puck, `0/5` block).
  - **1000 Hz Zero-GC C99 Header-Only Edge Runtime (`framework/c_edge/retroagi_edge.h`, `framework/export_c_edge.py`):** Compiles Layer 2 (`OutcomeNetwork`), Layer 3 (`CompiledSkillPolicy` + `MultiChannelRLS`), and `SafetyShield` into standalone C99 (`-O3 -march=native -lm`). Verified bit-exact (`0.0` `SafetyShield`, `1.06–1.13e-6` skill, `3.21–4.16e-5` Transformer), executes Layer 3 in **`2.27–4.50 µs` mean (`0 / 10,000` misses at 1 kHz)** and Layer 2 in **`125–178 µs`**, and finishes real MuJoCo Franka `PickPlace` **`10/10` (`3.94 cm`)** with zero PyTorch.
  - **Option 4 Motor Style & Live Operator Console (`scripts/dev/mission_console.py`):** Go2 `HardwareReal` (`5/5`, `mean ||u|| = 1.057 → 0.650`, **`-38.5%`**), Franka `HardwareReal` (`-33.3%` to `-34.1%` torque), Go2 left/right steering (`5/5`, `0.71 m` split), `"do not sprint"` (`5/5`, `0` violations), and stdlib web console streaming live dual-cam / Go2 depth views, Stage 2 risk-oracle bars, lifelong residuals, and one-click E-STOP.

![Zero-PyTorch Language Mission Showcase: Franka v3 PickPlace, Franka v3 MultiObject, and Unitree Go2 depth-camera mission](assets/language_mission_showcase.png)

See [scorecard.md](scorecard.md) for the live 19-domain multi-seed (`mean ± std`)
reproducible benchmark table and [paper.md](paper.md) for the full technical report.
