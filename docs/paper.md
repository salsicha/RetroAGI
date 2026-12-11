# RetroAGI: Two-Stage Distillation and a Three-Layer Error Rejection Funnel for Zero-Shot Sim-to-Real Autonomy

**Status:** Technical Report (`v1.7`, 2026-12-11)
**Repository:** `retroagi` ([README.md](../README.md), [requirements.md](requirements.md), [scorecard.md](scorecard.md), [results.md](results.md))

---

## Abstract

Real-world autonomous agents face a structural dilemma: learning policies directly in the target environment is too slow, fragile, or unsafe, while training inside monolithic neural pixel world models remains computationally heavy and opaque to clean domain randomization. **RetroAGI** resolves this dilemma through a **two-stage distillation and three-layer error rejection funnel** that places AI inside the *distillation step itself*. In **Stage 1**, bounded exploratory interaction with a real environment is distilled into a low-resolution, plain-arithmetic **platonic block world** running **`320×` to `63,389×` faster than real time** (`38k–1.27M fps` on a single CPU core, zero simulator or deep-learning imports). In **Stage 2**, massive snapshot-and-branch experience collected inside randomized block worlds—wrapped with synthetic sensor and physics noise—is distilled into a two-rate deployed agent comprising (1) a visual/belief perception layer, (2) a `~2–5 Hz` Transformer outcome predictor with a continuous risk-sensitive chooser (`mean + k * std` tail risk), and (3) a `60–1000 Hz` pure-NumPy low-level controller (`< 0.035 ms/step`, zero PyTorch at runtime) paired with passive recursive-least-squares (RLS) online identification and surprise-triggered lifelong Stage 1 refinement.

Implemented behind a single domain-agnostic core (`retroagi/framework/`, zero domain imports), RetroAGI is validated empirically across **28 distinct environments**: **21 registered domains** spanning a 2D scrolling platformer (`Super Mario Bros`), 7 raw-RGB Atari 2600 games (zero RAM, zero vision CNN), 2 nonlinear Gymnasium ODEs, and 11 MuJoCo continuous-torque robots up to 17-DOF 3D `Humanoid-v5`, 7-DOF 3D `Pusher-v5`, **hardware-grade 8-DOF Franka Emika Panda v3** (`franka_panda`), **hardware-grade 12-DOF Unitree Go2 v2** (`unitree_go2`), **16-DOF Bimanual Dual-Franka Cooperative Handover** (`bimanual_franka`, with RGB-D `--source vision_edge` & language missions), and **11-DOF Mobile Manipulator** (`mobile_manipulator`: holonomic base + 7-DOF arm whole-body fetch-and-deliver — all four robotics domains distilled **100% offline** with `online_env_queries = 0`), paired with **complete Python-free 1000 Hz C99 robot firmware & `9.9 µs` C99 online lifelong ODE refitting** (`retroagi_edge.h`, `examples/c99_{franka,go2,bimanual}_node.c`), **Options 1–4 language conditioning + pluggable LLM adapter**, **Franka FCI / Unitree SDK2 HIL adapters**, and **7 completely unseen zero-code auto-onboarded environments** (`Swimmer-v5`, `InvertedDoublePendulum-v5`, `ALE/DemonAttack-v5`, `ALE/Phoenix-v5`, `ALE/Galaxian-v5`, camera-only `CartPole-v1`, and camera-only `Pendulum-v1`).

---

## 1. Core Thesis and Architecture

Standard reinforcement learning couples world understanding, strategic risk evaluation, and reactive actuation inside one monolithic neural policy. RetroAGI factors these concerns along **timescale** and **error class**, so each layer expects and absorbs the residual errors passed down from the layer above it:

```mermaid
flowchart TB
    subgraph REAL["Real Environment (Game / Simulator / Robot)"]
        E["Raw Observations, Actions, Outcomes"]
    end

    subgraph S1["Stage 1: AI World & Skill Distillation"]
        W["Symbolic ODE / Hybrid Contact / Unsupervised RGB /<br/>Spatial-Softmax Keypoints / SAC-MBPO Distillers"]
        G["Procedural Platonic Block World<br/>(plain NumPy, 320x–63,389x real-time)"]
        W --> G
    end

    subgraph S2["Stage 2: Snapshot-and-Branch Bulk Training"]
        B["Exact Snapshot & Rollout of Every Candidate Choice<br/>(+ Synthetic Sensor & Physics Domain Randomization)"]
        T["Supervised OutcomeNetwork / Ensemble<br/>+ Compiled Pure-NumPy Fast Skills"]
        B --> T
    end

    subgraph DEPLOY["Deployed 3-Layer Error Rejection Funnel"]
        P["Layer 1: Perception & Belief<br/>(visual error rejection -> platonic state)"]
        O["Layer 2: High-Level Policy (~2-5 Hz)<br/>(strategic error rejection: risk-sensitive chooser)"]
        K["Layer 3: Low-Level Controller (60-1000 Hz)<br/>(numerical error rejection: pure NumPy + passive RLS)"]
        M["Lifelong Surprise Monitor<br/>(triggers ms-scale Stage 1 re-distillation on regime shift)"]
        P --> O --> K
        P --> K
        P -. "prediction residual" .-> M
        M -. "updated ODE / rules" .-> K
    end

    E -. "bounded exploration" .-> W
    G --> B
    T --> O
    T --> K
    E -- "zero-shot deploy" --> P
    K -- "actions every step" --> E
```

### 1.1 Architectural Boundary Invariants

Every domain plugs into five interfaces in [interfaces.py](../retroagi/framework/interfaces.py) (`World`, `Practice`, `StateSource`, `ChoiceSpace`, `Controller`) with swappable parts (`--use PART=NAME`). Three hard invariants are verified by AST tests in [test_architecture.py](../scripts/tests/test_architecture.py):

1. **Zero domain leakage:** No module in `retroagi/framework/` may import `retroagi.domains.*`.
2. **Pure-NumPy block worlds and controllers:** Every domain's `distilled_world.py` and `controller.py` is forbidden from importing deep-learning frameworks (`torch`, `tensorflow`, `jax`) or external simulators (`gymnasium`, `mujoco`, `ale_py`, `retro`, `pygame`).
3. **Zero trial-and-error policy learning in the real environment:** Policy weights never update during real deployment; real interaction is strictly partitioned into (a) bounded Stage 1 system/world identification, (b) optional perception training, and (c) zero-shot evaluation with passive online dynamics identification.

---

## 2. Method

### 2.1 Stage 1: Unified World, Perception, and Skill Distillation

RetroAGI's Stage 1 library spans six domain-agnostic distillers across symbolic, hybrid-contact, raw-pixel, and self-supervised visual modalities:

| Distiller module & entry point | Target environment class | Output artifact | Typical runtime |
|---|---|---|---|
| `world_distill.distill_sparse_ode()` | Low-D nonlinear continuous ODEs | Sparse SINDy symbolic equations (`sin`, `cos`, polynomials) | `0.06–1.1s` |
| `world_distill.distill_hybrid_ode()` | Multi-DOF contact-rich MuJoCo robots | Mode-switched affine ODEs (`A_m, B_m, c_m`) + quaternion renorm | `0.2–6.0s` |
| `world_distill.discover_pixel_world()` | Static-camera raw-RGB arcade games | Unsupervised topology (`paddle_ball`, `brick_grid`, `traffic_lanes`, `combat_formation`, `maze_2d`) | `0.4–1.0s` |
| `world_distill.discover_pixel_interactions()` & `discover_scrolling_world()` | Zero-code-physics raw-RGB hazard/collectible & scrolling games | Generic `CompiledInteractionWorld` / `CompiledScrollingWorld` | `1.4–5.9s` |
| `world_distill.discover_visual_kinematics()` & `visual_keypoints.distill_keypoint_world()` | Camera-only continuous control (zero `obs`, zero state labels) | Geometric link trackers or Transporter-style self-supervised spatial-softmax keypoints + `HybridODEModel` | `0.5–9.3s` |
| `skill_distill.distill_mbpo_skill()` & `offline_distill.distill_offline_iql_chunked_skill()` / `distill_offline_mopo_skill()` | High-DOF unstable locomotion & manipulation (3–17 DOF; online MBPO or **100% offline IQL + Action Chunking / AWAC-MOPO** with `online_env_queries=0`) | 7-model probabilistic Gaussian ensemble or Twin-Q/Expectile IQL exported bit-for-bit to pure-NumPy `CompiledSkillPolicy` + `ActionChunkExecutor` | `10–260s` |

Crucially, `skill_distill.py` trains inside a GPU/CPU PyTorch MBPO loop with alive-state rollout filtering (`s = ns[alive]`) and short model horizons ($H \le 3$ for 17-DOF dynamics), then exports only the deterministic mean actor weights to a plain JSON file executed in pure NumPy (`0.0056–0.0357 ms/step`).

### 2.2 Stage 2: Snapshot-and-Branch Supervised Outcome Learning

Instead of noisy policy-gradient updates over delayed episodic rewards, Stage 2 ([sampling.py](../retroagi/framework/sampling.py), [training.py](../retroagi/framework/training.py)) exploits the `exact snapshot() / restore()` capability of the compiled block world:

1. At every macro-decision point $s_t$, the sampler snapshots the block world and rolls out **every candidate macro-choice** $c \in \mathcal{C}(s_t)$ through the low-level controller (optionally under synthetic sensor and physics noise `--use sim=noisy`), recording exact binary and scalar outcomes $(y_{\text{die}}, y_{\text{infeas}}, y_{\text{stuck}}, y_{\text{fin}}, \Delta p, \Delta t, \Delta r)$ plus multi-step continuation value.
2. A permutation-equivariant Transformer (`OutcomeNetwork`, [outcome_network.py](../retroagi/framework/outcome_network.py)) predicts all candidates in a single forward pass. Training $M$ heterogeneous ensemble members yields calibrated tail-risk estimates $\hat{p}_{\text{risk}}(c) = \mu_{\text{die}}(c) + k \cdot \sigma_{\text{die}}(c)$.
3. The continuous risk-sensitive chooser ([chooser.py](../retroagi/framework/chooser.py)) replaces brittle hard thresholds with a smooth trade-off over survival probability, kinematic feasibility, progress rate, and score.
4. Finally, each domain's low-level analytic or search controller is compiled into a compact goal-conditioned pure-NumPy MLP (`fast_skill.py`, `--use controller=distilled`) via supervised distillation or on-policy DAgger, eliminating runtime rollout search.

### 2.3 Online Numerical Rejection & Closed-Loop Lifelong Refinement

During zero-shot deployment under unmodeled physical perturbations (mass, damping, gravity, actuator scaling), two complementary mechanisms run strictly inside Layer 3:

- **Passive Online Identification ([online_id.py](../retroagi/framework/online_id.py)):** Scalar `RecursiveLeastSquares` and vector `MultiChannelRLS` (1 to 17 simultaneous channels) track step-to-step dynamics residuals with forgetting factor $\lambda \in [0.97, 0.99]$ and bounded excitation guards, updating torque/force scale estimates without touching policy weights.
- **Surprise-Triggered Lifelong Refinement ([lifelong.py](../retroagi/framework/lifelong.py)):** When severe regime shifts (e.g., actuator polarity reversal, joint damage, or flipped visual hazard semantics) exceed `SurpriseMonitor` / `VisualSurpriseMonitor` thresholds, the agent triggers millisecond-to-sub-second Stage 1 re-distillation (`refine_sparse_ode`, `refine_hybrid_ode`, `refine_interaction_world`) directly from its online buffer.
- **Hardware-Ready Safety Shield & Real-Time Transport ([robot_bridge.py](../retroagi/framework/robot_bridge.py)):** Sits directly ahead of robot actuators in pure NumPy (`SafetyShield`: joint-stop braking, velocity/torque/slew-rate clamping, Cartesian workspace barriers, NaN/E-stop latch; `LatencyActionBuffer` for `20–60 ms` transport delay; `RealTimeWatchdog`; TCP `RobotBridgeServer`/`RobotBridgeClient` verified at **`0.50 ms` mean / `2.01 ms` p99 / `0` deadline misses** at 50 Hz).

---

## 3. Empirical Results Across 28 Environments

All 21 registered domains share one reproducible multi-seed harness ([scorecard.py](../retroagi/framework/scorecard.py), snapshot in [scorecard.md](scorecard.md)). Seven additional environments were onboarded completely zero-code via `framework/onboard.py --train [--camera]`.

![Hardware-grade 3-Layer Error Rejection Funnel: Franka Panda dual cameras + Unitree Go2 SlipperyPush + RLS & SafetyShield telemetry](assets/robotics_funnel_showcase.png)

### 3.1 Registered Domains (21 Environments)

| # | Domain | Modality & DOF | Stage 1 speed | Real-time factor | Pure-NumPy fast skill latency | Headline zero-shot real-world result |
|---|---|---|---:|---:|---:|---|
| 1 | **Super Mario Bros** ([generalization.md](generalization.md)) | 2D scrolling platformer (14+ entities) | `131,935 fps` | `2,199×` | `0.033 ms/jump` | Distilled world: **8/8** real 1-1; Ensemble: **31/64** mem (8/8 levels), **22/64** vision (`1-1` 8/8, `8-1` passed); zero-search DAgger fast skill: **4/4 (100%)** real 1-1 (`score 1,500`) |
| 2 | **Atari Pong** ([pong.md](pong.md)) | Raw RGB (`--source pixels`, zero RAM/CNN) | `310k–702k fps` | `5,100×–11,700×` | `0.0093 ms` | **21–0 shutout** in **4/4** memory, **4/4** vision, **4/4** raw RGB pixels (both analytic & distilled) |
| 3 | **Atari Breakout** ([breakout.md](breakout.md)) | Raw RGB `6×18` brick grid (zero RAM/CNN) | `613,453 fps` | `20,448×` | `0.0084 ms` | Raw RGB zero-shot: **6/6** survived, mean **`380.0`** (max `401`) analytic / **`360.0`** (max `385`) distilled |
| 4 | **Atari Freeway** ([freeway.md](freeway.md)) | Raw RGB 10 traffic lanes (zero RAM/CNN) | `209,913 fps` | `6,997×` | `0.0082 ms` | Raw RGB zero-shot: mean **`16.8`** (max `18.0`) crossings across 6 games (analytic & distilled) |
| 5 | **Atari Space Invaders** ([space_invaders.md](space_invaders.md)) | Raw RGB formation & bullets (zero RAM/CNN) | `212,897 fps` | `14,193×` | `0.0079 ms` | Raw RGB zero-shot: mean **`260.0`** (max `515`) analytic / **`173.3`** (max `270`) distilled |
| 6 | **Atari Ms. Pac-Man** ([ms_pacman.md](ms_pacman.md)) | Raw RGB 2D maze + 4 ghosts (zero RAM/CNN) | `49,959 fps` | `3,331×` | `0.0095 ms` | Raw RGB zero-shot: mean **`526.7`** (max `1,030`) analytic / **`658.3`** (max `1,510`) distilled |
| 7 | **Atari Asterix** ([asterix.md](asterix.md)) | Raw RGB **zero-code physics** 8-lane hazards | `314,553 fps` | `20,970×` | `0.0058 ms` | Raw RGB zero-shot: mean **`550.0`** (max `1,150`) analytic / **`525.0`** (max `650`) distilled |
| 8 | **Atari Riverraid** ([riverraid.md](riverraid.md)) | Raw RGB **zero-code physics** scrolling shooter | `85,018 fps` | `5,668×` | `0.0065 ms` | Raw RGB zero-shot: mean **`586.7`** analytic / **`1,081.7`** (max `1,890`) distilled |
| 9 | **MountainCar-v0** ([mountain_car.md](mountain_car.md)) | 2-D nonlinear `cos(3x)` ODE (1-ch RLS) | `1,191,018 fps` | `19,850×` | `0.0065 ms` | **`150/150` (`100%`)** Std/Noisy/Perturbed (`+25%` g, `-10%` F); **`20/20`** distilled |
| 10 | **Pendulum-v1** ([pendulum.md](pendulum.md)) | Continuous torque `u ∈ [-2,2]` + **camera RGB** | `1,267,781 fps` | `63,389×` | `0.0084 ms` | **`150/150` (`100%`)** analytic; **`149/150`** distilled; **`40/40` (`100%`)** camera-only `--source pixels` |
| 11 | **MuJoCo Reacher-v5** ([reacher.md](reacher.md)) | 2-DOF robot arm + **overhead camera RGB** | `175,589 fps` | `3,512×` | `0.0100 ms` | **`150/150` (`100%`, `4.7–5.0 mm`)** analytic; **`146/150`** distilled; camera-only: `14/15` (`4.9 mm`) distilled, `10/10` (`4.4 mm`) Perturbed |
| 12 | **MuJoCo Hopper-v5** ([hopper.md](hopper.md)) | 3-DOF unstable contact biped (3-ch RLS) | `79,737 fps` | `638×` | `0.0103 ms` | SAC-MBPO `415.6`; Stage 2 **`298.9–330.5`** analytic / **`313.2–331.5`** distilled (Std/Noisy/Pert) |
| 13 | **MuJoCo HalfCheetah-v5** ([half_cheetah.md](half_cheetah.md)) | 6-DOF quadruped (17-D, 6-ch RLS) | `68,104 fps` | `3,405×` | `0.0058 ms` | SAC-MBPO **`+636.4`**; Stage 2 **`+475.0`** Std / **`+495.8`** Noisy / **`+398.0`** Pert |
| 14 | **MuJoCo Walker2d-v5** ([walker2d.md](walker2d.md)) | 6-DOF unstable biped (17-D, 6-ch RLS) | `62,853 fps` | `503×` | `0.0056 ms` | SAC-MBPO `397.7`; Stage 2 **`371.5`** (max `407.0`) Std / **`357.1`** Noisy / **`344.8`** Pert |
| 15 | **3D MuJoCo Ant-v5** ([ant.md](ant.md)) | 3D 8-DOF quadruped (27-D, 8-ch RLS) | `57,288 fps` | `2,864×` | `0.0224 ms` | SAC-MBPO `486.8`; unified 8-DOF fast skill finishes **`26/30` (`87%`)** full 500f runs (`+349.8` Std / `+377.1` Noisy / `+367.7` Pert) |
| 16 | **3D MuJoCo Humanoid-v5** ([humanoid.md](humanoid.md)) | 3D 17-DOF biped (45-D, 17-ch RLS) | `53,358 fps` | `800×` | `0.0235 ms` | Short-horizon `H=3` SAC-MBPO **`503.1`** (`510.4` 10-ep); Stage 2 beats standalone: **`519.0 ± 51.3`** Std (`414.0`, max **`622.2`** dist), **`473.4`** Noisy, **`478.9`** Pert |
| 17 | **3D MuJoCo Pusher-v5** ([pusher.md](pusher.md)) | 3D **7-DOF non-prehensile manipulation** (23-D, 7-ch RLS) | `64,618 fps` | `3,231×` | `0.0311 ms` | Contact-switched Block Pusher lifts **+17%** over standalone SAC-MBPO (`-40.5`): **`-33.8 ± 4.2`** Std (`-38.4` dist), **`-38.6`** Noisy (`-40.2` dist), **`-37.0`** Pert (`-40.9` dist) |
| 18 | **Franka Emika Panda v3** ([franka_panda.md](franka_panda.md)) | **100% offline** 8-DOF arm + 2-finger gripper (`40 ms` delay, `SafetyShield`, **color-free 3D `vision_edge`**, **1000 Hz C99**) | `27,156 fps` | `543×` | `0.0189 ms` (`4.5 µs` C99) | **Zero online RL (`online_q=0`) & zero-PyTorch Edge**: **`10/10` (`100%`)** `HardwareReal`, **`9/10`** `HeavyPayload`, **`10/10` (`100%`)** `PickPlace` lift-over-barrier (`19.0 cm` / `3.9 cm` memory; **`10/10` vision-only `--source pixels`**; **`10/10` nominal & `8/10` `VisualShift`** color-free `--source vision_edge` vs `2/10` RGB!), **`5/5` BOTH** `MultiObject` (memory & vision-only; **`3/5` BOTH `VisualShift`** vs `0/5` RGB), **`10/10`** C99 runtime (`4.5 µs` L3, `0` misses at 1 kHz) |
| 19 | **Unitree Go2 v2** ([unitree_go2.md](unitree_go2.md)) | **100% offline** 12-DOF quadruped (`20 ms` delay, `SafetyShield`, **DepthCam**, 7 gaits, **12-ch RLS**, **1000 Hz C99**) | `33,496 fps` | `670×` | `0.0258 ms` (`2.27 µs` C99) | **Zero online RL (`online_q=0`) & zero-PyTorch Edge**: **`10/10`** `HardwareReal` (`288.5`, `+1.02 m`), **`9/10`** `SlipperyPush` (`22 N` kicks vs `0/10` blind), **`8/10`** `ObstacleCourse` (**`6/10`** onboard DepthCam `--source vision`), Option 4 motor style (`-38.5%` torque), live `EdgeLifelongAdapter` (`+122%` fault progress, `0.96 ms` ODE refine), C99 **`2.27 µs` L3** (`0` misses at 1 kHz) |
| 20 | **Bimanual Dual-Franka** ([bimanual_franka.md](bimanual_franka.md)) | **100% offline** **16-DOF** dual-arm cooperative handover (`1.24 m` bench, RGB-D `vision_edge`, dual `SafetyShield`, **C99**) | `61,382 fps` | `1,228×` | `0.0208 ms` (`4.45 µs` C99) | **Zero online RL (`online_q=0`) & zero-PyTorch/C99**: **`10/10` handovers / `9/10` deliveries** `Handover` (`0/10` collisions), **`5/5`** `HardwareReal`, **`5/5` closed-loop C99** (`61.5 µs` L2), **`5/5` handovers & `3/5` deliveries** RGB-D vision-only + language |
| 21 | **Mobile Manipulator** ([mobile_manipulator.md](mobile_manipulator.md)) | **100% offline** **11-DOF** whole-body fetch & deliver (holonomic base + 7-DOF Franka arm + floor pillar, **C99**) | `29,842–44,147 fps` | `597×–883×` | `0.0194 ms` | **Zero online RL (`online_q=0`) & zero-PyTorch/C99**: **`4/5` picks / `3/5` deliveries** `HardwareReal` (`0/5` collisions, `273f`), **`8/10` picks / `3/10` deliveries** `FetchDeliver` (`0/10` collisions), C99 L2 **`61.9 µs`** (`2.48e-5` parity) |

### 3.2 Zero-Code Auto-Onboarded Environments (7 Unseen Envs, Zero Domain Files)

Running `python -m retroagi.framework.onboard --env <ID> --train [--camera]` with zero files under `retroagi/domains/` compiles in-memory `AutoContinuousDomain`, `AutoPixelDomain`, or `AutoCameraDomain` instances and deploys zero-shot:

| Unseen environment | Modality | Compiled speed | Stage 2 time | Zero-shot real result (5 eps) |
|---|---|---:|---:|---|
| `Swimmer-v5` | Continuous vector | `1,128,448 fps` | `7.8s` | **`5/5` fin** · **`29.4 ± 1.3`** (max `30.6`) |
| `InvertedDoublePendulum-v5` | Continuous vector | `1,183,333 fps` | `7.1s` | **`129.1 ± 31.4`** (max `185.3`) |
| `ALE/DemonAttack-v5` | Raw RGB pixels (zero RAM/CNN) | `552,779 fps` | `19.3s` | **`5/5` fin (600f)** · **`102.0 ± 36.6`** (max `150.0`) |
| `ALE/Phoenix-v5` | Raw RGB pixels (zero RAM/CNN) | `412,786 fps` | `27.3s` | **`5/5` fin (600f)** · **`606.0 ± 334.6`** (max `1,270.0`) |
| `ALE/Galaxian-v5` | Raw RGB pixels (zero RAM/CNN) | `532,984 fps` | `17.2s` | **`4/5` fin (586f)** · **`792.0 ± 166.1`** (max `1,080.0`) |
| `CartPole-v1 --camera` | **Camera RGB → ODE** (zero `obs`/CNN) | `370,013 fps` | `7.7s` | **`5/5` fin (500f)** · **`500.0 ± 0.0`** (camera-synthesized LQR) |
| `Pendulum-v1 --camera` | **Camera RGB → ODE** (zero `obs`/CNN) | `154,865 fps` | `7.1s` | **`5/5` fin (76.6f)** · **`-215.0 ± 93.7`** (`dy0 = +0.153*u0 + 0.754*sin(x0)`) |

### 3.3 Self-Supervised Spatial-Softmax Visual Keypoints (Side-View MuJoCo)

To move beyond color/blob heuristics on visually complex robots, [visual_keypoints.py](../retroagi/framework/visual_keypoints.py) implements a Transporter-style self-supervised spatial-softmax keypoint encoder (`SpatialKeypointNet`) trained purely by source-to-target masked RGB frame transport (**zero state labels, zero color thresholds**), feeding directly into `distill_hybrid_ode()`:

- **Side-view `64×64` MuJoCo `Hopper-v5` (`5.7–9.3s` self-supervised training):** held-out linear probe recovers **`mean R² = 0.8568`** across all 5 pose variables (**`torso_z = 0.9643`**, `thigh = 0.9438`, `leg = 0.8530`, `foot = 0.8456`, `pitch = 0.7826`); compiled keypoint-space `HybridODEModel` runs at **`374k–432k fps`** (`0.00091` 1-step keypoint MAE) and achieves closed-loop camera-only control on real MuJoCo `Hopper-v5` (zero `qpos`/`qvel` reads) up to **`150.0` max reward (`51.4 ± 35.7` mean)**.
- **Side-view `64×64` MuJoCo `HalfCheetah-v5` (`4.6–6.5s`):** torso height **`R² = 0.818`**, compiled keypoint-space ODE **`412k–426k fps`**.
- **Dual-camera 3D `64×64` Franka Emika Panda (`cam_front` + `cam_side`, `14.1s`, zero state labels, zero color thresholds):** held-out 3D Cartesian probe recovers **`mean R² = 0.8533`**, **`mean MAE = 12.7 mm`** (**`ee_x = 7.1 mm / R²=0.922`**, **`ee_y = 3.9 mm / R²=0.996`**, **`ee_z = 4.1 mm / R²=0.936`**, `obj_x = 15.8 mm`, `obj_y = 32.5 mm`), compiling to **`488,839 fps`** (`0.00118` 1-step keypoint MAE).

### 3.4 Key Cross-Domain Ablations

1. **Probabilistic Gaussian Ensemble + SAC MBPO vs Deterministic TD3:** Upgrading [skill_distill.py](../retroagi/framework/skill_distill.py) lifted `Hopper-v5` standalone `leap_skill` **`+78%`** (`233.6 → 415.6`), `HalfCheetah-v5` **`+55%`** (`+410.5 → +636.4`, translating to a **`4×–5×`** Stage 2 zero-shot jump), `Ant-v5` **`+95%`** (`486.8`), and `Humanoid-v5` **`+46%+`**, all exported to `< 0.036 ms/step` pure-NumPy MLPs.
2. **Closed-Loop Lifelong Regime Recovery ([lifelong.py](../retroagi/framework/lifelong.py)):** Under severe unmodeled shifts where frozen agents fail completely, surprise-triggered Stage 1 refinement recovers `Pendulum-v1` actuator polarity reversal + `1.4×` gravity from **`0/10` (`-1,524.1`) → `10/10` (`-139.5`)** in **`0.70s`** (`8.18M×` ODE error reduction), cuts damaged MuJoCo `HalfCheetah-v5` 17-D MAE **`6.33×`** in **`3.2 ms`**, and recovers raw-RGB visual hazard/collectible polarity flips + novel hazards from **`15.0` → `2,795.0` (`186×`)** in **`0.047 ms`** with zero neural weight updates.
3. **Multi-World Shared Transformer Trunk Pretraining ([pretrain.py](../retroagi/framework/pretrain.py)):** Pretraining a shared `OutcomeNetwork` trunk across 4 robots (`hopper`, `half_cheetah`, `walker2d`, `ant`, `87k` choices in `6.6s`) improves `5%` few-shot transfer to unseen 17-DOF `humanoid` (`death_bce: 0.4035 → 0.3795`, `chances_bce: 0.2658 → 0.2475`) across incompatible `ChoiceSpec` token dimensions.
4. **Zero-PyTorch Hard Real-Time Edge Runtime ([edge_runtime.py](../retroagi/framework/edge_runtime.py), [export_edge.py](../retroagi/framework/export_edge.py)):** Compiling Stage 2 Transformer `OutcomeNetwork` models (single or ensembles with `risk_std`) to pure-NumPy `.npz` edge bundles preserves bit-exact parity (`max_abs_diff = 2.3e-5–6.1e-5`), speeds up inference `1.4×–4.4×` mean (`9.5×–68×` lower worst-case cold-start spike), achieves **`0` deadline misses** at 50 Hz over live TCP `robot_bridge_ros2.py --edge` (`0.73–0.81 ms` mean, `1.62–3.74 ms` max), and enforces **`"torch" not in sys.modules`** throughout live deployment.
5. **100% Offline Robotics, Four-Layer Language Conditioning & Vision-Only 3D Pick-and-Place ([language.md](language.md), [vision_edge.py](../retroagi/framework/vision_edge.py)):** Adding Options 1–4 language conditioning (`InstructionCompiler`, 16-D `instruction` token group, `MissionPlanner`/`MissionExecutor` risk oracle, continuous 3-D motor style `(speed_gain, softness, clearance)` inside Layer 3, plus stdlib Gemini/OpenAI/Ollama adapter) and 100%-offline `pick_skill.json` yields **`10/10` (`100%`)** `PickPlace` (memory & `--source pixels` vision-only, **`18.9–19.0 cm`** lift over the `8.4 cm` barrier) and **`5/5` BOTH (`100%`)** `MultiObject` (blue puck → green pad, amber block → purple pad). Under severe **`VisualShift`** (recolored objects/pads/barrier + dimmed angled lights), hand-coded RGB `--source pixels` collapses to **`2/10` / `0/5`**, whereas zero-PyTorch color-free `[luminance, sobel_x, sobel_y]` Spatial-Softmax **`--source vision_edge`** (`131 KB` `.npz`, **`1.83 ms/stereo-pair`**) holds **`10/10` nominal & `8/10` (`4×`) `VisualShift` `PickPlace`** and **`3/5` BOTH (`4/5` puck, `4/5` block) `VisualShift` `MultiObject`**.
6. **Python-Free 1000 Hz C99 Robot Firmware, 4-ch RGB-D Cluttered-Tabletop VisionEdge v2 & HIL Stress Suite ([retroagi_edge.h](../retroagi/framework/c_edge/retroagi_edge.h), [hardware_readiness.md](hardware_readiness.md)):** Compiling Layer 1 (`ragi_vision_t` 3-ch/4-ch RGB-D CNN, `ragi_franka_fk`, `ragi_triangulate_two_views`, `ragi_surprise_t`), Layer 2 (`OutcomeNetwork`), Layer 3 (`CompiledSkillPolicy` + `MultiChannelRLS`), and `SafetyShield` into header-only C99 (`-O3 -Wall -Wextra -Werror`) preserves bit-exact parity (`0.0` `SafetyShield`, `0.0 m` FK, `6.9e-17 m` triangulation, `3.8e-6 px` 4-ch RGB-D VisionEdge, `1.1e-6` skill, `2.8–4.2e-5` Transformer) and powers standalone zero-Python firmware nodes (`examples/c99_franka_node.c`: `7.26 µs` L3, `0/5000` 1 kHz misses; `examples/c99_go2_node.c`: `2.71 µs` L3, `0/5000` misses). Upgrading `VisionEdge` to 4-channel RGB-D (`[lum, gx, gy, depth]`, `271 KB`, `1.46 ms` C99 stereo) with tabletop clutter & camera-extrinsic jitter DR lifts `VisualShift + Clutter` `PickPlace` to **`10/10` (`100%`, `10×` over `1/10` RGB)** and `MultiObject` to **`3/5` BOTH** (vs `0/5` RGB). Live zero-PyTorch `EdgeLifelongAdapter` recovers mid-episode faults in **`0.66–0.96 ms`** (`+122%` Go2 progress, **`2×` Franka completion `3/10 → 6/10`**); under severe HIL stress (`15%` packet loss, `20–80 ms` jitter, `10%` freezes), Franka `PickPlace` holds **`5/5` (`100%`)** and Go2 holds **`5/5`** survival while `FrankaFCIAdapter` and `UnitreeGo2SDK2Adapter` latch passive damped E-stops at **drop #3**.

![Zero-PyTorch Language Mission Showcase: Franka v3 PickPlace, Franka v3 MultiObject, and Unitree Go2 DepthCam](assets/language_mission_showcase.png)

---

## 4. Limitations and Future Work

1. **High-DOF long-horizon locomotion (`Humanoid-v5`):** Short-horizon MBPO ($H \le 3$) substantially reduces model compounding error on 45-D dynamics, yet reaching `> 2,000` asymptotic returns on `Humanoid-v5` requires either larger real-interaction budgets or multi-step contact-aware dynamics representations.
2. **Scrolling partial observability & vision jitter (`Super Mario Bros`):** On real NES screens (`--source vision`), off-screen enemy spawns and structured detector/scroll glitches remain the primary gap between memory-source (`100%` World 1-1) and pixel-only fast-skill control. Notably, adding naive isotropic Gaussian feature jitter (`vision_dr=True`, `±0.035`) to SMB's 46-D DAgger fast skill degrades jump-timing accuracy (`pre_run_mae` `2.14f`) and regresses both `memory` (`3,161 → 2,468 px`) and `vision` (`1,051 → 572 px` mean across 5 levels), confirming that visual robustness for precision platforming requires structured perception-belief modeling rather than blind i.i.d. feature noise.
3. **Closed-loop 3D visual manipulation:** Extending `visual_keypoints.py` from side-view 2D/planar MuJoCo cameras (`Hopper`, `HalfCheetah`) to multi-view 3D keypoint discovery for `Pusher-v5` and real RGB-D robotic arms is the natural next frontier.

---

## 5. Reproducibility

Every claim in this report is reproducible from a clean checkout using standard framework commands (see [reproducibility.md](reproducibility.md) and [scorecard.md](scorecard.md)):

```bash
# Full 19-domain multi-seed scorecard (Stage 1 FPS, fast-skill latency, zero-shot real eval)
python -m retroagi.framework.scorecard --runs 3 --block-steps 5000

# Zero-PyTorch edge export & hard real-time TCP robot bridge (0 deadline misses)
python -m retroagi.framework.export_edge --model artifacts/block_unitree_go2/outcome_go2_1_2/outcome.pt --output artifacts/unitree_go2/outcome_edge.npz --verify-domain unitree_go2
python scripts/dev/robot_bridge_ros2.py --domain unitree_go2 --level SlipperyPush --controller distilled --edge artifacts/unitree_go2/outcome_edge.npz --mode tcp --steps 250

# Zero-code auto-onboarding on unseen MuJoCo, Atari RGB, and camera-only physics
python -m retroagi.framework.onboard --env Swimmer-v5 --train
python -m retroagi.framework.onboard --env ALE/Galaxian-v5 --train
python -m retroagi.framework.onboard --env CartPole-v1 --camera --train

# Self-supervised spatial-softmax visual keypoints on side-view MuJoCo cameras
MUJOCO_GL=egl python scripts/dev/bench_visual_keypoints.py --envs Hopper-v5 HalfCheetah-v5

# Closed-loop lifelong surprise-triggered Stage 1 refinement benchmark
python scripts/dev/bench_lifelong.py

# Record side-by-side raw vs platonic animated GIF demo reel
MUJOCO_GL=egl python scripts/dev/record_reel.py --domains breakout asterix riverraid walker2d pusher --frames 120 --controller distilled

# 1000 Hz C99 zero-GC edge parity, latency & closed-loop benchmark
MUJOCO_GL=egl python scripts/dev/bench_c_edge.py

# Zero-PyTorch color-free VisualShift 3D vision benchmark
MUJOCO_GL=egl python scripts/dev/train_and_bench_vision_edge.py

# Live zero-PyTorch lifelong fault recovery & HIL stress pre-flight suites
MUJOCO_GL=egl python scripts/dev/bench_robotics_lifelong.py
MUJOCO_GL=egl python scripts/dev/bench_hil_stress.py

# Zero-dependency live operator web console (dual-cam/depth stream, risk oracle, E-STOP)
MUJOCO_GL=egl python scripts/dev/mission_console.py --port 8765

# Full test suite & architecture boundary enforcement
python -m pytest -q --ignore=scripts/tests/legacy scripts/tests
```
