# RetroAGI

A **domain-agnostic autonomous intelligence and sim-to-real framework** for
environments where an agent must work **zero-shot** in the real world without
learning by trial and error there (such as robotics, or games standing in for a
robot's real situation).

The framework (`retroagi/framework/`) imports **zero domain code**, supports
both discrete and continuous vector action spaces, and composes
interchangeable models, world distillers, and adaptive controllers through
declared interfaces ([the framework](docs/framework.md)). Any environment plugs
in as a domain module (`--domain NAME`, with swappable components via
`--use PART=NAME`) or auto-onboarded with zero domain code via
`framework/onboard.py --train [--camera]`. It is currently proven end-to-end across
**twenty-one registered domains** ([technical report](docs/paper.md),
[unified scorecard](docs/scorecard.md),
[empirical synthesis](docs/results.md)) plus **seven unseen zero-code
auto-onboarded environments** (28 total — `Swimmer-v5`, `InvertedDoublePendulum-v5`,
`ALE/DemonAttack-v5`, `ALE/Phoenix-v5`, `ALE/Galaxian-v5`, camera-only
`CartPole-v1`, camera-only `Pendulum-v1` — zero files under
`retroagi/domains/`), **camera-only continuous control** (`--source pixels` on
`Pendulum-v1` and MuJoCo `Reacher-v5`), **self-supervised spatial-softmax visual
keypoints** (`framework/visual_keypoints.py` on side-view MuJoCo), and **closed-loop lifelong Stage 1
refinement** (`framework/lifelong.py`): **Super
Mario Bros** (`smb`, [docs/generalization.md](docs/generalization.md)),
**Atari 2600 Pong** (`pong`, [docs/pong.md](docs/pong.md)), **Atari 2600
Breakout** (`breakout`, [docs/breakout.md](docs/breakout.md)), **Atari 2600
Freeway** (`freeway`, [docs/freeway.md](docs/freeway.md)), **Atari 2600 Space
Invaders** (`space_invaders`, [docs/space_invaders.md](docs/space_invaders.md)),
**Atari 2600 Ms. Pac-Man** (`ms_pacman`, [docs/ms_pacman.md](docs/ms_pacman.md)),
**Atari 2600 Asterix** (`asterix`, [docs/asterix.md](docs/asterix.md)),
**Atari 2600 Riverraid** (`riverraid`, [docs/riverraid.md](docs/riverraid.md)),
**Gymnasium MountainCar-v0** (`mountain_car`,
[docs/mountain_car.md](docs/mountain_car.md)), **Gymnasium Pendulum-v1**
(`pendulum`, [docs/pendulum.md](docs/pendulum.md)), **MuJoCo Reacher-v5**
2-DOF robot arm (`reacher`, [docs/reacher.md](docs/reacher.md)), **MuJoCo
Hopper-v5** contact-rich 3-DOF biped (`hopper`,
[docs/hopper.md](docs/hopper.md)), **MuJoCo HalfCheetah-v5** 6-DOF
quadruped (`half_cheetah`, [docs/half_cheetah.md](docs/half_cheetah.md)),
**MuJoCo Walker2d-v5** 6-DOF unstable biped (`walker2d`,
[docs/walker2d.md](docs/walker2d.md)), **3D MuJoCo Ant-v5** 8-DOF 3D
quadruped (`ant`, [docs/ant.md](docs/ant.md)), **3D MuJoCo Humanoid-v5**
17-DOF 3D biped (`humanoid`, [docs/humanoid.md](docs/humanoid.md)), and
**3D MuJoCo Pusher-v5** 7-DOF 3D tabletop manipulation (`pusher`,
[docs/pusher.md](docs/pusher.md)), **8-DOF Franka Emika Panda** 100%-offline
industrial arm with actuated 2-finger parallel gripper, tabletop obstacle
avoidance, `SafetyShield`, `40 ms` latency, color-free 3D keypoints &
zero-PyTorch TCP/ROS 2 edge bridge (`franka_panda`,
[docs/franka_panda.md](docs/franka_panda.md)), and **12-DOF Unitree Go2**
100%-offline quadruped with onboard depth-camera obstacle locomotion, 12-ch RLS,
`20 ms` latency, `22 N` push recovery & zero-PyTorch / C99 edge runtime
(`unitree_go2`, [docs/unitree_go2.md](docs/unitree_go2.md)), and **16-DOF
Bimanual Dual-Franka Cooperative Handover** (`bimanual_franka`,
[docs/bimanual_franka.md](docs/bimanual_franka.md)) with 100%-offline
bidirectional pick-and-handover skill (`online_env_queries = 0`), RGB-D
`--source vision_edge` + language missions, dual `SafetyShield`, `9/10`
`Handover` / `5/5` `HardwareReal` / `5/5` closed-loop C99 deliveries, and
**11-DOF Mobile Manipulator** (`mobile_manipulator`,
[docs/mobile_manipulator.md](docs/mobile_manipulator.md)) uniting holonomic
obstacle-avoiding base navigation + mounted 7-DOF Franka arm whole-body
fetch-and-deliver (`online_env_queries = 0`), plus standalone zero-Python C99
robot firmware nodes ([examples/c99_franka_node.c](examples/c99_franka_node.c),
[examples/c99_go2_node.c](examples/c99_go2_node.c),
[examples/c99_bimanual_node.c](examples/c99_bimanual_node.c)) with `9.9 µs`
C99 online lifelong ODE refitting.

**What the project must be** is in
[docs/requirements.md](docs/requirements.md), in the project owner's words.
That page is the authority: where any other document or the code disagrees with
it, they are wrong and are corrected.

## Core thesis: two-stage distillation and the error rejection funnel

What distinguishes RetroAGI from standard RL (training directly in an expensive
real environment) and from pixel-level neural world models (still slow and hard
to randomize cleanly) is **using AI in the distillation step itself**:

1. **Stage 1 — Distill the real environment into a simplified block world:**
   From a short, bounded burst of exploratory interaction in the real
   environment, strip away irrelevant visual detail to automatically discover
   the underlying physics, entity dynamics, contact/goal rules, and reusable
   local motifs. Compile those rules into a plain-arithmetic **block world**
   optimized specifically for fast, cheap procedural data generation
   (**2,000× to 20,000× real-time**), never memorizing any real layout.
2. **Stage 2 — Distill bulk randomized experience into a 3-layer error rejection funnel:**
   Train a hierarchical agent inside randomized block worlds (wrapped with
   synthetic sensor and physics noise) so each deployed layer rejects a
   different class of error:
   - **Perception & belief (visual error rejection):** turns raw sensory frames
     or noisy sensors into clean platonic objects, tracks, and velocities —
     holding beliefs across brief occlusions and rejecting visual clutter.
   - **High-level policy (~2–5 Hz, strategic error rejection):** a deep outcome
     predictor (or small uncertainty ensemble) paired with a continuous
     risk-sensitive chooser. Consulted only between macro-skills, it evaluates
     every candidate move in one pass to reject traps, infeasible plans, and
     unsafe risks.
   - **Low-level controller (60–1000 Hz, numerical error rejection):** plain
     arithmetic only — **zero deep learning** — running every step in
     microseconds to execute the chosen skill, absorb timing and jitter errors,
     and passively adapt its internal dynamics model online from prediction
     residuals.

```mermaid
flowchart TB
    subgraph REAL["Real Environment (Game / Simulator / Robot)"]
        E["Raw Observations, Actions, Outcomes"]
    end

    subgraph S1["Stage 1: AI Distillation to Platonic Block Space"]
        W["World, Kinematics & Dynamics Distiller<br/>(discovers physics, entities, and local motifs)"]
        G["Procedural Block-World Generator<br/>(recombines motifs; never memorizes real layouts)"]
        W --> G
    end

    subgraph BLOCK["Simplified Block World (Fast Data Engine)"]
        S["Randomized Platonic Worlds (2,000x–20,000x real-time)<br/>+ Synthetic Sensor & Physics Domain Randomization"]
    end

    subgraph FUNNEL["Stage 2: Hierarchical Error Rejection Funnel (Deployed Agent)"]
        P["1. Perception & Belief<br/>(visual error rejection -> platonic state + uncertainty)"]
        O["2. High-Level Policy (~2–5 Hz)<br/>(strategic error rejection: outcome network + risk chooser)"]
        K["3. Low-Level Controller (60–1000 Hz)<br/>(numerical error rejection: plain arithmetic + online ID)"]
        P --> O --> K
        P --> K
    end

    E -. "bounded exploratory interaction" .-> W
    G --> S
    S -- "bulk snapshot-and-branch outcomes" --> O
    S -- "identified kinematics & dynamics priors" --> K
    E -- "deploy (zero-shot + passive online ID)" --> P
    K -- "actions every step" --> E
```

### Rules governing real-environment access

The real environment is never used for policy trial-and-error or memorizing
layouts ([docs/requirements.md](docs/requirements.md)):

1. **Perception:** real sensory frames may train perception models that map raw
   inputs into the platonic state space.
2. **Stage 1 world distillation:** bounded exploratory interaction may identify
   body kinematics, entity dynamics, and local reusable motifs for the fast
   block world (on designated building environments only, never held-out test
   environments).
3. **Evaluation & passive online ID:** once trained purely in randomized block
   worlds, the agent deploys zero-shot to score. Passive online dynamics
   adaptation from step-to-step prediction residuals is allowed; policy weights
   never update during real deployment.

## Framework architecture: choose and control

Every domain plugs into five interchangeable interfaces declared in
[retroagi/framework/interfaces.py](retroagi/framework/interfaces.py). Any part
can be swapped via `--use PART=NAME` without changing the framework.

```mermaid
flowchart LR
    W["World<br/>(Distilled Block World or Real Environment)"] --> S["State source<br/>(fast lookup or perception + belief)"]
    S -- "platonic state" --> C["Choice space<br/>(candidate macro-skills + care settings)"]
    C -- "candidates + state tokens" --> O["Outcome network / ensemble"]
    O -- "predicted risk, feasibility,<br/>progress, duration, uncertainty" --> H["Risk-sensitive chooser"]
    H -- "one macro-choice" --> K["Fast controller<br/>(plain arithmetic + online dynamics ID)"]
    S -- "state, every step" --> K
    K -- "low-level action, every step" --> W
    K -- "choice ended (event)" --> C
```

| Part | Interface / Module | What it reads | What it gives |
|---|---|---|---|
| **World & Practice** | `World`, `Practice` | low-level actions | next step outcome (`over`, `died`, `finished`), progress, score, and exact `snapshot()` / `restore()` in practice worlds |
| **State source** | `StateSource` | the world | the current platonic state (instant lookup in the block world; perception network + belief tracker in the real environment) |
| **Choice space** | `ChoiceSpace` | platonic state | the open candidate macro-choices (with any controller care/margin variants) and compact numeric token groups for the network |
| **Outcome network & Edge Runtime** | `framework/outcome_network.py`, `framework/edge_runtime.py`, `framework/export_edge.py` | state tokens and every candidate | in one forward pass, each candidate's predicted death risk, infeasibility, stuck probability, progress, duration, and (for ensembles) tail-risk uncertainty — exportable to bit-exact (`<3e-5`), zero-PyTorch pure-NumPy `.npz` edge bundles (`0.34–0.66 ms/pass`, `0` deadline misses) |
| **Language Conditioning, Motor Style & LLM Adapter** | `framework/language.py`, `framework/llm_adapter.py` ([docs/language.md](docs/language.md)) | natural-language instructions & multi-step missions | Option 1 Layer-0 constraint/goal/object compiler (`InstructionCompiler` + `LanguageGuidedChooser` with safety veto), Option 2 16-D `instruction` token group inside `OutcomeNetwork` / `edge_runtime.py`, Option 3 multi-step `MissionPlanner` + `MissionExecutor` grounded in Stage 2's physical risk oracle, Option 4 continuous 3-D motor style `(speed_gain, softness, clearance)` inside Layer 3 `fast_skill.json`, and zero-dependency Gemini/OpenAI/Ollama adapter (zero PyTorch at runtime) |
| **Chooser** | `framework/chooser.py` | predictions for all candidates | one macro-choice selected by a continuous risk-vs-progress trade-off (`mean + k * std` risk penalty) |
| **Controller & Fast Skills** | `Controller`, `framework/fast_skill.py` | active choice and state every step | one discrete or continuous low-level action every step in plain arithmetic or a tiny compiled pure-NumPy MLP (`< 0.01 ms/step`, zero deep learning) plus a completion event |
| **World, Vision & Lifelong ID** | `framework/world_distill.py`, `framework/lifelong.py`, `framework/online_id.py`, `framework/observed_dynamics.py`, `framework/self_motion.py` | exploratory transitions, raw RGB screens, and entity tracks | generic Stage 1 SINDy & hybrid contact-switched ODE discovery, unified raw-RGB pixel & combat/interaction/scrolling worlds, camera-only continuous kinematics (`discover_visual_kinematics`), surprise-triggered online Stage 1 refinement (`SurpriseMonitor` + ODE refiners), and pure-NumPy RLS online ID |

### Two-rate execution loop

The deep outcome model is consulted seldom (when a macro-skill finishes or
aborts); the plain-arithmetic controller acts every frame in between:

```mermaid
sequenceDiagram
    participant N as High-level policy (Outcome network + Chooser)
    participant K as Low-level controller (Plain arithmetic + Online ID)
    participant W as World (Block world or Real environment)
    N->>K: macro-choice + safety margin (step 0)
    K->>K: plan low-level trajectory using identified dynamics
    loop every step (microseconds/step, zero deep learning)
        W->>K: platonic state
        K->>K: update passive online dynamics & correct tracking error
        K->>W: low-level action
    end
    K->>N: skill ended (completed, goal reached, threat, or infeasible)
    N->>K: next macro-choice
```

## How the framework learns (no demonstrations, no fragile RL)

Policy training runs entirely inside the fast, randomized block world via
[framework/sampling.py](retroagi/framework/sampling.py) and
[framework/training.py](retroagi/framework/training.py):

1. **Snapshot-and-branch outcome sampling:** As an agent plays randomized
   practice worlds and short skill scenes, at every decision point the sampler
   saves an exact snapshot of the block world, rolls out **every candidate
   choice** through the fast controller, and records the true measured outcome
   (survival, infeasibility, stuck, progress, frames, score).
2. **Supervised outcome & uncertainty training:** One or more transformer
   outcome networks train supervised on those measured outcomes across millions
   of choices (optionally under synthetic sensor and physics noise,
   `--use sim=noisy`), separating kinematic feasibility from dynamic risk.
3. **Practice exam & zero-shot deployment:** Each round is scored on held-out
   random block worlds (`framework/practice.py`) before the finished agent is
   evaluated zero-shot on the real environment (`framework/play.py`,
   `framework/bench.py`).

```mermaid
flowchart TD
    A["Randomized block worlds & skill scenes<br/>(procedurally generated from distilled motifs)"] --> B["Play with current policy"]
    B --> C["At each decision: snapshot world,<br/>roll out every candidate choice,<br/>record exact measured outcomes"]
    C --> D["Train outcome network / ensemble<br/>on measured outcomes"]
    D --> E["Held-out block-world exam<br/>(unseen random seeds)"]
    E -- "next round (self-generated states)" --> B
    E --> F["Deploy zero-shot to real environment<br/>(score only + passive online ID)"]
```

## Domains and results (2026-12-10)

The exact same framework (`retroagi/framework/`, zero domain imports) is proven
end-to-end across **nineteen registered domains** plus **seven unseen zero-code
auto-onboarded environments** (26 total — see the technical whitepaper
[docs/paper.md](docs/paper.md), reproducible 19-domain multi-seed
benchmark snapshot in [docs/scorecard.md](docs/scorecard.md), empirical
synthesis in [docs/results.md](docs/results.md), and enforced architecture
boundaries in [scripts/tests/test_architecture.py](scripts/tests/test_architecture.py)):

![Raw RGB environments vs unsupervised discovered platonic block worlds](docs/assets/platonic_showcase.png)
*Top: live Atari RGB screens (`Breakout`, `Freeway`, `Space Invaders`, `Ms. Pac-Man`, `Asterix`, `Riverraid`). Bottom: discovered platonic block states extracted strictly from raw pixels (zero RAM, zero vision CNN).*

![Raw RGB camera frames vs discovered platonic continuous kinematics](docs/assets/camera_physics_showcase.png)
*Camera-only pixel-to-platonic continuous control (`Pendulum-v1`, overhead MuJoCo `Reacher-v5`, `CartPole-v1`): zero CNNs, zero ground-truth `obs` vector reads.*

![Hardware-grade 3-Layer Error Rejection Funnel: Franka Panda dual cameras + Unitree Go2 SlipperyPush + RLS & SafetyShield telemetry](docs/assets/robotics_funnel_showcase.png)
*100%-offline hardware-grade robotics (`online_env_queries = 0`): 7-DOF Franka Panda (`HardwareReal`, dual RGB cameras) + 12-DOF Unitree Go2 (`SlipperyPush`, `22 N` kicks) + live `SafetyShield` & 7/12-ch RLS telemetry.*

![Zero-PyTorch Language Mission Showcase: Franka v3 PickPlace lift-over-barrier, Franka v3 MultiObject, and Unitree Go2 depth-camera 3-step mission](docs/assets/language_mission_showcase.png)
*Zero-PyTorch language missions (`"torch" not in sys.modules`, `scripts/dev/run_language_mission.py`): Franka v3 100%-offline 2-finger `PickPlace` lift over red barrier (`10/10`, `19.0 cm` peak, `3.9 cm`), Franka v3 2-step `MultiObject` (`5/5` BOTH blue→green & amber→purple), and Go2 live `64×64` depth-camera 3-step mission.*

| Domain | Type | Stage 1: Distilled Block World | Compiled speed | Stage 2: Policy & zero-shot real transfer |
|---|---|---|---|---|
| **Super Mario Bros** ([docs/generalization.md](docs/generalization.md)) | 2D scrolling platformer (14+ entity types, partial observability) | Distilled from building levels `2-1`, `3-1`, `5-1` only (never `1-1`, `4-1`, `6-1`, `7-1`, `8-1`): body kinematics (`0.71 px` 16-frame error, `100%` within 4 px), 14 entity dynamics, 17 reusable local motifs + synthetic vision-noise DR (`--use sim=noisy`) | **131,935 fps** (`2,199×`) | Policy trained purely inside distilled Block SMB (`--use world=distilled --use dynamics=learned --use motion=learned`) finishes real NES **World 1-1: 8/8 (100%)** zero-shot from memory. Full domain-randomized ensemble finishes **2,041/2,400 (85.0%)** fresh practice plays, **31/64 (48.4%)** real memory (all 8 levels passed), and **22/64 (34.4%)** from raw screen vision (**1-1: 8/8**, **4-1** finished, **5-1: 4/8**, first-ever **8-1** vision pass). DAgger 46-D pure-NumPy jump skill + O(1) airborne guards (`--use controller=distilled`, `0.033 ms/jump`, `98.6%` feasibility, **zero search**) **finishes real NES World 1-1 `4/4` (100%)** (`3,161 px`, **`score 1,500`**, `3,670f`)! |
| **Atari 2600 Pong** ([docs/pong.md](docs/pong.md)) | Arcade game with hidden actuator lag & periodic opponent AI | Distilled in ~13s: walls, paddle zones, **21/21** bounce-angle offsets exact, hidden period-8 opponent rest cadence (`99.94%` exact ball, `100%` paddles & score); plus zero-RAM unsupervised raw-RGB entity discovery (`framework/world_distill.py`) | **310k–702k fps** (`5,100×–11,700×`) | Policy trained purely inside distilled Block Pong (`--use world=distilled`) shuts out real Atari Pong **21–0 in 4/4 memory, 4/4 vision, and 4/4 raw RGB pixels** (`--source pixels`, **zero RAM & zero vision CNN**). Adding the pure-NumPy compiled fast skill (`--use controller=distilled`, **`0.0093 ms/step`**, **zero rollout search**) still shuts out real Atari Pong **21–0 in 4/4 memory, 4/4 vision, and 4/4 raw pixels** (`8,198–8,216` frames). |
| **Atari 2600 Breakout** ([docs/breakout.md](docs/breakout.md)) | Visual arcade game with destructible `6×18` brick grid & horizontal paddle | Discovered purely from **360 raw RGB frames (`0.61s`, zero RAM)** via `discover_grid_layout`: exact walls (`x=[8, 152]`, `top=32`), paddle (`y=189`, `w=16`), destructible `6×18` brick band (`y=[57, 93]`), and ball speed (`v=(2.0, 2.0)`) | **613,453 fps** (`20,448×`) | Unified `framework/pipeline.py` (`71.15M choices/hr`, `50/50` return scenes): zero-shot real `ALE/Breakout-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero vision CNN)** survives **6/6** 4,000-frame games with **mean `380.0` (max `401.0`)** analytic and **mean `360.0` (max `385.0`)** with the compiled pure-NumPy fast skill (`0.0084 ms/step`, zero search). |
| **Atari 2600 Freeway** ([docs/freeway.md](docs/freeway.md)) | Multi-entity crossing game with **10 simultaneously moving traffic lanes** | Discovered purely from **360 raw RGB frames (`0.47s`, zero RAM)** via `discover_lane_layout`: all **10 lanes**, exact signed speeds (`[-0.33..-2.0, +2.0..+0.33]` px/step), car widths, and agent column/RGB | **209,913 fps** (`6,997×`) | Unified `framework/pipeline.py` (`30.92M choices/hr`, `death_auc = 0.9970`): zero-shot real `ALE/Freeway-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN)** scores **mean `16.8` (max `18.0`) crossings** across 6 full 4,096-frame games for **both** analytic and compiled pure-NumPy fast skill (`0.0082 ms/step`). |
| **Atari 2600 Space Invaders** ([docs/space_invaders.md](docs/space_invaders.md)) | Combat shooter with marching alien formation, shields & dual projectiles | Discovered purely from **260 raw RGB frames (`0.40s`, zero RAM)** via unified `discover_pixel_world()` (`combat_formation`): playfield `x=[31, 125]`, ship (`y=188`), shields (`y=166`), alien RGB & projectile separation | **212,897 fps** (`14,193×`) | Unified `framework/pipeline.py` (`31.50M choices/hr`, `death_auc = 0.907`, `39/50` dodge scenes): zero-shot real `ALE/SpaceInvaders-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN)** scores **mean `260.0` (max `515.0`)** analytic and **mean `173.3` (max `270.0`)** compiled fast skill. |
| **Atari 2600 Ms. Pac-Man** ([docs/ms_pacman.md](docs/ms_pacman.md)) | **2D 4-way maze** with pellets & **4 simultaneous pursuing ghosts** | Auto-classified & discovered purely from **raw RGB frames (`1.02s`, zero RAM)** via unified `discover_pixel_world()` (`topology=maze_2d, dof=2d_xy`): `366` walkable cells, `156` pellets, Ms. Pac-Man (`[210, 164, 74]`) & `4` ghost RGB clusters | **49,959 fps** (`3,331×`) | Unified `framework/pipeline.py` (`24.71M choices/hr`, `death_auc = 0.913`, `30/50` evade scenes): zero-shot real `ALE/MsPacman-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN)** across 6 diverse starts scores **mean `526.7` (max `1,030.0`)** analytic and **mean `658.3` (max `1,510.0`)** with its compiled pure-NumPy 2D fast skill (`0.0056–0.0095 ms/step`, `6/6` passed). |
| **Atari 2600 Asterix** ([docs/asterix.md](docs/asterix.md)) | **Zero-code-physics** 8-lane 2D hazard + collectible game | Learned strictly from **raw RGB + scalar `(reward, death)` events (`5.94s`, zero RAM)** via `discover_pixel_interactions()` + generic `CompiledInteractionWorld`: `8` lanes, agent (`[182, 182, 42]`), learned hazard vs collectible contact rules, **zero domain physics** | **314,553 fps** (`20,970×`) | Unified `framework/pipeline.py` (`7.41M choices/hr`, `death_auc = 0.883`, `36/50` practice, `34/50` dodge scenes): zero-shot real `ALE/Asterix-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN)** across 6 diverse starts scores **mean `550.0` (max `1,150.0`)** analytic and **mean `525.0` (max `650.0`)** compiled 2D fast skill (`0.0058–0.0148 ms/step`, `6/6` passed). |
| **Atari 2600 Riverraid** ([docs/riverraid.md](docs/riverraid.md)) | **Zero-code-physics scrolling** corridor, fuel & shooting game | Discovered strictly from **360 raw RGB frames (`1.40s`, zero RAM)** via `discover_scrolling_world()` + generic `CompiledScrollingWorld`: scrolling green riverbanks, blue water, `scroll_vy=5.0`, yellow jet, red fuel depots, **zero domain physics** | **85,018 fps** (`5,668×`) | Unified `framework/pipeline.py` (`28.15M choices/hr`, `33/50` dodge scenes): zero-shot real `ALE/Riverraid-v5` from **raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN)** across 6 diverse starts scores **mean `586.7` (max `660.0`)** analytic and **mean `1,081.7` (max `1,890.0`, `6/6` passed)** with its compiled pure-NumPy fast skill (`0.0065–0.0090 ms/step`). |
| **Gymnasium MountainCar-v0** ([docs/mountain_car.md](docs/mountain_car.md)) | Continuous nonlinear physics ODE (discrete thrust) | Distilled in 1.1s via shared SINDy (`framework/world_distill.py`): discovers `cos(3x)` ODE (`force=0.001000`, `grav=-0.002500`, `freq=3.0000`) to **`1.5 × 10^-8` error** over 50 open-loop steps + shared `online_id.py` RLS adaptation | **1,191,018 fps** (`19,850×`) | Trained in ~1 min (`100/100` exam): solves real `MountainCar-v0` zero-shot **150/150 (100%)** (50/50 standard, 50/50 noisy, 50/50 under `+25%` gravity / `-10%` motor force) and **20/20 (100%)** with `--use controller=distilled`. |
| **Gymnasium Pendulum-v1** ([docs/pendulum.md](docs/pendulum.md)) | Continuous-torque nonlinear ODE (`u ∈ [-2, +2]`, **camera-only `--source pixels`**) | Distilled in 0.06s via generic SINDy (`dy0 = +0.15*u0 +0.75*sin(1*x0)`, `1.49 × 10^-7` error) — and **from raw RGB camera frames alone** (`dy0 = +0.151*u0 + 0.755*sin(1*x0)`) + shared `online_id.py` RLS + `lifelong.py` | **1,267,781 fps** (`63,389×`) | Solves real `Pendulum-v1` zero-shot **150/150 (100%)** analytic, **149/150 (99.3%)** pure-NumPy fast skill (`0.0084 ms/step`), and **40/40 (100%)** **from camera RGB pixels alone (`--source pixels`, zero `obs`, zero CNN)**; `lifelong.py` recovers actuator polarity reversal `0/10 → 10/10` in `0.70s`. |
| **MuJoCo Reacher-v5** ([docs/reacher.md](docs/reacher.md)) | 2-DOF articulated robot arm (`u ∈ [-1, +1]^2`, **camera-only `--source pixels`**) | Distilled in 0.20s from 24 random MuJoCo episodes: discovers exact link lengths (`l1=0.10000`, `l2=0.11000`) and coupled 2-DOF manipulator dynamics (`0.1 mm` 1-step / `5.7 mm` 10-step tip error) + overhead visual kinematics + shared `MultiChannelRLS` | **175,589 fps** (`3,512×`) | Solves real MuJoCo `Reacher-v5` zero-shot **150/150 (100%)** analytic (`4.7–5.0 mm`), **146/150 (97.3%)** pure-NumPy fast skill (`0.0100 ms/step`), and **camera-only overhead RGB (`--source pixels`, zero `obs`, zero CNN)**: `13/15` (`4.0 mm`) analytic, **`14/15` (`4.9 mm`)** distilled, **`10/10` (`4.4 mm`)** Perturbed. |
| **MuJoCo Hopper-v5** ([docs/hopper.md](docs/hopper.md)) | Contact-rich unstable 3-DOF biped (`u ∈ [-1, +1]^3`, fatal falls) | Distilled in 0.28s–0.96s via `distill_hybrid_ode`: discovers separate flight (`mode=0`) and stance (`mode=1`) 11-D dynamics (`0.0004` 1-step / `0.0209` 10-step pose error), contact & fall thresholds, stance LQR gain `K`, and SAC-MBPO ballistic `leap_skill` (`0.0057 ms/step`, direct **`415.6`**) + 3-ch `MultiChannelRLS` | **79,737 fps** (`638×`) | Unified `framework/pipeline.py` (`death_auc=0.946`, `50/50` practice): zero-shot real MuJoCo `Hopper-v5` reaches reward **`298.9–330.5`** analytic and **`313.2–331.5`** compiled 3-DOF fast skill (`0.0063–0.0103 ms/step`) across Standard, Noisy, and Perturbed (`+25%` mass, `+35%` damping); ballistic `leap_skill` + stance-LQR reaches **`112.1` flight steps / max reward `519.1`**. |
| **MuJoCo HalfCheetah-v5** ([docs/half_cheetah.md](docs/half_cheetah.md)) | 6-DOF multi-contact quadruped (`u ∈ [-1, +1]^6`, 17-D obs) | Distilled via upgraded `framework/skill_distill.py` (7-model probabilistic Gaussian ensemble + SAC -> `0.0058 ms/step` pure-NumPy `sprint_skill`, mean **`+636.4`** / max **`+697.4`** in 250 steps) + `distill_hybrid_ode` (`0.24s`) + 6-ch `MultiChannelRLS` | **68,104 fps** (`3,405×`) | Unified `framework/pipeline.py` (`death_auc=0.99998`, **`50/50`** practice runs, **`47/50`** recovery scenes): zero-shot real MuJoCo `HalfCheetah-v5` reaches **`+437.0`** analytic / **`+475.0`** distilled (max `+594.8`) Standard, **`+484.0`** / **`+495.8`** Noisy, and **`+398.0`** / **`+356.3`** Perturbed (`+25%` mass, `+35%` damping). |
| **MuJoCo Walker2d-v5** ([docs/walker2d.md](docs/walker2d.md)) | **6-DOF unstable biped** (`u ∈ [-1, +1]^6`, 17-D obs, fatal falls) | Distilled via SAC-MBPO `framework/skill_distill.py` (`0.0056 ms/step` pure-NumPy `stride_skill`, `best_eval=397.7`) + `distill_hybrid_ode` (`0.39s`, flight/stance modes, `contact_z=1.212`) + 6-ch `MultiChannelRLS` | **62,853 fps** (`503×`) | Unified `framework/pipeline.py` (`death_auc=0.928`, `infeasible_right=1.000`): zero-shot real MuJoCo `Walker2d-v5` reaches **`371.5`** (max `407.0`) analytic / `310.1` (**`5/10` full 300-step finishes**) distilled Standard, **`357.1` / `356.7`** Noisy, and **`342.9` / `344.8`** Perturbed (`+25%` mass, `+35%` damping). |
| **3D MuJoCo Ant-v5** ([docs/ant.md](docs/ant.md)) | **3D 8-DOF quadruped** (`u ∈ [-1, +1]^8`, 27-D 3D kinematics + quaternion) | Distilled via upgraded SAC-MBPO `framework/skill_distill.py` (`0.0158 ms/step` pure-NumPy `stride_skill`, **`best_eval=486.8`**, **+95%**) + 3D `distill_hybrid_ode` + 8-ch `MultiChannelRLS` | **46,846–57,288 fps** (`2,342×–2,864×`) | Unified `framework/pipeline.py` (`100/100` practice runs, `100/100` recovery scenes): unified pure-NumPy 8-DOF fast skill (`0.0224 ms/step`) finishes **`26/30` (`87%`)** full 500-step real runs — Standard (**`+349.8` / `8/10`**, analytic max `+563.8`), Noisy (**`+377.1` / `9/10`**), and Perturbed (**`+367.7` / `9/10`** distilled, **`10/10`** analytic). |
| **3D MuJoCo Humanoid-v5** ([docs/humanoid.md](docs/humanoid.md)) | **3D 17-DOF biped** (`u ∈ [-0.4, +0.4]^17`, 45-D 3D kinematics + quaternion) | Distilled via short-horizon `H=3` SAC-MBPO `framework/skill_distill.py` (`0.0230 ms/step` pure-NumPy `stride_skill`, **`best_eval=503.1`**, **+68%**) + 3D `distill_hybrid_ode` + 17-ch `MultiChannelRLS` | **53,358 fps** (`800×`) | Unified `framework/pipeline.py` (`death_auc=0.947`, `61/100` recovery scenes): zero-shot real MuJoCo **beats standalone SAC-MBPO** (`510.4` → **`519.0 ± 51.3`**, max **`604.5`**) analytic and **`414.0`** (max **`622.2`**) distilled (`0.0235 ms/step`) Standard, **`473.4` / `391.3`** Noisy, and **`478.9` / `405.4`** under `+20%` mass / `+30%` damping + 17-ch RLS. |
| **3D MuJoCo Pusher-v5** ([docs/pusher.md](docs/pusher.md)) | **3D 7-DOF tabletop manipulation** (`u ∈ [-2, +2]^7`, 23-D arm + puck + goal) | Distilled via SAC-MBPO (`push_skill`, `best_eval=-40.5`) + contact-switched `distill_hybrid_ode` (`1.09s`, `0.15 m` contact radius) + 7-ch `MultiChannelRLS` | **64,618 fps** (`3,231×`) | Unified `framework/pipeline.py` (`death_auc=1.000`, `infeasible_right=1.000`): lifts **+17% above standalone SAC-MBPO** — Standard **`-33.8 ± 4.2`** (`-38.4` dist), Noisy **`-38.6`** (`-40.2` dist), Perturbed `+35%` m / `+40%` damp **`-37.0`** (`-40.9` dist, `0.0311 ms/step`). |
| **8-DOF Franka Emika Panda** ([docs/franka_panda.md](docs/franka_panda.md)) | **100%-offline 8-DOF arm + 2-finger gripper** (`40 ms` delay, tabletop barrier, `SafetyShield`, color-free 3D keypoints, zero-PyTorch edge bridge) | Distilled **100% offline (`online_queries=0`)** from `36.6k` omnidirectional `.npz` via `IQL-Chunk(K=4)` (`11.4s`) + 2-regime contact ODE + 7-ch `MultiChannelRLS` | **27,156 fps** (`543×`) | Zero-PyTorch edge funnel (`0` E-stops, `"torch" not in sys.modules`): **`10/10` (`100%`, `-13.2`, `6.3 cm`)** `HardwareReal`, **`9/10` (`-14.5`)** `HeavyPayload`, **`7/10`** `Standard`, **`4/10` vs `1/10` blind** (`4×`) on `ObstacleAvoid`; color-free 3D keypoints hold **`-36.5`** under `VisualShift`; TCP `--edge` **`0.73 ms` mean / `1.62 ms` max (`0` misses)**. |
| **12-DOF Unitree Go2** ([docs/unitree_go2.md](docs/unitree_go2.md)) | **100%-offline 12-DOF quadruped** (`20 ms` delay, **depth-cam obstacles**, `SafetyShield`, 12-ch RLS, `22 N` kicks, zero-PyTorch edge bridge) | Distilled **100% offline (`online_queries=0`)** from `15.7k` noisy `.npz` (`16.9%` log finish) via `IQL-Chunk(K=4)` (`9.9s`) + 2-regime ODE + 7-gait fast skill | **33,496 fps** (`670×`) | Zero-PyTorch edge funnel (`death_auc=0.994`): **`10/10` (`100%`, `288.5`, `+1.02 m` vs `4/10` blind)** `HardwareReal`, **`9/10` (`198.7` vs `0/10` blind)** `SlipperyPush` (`22 N` kicks), **`8/10` (`200.7` vs `5/10` blind)** `ObstacleCourse` (**`6/10`** onboard depth cam `--source vision`, `3 mm` accuracy), TCP `--edge` **`0.81 ms` mean / `3.74 ms` max (`0` misses)**. |
| **Zero-Code Auto-Onboarded** ([docs/results.md](docs/results.md)) | 7 unseen/camera envs (**`Swimmer-v5`**, **`InvertedDoublePendulum-v5`**, **`ALE/DemonAttack-v5`**, **`ALE/Phoenix-v5`**, **`ALE/Galaxian-v5`**, **`CartPole-v1 --camera`**, **`Pendulum-v1 --camera`** — **zero files** in `domains/`) | Automated via `framework/onboard.py --train [--camera]`: `AutoContinuousDomain`, `AutoPixelDomain`, & `AutoCameraDomain` | **155k–1.18M fps** | Zero-code end-to-end real eval: **`Swimmer-v5` `5/5` (`29.4±1.3`)**, **`InvertedDoublePendulum-v5` `129.1±31.4`**, **`DemonAttack-v5` `5/5` (`102.0`)**, **`Phoenix-v5` `5/5` (`606.0`, max `1,270`)**, **`Galaxian-v5` `4/5` (`792.0`, max `1,080`)**, **`CartPole-v1 --camera` `5/5` (`500.0±0.0`)**, **`Pendulum-v1 --camera` `5/5` (`-215.0`)**. |

## Roadmap status

Full design details and phase history are in [docs/roadmap.md](docs/roadmap.md).

| Phase | Goal | Status (2026-12-10) |
|---|---|---|
| **0. Reset the loop** | Freeze hand-patches; evaluate predictor and chooser changes offline on saved data in minutes | Done — fast offline evals & parallel benchmarks |
| **1. Fix decision-making** | Continuous risk-sensitive chooser, uncertainty ensemble, temporal tracks, feasibility loss | Done — calibrated tail risk & `85.0%` practice completion |
| **2. Close sim-to-real gap** | Domain randomization (`--use sim=noisy`), belief tracking across occlusions, exact background scroll, 1-frame sync | Done — real vision `1-1: 8/8`, `5-1: 4/8`, first `8-1` vision pass (`22/64` overall) + distilled SMB vision DR (`--use world=distilled --use sim=noisy`) |
| **3. Replace hand-written rules** | Learned online-adapting dynamics (`--use dynamics=learned`), shared pure-NumPy RLS (`framework/online_id.py`), passive self-motion ID, compiled fast skills (`framework/fast_skill.py`), SAC-MBPO skill distillation (`framework/skill_distill.py`) | Done — pure-NumPy compiled fast skills across **all 17/17 domains** (`0.005–0.033 ms/step`), including **SMB finishing real NES World 1-1 `4/4` (100%, `score 1,500`) with zero search** and matching/beating analytic controllers across Atari & MuJoCo |
| **4. Distill the block world** | Generic Stage 1 world distillers (`framework/world_distill.py`), self-supervised spatial-softmax keypoints (`framework/visual_keypoints.py`), 100×+ real-time compilation, unified raw-pixel discovery (`discover_pixel_world()`), learned contact rules (`CompiledInteractionWorld`) & scrolling shooter (`CompiledScrollingWorld`) | Proven across **7 Atari games** (`Pong`, `Breakout`, `Freeway`, `Space Invaders`, `Ms. Pac-Man`, **zero-code-physics `Asterix`**, and **scrolling `Riverraid`** — zero RAM, zero vision CNN), side-view MuJoCo visual keypoints (`R² = 0.857`, `>400k fps`), plus **SMB** (`0.71 px` 16f err, `131k fps`, `8/8` real 1-1 zero-shot) |
| **5. True generality test** | Unified `framework/pipeline.py`, zero-code `framework/onboard.py --train [--camera]`, 3D 17-DOF locomotion & 7-DOF manipulation, scrolling pixel worlds, SAC-MBPO skills, shared online ID & 17-domain multi-seed `scorecard.py` | Proven across **17 registered domains + 7 zero-code auto-onboarded envs (24 total)** ([docs/paper.md](docs/paper.md), [docs/scorecard.md](docs/scorecard.md), [docs/results.md](docs/results.md)) up to **17-DOF 3D `Humanoid-v5`** and **7-DOF `Pusher-v5`** with zero framework changes |

## Usage

Every framework command works across any registered domain via `--domain NAME`
and `--use PART=NAME`. See [docs/reproducibility.md](docs/reproducibility.md)
for a full walkthrough from a clean checkout.

```bash
# Zero-code end-to-end auto-onboarding on any unseen MuJoCo / Gym / ALE pixel / camera env
python -m retroagi.framework.onboard --env Swimmer-v5 --train
python -m retroagi.framework.onboard --env ALE/Galaxian-v5 --train
python -m retroagi.framework.onboard --env CartPole-v1 --camera --train

# Multi-world shared Transformer trunk pretraining & few-shot transfer
python -m retroagi.framework.pretrain --sources hopper=data/datasets/block_hopper/outcomes_hop_1_1 half_cheetah=data/datasets/block_half_cheetah/outcomes_cheetah_3_1 walker2d=data/datasets/block_walker2d/outcomes_walk_1_1 ant=data/datasets/block_ant/outcomes_ant_1_1 --target humanoid --target-data data/datasets/block_humanoid/outcomes_hum_1_1 --target-fresh data/datasets/block_humanoid/outcomes_fresh_hum_1_1

# Camera-only continuous control (zero ground-truth obs, zero CNN)
python -m retroagi.framework.play --domain pendulum --source pixels --model artifacts/block_pendulum/outcome_pend_1_1/outcome.pt
MUJOCO_GL=egl python -m retroagi.framework.play --domain reacher --source pixels --model artifacts/block_reacher/outcome_reach_1_1/outcome.pt

# Closed-loop lifelong surprise-triggered Stage 1 refinement benchmark
python scripts/dev/bench_lifelong.py

# Unified 17-domain multi-seed scorecard (mean ± std), visual showcase & animated GIF reel
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json
python scripts/dev/make_showcase.py
MUJOCO_GL=egl python scripts/dev/record_reel.py --domains breakout asterix riverraid walker2d pusher --frames 120 --controller distilled
MUJOCO_GL=egl python scripts/dev/bench_visual_keypoints.py --envs Hopper-v5 HalfCheetah-v5

# Unified end-to-end pipeline (Stage 1 distill -> Stage 2 sample/train/exam -> zero-shot real play)
python -m retroagi.framework.pipeline --domain ms_pacman --name pac_1 --distill --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Start --real-source pixels --real-runs 4 --real-frames 1500
python -m retroagi.framework.pipeline --domain freeway --name frw_1 --distill --rounds 1 --levels 250 --scenes 250 --steps 4000 --real-level Start --real-source pixels --real-runs 4 --real-frames 4000
python -m retroagi.framework.pipeline --domain breakout --name brk_1 --distill --rounds 1 --levels 200 --scenes 200 --steps 4000 --real-level Start --real-source pixels --real-runs 4 --real-frames 2000
python -m retroagi.framework.pipeline --domain hopper --use sim=noisy --name hop_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 300
python -m retroagi.framework.pipeline --domain reacher --use sim=noisy --name reach_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 60
python -m retroagi.framework.pipeline --domain pendulum --use sim=noisy --name pend_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 210

# Stage 1 standalone: distill a fast block world (+ compiled fast skill) from bounded interaction
python -m retroagi.domains.breakout.distill --output artifacts/breakout/distilled_world.json
python -m retroagi.domains.hopper.distill --output artifacts/hopper/distilled_world.json
python -m retroagi.domains.reacher.distill --output artifacts/reacher/distilled_world.json
python -m retroagi.domains.pendulum.distill --output artifacts/pendulum/distilled_world.json
python -m retroagi.domains.mountain_car.distill --output artifacts/mountain_car/distilled_world.json
python -m retroagi.domains.pong.distill --output artifacts/pong/distilled_world.json
python -m retroagi.domains.smb.distill --output artifacts/smb/distilled_world.json

# Identify entity dynamics priors from practice worlds (--use dynamics=learned)
python -m retroagi.framework.observed_dynamics --domain smb --output artifacts/block_smb/learned_dynamics.json

# Stage 2 standalone: sample, exam, and zero-shot play (zero-RAM pixels & compiled fast skills)
python -m retroagi.framework.sampling --domain mountain_car --use sim=noisy --levels 400 --scenes 400 --then 0 --output data/datasets/block_mountain_car/outcomes_mc
python -m retroagi.framework.practice --domain smb --levels 100 --first-seed 100000 --model data/outcome/outcome_sided_20261117.pt
python -m retroagi.framework.play --domain breakout --use controller=distilled --level Start --source pixels --runs 4 --frames 4000 --model artifacts/block_breakout/outcome_brk_1_1/outcome.pt
python -m retroagi.framework.play --domain pong --use world=distilled --use controller=distilled --level Start --source pixels --model data/outcome/outcome_pong1.pt
python -m retroagi.framework.play --domain hopper --use controller=distilled --level Perturbed --source memory --runs 4 --frames 300 --model artifacts/block_hopper/outcome_hop_1_1/outcome.pt
python -m retroagi.framework.play --domain reacher --use controller=distilled --level Standard --source memory --runs 4 --frames 60 --model artifacts/block_reacher/outcome_reach_1_1/outcome.pt
python -m retroagi.framework.play --domain pendulum --use controller=distilled --level Standard --source memory --runs 4 --frames 210 --model artifacts/block_pendulum/outcome_pend_1_1/outcome.pt
python -m retroagi.framework.play --domain smb --level Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt
python -m retroagi.framework.bench --domain smb --bench data/full_smb_obstacles/Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt

# Run the full test suite (all 17 domains, architecture guards, docs)
python -m pytest --ignore=scripts/tests/legacy scripts/tests
```

## Project layout

```text
retroagi/
  framework/                     # domain-agnostic core: imports zero domain code
    interfaces.py                # World, Practice, StateSource, ChoiceSpace, Controller (discrete & continuous)
    agent.py                     # two-rate loop: high-level decisions over frame-by-frame control
    world_distill.py             # SINDy & hybrid ODEs + discover_pixel_world() + CompiledInteractionWorld + CompiledScrollingWorld
    visual_keypoints.py          # Transporter-style self-supervised spatial-softmax visual keypoints -> >400k fps keypoint ODEs
    lifelong.py, pretrain.py     # surprise-triggered lifelong Stage 1 refinement & multi-world shared Transformer trunk pretraining
    skill_distill.py             # probabilistic Gaussian ensemble + SAC MBPO -> pure-NumPy CompiledSkillPolicy distiller
    offline_distill.py           # 100% offline return-weighted AWAC-MOPO distiller (online_env_queries = 0 from .npz logs)
    robot_bridge.py, hardware_adapters.py  # pure-NumPy SafetyShield, Franka FCI / Unitree SDK2 adapters, HILFaultChannel & TCP bridge
    edge_runtime.py, export_edge.py  # zero-PyTorch pure-NumPy OutcomeNetwork edge inference & .npz exporter (<3e-5 parity)
    export_c_edge.py, c_edge/    # 1000 Hz zero-GC C99/C++17 header-only runtime (retroagi_edge.h: VisionEdge, FK, L2, L3, Shield, RLS)
    vision_edge.py               # zero-PyTorch color-free & 4-ch RGB-D Spatial-Softmax 3D detector (1.46 ms/pair in C99)
    language.py, llm_adapter.py  # Options 1–4 zero-PyTorch language conditioning, motor style, mission oracle & Gemini/OpenAI/Ollama adapter
    onboard.py                   # zero-code Stage 1 (+ Stage 2 AutoContinuousDomain via --train) onboarding CLI
    online_id.py                 # pure-NumPy RecursiveLeastSquares & MultiChannelRLS online system identification
    fast_skill.py                # pure-NumPy compiled goal-conditioned fast skills (<0.035 ms/step, zero PyTorch)
    outcome_network.py           # transformer outcome predictor & heterogeneous uncertainty ensembles
    chooser.py                   # continuous risk-sensitive chooser (mean + k * std tail risk)
    observed_dynamics.py         # learned + online-adapting entity dynamics with uncertainty margins
    self_motion.py               # passive body-kinematics identification from interaction
    registry.py                  # pluggable domains (--domain NAME) & swappable parts (--use PART=NAME)
    pipeline.py, scorecard.py    # unified Stage 1+2 CLI & 17-domain multi-seed benchmark scorecard (zero domain imports)
    sampling.py, training.py     # snapshot-and-branch outcome collection & supervised training
    practice.py, bench.py, play.py   # held-out block-world exams, obstacle benches, zero-shot real runs
  domains/                       # concrete domain plugins behind framework/interfaces.py
    smb/                         # Super Mario Bros (NES emulator, perception, Block SMB, distilled world & DAgger fast skill)
    pong/                        # Atari 2600 Pong (emulator, vision/pixels/tracker, Block Pong & distilled world)
    breakout/                    # Atari 2600 Breakout (zero-RAM raw-RGB brick-grid discovery & compiled fast skill)
    freeway/                     # Atari 2600 Freeway (zero-RAM raw-RGB 10-lane traffic discovery & fast skill)
    space_invaders/              # Atari 2600 Space Invaders (zero-RAM marching formation & projectile discovery)
    ms_pacman/                   # Atari 2600 Ms. Pac-Man (zero-RAM 2D maze, pellets & 4-ghost pursuit discovery)
    asterix/                     # Atari 2600 Asterix (zero-code-physics 8-lane hazard/collectible via CompiledInteractionWorld)
    riverraid/                   # Atari 2600 Riverraid (zero-code-physics scrolling corridor/shooter via CompiledScrollingWorld)
    mountain_car/                # Gymnasium MountainCar-v0 (shared SINDy ODE, block world, RLS ID, fast skill)
    pendulum/                    # Gymnasium Pendulum-v1 (continuous torque, SINDy ODE, RLS ID, compiled fast skill)
    reacher/                     # MuJoCo Reacher-v5 (2-DOF robot arm, 2D continuous torques, MultiChannelRLS, fast skill)
    hopper/                      # MuJoCo Hopper-v5 (contact-rich 3-DOF biped, hybrid ODE, SAC-MBPO leap skill, 3-ch RLS)
    half_cheetah/                # MuJoCo HalfCheetah-v5 (6-DOF quadruped, SAC-MBPO sprint skill, 6-ch RLS, fast skill)
    walker2d/                    # MuJoCo Walker2d-v5 (6-DOF unstable biped, SAC-MBPO stride skill, 6-ch RLS, fast skill)
    ant/                         # 3D MuJoCo Ant-v5 (3D 8-DOF quadruped, quaternion hybrid ODE, SAC-MBPO stride skill, 8-ch RLS)
    humanoid/                    # 3D MuJoCo Humanoid-v5 (3D 17-DOF biped, 45-D hybrid ODE, SAC-MBPO skill, 17-ch RLS)
    pusher/                      # 3D MuJoCo Pusher-v5 (3D 7-DOF tabletop manipulation, contact-switched ODE, 7-ch RLS)
    franka_panda/                # 8-DOF Franka Emika Panda (100% offline IQL-Chunk, SafetyShield, 40ms latency, 4-ch RGB-D VisionEdge)
    unitree_go2/                 # 12-DOF Unitree Go2 quadruped (100% offline IQL-Chunk, 12-ch RLS, 20ms latency, 22 N push recovery)
    bimanual_franka/             # 16-DOF Bimanual Dual-Franka cooperative handover (100% offline, RGB-D vision_edge, dual SafetyShield)
    mobile_manipulator/          # 11-DOF Mobile Manipulator whole-body fetch-and-deliver (holonomic base + 7-DOF arm, online_q=0)
  legacy/                        # retired code, kept isolated; nothing above imports it
examples/
  c99_franka_node.c              # standalone Python-free 1000 Hz C99 Franka firmware (VisionEdge + FK + L2 + L3 + Shield + RLS)
  c99_go2_node.c                 # standalone Python-free 1000 Hz C99 Unitree Go2 firmware (L2 + 12-DOF L3 + Shield + 12-ch RLS)
  c99_bimanual_node.c            # standalone Python-free 1000 Hz C99 16-DOF Bimanual firmware (+ 9.9 us C99 lifelong ODE refiner)
scripts/
  tests/                         # unit tests, architecture boundary guards, and doc verification
  vit/, vision/                  # perception network training & evaluation tools
  dev/                           # measurement tools, scorecards, demo reel recorder (record_reel.py)
docs/
  requirements.md                # standing architectural requirements (authority)
  framework.md                   # interfaces, parts, and composition guide
  roadmap.md                     # two-stage distillation thesis & phase history
  generalization.md              # Super Mario Bros measurements & sim-to-real logs
  pong.md                        # Atari Pong, Stage 1 world distillation, zero-RAM pixels & zero-search fast skill
  breakout.md                    # Atari Breakout zero-RAM raw-RGB discovery & compiled fast-skill results
  freeway.md                     # Atari Freeway zero-RAM 10-lane multi-entity raw-RGB discovery results
  paper.md                       # Concise technical whitepaper synthesizing Two-Stage Distillation across all 24 envs
  scorecard.md                   # Reproducible 17-domain multi-seed (mean ± std) benchmark scorecard snapshot
  results.md                     # Cross-domain empirical synthesis, ablations, visual showcase & zero-code onboarding
  space_invaders.md              # Atari Space Invaders zero-RAM combat & projectile raw-RGB discovery results
  ms_pacman.md                   # Atari Ms. Pac-Man zero-RAM 2D maze & 4-ghost pursuit raw-RGB discovery results
  asterix.md                     # Atari Asterix zero-code-physics learned pixel interaction-rule results
  riverraid.md                   # Atari Riverraid zero-code-physics scrolling corridor & shooter results
  mountain_car.md                # Gymnasium MountainCar-v0 Phase 5 results
  pendulum.md                    # Gymnasium Pendulum-v1 continuous-torque & compiled fast-skill results
  reacher.md                     # MuJoCo Reacher-v5 2-DOF robot arm results
  hopper.md                      # MuJoCo Hopper-v5 hybrid contact robotics results
  half_cheetah.md                # MuJoCo HalfCheetah-v5 6-DOF SAC-MBPO skill & 6-ch RLS results
  walker2d.md                    # MuJoCo Walker2d-v5 6-DOF unstable bipedal locomotion results
  ant.md                         # 3D MuJoCo Ant-v5 8-DOF 3D quadruped locomotion results
  humanoid.md                    # 3D MuJoCo Humanoid-v5 17-DOF 3D bipedal humanoid results
  pusher.md                      # 3D MuJoCo Pusher-v5 7-DOF 3D tabletop manipulation results
  franka_panda.md                # 8-DOF Franka Emika Panda 100%-offline IQL-Chunk, 4-ch RGB-D VisionEdge, PickPlace/MultiObject & SafetyShield
  unitree_go2.md                 # 12-DOF Unitree Go2 quadruped 100%-offline IQL-Chunk, DepthCam, 12-ch RLS & SlipperyPush recovery
  bimanual_franka.md             # 16-DOF Bimanual Dual-Franka cooperative handover (RGB-D vision_edge, language, closed-loop C99)
  mobile_manipulator.md          # 11-DOF Mobile Manipulator whole-body fetch-and-deliver (holonomic base + 7-DOF arm, online_q=0)
  language.md                    # Options 1–4 zero-PyTorch language conditioning, motor style, LLM adapter & operator console
  hardware_readiness.md          # Drop-in Franka FCI / Unitree SDK2 adapters, Python-free C99 firmware, HIL stress & bring-up checklist
CHANGELOG.md                     # Release history from v1.0.0 through v1.7.0
```

## Supported platforms

Linux x86-64 and macOS Apple Silicon, Python 3.12 to 3.14, PyTorch with CUDA or
Apple Metal when present (CPU-only execution is fully supported). See the
[compatibility matrix](docs/compatibility.md) before creating an environment.
NES/Pong emulator domains require ROMs imported into `stable-retro`
([docs/full-smb-content.md](docs/full-smb-content.md)); `mountain_car` and
`pendulum` run out of the box with `gymnasium`, `reacher`, `hopper`, and
`half_cheetah`, `walker2d`, `ant`, `humanoid`, `pusher`, `franka_panda`, `unitree_go2`, `bimanual_franka`, and `mobile_manipulator` use `mujoco`, and `breakout`,
`freeway`, `space_invaders`, `ms_pacman`, `asterix`, and `riverraid` use
`ale-py`.
