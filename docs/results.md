# Cross-Domain Empirical Synthesis & Ablations

RetroAGI validates a single **two-stage distillation and three-layer error
rejection funnel** across **16 registered domains** plus **2 zero-code
auto-onboarded environments** (`InvertedDoublePendulum-v5` and `Swimmer-v5`,
trained end-to-end with zero files under `retroagi/domains/`) — all sharing one
domain-agnostic core (`retroagi/framework/`, zero domain imports, enforced by
[test_architecture.py](../scripts/tests/test_architecture.py)).

## Visual Distillation Showcase (Zero RAM, Zero Vision CNN)

Top row: real Atari 2600 RGB screens (`Breakout`, `Freeway`, `Space Invaders`,
`Ms. Pac-Man`, `Asterix`, `Riverraid`). Bottom row: live platonic block state
extracted strictly from raw RGB pixels via
[world_distill.py](../retroagi/framework/world_distill.py) (`discover_pixel_world`,
`discover_pixel_interactions`, and `discover_scrolling_world`) — **zero RAM
reads and zero trained vision CNNs**:

![Raw RGB environments vs unsupervised discovered platonic block worlds](assets/platonic_showcase.png)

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
| `Ant-v5` (3D 8-DOF quadruped, 10 eps) | — | **`+82.3` Standard / `+145.4` (`7/10` fin) Perturbed** | New |
| `Humanoid-v5` (3D 17-DOF biped, 10 eps) | — | **`365.3`** (max **`479.0`**; lifts `+22%` over `299.4` standalone) | New |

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
  **World 1-1 `4/4` (100%)** (`3,161 px`, `score 1,000`, `2,965f`) with **zero
  rollout search** in the low-level controller.

### 4. Passive Online System Identification (`framework/online_id.py`)

Under unmodeled real-world physical perturbations (`+20–50%` body mass,
`+30–40%` joint damping, `+25–30%` gravity, zero policy weight updates),
passive `RecursiveLeastSquares` and `MultiChannelRLS` (1 to 17 simultaneous
torque channels) maintain zero-shot transfer across `MountainCar` (`50/50`),
`Pendulum` (`50/50`), `Reacher` (`50/50`, `4.8 mm`), `Hopper` (`316.0`),
`HalfCheetah` (`+398.0`), `Walker2d` (`344.8`), `Ant` (`+145.4`, `7/10`
finished), and 17-DOF `Humanoid` (`363.7`).

### 5. Zero-Code End-to-End Auto-Onboarding (`framework/onboard.py --train`)

Running `python -m retroagi.framework.onboard --env <ID> --train` with **zero
files under `retroagi/domains/`** automatically compiles an in-memory
`AutoContinuousDomain`, samples and trains a Stage 2 `OutcomeNetwork`, and
deploys zero-shot to unseen MuJoCo environments:

| Unseen environment (zero files in `retroagi/domains/`) | Stage 1 speed | Stage 2 time | Zero-shot real MuJoCo result (5 eps) |
|---|---:|---:|---|
| `InvertedDoublePendulum-v5` | `1,183,333 fps` | `7.1s` | mean **`129.1 ± 31.4`** · max **`185.3`** |
| `Swimmer-v5` | `1,128,448 fps` | `7.8s` | **`5/5` finished** · mean **`29.4 ± 1.3`** · max **`30.6`** |

See [scorecard.md](scorecard.md) for the live 16-domain multi-seed (`mean ± std`)
reproducible benchmark table.
