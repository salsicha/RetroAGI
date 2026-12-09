# RetroAGI

A **domain-agnostic autonomous intelligence and sim-to-real framework** for
environments where an agent must work **zero-shot** in the real world without
learning by trial and error there (such as robotics, or games standing in for a
robot's real situation).

The framework (`retroagi/framework/`) imports **zero domain code** and composes
interchangeable models and adaptive controllers through declared interfaces
([the framework](docs/framework.md)). Any environment plugs in as a domain
module (`--domain NAME`, with swappable components via `--use PART=NAME`). It
is currently proven end-to-end across three structurally different domains:
**Super Mario Bros** (`smb`, [docs/generalization.md](docs/generalization.md)),
**Atari 2600 Pong** (`pong`, [docs/pong.md](docs/pong.md)), and **Gymnasium
MountainCar-v0** (`mountain_car`, [docs/mountain_car.md](docs/mountain_car.md)).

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
| **Outcome network** | `framework/outcome_network.py` | state tokens and every candidate | in one forward pass, each candidate's predicted death risk, infeasibility, stuck probability, progress, duration, and (for ensembles) tail-risk uncertainty |
| **Chooser** | `framework/chooser.py` | predictions for all candidates | one macro-choice selected by a continuous risk-vs-progress trade-off (`mean + k * std` risk penalty) |
| **Controller** | `Controller` | active choice and state every step | one low-level action every frame in plain arithmetic (zero deep learning) plus a completion event when the skill finishes or aborts |
| **System ID** | `framework/observed_dynamics.py`, `framework/self_motion.py` | observed entity tracks and `(state, action)` trajectories | identified body kinematics, entity dynamics, and prediction-error safety pads — learned passively and updated online |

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

## Domains and results (2026-12-08)

The exact same framework (`retroagi/framework/`, zero domain imports) is proven
end-to-end across **three structurally different domains** (127 passing tests,
enforced architecture boundaries in
[scripts/tests/test_architecture.py](scripts/tests/test_architecture.py)):

| Domain | Type | Stage 1: Distilled Block World | Compiled speed | Stage 2: Policy & zero-shot real transfer |
|---|---|---|---|---|
| **Super Mario Bros** ([docs/generalization.md](docs/generalization.md)) | 2D scrolling platformer (14+ entity types, partial observability) | Distilled from building levels `2-1`, `3-1`, `5-1` only (never `1-1`, `4-1`, `6-1`, `7-1`, `8-1`): body kinematics (`0.71 px` 16-frame error, `100%` within 4 px), 14 entity dynamics, 17 reusable local motifs | **131,935 fps** (`2,199×`) | Policy trained purely inside distilled Block SMB (`--use world=distilled --use dynamics=learned --use motion=learned`) finishes real NES **World 1-1: 8/8 (100%)** zero-shot from memory. Full domain-randomized ensemble finishes **2,041/2,400 (85.0%)** fresh practice plays, **31/64 (48.4%)** real memory (all 8 levels passed), and **22/64 (34.4%)** from raw screen vision (**1-1: 8/8**, **5-1: 4/8**, first-ever **8-1** vision pass). |
| **Atari 2600 Pong** ([docs/pong.md](docs/pong.md)) | Arcade game with hidden actuator lag & periodic opponent AI | Distilled in ~13s: walls, paddle zones, **21/21** bounce-angle offsets exact, hidden period-8 opponent rest cadence (`99.94%` exact ball, `100%` paddles & score); plus zero-RAM unsupervised raw-pixel entity discovery | **310k–702k fps** (`5,100×–11,700×`) | Policy trained purely inside distilled Block Pong (`--use world=distilled`, ~3 min) passes **100/100** exam points & scenes and shuts out real Atari Pong **21–0 in 4/4 plays from memory** and **4/4 from raw screen vision**. |
| **Gymnasium MountainCar-v0** ([docs/mountain_car.md](docs/mountain_car.md)) | Continuous nonlinear physics ODE (momentum pumping required) | Distilled in 1.1s from 3,432 exploratory steps: discovers nonlinear `cos(3x)` ODE (`force=0.001000`, `grav=-0.002500`, `freq=3.0000`) to **`1.5 × 10^-8` error** over 50 open-loop steps + 2×2 RLS passive online adaptation | **1,191,018 fps** (`19,850×`) | Trained in ~1 min using the distilled ODE's Hamiltonian energy (`100/100` exam levels & scenes): solves real Gymnasium `MountainCar-v0` zero-shot **50/50 (100%) standard** (120.1 steps), **50/50 (100%) noisy sensors** (131.8 steps), and **50/50 (100%) under +25% gravity / -10% motor force** (139.1 steps). |

## Roadmap status

Full design details and phase history are in [docs/roadmap.md](docs/roadmap.md).

| Phase | Goal | Status (2026-12-08) |
|---|---|---|
| **0. Reset the loop** | Freeze hand-patches; evaluate predictor and chooser changes offline on saved data in minutes | Done — fast offline evals & parallel benchmarks |
| **1. Fix decision-making** | Continuous risk-sensitive chooser, uncertainty ensemble, temporal tracks, feasibility loss | Done — calibrated tail risk & `85.0%` practice completion |
| **2. Close sim-to-real gap** | Domain randomization (`--use sim=noisy`), belief tracking across occlusions, exact background scroll, 1-frame sync | Done — real vision `1-1: 8/8`, `5-1: 4/8`, first `8-1` vision pass (`22/64` overall) |
| **3. Replace hand-written rules** | Learned online-adapting dynamics (`--use dynamics=learned`) + uncertainty pads, passive self-motion ID (`--use motion=learned`) | Done — `309/400` practice, `27/64` real SMB (`1-1: 8/8`, `8-1: 1/8`) with zero hand-coded enemy rules |
| **4. Distill the block world** | Stage 1 AI world distillation compiled for 100×+ real-time speed + zero-shot policy transfer | Proven on **Pong** (`21–0` 4/4 memory & vision) and **SMB** (`0.71 px` 16f err, `131k fps`, `8/8` real 1-1 zero-shot) |
| **5. True generality test** | Full distilled pipeline on a third unseen continuous-physics domain with zero framework edits | Proven on **Gymnasium MountainCar-v0** (`1.5e-8` ODE err, `1.19M fps`, **150/150** zero-shot across standard, noisy & perturbed physics) |

## Usage

Every framework command works across any registered domain via `--domain NAME`
and `--use PART=NAME`. See [docs/reproducibility.md](docs/reproducibility.md)
for a full walkthrough from a clean checkout.

```bash
# Stage 1: distill a fast block world from bounded interaction
python -m retroagi.domains.mountain_car.distill --output artifacts/mountain_car/distilled_world.json
python -m retroagi.domains.pong.distill --output artifacts/pong/distilled_world.json
python -m retroagi.domains.smb.distill --output artifacts/smb/distilled_world.json

# Identify entity dynamics priors from practice worlds (--use dynamics=learned)
python -m retroagi.framework.observed_dynamics --domain smb --output artifacts/block_smb/learned_dynamics.json

# Stage 2: sample outcomes, train an outcome network, exam in block world, and deploy zero-shot
python -m retroagi.framework.sampling --domain mountain_car --use sim=noisy --levels 400 --scenes 400 --then 0 --output data/datasets/block_mountain_car/outcomes_mc
python -m retroagi.framework.practice --domain smb --levels 100 --first-seed 100000 --model data/outcome/outcome_sided_20261117.pt
python -m retroagi.framework.play --domain pong --level Start --source vision --model data/outcome/outcome_pong1.pt
python -m retroagi.framework.play --domain smb --level Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt
python -m retroagi.framework.bench --domain smb --bench data/full_smb_obstacles/Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt

# Multi-round training helper (works with DOMAIN=smb, DOMAIN=pong, or DOMAIN=mountain_car)
DOMAIN=pong scripts/learn_in_block_smb.sh NAME

# Run the full test suite (all 3 domains, architecture guards, docs)
python -m pytest scripts/tests
```

## Project layout

```text
retroagi/
  framework/                     # domain-agnostic core: imports zero domain code
    interfaces.py                # World, Practice, StateSource, ChoiceSpace, Controller, Dynamics
    agent.py                     # two-rate loop: high-level decisions over frame-by-frame control
    outcome_network.py           # transformer outcome predictor & heterogeneous uncertainty ensembles
    chooser.py                   # continuous risk-sensitive chooser (mean + k * std tail risk)
    observed_dynamics.py         # learned + online-adapting entity dynamics with uncertainty margins
    self_motion.py               # passive body-kinematics identification from interaction
    registry.py                  # pluggable domains (--domain NAME) & swappable parts (--use PART=NAME)
    sampling.py, training.py     # snapshot-and-branch outcome collection & supervised training
    practice.py, bench.py, play.py   # held-out block-world exams, obstacle benches, zero-shot real runs
  domains/                       # concrete domain plugins behind framework/interfaces.py
    smb/                         # Super Mario Bros (NES emulator, perception, Block SMB & distilled world)
    pong/                        # Atari 2600 Pong (emulator, vision/tracker, Block Pong & distilled world)
    mountain_car/                # Gymnasium MountainCar-v0 (ODE distiller, block world, 2x2 RLS online ID)
  legacy/                        # retired code, kept isolated; nothing above imports it
scripts/
  tests/                         # unit tests, architecture boundary guards, and doc verification
  vit/, vision/                  # perception network training & evaluation tools
  dev/                           # measurement tools, scorecards, and diagnostics
docs/
  requirements.md                # standing architectural requirements (authority)
  framework.md                   # interfaces, parts, and composition guide
  roadmap.md                     # two-stage distillation thesis & phase history
  generalization.md              # Super Mario Bros measurements & sim-to-real logs
  pong.md                        # Atari Pong & Stage 1 world distillation results
  mountain_car.md                # Gymnasium MountainCar-v0 Phase 5 results
```

## Supported platforms

Linux x86-64 and macOS Apple Silicon, Python 3.12 to 3.14, PyTorch with CUDA or
Apple Metal when present (CPU-only execution is fully supported). See the
[compatibility matrix](docs/compatibility.md) before creating an environment.
Emulator domains require ROMs imported into `stable-retro`
([docs/full-smb-content.md](docs/full-smb-content.md)); `mountain_car` runs out
of the box with `gymnasium`.
