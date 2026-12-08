# RetroAGI

A Super Mario Bros agent that learns to play in a fast, cheap stand-in for
the game. It meets the real game only after it has been trained, and it
plays the real game from the screen's picture alone. The game stands in for
a robot's real situation, where nothing can be trained by trial and error.

The project is a game-neutral framework (`retroagi/framework`) with Super
Mario Bros as its first domain (`retroagi/domains/smb`), Pong as its second
(`retroagi/domains/pong`, [docs/pong.md](docs/pong.md)), and Gymnasium
Mountain Car as its third continuous-physics domain
(`retroagi/domains/mountain_car`, [docs/mountain_car.md](docs/mountain_car.md)).
It is built from an adaptive controller and interchangeable models, composed
through declared interfaces ([the framework](docs/framework.md)).

Its core thesis is a **two-stage distillation and error rejection funnel**
([the roadmap](docs/roadmap.md)):

1. **Stage 1 — AI distillation from the full environment into a simplified block world:**
   Instead of training directly in an expensive real environment or relying on a
   slow pixel-prediction world model, RetroAGI spends a short burst of bounded
   exploratory play in the real environment to automatically discover its
   underlying physics, entities, and reusable building blocks. It compiles those
   rules into a stripped-down, plain-arithmetic **block world** optimized for
   ultra-fast procedural data generation (**2,000× to 20,000× real-time**),
   never memorizing any real level layout.
2. **Stage 2 — Policy distillation into a 3-layer error rejection funnel:**
   Massive randomized experience generated inside that cheap block world (with
   synthetic perception and physics noise) is distilled into a deployed agent
   where each layer absorbs a different class of error:
   - **Perception & belief (visual error rejection):** maps raw pixels or
     noisy sensors into clean platonic objects, tracks, and velocities — holding
     beliefs across brief occlusions and correcting camera scroll drift.
   - **High-level policy (~2–5 Hz, strategic error rejection):** a transformer
     outcome network (or small ensemble for tail-risk uncertainty) paired with a
     continuous risk-sensitive chooser. Consulted only once every ~25 frames, it
     evaluates all candidate macro-moves in one forward pass and rejects traps,
     infeasible plans, and unsafe risks.
   - **Low-level controller (60–1000 Hz, numerical error rejection):** plain
     arithmetic only — zero deep learning — running every frame in microseconds
     to absorb timing, physics, and perception-jitter errors while passively
     adapting its internal dynamics model online from prediction residuals.

**What the project must be** is in
[docs/requirements.md](docs/requirements.md), in the project owner's words.
That page is the authority: where any other document or the code disagrees
with it, they are wrong and are corrected.

## The real game and Block SMB

Block SMB is a simulator that copies how the game behaves: Mario's motion,
each enemy's rules, the pieces levels are made of and their sizes. It is
drawn as plain blocks and loads none of the game's pictures, levels or
program. Everything that decides and controls learns there.

```mermaid
flowchart LR
    subgraph REAL["The real game (emulator)"]
        G[Frames and memory]
    end
    subgraph SIM["Block SMB (simulator)"]
        R["Random levels and skill scenes,<br/>drawn from the game's pieces"]
    end
    G -- "1. frames and labels from memory" --> V[Vision network]
    G -- "2. measured: how things move,<br/>what levels are made of" --> R
    R -- "outcomes of every choice,<br/>played from saved states" --> P["The policy:<br/>outcome network, chooser, controller"]
    P -- "3. scored, nothing learned" --> G
    V -. "what is on the screen" .-> P
```

The real game is used for three things only:

1. **To train seeing.** The vision network learns from the game's frames,
   labelled from its memory.
2. **To measure how the game behaves**, so that Block SMB behaves the same.
   Things are read from the game's memory while Mario is flown through a
   level or held still beside an enemy.
3. **To score the finished agent.** Nothing learns while it plays, and a
   failure there is only ever turned into the question "what does Block
   SMB lack?".

No model learns a real level's layout. Every practice world is drawn at
random from the game's pieces. The levels scored on (Worlds 1-1, 4-1, 6-1,
7-1 and 8-1) are not even read for building Block SMB.

## The design: choose and control

The agent has five parts, each behind an interface in
`retroagi/framework/interfaces.py`, so any one can be exchanged for
another that answers the same question.

```mermaid
flowchart LR
    W[World:<br/>Block SMB or the real game] --> S[State source]
    S -- "Mario, solids, enemies, items" --> C[Choice space]
    C -- "candidate choices,<br/>each bold, usual or careful" --> O[Outcome network]
    O -- "each candidate's<br/>predicted outcome" --> H[Chooser]
    H -- "one choice" --> K[Controller]
    S -- "the state, every frame" --> K
    K -- "buttons, every frame" --> W
    K -- "the choice has ended" --> C
```

| Part | What it reads | What it gives |
|---|---|---|
| **State source** | the world | where Mario, the solids, the enemies and the items are. In Block SMB a lookup in the simulator; in the real game from the vision network (`domains/smb/perception/`) |
| **Choice space** (`domains/smb/choices.py`) | the state | what can be done now: jump onto a thing, stomp or pass an enemy, run to a place, wait, bump a block, collect an item. Each comes in several ways of being carried out (bold, usual, careful, and in the wide menu two more: how wide a berth enemies get, how long a landing must stay clear of them, how soon a coming enemy ends a run). The menu of choices is kept with the network learned on it (`--use menu=wide`) |
| **Outcome network** (`framework/outcome_network.py`) | the state and every candidate | in one pass, for every candidate: the chance of dying, of being infeasible, of getting stuck, of reaching the flag with it; the progress, frames and points; and, given the candidate, how the level ends: the chance the flag is reached and the frames lost after it on the way (frames to the flag less the distance at a steady 1.6 pixels a frame), as a part for the screen and a part for the candidate |
| **Chooser** (`framework/chooser.py`) | the predictions | one choice: the best chance of reaching the flag (within 2% of it), then the fewest frames lost on the way to it, the candidate's own (its frames less its progress at the pace) and after it (the fewest frames to it: the distance left is the same whatever is chosen), a point worth some frames when points count. For a network trained before it gave the level's end, fixed priorities: don't die, progress to the right, get coins and power-ups |
| **Controller** (`domains/smb/controller.py`, `planner.py`) | the choice, and the state every frame | the buttons each frame. It plans the jump (run-up, how long the button is held) with Mario's motion as the game computes it, plans again before takeoff, corrects in the air, and says how the choice ended |

The deep model is consulted seldom; the controller runs every frame
between decisions, with no network inside it:

```mermaid
sequenceDiagram
    participant N as Outcome network and chooser
    participant K as Controller
    participant W as World
    N->>K: a choice (frame 0), e.g. jump onto the pipe, careful
    K->>K: plan the jump: run-up frames, how long A is held
    loop every frame, about 25 of them
        W->>K: the state
        K->>W: the buttons
    end
    K->>N: the choice has ended: landed, stomped, arrived, a threat, infeasible
    N->>K: the next choice
```

| Measured on one processor core | Time |
|---|---|
| The controller, each frame | 0.03 to 0.05 ms |
| The controller, planning a jump | 0.7 to 1.0 ms, once a choice |
| The outcome network, one decision | 1.4 ms (2.3 on the GPU), once a choice |
| Vision in the real game, each frame | 4 ms |
| Block SMB, a step and a state lookup | 0.09 ms |

The whole agent plays Block SMB 70 to 105 times faster than the game's 60
frames a second, so training data is cheap.

## How the outcome network learns

It learns from outcomes measured, not from a teacher. At states the agent
reaches in Block SMB, every candidate choice is played out from a saved
copy of the world by the controller, and what happened is recorded.

How the level ends after a choice cannot be played out for every
candidate: that would mean playing each to the flag. Where a candidate
leaves Mario alive, play goes on from there for 8 more choices, made by
the chooser whose play is being sampled, and what they come to is
recorded; the state they reach is kept, with the candidates open there and
the one the same chooser takes there. In training, a copy of the network
says how the level ends after that choice, and the candidate's end is
that: its chance of the flag, and the frames lost after the candidate,
those of the 8 choices and those after them. Where the choice taken there
is none of the candidates (the hand-written chooser's mostly are not),
only what the 8 choices really came to teaches the end. A candidate after
which Mario dies, by it or in the 8 choices, never reaches the flag; one
that reached it loses nothing after it. (Bootstrapped from the
best-looking of the some thirty candidates there instead, the guesses ran
ever more hopeful: the best of thirty uncertain guesses is too good,
nothing bounds it, and each refresh of the copy added to it, by thousands
of frames once the 8 choices were played on first.) Time is counted as frames lost against a steady pace
because how far the flag is cannot be seen: asked for the frames to the
flag, the network guessed about the same everywhere, and the shortest
choice, a wait, won again and again. A candidate's own frames lost come
from its own predicted frames and progress; the network gives only those
after it, as one part for the screen, the same for every candidate, and a
small part for each candidate. Asked for each candidate's whole frames
lost, some 500 guessed some 50 wrong, it could not tell a run ahead from a
run back, which differ by a few tens, and Mario stepped back and forth
until the time ran out. Each refresh of the copy carries the guess nine
choices further ahead. The levels are random, so what is learned is how a level
goes on from such a place, never a real level's layout.

```mermaid
flowchart TD
    A["Fresh random levels and skill scenes<br/>(drawn from the game's pieces)"] --> B[Play them with the present agent]
    B --> C["At each decision: save the world,<br/>play every candidate from the save,<br/>record how each ended<br/>and where it left Mario"]
    C --> D[Train the outcome network on all the outcomes so far]
    D --> E["The Block SMB exam:<br/>worlds never trained on"]
    E -- next round --> B
    E --> F["Scored once on the real game<br/>(nothing learned there)"]
```

A skill scene is a short world that calls for one skill (a gap, a
springboard, a fire bar, a Hammer Bro); a random level strings the game's
pieces together at the spacings measured in the game.

## What Block SMB has of the game

Each thing was measured in the game's memory, in levels not scored on:

- Goombas, green and red Koopa Troopas and their shells, Buzzy Beetles,
  hopping and flying Paratroopas, piranha plants;
- Hammer Bros, Lakitu and his Spinies, Bullet Bills and their cannons,
  Bullet Bill and Cheep Cheep frenzies;
- question blocks, bricks, mushrooms and big Mario;
- lifts across, up and down, falling, looping and on a rope, springboards;
- castle fire bars and lava fireballs, Bowser on his bridge, his flames and his hammers;
- pipes, staircases, pits, bridges, the sky levels' ledges, and blocks invisible until hit.

Still missing: water levels.
[How general is it?](docs/generalization.md) has every measurement.

## Where it stands (2026-12-08)

The exact same domain-agnostic framework (`retroagi/framework/`, importing zero
domain code) has now been proven end-to-end across **three structurally
different domains** — a 2D scrolling platformer, an Atari arcade game, and a
continuous nonlinear physics control environment (127 passing tests):

| Domain | Stage 1: Distilled Block World | Compiled speed | Stage 2: Policy & zero-shot real transfer |
|---|---|---|---|
| **Super Mario Bros** ([generalization.md](docs/generalization.md)) | Distilled from building levels `2-1`, `3-1`, `5-1` only (never `1-1`, `4-1`, `6-1`, `7-1`, `8-1`): Mario kinematics (`0.71 px` 16-frame error, `100%` within 4 px), 14 entity dynamics, 17 reusable local terrain motifs | **131,935 fps** (`2,199×`) | Policy trained purely inside `DistilledBlockSMB` (`--use world=distilled --use dynamics=learned --use motion=learned`) finishes real NES **World 1-1: 8/8 (100%)** zero-shot from memory. Full domain-randomized ensemble finishes **2,041/2,400 (85.0%)** fresh Block SMB plays, **31/64 (48.4%)** real SMB memory (all 8 levels passed), and **22/64 (34.4%)** from raw screen vision (**1-1: 8/8**, **5-1: 4/8**, first-ever **8-1** pass from pure vision). |
| **Atari 2600 Pong** ([pong.md](docs/pong.md)) | Distilled in ~13s from bounded play: walls, paddle zones, **21/21** bounce-angle offsets exact, hidden period-8 opponent rest cadence (`99.94%` exact ball, `100%` paddles & score); plus zero-RAM unsupervised raw-pixel entity discovery | **310k–702k fps** (`5,100×–11,700×`) | Policy trained purely inside `DistilledBlockPong` (`--use world=distilled`, ~3 min) passes **100/100** exam points & scenes and shuts out real Atari Pong **21–0 in 4/4 plays from memory** and **4/4 from raw screen vision**. |
| **Gymnasium MountainCar-v0** ([mountain_car.md](docs/mountain_car.md)) | Distilled in 1.1s from 3,432 exploratory steps: discovers nonlinear `cos(3x)` ODE (`force=0.001000`, `grav=-0.002500`, `freq=3.0000`) to **`1.5 × 10^-8` error** over 50 open-loop steps + 2×2 RLS passive online adaptation | **1,191,018 fps** (`19,850×`) | Trained in ~1 min using the distilled ODE's Hamiltonian energy (`100/100` exam levels & scenes): solves real Gymnasium `MountainCar-v0` zero-shot **50/50 (100%) standard** (120.1 steps), **50/50 (100%) noisy sensors** (131.8 steps), and **50/50 (100%) under +25% gravity / -10% motor force** (139.1 steps). |

Key milestones behind those numbers:

- **Continuous risk-sensitive decision-making (Phase 1):** Replaced the hard
  5% risk cliff in `framework/chooser.py` with a continuous survival-vs-progress
  trade-off, added feasible-choice loss separation and enemy track history, and
  built heterogeneous outcome ensembles (`mean + k * std` tail risk).
- **Sim-to-real perception & domain randomization (Phase 2):** Added exact
  background-pixel camera scroll (`7,566/7,566` = `100%` exact frames, `0.0 px`
  drift), enemy occlusion & Mario-lost belief holding, emerging Piranha Plant
  detection, 1-frame airborne Mario synchronization (cutting airborne position
  error 6–10×), and snapshot-safe synthetic perception/physics noise
  (`--use sim=noisy`), lifting real-SMB vision from `19.9%` to `34.4%` and
  `1-1` to `8/8`.
- **Learned, online-adapting dynamics & self-motion (Phase 3):** Upgraded
  `framework/observed_dynamics.py` (`--use dynamics=learned`, lifting untouched
  `120k` Block SMB from `272/400` to `309/400` and passing real SMB `27/64`
  including `1-1: 8/8` and `8-1: 1/8` with zero hand-coded enemy rules) and
  added `framework/self_motion.py` (`--use motion=learned`) for passive body
  kinematics identification.
- **Stage 1 world distillation & third-domain generality (Phases 4 & 5):**
  Proven end-to-end on Pong, Super Mario Bros, and Gymnasium `MountainCar-v0`
  with zero changes to `retroagi/framework/`.

## Roadmap: the two-stage distillation and error rejection funnel

What distinguishes RetroAGI from both standard RL and standard hand-built
sim-to-real is using **AI in the first distillation step** — distilling the
full, expensive environment into a simplified low-resolution block model
optimized for fast data generation — and then distilling that block model into
a **hierarchical error rejection funnel** (a slower high-level policy in
platonic space for strategic error rejection, over a fast low-level controller
for frame-by-frame numerical error rejection). Today's hand-written Block SMB
and rule planner serve as scaffolding and benchmarks while we replace each part
behind [docs/framework.md](docs/framework.md)'s interfaces. Full details and
exit gates are in [docs/roadmap.md](docs/roadmap.md).

```mermaid
flowchart TB
    subgraph REAL["Real Environment (Full Game / Robot)"]
        E["Raw Frames, Actions, Outcomes"]
    end

    subgraph S1["Stage 1: AI Distillation to Platonic Block Space (Phase 4)"]
        W["AI World & Dynamics Distiller<br/>(strips visual noise into abstract rules)"]
        G["Procedural Block-World Generator<br/>(optimized for 100x+ real-time data generation)"]
        W --> G
    end

    subgraph BLOCK["Simplified Block World (Fast Data Engine)"]
        S["Randomized Platonic Worlds +<br/>Synthetic Perception & Physics Noise"]
    end

    subgraph FUNNEL["Stage 2: Hierarchical Error Rejection Funnel (Deployed Agent)"]
        P["1. Perception & Belief<br/>(visual error rejection -> platonic state + uncertainty)"]
        O["2. High-Level Policy (~2-5 Hz)<br/>(platonic/strategic error rejection:<br/>outcome predictor + chooser)"]
        K["3. Low-Level Controller (60-1000 Hz)<br/>(numerical error rejection:<br/>adaptive dynamics + fast reactive control)"]
        P --> O --> K
        P --> K
    end

    E -. "AI distillation (bounded interaction)" .-> W
    G --> S
    S -- "policy distillation (cheap bulk data)" --> O
    S -- "skill & dynamics distillation" --> K
    E -- "deploy (zero-shot + safe online ID)" --> P
    K -- "actions every frame" --> E
```

| Phase | Goal | Status (2026-12-08) |
|---|---|---|
| **0. Reset the loop** | Freeze controller patches; evaluate predictor and chooser changes offline on saved data in minutes | Done — fast offline evals & parallel benchmarks |
| **1. Fix decision-making** | Continuous risk-sensitive chooser, uncertainty ensemble, temporal enemy tracks, feasibility loss | Done — `2,041/2,400` (85.0%) Block SMB, `31/64` real SMB memory (all 8 levels) |
| **2. Close sim-to-real gap** | Domain randomization (`--use sim=noisy`), SMB belief tracking, exact background scroll, 1-frame sync | Done — real vision `1-1: 8/8`, `5-1: 4/8`, first `8-1` vision pass (`22/64` overall) |
| **3. Replace hand-written rules** | Learned online-adapting dynamics (`--use dynamics=learned`) + uncertainty pads, passive self-motion ID (`--use motion=learned`) | Done — `309/400` Block SMB, `27/64` real SMB (`1-1: 8/8`, `8-1: 1/8`) with zero hand-coded enemy rules |
| **4. Distill the block world** | Stage 1 AI world distillation compiled for 100×+ real-time speed + zero-shot policy transfer | Proven on **Pong** (`21–0` 4/4 memory & vision) and **SMB** (`0.71 px` 16f err, `131k fps`, `8/8` real 1-1 zero-shot) |
| **5. True generality test** | Full distilled pipeline on a third unseen continuous-physics domain with zero framework edits | Proven on **Gymnasium MountainCar-v0** (`1.5e-8` ODE err, `1.19M fps`, **150/150** zero-shot across standard, noisy & perturbed physics) |

## Usage

The [reproducibility procedure](docs/reproducibility.md) goes from a clean
checkout to a trained and scored agent. The main commands:

```bash
# learn the deciding network from nothing in Block SMB, round after round (hours)
scripts/learn_in_block_smb.sh NAME
# the same on the wide menu of choices, chosen by the priorities (no end of the level learned)
USE=menu=wide ENDS=no scripts/learn_in_block_smb.sh NAME
# play fresh random Block SMB levels with a network choosing
python -m retroagi.framework.practice --domain smb --levels 100 --first-seed 100000 --model data/outcome/outcome_sided_20261117.pt
# score it on each obstacle of a real level, from the screen
python -m retroagi.framework.bench --domain smb --bench data/full_smb_obstacles/Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt
# play a whole real level from its start
python -m retroagi.framework.play --domain smb --level Level1-1 --source vision --model data/outcome/outcome_sided_20261117.pt
# Pong: learn in Block Pong, then play the real game from the screen
DOMAIN=pong scripts/learn_in_block_smb.sh NAME
python -m retroagi.framework.play --domain pong --level Start --source vision --model data/outcome/outcome_pong1.pt
# Phase 4: distill Block Pong and Block SMB from bounded interaction
python -m retroagi.domains.pong.distill --output artifacts/pong/distilled_world.json
python -m retroagi.domains.smb.distill --output artifacts/smb/distilled_world.json
# Phase 5: distill MountainCar-v0 from bounded interaction (~1s)
python -m retroagi.domains.mountain_car.distill --output artifacts/mountain_car/distilled_world.json
# Phase 3: identify entity dynamics priors from practice worlds (--use dynamics=learned)
python -m retroagi.framework.observed_dynamics --domain smb --output artifacts/block_smb/learned_dynamics.json
# run the tests
python -m pytest scripts/tests
```

Other tools:

- `python scripts/mario_scenario_env.py` plays Block SMB by keyboard.
- `python scripts/dev/game_catalogue.py` and `scripts/dev/measure_enemy.py`
  read what the game holds and how each thing moves.
- `python scripts/smb_physics_audit.py --output <file>` checks that Block
  SMB moves Mario exactly as the emulator does.

## Project layout

```text
retroagi/
  framework/                     # game-neutral: imports no domain
    interfaces.py                # what a domain supplies; what the parts ask of each other
    agent.py                     # the loop: state, chooser, controller, one action a frame
    outcome_network.py           # predicts every choice's outcome in one pass
    chooser.py                   # the fixed priorities on those predictions
    observed_dynamics.py         # learned + online-adapting entity dynamics with uncertainty margins
    self_motion.py               # passive self-motion kinematics identification from interaction
    registry.py                  # domains by name; their parts' alternatives (--use PART=NAME)
    sampling.py, training.py     # outcomes measured in practice worlds; the network trained on them
    practice.py, bench.py, play.py   # practice worlds, obstacle benches, whole levels
  domains/smb/                   # Super Mario Bros
    domain.py                    # the game as the framework sees it
    controller.py, planner.py    # one choice at a time, every frame; the jump planner (compiled)
    physics.py                   # Mario's motion, as the game computes it
    choices.py                   # the candidate choices and the state as numbers
    scripted_chooser.py          # a hand-written chooser, the yardstick
    perception/                  # the vision network, tracking, vision to state
    sim/                         # Block SMB: the simulator, random levels and skill scenes
    distill.py, distilled_world.py  # Stage 1 SMB world/motif distiller and compiled fast Distilled Block SMB
    nes/                         # the real game: emulator, game memory, obstacle benches
  domains/pong/                  # Pong (the Atari 2600 cartridge)
    domain.py                    # the game as the framework sees it
    block_pong.py, knob.py       # Block Pong: the game's rules in plain arithmetic
    distill.py, distilled_world.py  # Stage 1 AI world distiller and compiled fast Distilled Block Pong
    world.py                     # its practice worlds: points from random situations
    controller.py, choices.py    # returns with a part of the paddle, rests; the state as numbers
    game.py, real.py             # the real game in the emulator, read from its memory or the screen
    vision.py, seeing.py         # the vision network for its screen; following the exact state from it
  domains/mountain_car/          # Mountain Car (Gymnasium MountainCar-v0: Phase 5 third domain)
    distill.py, distilled_world.py  # nonlinear ODE distiller, compiled block world, 2x2 RLS online ID
    controller.py, choices.py    # plain-arithmetic macro-skills; Hamiltonian energy choice space
    domain.py, real.py           # framework domain adapter and Gymnasium wrapper (Standard & Perturbed)
  legacy/                        # retired code, kept running; nothing above imports it
scripts/
  vit/, vision/                  # train and measure the vision networks
  dev/                           # measuring the game, the scorecard, result tables
  tests/                         # the test suite
```

## Supported platforms

Linux x86-64 and macOS Apple Silicon, Python 3.12 to 3.14, PyTorch 2.9.1
with torchvision 0.24.1. It runs on the processor alone; CUDA and Apple
Metal are used when present. The reference runs used an Intel NUC (12th
generation, 64 GB) with an NVIDIA Tesla V100 (32 GB) in an external
enclosure over Thunderbolt.

See the [compatibility matrix](docs/compatibility.md) before creating an
environment. The real game needs the ROM imported into stable-retro:
[docs/full-smb-content.md](docs/full-smb-content.md).
