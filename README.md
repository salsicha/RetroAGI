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

1. **AI distillation from the full environment into a simplified block world:**
   distill the real game or robotic world into a low-resolution, abstract block
   model optimized specifically for fast, cheap procedural data generation.
2. **Policy distillation from the block world into a hierarchical agent:**
   train a two-tier error-rejection hierarchy inside that fast block world:
   - a **slower, high-level policy** (~2–5 Hz) operating in the *platonic space*
     of the game for strategic error rejection (avoiding traps, choosing safe
     plans and margins); and
   - a **high-efficiency, low-level controller** (60–1000 Hz) running every
     frame for *numerical error rejection* (absorbing timing, physics, and
     perception-jitter errors in plain arithmetic without invoking heavy models).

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

## Where it stands (2026-11-19)

The kept network learned from nothing in Block SMB in one run (`scripts/learn_in_block_smb.sh`,
three rounds), then scored on the real game. Each round ends with the Block
SMB exam on 100 random levels never trained on, each played for points and
for speed:

```mermaid
xychart-beta
    title "Fresh Block SMB levels finished, of 200 plays"
    x-axis ["Round 1", "Round 2", "Round 3"]
    y-axis "Finished" 0 --> 200
    bar [156, 161, 152]
```

The network kept (`data/outcome/outcome_sided_20261117.pt`, the third
round, chosen by Block SMB alone) against the one learned again since with
pits holding lava seen (2026-11-19), both played with the present code:

| | The network kept (2026-11-18) | Learned again, lava seen (2026-11-19) |
|---|---|---|
| Fresh Block SMB plays finished | 675 of 800 | 657 of 800 |
| World 1-1 finished, from the screen | 6 of 8 | 5 of 8 |
| Held-out real levels (4-1, 6-1, 7-1, 8-1): tries at an obstacle that fail, from the screen | 26% | 27% |
| The same with exact positions in place of seeing | 17% | 24% |
| Held-out real levels finished, from the screen | 4 of 32 | 4 of 32 |

A working agent needs about 2% of tries to fail: a level has about 35
obstacles. The gap is what Block SMB still lacks of the game, which is
closed by measuring more of it, and what vision's errors cost, which is
seeing's own work. What kills Mario in Block SMB is traced there, and
the planner and controller corrected wherever they foresaw what Block SMB
does not do ([How general is it?](docs/generalization.md#learned-again-with-lava-pits-seen-2026-11-19)):
with those corrections the kept network, unchanged, finishes 675 of the
same 800 plays, against 617 before them (deaths in pits 15 against 34, by
Bullet Bills 10 against 14, by hammers 14 against 21). Seeing which pits
hold lava did not help the network learned again with it, nor did
telling it how long each pit's fireball has been under the lava: it still
jumps over lava pits at a small risk instead of waiting, and dies there as
often. Learned again to choose by the level's end
([requirements](docs/requirements.md), section 7; [How general is
it?](docs/generalization.md#learned-again-to-choose-by-the-levels-end-2026-11-22-to-2026-11-25)),
the network's third round finishes 667 of the 800 plays, against 647 for
the same network choosing by the fixed rules, and is not kept: 8 short of
the kept network, with more deaths in pits (28 against 15) and fewer by
Hammer Bros (23 against 32). A fourth round is worse: 632, against 650
for it by the fixed rules.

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

| Phase | Goal | Exit gate |
|---|---|---|
| **0. Reset the loop** | Stop 26-hour trial-and-error cycles; freeze controller patches; evaluate predictor and chooser changes offline on saved data first | Predictor and chooser ideas tested in under 15 minutes before any new sampling run |
| **1. Fix decision-making** | Continuous risk-sensitive chooser, small uncertainty ensemble, short temporal context, kinematic feasibility separation, discounted short-horizon value | **>= 760 of 800 (95%)** fresh Block SMB plays finished; World 1-1 at **100%** with exact positions across retrains |
| **2. Close sim-to-real gap** | Cheap observation and physics domain randomization in Block SMB, SMB belief tracker (as in Pong), bare-floor scroll fix, mid-air recovery | **World 1-1 >= 90–95%** from the screen across 3 independent retrainings; held-out levels **>= 50%** whole plays finished from the screen |
| **3. Replace hand-written rules** | Learned, online-adapting dynamics with uncertainty-driven safety margins, identified self-motion, parameterized distilled fast skills | `--use dynamics=learned` + identified self-motion matches or beats `rules` with no hand-coded enemy motion rules |
| **4. Distill the block world** | Self-supervised entity/geometry discovery, factored object-centric world model + procedural generator compiled into a fast block world, skills and chooser distilled inside it | Proven on **Pong** first, then **SMB**: agent trained in a distilled block world passes the real game zero-shot |
| **5. True generality test** | Run the full distilled pipeline on a third unseen domain (e.g., continuous physics or robotics sim) without hand-coded domain physics | Agent distills world + skills from limited interaction and transfers reliably back to the real environment |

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
