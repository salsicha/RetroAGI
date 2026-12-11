# The framework and its domains

RetroAGI is a domain-neutral framework (`retroagi/framework`) plus one package
per game or robot (`retroagi/domains/<name>`). It currently runs across
**nineteen registered domains** ([scorecard.md](scorecard.md),
[results.md](results.md), [paper.md](paper.md)) — Super Mario Bros (`smb`), seven Atari 2600 games
(`pong`, `breakout`, `freeway`, `space_invaders`, `ms_pacman`, `asterix`,
`riverraid`), two nonlinear Gymnasium ODEs (`mountain_car`, `pendulum`), and
nine MuJoCo continuous-torque robots (`reacher`, `hopper`, `half_cheetah`,
`walker2d`, 3D 8-DOF `ant`, 3D 17-DOF `humanoid`, 3D 7-DOF `pusher`,
**100%-offline 7-DOF `franka_panda`**, and **100%-offline 12-DOF `unitree_go2`**) — plus zero-code
in-memory `AutoContinuousDomain`, `AutoPixelDomain`, and `AutoCameraDomain` onboarding
(`framework/onboard.py --train [--camera]`) for unseen continuous, raw-RGB, and camera-only environments,
camera-only continuous kinematics (`--source pixels` on `pendulum` and
`reacher`), self-supervised spatial-softmax visual keypoints (`framework/visual_keypoints.py`),
and closed-loop surprise-triggered lifelong Stage 1 refinement
(`framework/lifelong.py`).
The framework knows nothing of any domain: it is given a domain by name and
uses it only through the interfaces below. What all of it must be, in the
project owner's words, is in [requirements.md](requirements.md).

## The agent's five parts

```text
world ──source──▶ state ──choice space──▶ candidate choices
                            │
                            ▼
                    outcome predictor ──▶ each candidate's predicted outcome
                            │
                            ▼
                         chooser ──▶ one choice ──▶ controller ──▶ an action a frame
                                                        │
                                                        └─▶ an event when the choice has ended
```

| Part | What it reads | What it gives | Who supplies it |
|---|---|---|---|
| World | an action | the next moment; whether the agent died or finished | the domain: a simulator, or the real thing |
| State source | the world | the state the other parts read | the domain: from the world's truth, or from perception |
| Choice space | the state | the choices open now, and the state as numbers for a learned predictor | the domain |
| Outcome predictor | the state and the candidates | for each: chance of death, of being infeasible, of finishing, of getting stuck; progress, frames, points; and, given it, how the task ends: the chance it is finished and the frames lost after it on the way (against the domain's pace) | the framework's outcome network, or anything with the same answer |
| Chooser | the predictions | one choice: the best chance of finishing the task, then the fewest frames lost on the way, the choice's own (its frames less its progress at the domain's pace) and after it (points worth frames when they count); for a predictor that does not give the task's end, fixed priorities: don't die, make progress, gather points | the framework; a domain may add a hand-written one |
| Controller | a choice and the state each frame | an action each frame, and how the choice ended | the domain, planning with its dynamics model |
| Dynamics model | the things and solids in each state | where each thing will be for the frames ahead | the domain's rules, or the framework's model fitted to what is seen |

The declarations are in `retroagi/framework/interfaces.py` (`World`,
`Practice`, `StateSource`, `ChoiceSpace`, `OutcomePredictor`, `Chooser`,
`Controller`, `Dynamics`, `Domain`). The state and the choices are the
domain's own types; the framework only passes them between the parts. The
one thing it asks of a state is `decidable`: whether a choice can be made
now.

The controller is shown every state (`observe`), a choice in progress or
not, and passes what moves in it to its dynamics model: a model that
adapts learns from every frame, not only from the frames it plans in. A
controller can make another that knows what its model has learned
(`another`): outcome sampling plays each candidate with one.

## Parts with alternatives

A domain names the parts it has more than one of (`Domain.parts`), and
every tool takes `--use PART=NAME` to play with another. A part an outcome
network is made for (`Domain.network_parts`: its choice space's) is kept
with the network, and the network is always played with it. Super Mario
Bros has two dynamics models and two menus of choices:

| `--use dynamics=` | What it is |
|---|---|
| `rules` (the default) | The simulator's own rule for each kind of enemy (`domains/smb/planner.py`): Block SMB's behaviour, measured from the game. |
| `observed` | `framework/observed_dynamics.py`: told nothing of what a thing is, it fits each thing's motion to its own track and remembers by type what things have been seen to do (how they fall, bounce, come out of solids, pace). Its memory starts empty at each play. An experiment: it was shaped against recordings of the real game, which no part of the policy may be, and plays fresh Block SMB levels no better than the rules. |

| `--use menu=` | What the candidate choices are made of (`domains/smb/choices.py`) |
|---|---|
| `usual` (the default) | Each jump and run in three ways of carrying it out (bold, usual, careful); runs 32 or 96 pixels on, or 48 back; waits of 8 or 24 frames: the values set by hand. |
| `wide` | Five ways (the three, one bolder and one more careful than any); runs 16, 32, 64, 96 or 128 pixels on, or 24 or 48 back; waits of 4, 8, 16 or 32 frames: the network, not a hand-set value, picks how carefully and how far. |

```bash
python -m retroagi.framework.practice --domain smb --use dynamics=observed --levels 100 --first-seed 100000 --model data/outcome/outcome_20261111m.pt
python -m retroagi.domains.smb.nes.dynamics_check --bench data/full_smb_obstacles/Level2-1 --model data/outcome/outcome_20261111m.pt
```

The second command scores every dynamics model of the domain on the same
recorded plays: predicted against true places of each enemy, by kind and
by frames ahead. [How general is it?](generalization.md) has the results.

## What the framework provides

| File | What it does |
|---|---|
| `agent.py` | The one loop: read the state, let the controller press on, and when a choice has ended ask the chooser for the next. |
| `chooser.py` | Picks by a continuous risk-sensitive trade-off over predicted outcomes (`mean + k * std` tail risk for ensembles), with a short memory of what was tried where. |
| `world_distill.py` | Generic Stage 1 distillers: sparse SINDy ODEs, hybrid contact-switched multi-DOF ODEs, unified raw-RGB `discover_pixel_world()` across 5 Atari topologies, `CompiledCombatWorld`, learned contact interaction rules (`discover_pixel_interactions()` + `CompiledInteractionWorld`), scrolling corridor/shooter discovery (`discover_scrolling_world()` + `CompiledScrollingWorld`), and camera-only continuous visual kinematics (`discover_visual_kinematics()` / `extract_visual_kinematics()`). |
| `visual_keypoints.py` | Transporter-style self-supervised spatial-softmax visual keypoint distiller (`SpatialKeypointNet`, `distill_visual_keypoints`, `distill_keypoint_world`) learning robot body keypoints from raw RGB video (zero state labels, zero color thresholds) and compiling them directly into `>400k fps` keypoint-space hybrid ODEs. |
| `onboard.py` | Turnkey domain-agnostic Stage 1 + zero-code Stage 2 (`AutoContinuousDomain`, `AutoPixelDomain`, and camera-only `AutoCameraDomain` via `--camera --train`) auto-onboarding CLI for unseen Gymnasium, MuJoCo, and ALE Atari environments. |
| `lifelong.py` | Closed-loop lifelong Stage 1 refinement: `SurpriseMonitor` + `refine_sparse_ode()` / `refine_hybrid_ode()` for continuous ODE shifts, plus `VisualSurpriseMonitor` + `refine_interaction_world()` for raw-RGB visual rule flips and novel hazards. |
| `pretrain.py` | Multi-world shared Transformer trunk pretraining (`pretrain_shared_trunk`), cross-`ChoiceSpec` trunk loading (`load_pretrained_trunk`), and seed-matched few-shot transfer benchmarking. |
| `skill_distill.py` | Reusable GPU/CPU probabilistic Gaussian dynamics ensemble (7 models, top-5 elites) + SAC MBPO distiller exporting bit-for-bit to pure-NumPy `CompiledSkillPolicy`. |
| `offline_distill.py` | 100% offline world & return-weighted AWAC-MOPO skill distiller (`online_env_queries = 0`) learning strictly from fixed `.npz` robot logs. |
| `robot_bridge.py` | Hardware-ready pure-NumPy `SafetyShield` (joint stops, velocity/torque/slew-rate clamping, workspace barrier, NaN/E-stop latch), `LatencyActionBuffer`, `RealTimeWatchdog`, and TCP `RobotBridgeServer`/`RobotBridgeClient`. |
| `fast_skill.py` | Pure-NumPy compiled goal-conditioned fast skill MLPs (`< 0.03 ms/step`, zero PyTorch at runtime). |
| `online_id.py` | Pure-NumPy `RecursiveLeastSquares` and `MultiChannelRLS` passive online system identification. |
| `observed_dynamics.py` | A dynamics model identified from what is seen, for worlds of boxes moving among solid boxes, with uncertainty-padded margins: any domain of that shape can use it. |
| `self_motion.py` | Passive body-kinematics identification from exploratory interaction. |
| `registry.py` | Domains by name, and their parts' alternatives (`--use`). |
| `outcome_network.py` | A transformer over the state's tokens with a head per thing (plus heterogeneous uncertainty ensembles): every candidate's outcome in one pass. Its shape comes from the domain's `ChoiceSpec`; a saved network carries that spec and is checked against the domain when loaded. |
| `pipeline.py` | Unified end-to-end Stage 1 (distill) + Stage 2 (sample, train, exam, zero-shot real play) CLI for any registered domain. |
| `scorecard.py` | Unified 19-domain multi-seed (`mean ± std`) benchmark scorecard (Stage 1 FPS, fast-skill latency, zero-shot real play with non-aliased Atari starts) with zero domain imports. |
| `sampling.py` | Training data, measured: in practice worlds every candidate is played from a saved state by the domain's controller, then play goes on for 8 more choices (`--then`; none with 0, for a network that does not learn how the task ends) by the chooser whose play is sampled (what they come to recorded), and the state they reach kept, small: only the things present in it, and its candidates as one bit for each of the network's outputs (a few such states for every decision point; about 85 bytes for each choice sampled). |
| `training.py` | Trains the outcome network on sampled outcomes, the task's end from the choices played on after each and, bootstrapped, from the kept states they reach (not with `--no-ends`: the network is then chosen by the priorities), and measures it on fresh ones. |
| `practice.py` | Plays a domain's practice worlds and counts how they end. |
| `bench.py` | Scores an agent on each obstacle of a real level from saved states. |
| `play.py` | Plays a real level from its start. |

```bash
python -m retroagi.framework.sampling --domain smb --levels 2000 --workers 14 --output data/datasets/block_smb/outcomes_NEW
python -m retroagi.framework.training --domain smb --data data/datasets/block_smb/outcomes_NEW --fresh data/datasets/block_smb/outcomes_fresh_NEW --output artifacts/block_smb/outcome_NEW
python -m retroagi.framework.practice --domain smb --levels 100 --first-seed 100000 --model data/outcome/outcome_20261111m.pt
python -m retroagi.framework.bench --domain smb --bench data/full_smb_obstacles/Level1-1 --source vision --model data/outcome/outcome_20261111m.pt
python -m retroagi.framework.play --domain smb --level Level1-1 --source vision --model data/outcome/outcome_20261111m.pt
```

## What a domain supplies

A domain is `retroagi/domains/<name>/domain.py` exposing `DOMAIN`. For Super
Mario Bros (`retroagi/domains/smb`):

| Supplied | Where |
|---|---|
| The controller and its jump planner | `controller.py`, `planner.py`, with the motion model in `physics.py` |
| The choices and the state as tokens | `choices.py` |
| A hand-written chooser (the behaviour that visits the states outcomes are sampled at, and the baseline to beat) | `scripted_chooser.py` |
| Perception: vision, tracking, motion estimate, vision to state | `perception/` |
| The practice world: random levels and skill scenes of the game's pieces in a simulator, and a search that tells whether a world can be passed at all | `sim/` |
| The real game in the emulator, its game-memory state source, the obstacle benches | `nes/` |
| The ways to play and what a point is worth in each, and the parts with alternatives | `domain.py` |

Adding a domain means writing these for it; nothing in `framework/` changes.
`scripts/tests/test_architecture.py` keeps it so: the framework imports no
domain, and no domain imports the retired code.

## Retired code

`retroagi/legacy` holds retired code, with its own documents
(`retroagi/legacy/docs`) and tests (`scripts/tests/legacy`). It still runs;
the framework and the domains import nothing from it.

## Checking a change that should not change behaviour

Play is deterministic, so a refactoring must reproduce recorded behaviour
exactly. `scripts/dev/compare_reference.py REFERENCE NEW` compares two
folders of recordings: random levels played, outcomes sampled, obstacle
benches from game memory and from vision.

## What is not general yet

- **Most of the policy is written by hand, and was adjusted while watching
  the real game**: the tracking, the list of choices, the chooser's rules
  and the controller's. Only the outcome network is learned (from Block
  SMB). The rule ([generalization.md](generalization.md)) is that all of
  it is learned or set from Block SMB alone.
- **Block SMB does not yet behave as all of the game does**: of what the
  levels not scored on hold (read from the game's memory, 2026-11-13) it
  lacks water levels.
  (It is not meant to have the game's graphics or its levels:
  [requirements.md](requirements.md).) The agent finishes about three
  quarters of fresh Block SMB levels and one real level.
- **The controller's settings are chosen among hand-made sets** (the
  menu's cares: bold, usual, careful, and in the wide menu two more): each
  choice comes in each, and the outcome network's predictions pick one per
  situation. The sets themselves are set by hand; the controller's other
  constants were searched in Block SMB, and none tried did better.
- **Mario's own motion is transcribed from the game**
  (`domains/smb/physics.py`) and compiled into the planner: nothing about
  the agent's own body is identified.
- **Perception is trained on labels read from this game's memory**, and the
  collision boxes inside drawn sprites are entered by hand.
- **The simulator is a hand copy of the game's rules**; where it differs
  from the game, sampled outcomes teach the wrong thing.
- **Vision's errors cost the agent in the real game** (9 to 15 obstacles in
  100 on levels nobody looked at). In Block SMB the state is a fast lookup
  by design, so this is seeing's problem to solve, not the policy's.
- **Leftovers of retired code in live files:** vision's scene lists are
  still capped at an old policy's slot counts (`perception/scene_lists.py`),
  and the simulator still carries an old curriculum's reward and schedule
  features (`sim/env.py`).
