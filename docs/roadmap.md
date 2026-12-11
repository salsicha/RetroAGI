# Roadmap: The Two-Stage Distillation and Error Rejection Funnel

RetroAGI unites a **practical sim-to-real platform** with a **general
autonomous intelligence architecture** ([requirements.md](requirements.md))
around one core mechanism: a **two-stage distillation and error rejection
funnel**.

### The core thesis

1. **AI distillation from the full environment into a simplified block world:**
   Instead of training policies directly in an expensive real environment (too
   slow/unsafe) or keeping the world model as a heavy pixel/latent neural
   network (still slow and hard to randomize cleanly), RetroAGI uses AI in the
   *distillation step itself* — distilling the full environment into a
   low-resolution, abstract **block model** optimized specifically for
   ultra-fast, cheap procedural data generation (100×–1000× real-time).
2. **Policy distillation from the block world into a hierarchical error
   rejection funnel:** Massive randomized experience generated in that fast
   block world is distilled into a deployed agent structured as three
   error-rejection layers:
   - **Perception and belief (visual error rejection):** maps raw sensory
     frames into the clean low-resolution *platonic space* of the game (with
     uncertainty), rejecting irrelevant visual detail.
   - **High-level, slower policy (platonic / strategic error rejection, ~2–5 Hz):**
     operates in the platonic block space to reject bad plans, traps, and
     unsafe risks before committing to a skill or care level.
   - **Low-level, high-efficiency controller (numerical error rejection, 60–1000 Hz):**
     runs every frame in plain arithmetic or a tiny compiled policy to absorb
     numerical, timing, physics, and perception-jitter errors between
     high-level decisions.

Crucially, for the funnel to hold end-to-end, **each layer must be trained to
expect and reject the residual errors passed down from the layer above it** —
which is why synthetic perception/physics noise in the block world (Phase 2)
and online-adapting dynamics in the low-level controller (Phase 3) are integral
to the funnel.

Both goals share the interfaces in [interfaces.py](../retroagi/framework/interfaces.py)
and `Domain.parts` (`--use PART=NAME`). Today's hand-written Block SMB, jump
planner, and enemy rules serve as scaffolding and benchmarks: we make the
hierarchical error-rejection agent reliable first, then replace each
hand-written part — and finally the block simulator itself — with its learned
or distilled equivalent one interface at a time.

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

## Phases and exit gates

| Phase | Goal | Key changes | Exit gate |
|---|---|---|---|
| **0. Reset the loop** | End 26-hour trial-and-error cycles | Freeze hand-patches to the controller and planner; evaluate predictor and chooser changes offline on saved datasets before resampling; remove aliased start waits in real-game scoring | Predictor and chooser ideas tested in under 15 minutes before any new sampling run |
| **1. Fix decision-making** | Close the gap between the network and exact outcomes in Block SMB | Continuous risk-sensitive chooser, small ensemble for calibrated tail risk, short temporal context, kinematic feasibility separation, discounted short-horizon value | **>= 760 of 800 (95%)** fresh Block SMB plays finished; World 1-1 finished **100%** with exact positions across every fresh retraining |
| **2. Close the sim-to-real gap** | Pass real SMB reliably from the screen alone | Cheap observation and physics domain randomization inside Block SMB; hypothesis/belief tracker for SMB perception (as in Pong); bare-floor camera scroll fix; mid-air interrupt/replan | **World 1-1 >= 90–95%** from the screen across 3 independent retrainings from nothing; held-out levels (4-1, 6-1, 7-1, 8-1) **>= 50%** whole plays finished from the screen |
| **3. Replace hand-written rules** | Learn dynamics, body kinematics, and skill control | Upgrade [observed_dynamics.py](../retroagi/framework/observed_dynamics.py) to a learned + online-adapting dynamics model with uncertainty bounds; identify Mario's own motion from interaction; replace discrete hand-set menus and the rule planner with parameterized, distilled fast skills | `--use dynamics=learned` plus identified self-motion matches or beats `dynamics=rules` on Block SMB and real levels with no hand-coded enemy motion rules |
| **4. Distill the block world** | Learn the fast abstract world, dynamics, and skills from interaction | Self-supervised entity and geometry discovery (no game-memory labels); factored object-centric world model + procedural scene generator compiled into a fast block world; distill fast skills and chooser inside it | Proven on **Pong** first, then **SMB**: an agent trained inside the distilled block world passes the real game zero-shot without hand-coded simulator physics |
| **5. True generality test** | Prove domain-agnostic autonomy | Apply the framework and Phase 4 distillation pipeline to a third unseen domain (e.g., continuous physics or a robotics simulator) with no hand-coded domain physics or planner rules | Agent distills a fast abstract world and skills from limited interaction and transfers reliably back to the real environment |

## Phase details

### Phase 0: Reset the iteration loop

- Stop adding edge-case patches to [controller.py](../retroagi/domains/smb/controller.py) and [planner.py](../retroagi/domains/smb/planner.py) now. The `fixes3_20261206` retraining, which tried the last three, was stopped on 2026-12-07 before its first round trained; those three changes are not on main.
- Separate fast model iteration from slow multi-round sampling: test chooser rules, loss functions, ensembles, and architectures on already-sampled shards and the Block SMB exam in minutes before running a 24-hour sampling pass.
- Ensure real-game whole-level evaluation uses distinct start states rather than 48-frame-aliased starts that repeat the same play ([generalization.md](generalization.md#mario-s-height-in-the-air-2026-12-03-to-2026-12-04)).

### Phase 1: Fix the predictor, chooser, and horizon planning

The Dec 2–3 oracle test ([generalization.md](generalization.md#played-by-each-choices-real-outcome-2026-12-02)) showed that with exact outcomes the existing controller and menu finish **200 of 200** fresh Block SMB plays (and three binary predictions — `death`, `stuck`, `infeasible` — account for 194 of 196). Work here fixes the decision layer directly:

1. **Continuous risk-sensitive chooser ([chooser.py](../retroagi/framework/chooser.py)):** Replace the hard `SAFE = 5%` cliff, which treats `0.1%` and `4.9%` death risk alike and systematically chooses faster, deadlier bold moves, with a continuous trade-off between progress rate and survival risk (plus soft penalties where helpful).
2. **Small ensemble for calibrated tail risk ([outcome_network.py](../retroagi/framework/outcome_network.py), [training.py](../retroagi/framework/training.py)):** Train 3–5 outcome networks on the same data and use upper-confidence risk (`mean + k * std`) to catch overconfident `1%–5%` deadly picks.
3. **Temporal context and feasibility separation:** Feed a short history window (last 4–8 frames or compact per-track summary) so enemy phases and timers are visible; separate deterministic kinematic feasibility (which the fast planner already computes) from learned dynamic risk, or scale network capacity and training steps so infeasible landings are not mispredicted half the time.
4. **Discounted short-horizon value:** Replace undiscounted end-of-level `reach` (whose downstream random-level variance yields 0.53 AUC) with discounted multi-step survival and progress over the next 4–8 choices (~2–4 seconds), using double-Q / ensemble-minimum targets to prevent value runaway.

### Phase 2: Close the sim-to-real gap

1. **Observation and physics domain randomization in Block SMB:** Keep Block SMB fast and lookup-based (no pixel rendering), but wrap its state source during training with synthetic perception imperfections measured on the real game: 1-frame delay, transient enemy dropouts (~10%), box jitter (±2 pixels), velocity noise, and mild physics/speed perturbation (±5–10%).
2. **Hypothesis / belief tracker for SMB perception:** Modelled on Pong's [seeing.py](../retroagi/domains/pong/seeing.py), maintain object tracks across brief occlusions (plants in pipes, squashed vs live enemies), fix camera scroll on bare floors from background pixels, and pass track confidence into the state tokens so the chooser acts conservatively when seeing is uncertain.
3. **Mid-air interrupt and recovery:** Allow the controller/chooser to interrupt or replan mid-air when a newly visible hazard invalidates the active jump rather than waiting strictly until Mario stands.

### Phase 3: Replace hand-written internal rules with learned dynamics and adaptive control

1. **Learned, online-adapting dynamics (`--use dynamics=learned`):** Upgrade [observed_dynamics.py](../retroagi/framework/observed_dynamics.py) into an object-centric motion predictor conditioned on surrounding solids that outputs both trajectories and uncertainty intervals, adapts online from passive frame-to-frame prediction errors during play, and drives the controller's safety berth directly from predicted uncertainty.
2. **Identified self-motion:** Replace the hand-transcribed [physics.py](../retroagi/domains/smb/physics.py) with an agent motion model fitted from interaction.
3. **Parameterized, distilled fast skills:** Replace hand-authored discrete menus (`bold`, `usual`, `careful`; fixed run distances) and the 1,554-line rule planner with parameterized skill goals executed by a tiny compiled/distilled low-level controller (<0.1 ms per frame).

### Phase 4: Distill the world model, dynamics, and skills into a fast block world

Prove the full distillation loop on **Pong** first (proven 2026-12-08, [pong.md](pong.md#distilling-block-pong-from-interaction-2026-12-08)), then scale to **Super Mario Bros**:

1. **Self-supervised entity and geometry discovery:** Extract moving entities, static geometry, and agent motion from raw frames and actions without game-memory labels (keeping game memory solely as a measurement yardstick). On Pong (`domains/pong/distill.py --source pixels`), temporal-median background subtraction plus action-motion correlation already discovers the playfield walls, ball, agent paddle, opponent paddle, speeds, and hidden period-8 opponent cadence directly from raw RGB screens.
2. **Factored object-centric world model → fast Block World:** From a bounded interaction budget in the real environment, learn static contact/hazard/reward rules and entity dynamics, pair them with a procedural scene generator that recombines discovered motifs into novel randomized block worlds (still never memorizing real layouts), and compile the result so it runs 100×–1000× faster than real time. On Pong (`domains/pong/distilled_world.py`, `--use world=distilled`), 16,000 frames (~13s) compile into a >300,000 fps (>5,000× real-time) block world matching real Atari Pong at **99.94%** exact ball and **100.00%** paddle/score accuracy.
3. **Distill skills and policy inside the learned block world:** Train the fast reactive skill controller and slow outcome/value chooser inside the distilled block world and deploy zero-shot to the real game. On Pong, an outcome network trained inside `--use world=distilled` wins real Atari Pong **21 to 0** in **4/4** plays from memory and **4/4** from the screen alone.
4. **Scaling Stage 1 distillation to Super Mario Bros (proven 2026-12-08):** `domains/smb/distill.py` and `distilled_world.py` (`--use world=distilled`, plus `--use motion=learned` in `planner.py`) compose passive self-motion identification ([self_motion.py](../retroagi/framework/self_motion.py)), learned entity dynamics ([observed_dynamics.py](../retroagi/framework/observed_dynamics.py)), and local reusable tile-motif extraction from bounded play on building levels (`2-1`, `3-1`, `5-1` only — never held-out scoring levels). It compiles into a **131,935 fps (2,199× real-time)** procedural block world matching real NES 16-frame rollouts to **`0.71 px` mean error (`100.0%` within 4 px)**. A fresh outcome network trained from scratch purely inside `--use world=distilled --use dynamics=learned --use motion=learned` (17 distilled random levels, ~97k choices, 6,000 steps) finishes real NES World 1-1 **8/8 (100%)** zero-shot from memory (4/4 speed_run + 4/4 max_points) with zero hand-coded enemy rules or Mario motion constants.

### Phase 5: True generality test (proven 2026-12-08 — extended 2026-12-10)

Validates the full pipeline — generic Stage 1 world distillers (`framework/world_distill.py`: sparse SINDy ODEs, hybrid contact-switched multi-DOF ODEs, unified unsupervised raw-RGB `discover_pixel_world()` across 5 Atari topologies, learned contact interaction rules `discover_pixel_interactions()` + `CompiledInteractionWorld`, scrolling corridor + projectile discovery `discover_scrolling_world()` + `CompiledScrollingWorld`, and self-supervised spatial-softmax visual keypoints `framework/visual_keypoints.py`), zero-code end-to-end auto-onboarding (`framework/onboard.py --train [--camera]`), probabilistic Gaussian ensemble + SAC MBPO skill compilation (`framework/skill_distill.py`), shared pure-NumPy online identification (`framework/online_id.py`: `RecursiveLeastSquares` and `MultiChannelRLS`), unified Stage 1+2 CLI (`framework/pipeline.py`), continuous vector actions, and compiled pure-NumPy fast skills (`framework/fast_skill.py`) — across **fifteen new domains (seventeen registered + seven zero-code auto-onboarded = 24 total environments)** with zero hand-coded domain physics or planner rules (see [results.md](results.md) and [paper.md](paper.md)):

- **Gymnasium `MountainCar-v0`** ([mountain_car.md](mountain_car.md)): Stage 1 distills the nonlinear `cos(3x)` ODE via `framework/world_distill.distill_sparse_ode` (~1.1s) to **`1.63 × 10^-8`** 1-step / **`1.48 × 10^-8`** 50-step rollout error at **1,191,018 fps (19,850× real-time)**. Stage 2 solves real `MountainCar-v0` zero-shot in **150/150 (100%)** (standard, noisy, perturbed `+25%` gravity / `-10%` force) and **20/20 (100%)** with `--use controller=distilled`.
- **Gymnasium `Pendulum-v1`** ([pendulum.md](pendulum.md)): continuous torque `u ∈ [-2, +2]` via `framework/world_distill.distill_sparse_ode` (`dy0 = +0.15*u0 +0.75*sin(1*x0)`, **`1.49 × 10^-7`** 1-step / **`2.44 × 10^-7`** 30-step error, **1,267,781 fps = 63,389× real-time**). Solves real `Pendulum-v1` zero-shot **150/150 (100%)** with the analytic controller and **149/150 (99.3%)** with a compiled pure-NumPy **Distilled Fast Skill** (`--use controller=distilled`, **`0.0084 ms/step`**, zero PyTorch imports).
- **MuJoCo `Reacher-v5` (2-DOF articulated robot arm)** ([reacher.md](reacher.md)): 2-D continuous joint torques `u ∈ [-1, +1]^2`. Stage 1 distills exact link lengths (`l1=0.10000`, `l2=0.11000`) and coupled 2-DOF manipulator dynamics in `0.20s` (`0.1 mm` 1-step / `5.7 mm` 10-step tip error, **175,589 fps = 3,512× real-time**). Solves real MuJoCo `Reacher-v5` zero-shot **150/150 (100%)** with the analytic controller (`4.7–5.0 mm`, including `+50%` mass / `+40%` damping + shared `MultiChannelRLS`) and **146/150 (97.3%)** with a compiled pure-NumPy 2-DOF fast skill (`0.0100 ms/step`).
- **MuJoCo `Hopper-v5` (contact-rich unstable 3-DOF biped)** ([hopper.md](hopper.md)): 11-D observations, 3-D continuous torques `u ∈ [-1, +1]^3`, hybrid flight/stance ground contact switching, and fatal fall termination (`z < 0.70 m` or `|pitch| > 0.20 rad`). Stage 1 uses `distill_hybrid_ode` (`0.28s–0.96s`) to discover separate flight/stance matrices (`0.0004` 1-step / `0.0209` 10-step pose error, **75,029 fps = 600× real-time**) and derives stance LQR gain `K` directly from distilled `(A_stance, B_stance)`, paired with a pure-NumPy MBPO-distilled ballistic `leap_skill` (`artifacts/hopper/leap_skill.json`, `0.008 ms/step`, reaching **`112.1` ballistic flight steps, `+1.23 m`, max reward `519.1`** when alternating leaps with stance-LQR catches). Stage 2 (`death_auc=0.946`, `43/50` practice) + steady-stance 3-channel `MultiChannelRLS` transfers zero-shot to real MuJoCo `Hopper-v5` across Standard (`298.9` analytic / **`331.5`** compiled 3-DOF fast skill `0.0103 ms/step`), Noisy (`330.5` / `313.2`), and Perturbed `+25%` mass / `+35%` damping (`313.6` / **`316.0`**).
- **MuJoCo `HalfCheetah-v5` (6-DOF continuous-torque quadruped)** ([half_cheetah.md](half_cheetah.md)): 17-D observations, 6-D continuous torques `u ∈ [-1, +1]^6`, and 6-channel `MultiChannelRLS`. Upgraded `framework/skill_distill.py` (7-model probabilistic Gaussian ensemble, top-5 elites, entropy-regularized SAC → pure-NumPy `CompiledSkillPolicy`) distills `sprint_skill.json` (**`0.0058 ms/step`**, mean **`+636.4`** / max **`+697.4`**, `+36.25 m` in 250 steps — **+55%** over TD3) alongside a **68,104 fps (`3,405×`)** hybrid Block HalfCheetah (`death_auc = 0.99998`, `50/50` practice runs, `47/50` recovery scenes). Transfers zero-shot across Standard (`+437.0` analytic / **`+475.0`** compiled 6-DOF fast skill), Noisy (`+484.0` / **`+495.8`**), and Perturbed `+25%` mass / `+35%` damping (`+398.0` / `+356.3`) — a **4× jump** across every condition. (The same SAC-MBPO upgrade lifted `Hopper-v5` standalone `leap_skill.json` from `233.6` → `272.6` → **`415.6`**, max `417.7`, `0.0057 ms/step`.)
- **MuJoCo `Walker2d-v5` (6-DOF unstable bipedal walker with fatal falls)** ([walker2d.md](walker2d.md)): 17-D observations, 6-D continuous torques `u ∈ [-1, +1]^6`, fatal fall termination (`z < 0.80 m` or `|pitch| > 1.0 rad`), and 6-channel `MultiChannelRLS`. SAC-MBPO distills `stride_skill.json` (**`best_eval = 397.7`**, `0.0056 ms/step`) alongside a **62,853 fps (`503×`)** flight/stance hybrid Block Walker2d (`death_auc = 0.928`, `infeasible_right = 1.000`). Transfers zero-shot across Standard (**`371.5`** max `407.0` analytic / `310.1` with **`5/10` full 300-step finishes** distilled), Noisy (`357.1` / `356.7`), and Perturbed `+25%` mass / `+35%` damping (`342.9` / **`344.8`**).
- **3D MuJoCo `Ant-v5` (8-DOF 3D quadruped locomotion)** ([ant.md](ant.md)): 27-D 3D kinematics (height, 4-D orientation quaternion, 8 joints, 14 velocities), 8 continuous joint torques `u ∈ [-1, +1]^8`, fatal flip/collapse termination, and 8-channel `MultiChannelRLS`. Upgraded SAC-MBPO (`s = ns[alive]` rollout filtering, `real_ratio=0.25`, `episode_len=500`) distills `stride_skill.json` (**`best_eval = 486.8`**, **+95%**, `0.0158 ms/step`) alongside a **46,846–57,288 fps (`2,342×–2,864×`)** 3D hybrid Block Ant (`100/100` practice runs, `100/100` recovery scenes). Unified pure-NumPy 8-DOF compiled fast skill (`0.0224 ms/step`) finishes **`26/30` (`87%`)** full 500-step real MuJoCo runs: Standard (**`+349.8` / `8/10`** vs `+301.2` max `+563.8`), Noisy (**`+377.1` / `9/10`**), and Perturbed `+25%` mass / `+35%` damping (**`+367.7` / `9/10`** distilled, **`10/10`** analytic).
- **3D MuJoCo `Humanoid-v5` (17-DOF 3D bipedal humanoid)** ([humanoid.md](humanoid.md)): 45-D 3D kinematics + quaternion, 17 continuous joint torques `u ∈ [-0.4, +0.4]^17`, fatal fall termination, and 17-channel `MultiChannelRLS`. Short-horizon `H=3` SAC-MBPO (`real_ratio=0.35`, `episode_len=1000`, `75` rounds) distills `stride_skill.json` (**`best_eval = 503.1`**, **+68%**, standalone `510.4 ± 44.4`, `0.0230 ms/step`) alongside a **53,358 fps (`800×`)** 3D hybrid Block Humanoid (`death_auc = 0.947`, `61/100` recovery scenes). Zero-shot real MuJoCo transfer beats standalone SAC-MBPO: **`519.0 ± 51.3`** (max **`604.5`**) analytic and **`414.0`** (max **`622.2`**) distilled (`0.0235 ms/step`) Standard, **`473.4` / `391.3`** Noisy, and **`478.9` / `405.4`** under `+20%` mass / `+30%` damping.
- **3D MuJoCo `Pusher-v5` (7-DOF 3D non-prehensile tabletop manipulation)** ([pusher.md](pusher.md)): 23-D arm + movable cylinder + goal kinematics, 7 continuous torques `u ∈ [-2, +2]^7`, contact-radius `0.15 m` mode switching, and 7-channel `MultiChannelRLS`. SAC-MBPO distills `push_skill.json` (`best_eval = -40.5`), `distill_hybrid_ode` compiles a **64,618 fps (`3,231×`)** 2-regime Block Pusher (`death_auc = 1.000`, `infeasible_right = 1.000`), and the hierarchical funnel lifts zero-shot real MuJoCo performance **+17% over standalone SAC-MBPO**: **`-33.8 ± 4.2`** Std (`-38.4` distilled), **`-38.6`** Noisy (`-40.2` distilled), and **`-37.0`** Perturbed `+35%` mass / `+40%` damping (`-40.9` distilled, `0.0311 ms/step`).
- **Zero-RAM, zero-vision-CNN Atari games — unified `discover_pixel_world()`, learned interaction rules (`CompiledInteractionWorld`), & scrolling corridor/shooter (`CompiledScrollingWorld`) across 7 Atari games:**
  - Unified `framework/world_distill.discover_pixel_world()` / `extract_pixel_world()` auto-classifies all five Atari topologies (`paddle_ball`, `brick_grid`, `traffic_lanes`, `combat_formation`, and `maze_2d`) strictly from raw RGB frames + directional action axes with zero RAM and zero per-game layout code.
  - On **Breakout** ([breakout.md](breakout.md)), unsupervised `brick_grid` discovery finds walls (`x=[8, 152], top=32`), horizontal paddle (`y=189, w=16`), destructible `6×18` brick grid (`y=[57, 93]`), and ball speed strictly from 360 raw RGB frames (`0.61s`, **613,453 fps = 20,448× real-time**, `71.15M choices/hr`). Deployed zero-shot on real Atari `ALE/Breakout-v5` from raw RGB pixels alone (`--source pixels`, zero RAM, zero vision CNN), it survives **6/6** 4,000-frame games with **mean score `380.0` (max `401.0`)** analytic and **mean score `360.0` (max `385.0`)** with its compiled pure-NumPy fast skill (`0.0084 ms/step`).
  - On **Freeway** ([freeway.md](freeway.md)), unsupervised `traffic_lanes` discovery finds all **10 simultaneously moving traffic lanes**, each lane's **exact signed speed** (`[-0.33, -0.5, -0.67, -1.0, -2.0, +2.0, +1.0, +0.67, +0.5, +0.33]` px/step), vehicle widths, and the chicken column/RGB strictly from 360 raw RGB frames (`0.47s`, **209,913 fps = 6,997× real-time**, `30.92M choices/hr`, `death_auc = 0.9970`). Deployed zero-shot on real Atari `ALE/Freeway-v5` from raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN), both analytic and compiled pure-NumPy fast skill (`0.0082 ms/step`) score **mean `16.8` (max `18.0`) crossings** across 6 full 4,096-frame games.
  - On **Space Invaders** ([space_invaders.md](space_invaders.md)), unsupervised `combat_formation` discovery finds the marching alien formation RGB, destructible shields, horizontal laser cannon (`x=[31, 125]`), and ascending/descending projectiles strictly from 260 raw RGB frames (`0.40s`, **212,897 fps = 14,193× real-time**, `31.50M choices/hr`, `death_auc = 0.907`, `39/50` dodge scenes). Deployed zero-shot on real Atari `ALE/SpaceInvaders-v5` from raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN), it scores **mean `260.0` (max `515.0`)** analytic and **mean `173.3` (max `270.0`)** with its compiled pure-NumPy fast skill.
  - On **Ms. Pac-Man** ([ms_pacman.md](ms_pacman.md)), unified `discover_pixel_world()` auto-classifies `topology=maze_2d, agent_dof=2d_xy` strictly from raw RGB frames (`1.02s`, zero RAM): discovers `366` walkable corridor cells, `156` pellets, Ms. Pac-Man (`[210, 164, 74]`), and **4 pursuing ghost colors** (**49,959 fps = 3,331× real-time**, `24.71M choices/hr`, `death_auc = 0.913`, `30/50` evade scenes). Deployed zero-shot on real Atari `ALE/MsPacman-v5` from raw RGB pixels alone (`--source pixels`, zero RAM, zero CNN) across 6 diverse post-intro plays, it scores **mean `526.7` (max `1,030.0`)** analytic and **mean `658.3` (max `1,510.0`)** with its compiled pure-NumPy 2D fast skill (`0.0095 ms/step`, `6/6` passed).
  - On **Asterix** ([asterix.md](asterix.md)), `discover_pixel_interactions()` learns all **8 horizontal lanes**, signed speeds, Yellow Asterix RGB (`[182, 182, 42]`), and **hazard vs collectible contact rules** directly from raw RGB pixels + scalar `(reward, life_lost)` events (`5.94s`, zero RAM), compiling straight into the framework's generic `CompiledInteractionWorld` (**`314,553 fps = 20,970×`** with **zero hand-coded game physics** in `domains/asterix/`). Deployed zero-shot on real `ALE/Asterix-v5` from raw RGB pixels alone (`--source pixels`), it scores **mean `550.0` (max `1,150.0`)** analytic and **mean `525.0` (max `650.0`)** compiled 2D fast skill (`0.0058–0.0148 ms/step`, `6/6` passed).
  - On **Riverraid** ([riverraid.md](riverraid.md)), `discover_scrolling_world()` discovers scrolling green riverbanks, blue open channel, vertical scroll velocity (`scroll_vy = 5.0`), yellow fighter jet, and red fuel depots strictly from 360 raw RGB frames (`1.40s`, zero RAM), compiling straight into generic `CompiledScrollingWorld` (**`85,018 fps = 5,668×`**, `28.15M choices/hr`, **zero hand-coded game physics** in `domains/riverraid/`). Deployed zero-shot on real `ALE/Riverraid-v5` from raw RGB pixels alone (`--source pixels`), it scores **mean `586.7` (max `660.0`)** analytic and **mean `1,081.7` (max `1,890.0`, `6/6` passed)** with its compiled pure-NumPy fast skill (`0.0065–0.0090 ms/step`).
  - On **Pong** ([pong.md](pong.md)), `--use world=distilled --use controller=distilled --source pixels` wins **4/4** real games **21–0** in `8,198–8,216` frames.
- **SMB parameterized 46-D geometry fast skill + on-policy DAgger + O(1) airborne guards (2026-12-10):** Upgrading SMB's compiled fast skill (`--use controller=distilled`) with a 46-D local 8-column floor/wall clearance strip, on-policy DAgger (`94,464` samples, **`98.63%`** feasibility accuracy, `0.033 ms/jump`, zero search rollouts), and O(1) rising-jump pit-clearance & descending enemy-avoidance guards finishes real NES **World 1-1 `4/4` (`100%`)** across all **`3,161 px` to the flagpole (`score 1,500`, `3,670f`)** with zero rollout search!
- **Zero-code `AutoContinuousDomain` + `AutoPixelDomain` + `AutoCameraDomain` (`framework/onboard.py --train [--camera]`), camera-only continuous control, closed-loop lifelong ODE & visual refinement (`framework/lifelong.py`), & multi-world trunk pretraining (`framework/pretrain.py`):**
  - Proven end-to-end with **zero files under `retroagi/domains/`** across **7 unseen/camera environments**: `Swimmer-v5` (`5/5`, `29.4±1.3`), `InvertedDoublePendulum-v5` (`129.1±31.4`), `ALE/DemonAttack-v5` (`5/5`, `102.0±36.6`, `552k fps`), `ALE/Phoenix-v5` (`5/5`, `606.0±334.6`, max `1,270`, `413k fps`), `ALE/Galaxian-v5` (`4/5`, `792.0±166.1`, max `1,080`, `533k fps`), camera-only **`CartPole-v1 --camera --train` (`5/5` perfect `500.0±0.0`, `370k fps`)**, and camera-only **`Pendulum-v1 --camera --train` (`5/5`, `-215.0±93.7`, `155k fps`)**.
  - Camera-only `--source pixels` (zero CNNs, zero ground-truth `obs`): recovers `Pendulum-v1` ODE (`dy0 = +0.151*u0 + 0.755*sin(theta)`) and achieves `15/15` analytic / `15/15` distilled / `10/10` Perturbed on `Pendulum-v1` and `13/15` (`4.0 mm`) analytic / `14/15` (`4.9 mm`) distilled / `10/10` (`4.4 mm`) Perturbed on MuJoCo `Reacher-v5`.
  - Closed-loop `SurpriseMonitor` + `VisualSurpriseMonitor` recovers actuator-reversed heavy `Pendulum-v1` `0/10 → 10/10` in `0.70s` (`8.18M×` ODE error cut), cuts damaged MuJoCo `HalfCheetah-v5` 17-D held-out MAE `6.33×` in `3.2 ms`, and recovers raw-RGB visual rule polarity flips + novel hazards `15.0 → 2,795.0` (`186×`) in `0.047 ms` with zero policy updates.
  - Self-supervised spatial-softmax visual keypoints (`framework/visual_keypoints.py`, zero state labels, zero color thresholds): learns side-view MuJoCo `Hopper-v5` body keypoints in `5.7–9.3s` (**`mean R² = 0.8568`**, `torso_z = 0.9643`, **`374k–432k fps`** keypoint ODE, camera-only closed-loop max **`150.0`**) and `HalfCheetah-v5` (`torso_z R² = 0.818`, **`412k–426k fps`**).
  - Multi-world shared Transformer trunk pretraining (`framework/pretrain.py`) cuts 5% few-shot `death_bce` (`0.4035 → 0.3795`) and `chances_bce` (`0.2658 → 0.2475`) on unseen 17-DOF `humanoid` from a 4-robot shared trunk.
