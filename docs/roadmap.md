# Roadmap: Autonomous Intelligence and Sim-to-Real Platform

RetroAGI has two joint goals ([requirements.md](requirements.md)):

1. **A practical, composable sim-to-real platform:** keep the hierarchical split between a fast reactive controller and a slower learned decision layer, fix the predictor, chooser, and domain randomization, get Super Mario Bros World 1-1 and the held-out real levels passing reliably from the screen, and replace hand-written rules with learned dynamics.
2. **A general autonomous intelligent system:** distill the world model, dynamics, and low-level skills themselves from interaction into a fast low-resolution block world first, and then train and distill the agent inside that learned block world.

Both goals share one architecture behind the interfaces in [interfaces.py](../retroagi/framework/interfaces.py) and `Domain.parts` (`--use PART=NAME`). Today's hand-written Block SMB, jump planner, and enemy rules serve as scaffolding and benchmarks: we make the sim-to-real decision loop reliable first, then replace each hand-written component with a learned or distilled equivalent one interface at a time against that working bar.

```mermaid
flowchart TB
    subgraph REAL["Real Environment (Emulator / Robot)"]
        E["Frames, Actions, Outcomes"]
    end

    subgraph DISTILL["Phase 4: World and Skill Distillation"]
        W["Learned Object-Centric World Model<br/>(distilled into fast Block World)"]
        G["Procedural Block-World Generator<br/>(recombined motifs + uncertainty randomization)"]
        W --> G
    end

    subgraph SIM["Fast Abstract Block World (100x+ real-time)"]
        S["Randomized Worlds +<br/>Synthetic Perception and Physics Noise"]
    end

    subgraph AGENT["Hierarchical Agent (framework/interfaces.py)"]
        P["Perception + Belief Tracker<br/>(state + uncertainty)"]
        O["Slow Decision Layer (~2-5 Hz)<br/>Calibrated Ensemble Predictor +<br/>Risk-Sensitive Chooser"]
        K["Fast Control Layer (60-1000 Hz)<br/>Adaptive Dynamics + Distilled Skill Controller"]
        P --> O --> K
        P --> K
    end

    E -. "Phase 4: limited interaction" .-> W
    G --> S
    S -- "train policy and distill fast skills" --> O
    S -- "train / adapt dynamics and skills" --> K
    E -- "deploy (zero-shot + safe online ID)" --> P
    K -- "actions" --> E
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

- Stop adding edge-case patches to [controller.py](../retroagi/domains/smb/controller.py) and [planner.py](../retroagi/domains/smb/planner.py) once the in-flight `fixes3_20261206` retraining finishes.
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

Prove the full distillation loop on **Pong** first (fast 45-minute loop), then scale to **Super Mario Bros**:

1. **Self-supervised entity and geometry discovery:** Extract moving entities, static geometry, and agent motion from raw frames and actions without game-memory labels (keeping game memory solely as a measurement yardstick).
2. **Factored object-centric world model → fast Block World:** From a bounded interaction budget in the real environment, learn static contact/hazard/reward rules and entity dynamics, pair them with a procedural scene generator that recombines discovered motifs into novel randomized block worlds (still never memorizing real layouts), and compile the result so it runs 100×–1000× faster than real time. An ensemble of learned world models supplies natural domain randomization where the model is uncertain.
3. **Distill skills and policy inside the learned block world:** Train the fast reactive skill controller and slow outcome/value chooser inside the distilled block world and deploy zero-shot to the real game.

### Phase 5: Third unseen domain

Validate the full pipeline — world distillation into a fast abstract block world, skill and chooser training inside it, and zero-shot transfer with safe online dynamics adaptation — on a third, structurally different domain (such as continuous-physics control or a robotics simulator) without hand-coded domain physics or planner rules.
