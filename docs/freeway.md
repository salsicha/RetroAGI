# Freeway: zero-RAM multi-entity 10-lane raw-pixel discovery (Atari 2600)

Freeway (Atari 2600 `ALE/Freeway-v5`) is the eighth domain the framework plays,
proving **unsupervised raw-RGB Stage 1 discovery on a crowded multi-entity
arcade game** with **10 simultaneously moving traffic lanes** (vehicles moving
left and right at 5 distinct speeds), vertical agent navigation, and collision
stun/knockback — using **zero RAM reads**, **zero trained vision CNN**, **zero
hand-coded lane speeds or coordinates**, and **zero changes to
`retroagi/framework/`**.

## Stage 1: unsupervised 10-lane raw-RGB discovery (`0.47s`, 360 real frames)

`retroagi/domains/freeway/distill.py` runs 360 exploratory steps (`0.47s`) in
real `ALE/Freeway-v5` observing only raw `(210, 160, 3)` RGB screens and its
own actions (`NOOP`, `UP`, `DOWN`):

- `framework/world_distill.discover_lane_layout` computes the temporal median
  background, segments all **10 horizontal traffic lanes** (`y=[27, 36]` through
  `y=[171, 180]`), identifies the vertical chicken column (`x=[44, 49]`) and
  RGB color signature (`[252, 252, 84]`) purely by correlating vertical
  displacement with `UP`/`DOWN` actions, and measures every lane's **exact
  signed speed** via 1-D circular horizontal cross-correlation across frames:
  **`[-0.33, -0.50, -0.67, -1.00, -2.00, +2.00, +1.00, +0.67, +0.50, +0.33]`**
  px/step (exact Atari 2600 harmonic traffic speeds at `frameskip=2`).
- Compiles into pure-NumPy `DistilledFreewayModel`
  (`retroagi/domains/freeway/distilled_world.py`, saved to
  `artifacts/freeway/distilled_world.json`, zero `ale_py`, `gymnasium`, or
  PyTorch imports):

| Metric | Result |
|---|---|
| Stage 1 raw-pixel discovery time (360 real frames, zero RAM) | **`0.47s`** |
| Auto-discovered traffic lanes & exact speeds | **`10` lanes**, **`[-0.33, -0.5, -0.67, -1.0, -2.0, +2.0, +1.0, +0.67, +0.5, +0.33]`** px/step |
| Compiled Block Freeway speed (one CPU core) | **`209,913 fps` (`6,997×` real-time at 30 Hz)** |

## Stage 2: 10-lane transformer outcome network & compiled fast skill

Running the unified `retroagi/framework/pipeline.py` inside Distilled Block
Freeway encodes the chicken plus **10 variable-slot lane tokens** (relative
`dy`, lane velocity, nearest vehicle distance, time-to-impact, overlap flag) so
the `OutcomeNetwork` attends across all 10 lanes simultaneously:

- Samples **17,635 multi-lane crossing choices in 2 seconds** (**30.92 million
  choices per hour**) and trains to **`death_auc = 0.9970`**,
  **`infeasible_right = 0.9987`**, **`stuck_right = 0.9996`**, and
  **`progress_error = 0.93`**.
- **Analytic (`--use controller=analytic`, default):** pure-arithmetic lane
  stepping (`advance(1/2)`, `wait(4/8)`, `retreat(1)`).
- **Distilled Fast Skill (`--use controller=distilled`):** a tiny 24×24
  pure-NumPy `CompiledSkillPolicy` (`artifacts/freeway/fast_skill.json`,
  distilled in **`0.18s`**, **`99.82%`** accuracy, running in
  **`0.0082 ms/step`** = 122,000 steps/s, zero PyTorch).

## Zero-shot real Atari `ALE/Freeway-v5` results (raw RGB pixels, zero RAM, zero CNN)

Evaluated directly on real Atari `ALE/Freeway-v5` (`--source pixels`, zero RAM
reads, zero trained vision CNN) across 6 full 4,096-frame games with distinct
opening offsets:

| Controller (`--source pixels`, zero RAM, zero CNN) | Full-game crossings (6 runs) | Mean crossings | Max crossings |
|---|---|---|---|
| Analytic (`--use controller=analytic`) | `[17, 16, 16, 18, 16, 18]` | **`16.8`** | **`18.0`** |
| Compiled pure-NumPy fast skill (`--use controller=distilled`, `0.0082 ms/step`) | `[17, 16, 16, 18, 16, 18]` | **`16.8`** | **`18.0`** |

## Commands

```bash
# Stage 1: discover all 10 traffic lanes & speeds from raw RGB pixels + compile fast skill (<1s)
python -m retroagi.domains.freeway.distill --output artifacts/freeway/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real raw-pixel play)
python -m retroagi.framework.pipeline --domain freeway --name frw_1 --distill --rounds 1 --levels 250 --scenes 250 --steps 4000 --real-level Start --real-source pixels --real-runs 4 --real-frames 4000

# Play real Atari ALE/Freeway-v5 zero-shot from raw RGB pixels with the compiled pure-NumPy fast skill
python -m retroagi.framework.play --domain freeway --use controller=distilled --level Start --source pixels --runs 4 --frames 4000 --model artifacts/block_freeway/outcome_frw_1_1/outcome.pt
```
