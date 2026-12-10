# Breakout: zero-RAM, zero-vision-CNN raw-pixel discovery (Atari 2600)

Breakout (Atari 2600 `ALE/Breakout-v5`) is the seventh domain the framework
plays, proving **unsupervised raw-pixel Stage 1 discovery on a second visual
arcade game** with a **destructible `6×18` brick grid**, horizontal paddle,
multi-wall ball bounces, and score-dependent brick rows — using **zero RAM
reads**, **zero trained vision CNN**, **zero hand-coded game geometry**, and
**zero changes to `retroagi/framework/`**.

## Stage 1: unsupervised raw-RGB discovery (`0.61s`, 360 real frames)

`retroagi/domains/breakout/distill.py` runs 360 exploratory steps (`0.61s`) in
real `ALE/Breakout-v5` observing only raw `(210, 160, 3)` RGB screens and its
own actions (`NOOP`, `FIRE`, `RIGHT`, `LEFT`):

- `framework/world_distill.discover_grid_layout` computes the temporal median
  background, detects vertical side walls (`x=[8, 152]`) and the neutral-color
  top wall (`y_min=32`), identifies the horizontal agent paddle (`y=189`,
  `w=16`) purely by correlating horizontal foreground displacement with
  `RIGHT`/`LEFT` actions, and locates the colored destructible `6×18` brick
  band (`y=[57, 93]`).
- `extract_grid_entities` measures paddle speed and ball velocity (`v=(2.0, 2.0)`)
  strictly from raw pixel tracks and compiles into pure-NumPy
  `DistilledBreakoutModel` (`retroagi/domains/breakout/distilled_world.py`,
  saved to `artifacts/breakout/distilled_world.json`, zero `ale_py`,
  `gymnasium`, or PyTorch imports):

| Metric | Result |
|---|---|
| Stage 1 raw-pixel discovery time (360 real frames, zero RAM) | **`0.61s`** |
| Auto-discovered playfield walls & paddle | **`x=[8, 152]`, `top=32`, `paddle_y=189`, `w=16`** |
| Auto-discovered destructible brick grid & ball velocity | **`y=[57, 93]` (`6×18` bricks), `v=(2.0, 2.0)`** |
| Compiled Block Breakout speed (one CPU core) | **`613,453 fps` (`20,448×` real-time at 30 Hz)** |

## Stage 2: unified pipeline & compiled pure-NumPy fast skill

Running the unified `retroagi/framework/pipeline.py` inside Distilled Block
Breakout samples **58,986 macro-choices in 3 seconds** (**71.15 million choices
per hour**), trains an outcome network (`death_auc = 0.929`,
`death_error = 0.0077`, `infeasible_right = 0.9999`, `stuck_right = 0.974`,
`46/50` practice levels finished, **`50/50` (`100%`)** return scenes passed),
and pairs it with two pure-NumPy low-level controllers (zero rollout search):

- **Analytic (`--use controller=analytic`, default):** $O(1)$ closed-form
  wall-reflection intercept predictor (`predict_intercept_x`) + 5-zone paddle
  offset aiming in plain arithmetic.
- **Distilled Fast Skill (`--use controller=distilled`):** a tiny 32×32
  pure-NumPy `CompiledSkillPolicy` (`artifacts/breakout/fast_skill.json`,
  distilled in **`0.29s`**, **`99.88%`** accuracy, running in
  **`0.0084 ms/step`** = 119,000 steps/s, zero PyTorch).

## Zero-shot real Atari `ALE/Breakout-v5` results (raw RGB pixels, zero RAM, zero CNN)

Evaluated directly on real Atari `ALE/Breakout-v5` (`--source pixels`, zero RAM
reads, zero trained vision CNN) across 6 distinct opening offsets for 4,000
frames each:

| Controller (`--source pixels`, zero RAM, zero CNN) | 4,000-frame survival | Mean score | Max score | Lives left at 4,000f |
|---|---|---|---|---|
| Analytic (`--use controller=analytic`) | **6 / 6 (100%)** | **`380.0`** | **`401.0`** | `1–3` |
| Compiled pure-NumPy fast skill (`--use controller=distilled`, `0.0084 ms/step`) | **6 / 6 (100%)** | **`360.0`** | **`385.0`** | `1–3` |

## Commands

```bash
# Stage 1: discover Breakout geometry & dynamics from raw RGB pixels + compile fast skill (<1s)
python -m retroagi.domains.breakout.distill --output artifacts/breakout/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real raw-pixel play)
python -m retroagi.framework.pipeline --domain breakout --name brk_1 --distill --rounds 1 --levels 200 --scenes 200 --steps 4000 --real-level Start --real-source pixels --real-runs 4 --real-frames 2000

# Play real Atari ALE/Breakout-v5 zero-shot from raw RGB pixels with the compiled pure-NumPy fast skill
python -m retroagi.framework.play --domain breakout --use controller=distilled --level Start --source pixels --runs 4 --frames 4000 --model artifacts/block_breakout/outcome_brk_1_1/outcome.pt
```
