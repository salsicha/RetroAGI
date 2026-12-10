# Space Invaders: zero-RAM marching formation & projectile discovery (Atari 2600)

Space Invaders (Atari 2600 `ALE/SpaceInvaders-v5`) is the tenth domain the
framework plays, extending unsupervised raw-RGB Stage 1 discovery to a **combat
and projectile topology**: a **marching alien formation** that reverses at
walls and descends, **destructible shields**, a horizontal laser cannon, and
**simultaneous player laser + incoming enemy bullets** — with **zero RAM
reads**, **zero trained vision CNN**, and **zero changes to
`retroagi/framework/`**.

## Stage 1: unsupervised combat raw-RGB discovery (`0.40s`, 260 real frames)

`retroagi/domains/space_invaders/distill.py` sweeps across the screen for 260
frames (`0.40s`) in real `ALE/SpaceInvaders-v5` observing only raw RGB frames
and actions:

- `framework/world_distill.discover_combat_layout` detects the horizontal
  ground line (`y=195`), identifies the green player ship (`y=188`, `x=[31, 125]`,
  `speed=2.0 px/step`) via action-motion correlation, segments the orange
  destructible shield band (`y=166`), and extracts the marching alien formation
  RGB signature (`[134, 134, 29]`).
- `extract_combat_entities` extracts all surviving aliens and separates
  ascending player lasers from descending enemy projectiles strictly from raw
  RGB frames.
- Compiles into pure-NumPy `DistilledSpaceInvadersModel`
  (`artifacts/space_invaders/distilled_world.json`, zero `ale_py`, `gymnasium`,
  or PyTorch imports):

| Metric | Result |
|---|---|
| Stage 1 raw-pixel discovery time (260 real frames, zero RAM) | **`0.40s`** |
| Auto-discovered playfield & entity signatures | `x=[31, 125]`, `player_y=188`, `shield_y=166`, `alien_rgb=[134, 134, 29]` |
| Compiled Block Space Invaders speed (one CPU core) | **`212,897 fps` (`14,193×` real-time at 15 Hz)** |

## Stage 2: multi-entity combat outcome network & compiled fast skill

Running `retroagi/framework/pipeline.py` inside Distilled Block Space Invaders
encodes the player ship plus up to **9 entity tokens** (top-3 incoming enemy
projectiles + top-6 nearest/lowest aliens), sampling **18,045 combat choices in
2 seconds** (**31.50 million choices per hour**) and training to
**`death_auc = 0.907`**, **`infeasible_right = 1.000`**, **`stuck_right = 0.983`**,
and **`39/50` (`78%`)** dodge skill scenes passed.

- **Analytic (`--use controller=analytic`, default):** pure-arithmetic target
  alignment + firing + early threat-interrupt dodge (`attack_nearest`,
  `attack_lowest`, `dodge_left`, `dodge_right`, `hold_fire`).
- **Distilled Fast Skill (`--use controller=distilled`):** tiny 32×32 pure-NumPy
  `CompiledSkillPolicy` (`artifacts/space_invaders/fast_skill.json`, distilled
  in `0.28s`, **`99.60%`** accuracy, zero PyTorch).

## Zero-shot real Atari `ALE/SpaceInvaders-v5` results (raw RGB pixels, zero RAM, zero CNN)

Evaluated directly on real Atari `ALE/SpaceInvaders-v5` (`--source pixels`, zero
RAM reads, zero trained vision CNN) across 6 distinct opening offsets:

| Controller (`--source pixels`, zero RAM, zero CNN) | Scores (6 runs) | Mean score | Max score | Mean frames |
|---|---|---|---|---|
| Analytic (`--use controller=analytic`) | `[130, 515, 515, 175, 130, 95]` | **`260.0`** | **`515.0`** | `449` |
| Compiled pure-NumPy fast skill (`--use controller=distilled`) | `[270, 80, 80, 110, 270, 230]` | **`173.3`** | **`270.0`** | `433` |

## Commands

```bash
# Stage 1: discover Space Invaders combat layout from raw RGB pixels + compile fast skill (<1s)
python -m retroagi.domains.space_invaders.distill --output artifacts/space_invaders/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real raw-pixel play)
python -m retroagi.framework.pipeline --domain space_invaders --name si_2 --distill --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Start --real-source pixels --real-runs 4 --real-frames 2000
```
