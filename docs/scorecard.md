# Unified 16-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **16 registered domains** (plus **5 unseen zero-code
auto-onboarded environments**, camera-only continuous control, and lifelong
refinement in [results.md](results.md)) — covering **8 classic & visual
Atari/NES games** (7 zero-RAM raw-pixel Atari games including zero-code-physics
`Asterix` and scrolling `Riverraid`), **2 nonlinear Gymnasium ODEs**, and **6
MuJoCo continuous-torque robotics environments** (up to 6-DOF unstable bipedal
`Walker2d-v5`, 3D 8-DOF `Ant-v5`, and **17-DOF 3D `Humanoid-v5`**).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains and 500-step horizons on
3D `ant` and `humanoid`):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `753,918` | `12,565×` | `0.0050` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `517,255` | `25,863×` | `0.0054` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `225,222` | `4,504×` | `0.0056` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `80,589` | `645×` | `0.0062` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `66,518` | `3,326×` | `0.0247` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `38,909` | `311×` | `0.0170` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `ant` | `38,812` | `1,941×` | `0.0182` | fin `2/3` · score `304.0±154.4` · `364f` | fin `2/3` · score `314.5±228.0` · `337f` |
| `humanoid` | `37,133` | `557×` | `0.0194` | fin `0/3` · score `437.7±37.0` · `89f` | fin `0/3` · score `409.7±17.7` · `86f` |
| `breakout` | `201,114` | `6,704×` | `0.0101` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `186,358` | `6,212×` | `0.0054` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `253,352` | `16,890×` | `0.0052` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `50,134` | `3,342×` | `0.0055` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `339,218` | `22,614×` | `0.0055` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `riverraid` | `65,048` | `4,336×` | `0.0059` | fin `0/3` · score `496.7±4.7` · `219f` | fin `3/3` · score `960.0±206.1` · `406f` |
| `pong` | `532,612` | `8,877×` | `0.0054` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `12,781` | `213×` | `0.0973` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `3/3` · score `1500.0±0.0` · `3670f` |

> **Highlights:**
> - **16/16 domains run pure-NumPy Compiled Fast Skills (`0.0050–0.0973 ms/step`,
>   zero PyTorch at runtime)** — including **SMB finishing real NES World 1-1
>   `3/3` (`100%`) at `score 1,500` (`3,161 px`, `3,670f`) with ZERO rollout
>   search**!
> - **500-step 3D robotics leap:** `ant` jumped `5.5×` (`304.0±154.4` /
>   `314.5±228.0` distilled) and 17-DOF `humanoid` jumped to `437.7±37.0` /
>   `409.7±17.7` distilled.
> - All **seven** Atari domains plus camera-only `pendulum` and `reacher` run
>   with `--source pixels` (**zero RAM, zero vision CNN**), and both `asterix`
>   (`339,218 fps`) and scrolling `riverraid` (`65,048 fps`, `3/3` distilled
>   `960.0±206.1`) use **zero hand-coded game physics**.
> - See [results.md](results.md) for the visual showcase strip, ablations,
>   zero-code `onboard.py --train` results on 5 unseen continuous & raw-RGB
>   environments, camera-only continuous control, and lifelong Stage 1 refinement.

## Reproducing the scorecard, demo reel & zero-code onboarding

```bash
# Full 16-domain multi-seed scorecard (mean ± std + non-aliased Atari starts)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Zero-code end-to-end auto-onboarding on any unseen continuous MuJoCo/Gym env
python -m retroagi.framework.onboard --env Swimmer-v5 --train
python -m retroagi.framework.onboard --env InvertedDoublePendulum-v5 --train

# Side-by-side raw-environment vs platonic block-world GIF demo reel & PNG strip
python scripts/dev/make_showcase.py
python scripts/dev/record_reel.py --domains breakout freeway space_invaders ms_pacman asterix riverraid walker2d half_cheetah ant --frames 240 --controller distilled
```
