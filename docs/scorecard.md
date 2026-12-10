# Unified 16-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **16 registered domains** (plus 2 zero-code
auto-onboarded environments in [results.md](results.md)) — covering **8 classic
& visual Atari/NES games** (7 zero-RAM raw-pixel Atari games including
zero-code-physics `Asterix` and scrolling `Riverraid`), **2 nonlinear Gymnasium
ODEs**, and **6 MuJoCo continuous-torque robotics environments** (up to 6-DOF
unstable bipedal `Walker2d-v5`, 3D 8-DOF `Ant-v5`, and **17-DOF 3D
`Humanoid-v5`**).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `733,104` | `12,218×` | `0.0051` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `558,002` | `27,900×` | `0.0058` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `231,840` | `4,637×` | `0.0058` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `75,501` | `604×` | `0.0064` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `66,520` | `3,326×` | `0.0180` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `33,184` | `266×` | `0.0189` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `ant` | `32,894` | `1,645×` | `0.0256` | fin `1/3` · score `42.7±52.5` · `111f` | fin `1/3` · score `56.8±73.5` · `99f` |
| `humanoid` | `31,893` | `478×` | `0.0253` | fin `0/3` · score `363.4±30.1` · `72f` | fin `0/3` · score `352.6±40.4` · `68f` |
| `breakout` | `234,654` | `7,822×` | `0.0096` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `180,440` | `6,015×` | `0.0055` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `187,810` | `12,521×` | `0.0068` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `46,333` | `3,089×` | `0.0058` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `311,608` | `20,774×` | `0.0061` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `riverraid` | `59,720` | `3,981×` | `0.0066` | fin `0/3` · score `496.7±4.7` · `219f` | fin `3/3` · score `960.0±206.1` · `406f` |
| `pong` | `494,405` | `8,240×` | `0.0060` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `12,543` | `209×` | `0.0332` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `3/3` · score `1000.0±0.0` · `2965f` |

> **Highlights:**
> - **16/16 domains run pure-NumPy Compiled Fast Skills (`0.0051–0.0332 ms/step`,
>   zero PyTorch at runtime)** — including **SMB finishing real NES World 1-1
>   `3/3` (`100%`) at `score 1,000` (`3,161 px`, `2,965f`) with ZERO rollout
>   search**!
> - All **seven** Atari domains run with `--source pixels` (**zero RAM, zero
>   vision CNN**), and both `asterix` (`311,608 fps`) and scrolling `riverraid`
>   (`59,720 fps`, `3/3` distilled `960.0±206.1`) use **zero hand-coded game
>   physics**.
> - See [results.md](results.md) for the visual showcase strip, ablations, and
>   zero-code `onboard.py --train` results on unseen `InvertedDoublePendulum-v5`
>   and `Swimmer-v5`.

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
