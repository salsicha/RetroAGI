# Unified 15-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **15 registered domains** — covering **8 classic &
visual Atari/NES games** (7 zero-RAM raw-pixel Atari games including
zero-code-physics `Asterix` and scrolling `Riverraid`), **2 nonlinear Gymnasium
ODEs**, and **5 MuJoCo continuous-torque robotics environments** (up to 6-DOF
unstable bipedal `Walker2d-v5` and **3D 8-DOF quadruped `Ant-v5`**).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `749,450` | `12,491×` | `0.0051` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `554,051` | `27,702×` | `0.0056` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `234,438` | `4,689×` | `0.0057` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `76,466` | `612×` | `0.0063` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `67,326` | `3,366×` | `0.0174` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `40,058` | `320×` | `0.0180` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `ant` | `38,394` | `1,920×` | `0.0219` | fin `1/3` · score `42.7±52.5` · `111f` | fin `1/3` · score `56.8±73.5` · `99f` |
| `breakout` | `237,659` | `7,922×` | `0.0096` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `185,704` | `6,190×` | `0.0055` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `201,372` | `13,425×` | `0.0196` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `48,388` | `3,226×` | `0.0055` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `314,553` | `20,970×` | `0.0058` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `riverraid` | `59,626` | `3,975×` | `0.0065` | fin `2/3` · score `633.3±37.7` · `221f` | fin `3/3` · score `966.7±75.4` · `368f` |
| `pong` | `479,046` | `7,984×` | `0.0060` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `13,022` | `217×` | `0.0302` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `0/3` · score `400.0±0.0` · `2140f` |

> **Notes:**
> - All **seven** Atari domains (`breakout`, `freeway`, `space_invaders`,
>   `ms_pacman`, `asterix`, `riverraid`, and `pong`) run with `--source pixels`
>   — **zero RAM reads and zero trained vision CNNs**, powered by
>   `discover_pixel_world()`, `discover_pixel_interactions()`, and
>   `discover_scrolling_world()` in
>   [world_distill.py](../retroagi/framework/world_distill.py).
> - Both `asterix` (`CompiledInteractionWorld`, `314,553 fps`) and `riverraid`
>   (`CompiledScrollingWorld`, `59,626–85,018 fps`) run with **zero hand-coded
>   game physics** inside their domain packages.
> - Every **Compiled Fast Skill** runs in **pure NumPy** (`0.0051–0.0302 ms/step`,
>   zero PyTorch at runtime). On `half_cheetah`, `ant`, `ms_pacman`, `asterix`,
>   `riverraid` (`966.7` vs `633.3`), `freeway`, and `pong`, the pure-NumPy
>   compiled fast skill **matches or beats** the analytic controller zero-shot.
> - On `smb`, combining DAgger (`94,464` samples) with O(1) airborne
>   pit-clearance and descending enemy-avoidance guards pushed zero-search real
>   NES World 1-1 `speed_run` from `501f / 100` to **`2,140f / 400`** (`1,413 px`).

## Reproducing the scorecard, demo reel & turnkey onboarding

```bash
# Full 15-domain multi-seed scorecard (mean ± std + non-aliased Atari starts)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Turnkey Stage 1 auto-onboarding for any unseen Gymnasium / MuJoCo / ALE env
python -m retroagi.framework.onboard --env ALE/Riverraid-v5
python -m retroagi.framework.onboard --env Ant-v5

# Side-by-side raw-environment vs platonic block-world GIF demo reel
python scripts/dev/record_reel.py --domains breakout freeway space_invaders ms_pacman asterix riverraid walker2d half_cheetah ant --frames 240 --controller distilled
```
