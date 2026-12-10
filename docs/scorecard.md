# Unified 13-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **13 registered domains** — covering **7 classic &
visual Atari/NES games** (with zero-RAM raw-pixel discovery on Pong, Breakout,
Freeway, Space Invaders, Ms. Pac-Man, and zero-code-physics Asterix), **2
nonlinear Gymnasium ODEs**, and **4 MuJoCo continuous-torque robotics
environments** (up to 6-DOF unstable bipedal `Walker2d-v5` and 6-DOF quadruped
`HalfCheetah-v5`).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `765,980` | `12,766×` | `0.0050` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `566,798` | `28,340×` | `0.0055` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `235,678` | `4,714×` | `0.0054` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `79,737` | `638×` | `0.0063` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `68,104` | `3,405×` | `0.0237` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `38,446` | `308×` | `0.0148` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `breakout` | `167,685` | `5,590×` | `0.0107` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `193,948` | `6,465×` | `0.0052` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `211,545` | `14,103×` | `0.0064` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `47,617` | `3,174×` | `0.0056` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `318,808` | `21,254×` | `0.0059` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `pong` | `520,966` | `8,683×` | `0.0058` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `10,427` | `174×` | `0.0674` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `0/3` · score `300.0±0.0` · `1077f` |

> **Notes:**
> - All **six** Atari domains (`breakout`, `freeway`, `space_invaders`,
>   `ms_pacman`, `asterix`, and `pong`) run with `--source pixels` — **zero RAM
>   reads and zero trained vision CNNs**, powered by unified unsupervised raw-RGB
>   discovery (`discover_pixel_world()` and `discover_pixel_interactions()`) in
>   [world_distill.py](../retroagi/framework/world_distill.py).
> - `asterix` runs on the framework's generic `CompiledInteractionWorld`
>   (`318,808 fps = 21,254×`) with **zero hand-coded game physics** in
>   `retroagi/domains/asterix/`.
> - Every **Compiled Fast Skill** runs in **pure NumPy** (`0.0050–0.0674 ms/step`,
>   zero PyTorch at runtime). On `half_cheetah` (`494.3` vs `444.8`), `ms_pacman`
>   (`603.3` vs `426.7`), `asterix` (`566.7` vs `366.7`), `freeway`, and `pong`,
>   the compiled pure-NumPy fast skill **matches or beats** the analytic
>   controller zero-shot.
> - On `smb`, adding on-policy DAgger (`94,464` samples, `98.63%` feasibility
>   accuracy) lifted zero-search real NES World 1-1 `speed_run` from `501f / 100`
>   to **`1,077f / 300`** (`803 px`) and `max_points` to **`2,165f / 800`**
>   (`1,795 px`).

## Reproducing the scorecard & visual demo reel

```bash
# Full 13-domain multi-seed scorecard (mean ± std + non-aliased Atari starts)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Side-by-side raw-environment vs platonic block-world GIF demo reel
python scripts/dev/record_reel.py --domains breakout freeway space_invaders ms_pacman asterix walker2d half_cheetah --frames 240 --controller distilled

# Fast Stage-1-only throughput & fast-skill check (no real simulators required)
python -m retroagi.framework.scorecard --skip-real
```
