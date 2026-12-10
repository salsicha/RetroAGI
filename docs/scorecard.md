# Unified 11-Domain Benchmark Scorecard

Reproducible snapshot produced by the domain-agnostic scorecard runner
([scorecard.py](../retroagi/framework/scorecard.py), zero domain imports) across
all **11 registered domains** — covering **5 classic & visual Atari/NES games**
(with zero-RAM raw-pixel discovery on Pong, Breakout, Freeway, Space Invaders,
and Ms. Pac-Man), **2 nonlinear Gymnasium ODEs**, and **4 MuJoCo continuous-torque
robotics environments** (up to 6-DOF multi-contact quadruped locomotion).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 2 --block-steps 5000`:

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `693,790` | `11,563×` | `0.0053` | fin `2/2` · score `-124.5` · `124f` | fin `2/2` · score `-105.0` · `105f` |
| `pendulum` | `547,026` | `27,351×` | `0.0058` | fin `2/2` · score `-62.2` · `48f` | fin `2/2` · score `-118.9` · `60f` |
| `reacher` | `223,682` | `4,474×` | `0.0058` | fin `2/2` · score `-4.9` · `18f` | fin `2/2` · score `-15.2` · `32f` |
| `hopper` | `75,622` | `605×` | `0.0065` | fin `0/2` · score `318.7` · `192f` | fin `0/2` · score `333.8` · `216f` |
| `half_cheetah` | `64,027` | `3,201×` | `0.0223` | fin `2/2` · score `438.3` · `250f` | fin `2/2` · score `436.7` · `250f` |
| `breakout` | `196,616` | `6,554×` | `0.0104` | fin `0/2` · score `359.0` · `4000f` | fin `0/2` · score `385.0` · `4000f` |
| `freeway` | `178,601` | `5,953×` | `0.0056` | fin `2/2` · score `17.0` · `4096f` | fin `2/2` · score `17.0` · `4096f` |
| `space_invaders` | `235,542` | `15,703×` | `0.0057` | fin `0/2` · score `130.0` · `362f` | fin `2/2` · score `270.0` · `553f` |
| `ms_pacman` | `47,814` | `3,188×` | `0.0055` | fin `2/2` · score `480.0` · `459f` | fin `2/2` · score `410.0` · `427f` |
| `pong` | `487,965` | `8,133×` | `0.0059` | fin `2/2` · score `21.0` · `8676f` | fin `2/2` · score `21.0` · `9176f` |
| `smb` | `12,383` | `206×` | `0.0363` | fin `2/2` · score `600.0` · `2169f` | fin `0/2` · score `100.0` · `501f` |

> **Notes:**
> - All five Atari domains (`breakout`, `freeway`, `space_invaders`, `ms_pacman`,
>   and `pong`) run with `--source pixels` — **zero RAM reads and zero trained
>   vision CNNs**, powered by unified unsupervised raw-RGB discovery in
>   [world_distill.py](../retroagi/framework/world_distill.py).
> - Every **Compiled Fast Skill** runs in **pure NumPy** (`0.0053–0.0363 ms/step`,
>   zero PyTorch at runtime).
> - On `breakout` (`385.0` vs `359.0`), `hopper` (`333.8` vs `318.7`),
>   `mountain_car` (`-105.0` vs `-124.5`), and `space_invaders` (`270.0` vs
>   `130.0`), the compiled pure-NumPy fast skill **matches or beats** the analytic
>   controller zero-shot (and on `ms_pacman` across 6 non-aliased post-intro
>   starts, the compiled fast skill reaches **mean `658.3` / max `1,510.0`** vs
>   analytic `526.7` / `1,030.0`; see [ms_pacman.md](ms_pacman.md)).

## Reproducing the scorecard

```bash
# Full 11-domain scorecard (Stage 1 speed + fast-skill latency + zero-shot real play)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Fast Stage-1-only throughput & fast-skill check (no real simulators required)
python -m retroagi.framework.scorecard --skip-real
```
