# Unified 18-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **18 registered domains** (plus **7 unseen zero-code
auto-onboarded environments**, camera-only continuous control, self-supervised
2D & 3D multi-view visual keypoints, 100% offline AWAC-MOPO distillation,
hardware `SafetyShield` + TCP `RobotBridge`, and lifelong refinement in
[results.md](results.md) and [paper.md](paper.md)) — covering **8 classic &
visual Atari/NES games** (7 zero-RAM raw-pixel Atari games including
zero-code-physics `Asterix` and scrolling `Riverraid`), **2 nonlinear Gymnasium
ODEs**, and **8 MuJoCo continuous-torque robotics environments** (up to 6-DOF
unstable bipedal `Walker2d-v5`, 3D 8-DOF `Ant-v5`, **17-DOF 3D `Humanoid-v5`**,
**7-DOF 3D `Pusher-v5`**, and **100%-offline hardware-grade 7-DOF Franka Emika
Panda**).

## Snapshot (`2026-12-10`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains and 500-step horizons on
3D `ant` and `humanoid`):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `736,633` | `12,277×` | `0.0051` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `561,544` | `28,077×` | `0.0054` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `237,229` | `4,745×` | `0.0055` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `80,177` | `641×` | `0.0061` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `67,525` | `3,376×` | `0.0148` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `39,214` | `314×` | `0.0166` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `ant` | `38,899` | `1,945×` | `0.0179` | fin `2/3` · score `304.0±154.4` · `364f` | fin `2/3` · score `314.5±228.0` · `337f` |
| `humanoid` | `37,422` | `561×` | `0.0191` | fin `0/3` · score `495.8±35.8` · `86f` | fin `0/3` · score `495.0±23.9` · `89f` |
| `pusher` | `36,216` | `1,811×` | `0.0152` | fin `0/3` · score `-36.4±5.5` · `100f` | fin `0/3` · score `-35.8±4.2` · `100f` |
| `franka_panda` | `24,607` | `492×` | `0.0065` | fin `3/3` · score `-7.1±0.0` · `66f` | fin `3/3` · score `-4.2±0.0` · `56f` |
| `breakout` | `545,662` | `18,189×` | `0.0054` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `189,270` | `6,309×` | `0.0053` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `242,358` | `16,157×` | `0.0054` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `48,587` | `3,239×` | `0.0056` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `325,182` | `21,679×` | `0.0059` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `riverraid` | `61,182` | `4,079×` | `0.0063` | fin `0/3` · score `496.7±4.7` · `219f` | fin `3/3` · score `960.0±206.1` · `406f` |
| `pong` | `503,964` | `8,399×` | `0.0058` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `13,734` | `229×` | `0.0177` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `3/3` · score `1500.0±0.0` · `3670f` |

> **Highlights:**
> - **18/18 domains run pure-NumPy Compiled Fast Skills (`0.0051–0.0191 ms/step`,
>   zero PyTorch at runtime)** — including **SMB finishing real NES World 1-1
>   `3/3` (`100%`) at `score 1,500` (`3,161 px`, `3,670f`) with ZERO rollout
>   search**, 17-DOF `humanoid` at **`495.8±35.8` / `495.0±23.9` distilled**,
>   7-DOF `pusher` at **`-36.4±5.5` / `-35.8±4.2` distilled**, and **100%-offline
>   hardware-grade 7-DOF `franka_panda`** (`online_env_queries = 0`, `SafetyShield`
>   active; see [franka_panda.md](franka_panda.md) for 10-distinct-seed evaluations
>   across `Standard`, `HardwareReal` `40 ms` delay, `HeavyPayload`, dual-camera
>   `--source pixels`, and `0.50 ms` TCP `RobotBridge`).
> - All **seven** Atari domains plus camera-only `pendulum`, `reacher`, and
>   dual-camera `franka_panda` run with `--source pixels` (**zero RAM, zero
>   vision CNN**), and both `asterix` (`325,182 fps`) and scrolling `riverraid`
>   (`61,182 fps`, `3/3` distilled `960.0±206.1`) use **zero hand-coded game physics**.
> - See [results.md](results.md) and [paper.md](paper.md) for the visual
>   showcase strip, 2D & 3D multi-view self-supervised visual keypoints,
>   zero-code `onboard.py --train [--camera]` results on 7 unseen environments,
>   and closed-loop lifelong Stage 1 refinement.

## Reproducing the scorecard, demo reel & zero-code onboarding

```bash
# Full 18-domain multi-seed scorecard (mean ± std + non-aliased Atari starts)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Zero-code end-to-end auto-onboarding on any unseen continuous / pixel / camera env
python -m retroagi.framework.onboard --env Swimmer-v5 --train
python -m retroagi.framework.onboard --env ALE/Galaxian-v5 --train
python -m retroagi.framework.onboard --env CartPole-v1 --camera --train

# Side-by-side raw-environment vs platonic block-world GIF demo reel & PNG strip
python scripts/dev/make_showcase.py
MUJOCO_GL=egl python scripts/dev/record_reel.py --domains breakout asterix riverraid walker2d pusher --frames 120 --controller distilled
```
