# Unified 19-Domain Benchmark Scorecard

Reproducible multi-seed (`mean ± std`) snapshot produced by the domain-agnostic
scorecard runner ([scorecard.py](../retroagi/framework/scorecard.py), zero
domain imports) across all **19 registered domains** (plus **7 unseen zero-code
auto-onboarded environments**, camera-only continuous control, self-supervised
2D & color-free 3D multi-view visual keypoints, 100% offline IQL + Action
Chunking distillation, hardware `SafetyShield` + TCP/ROS 2 `RobotBridge`, and
lifelong refinement in [results.md](results.md) and [paper.md](paper.md)) —
covering **8 classic & visual Atari/NES games** (7 zero-RAM raw-pixel Atari
games including zero-code-physics `Asterix` and scrolling `Riverraid`), **2
nonlinear Gymnasium ODEs**, and **9 MuJoCo continuous-torque robotics
environments** (up to 6-DOF unstable bipedal `Walker2d-v5`, 3D 8-DOF `Ant-v5`,
**17-DOF 3D `Humanoid-v5`**, **7-DOF 3D `Pusher-v5`**, **100%-offline 7-DOF
Franka Emika Panda**, and **100%-offline 12-DOF Unitree Go2 quadruped**).

## Snapshot (`2026-12-10`, `v1.1`)

Generated with `python -m retroagi.framework.scorecard --runs 3 --block-steps 5000`
(using non-aliased per-run start waits on Atari domains and 500-step horizons on
3D `ant` and `humanoid`):

| Domain | Block World FPS | Real-Time Factor | Fast Skill (ms/step) | Real Zero-Shot (Default) | Real Zero-Shot (Compiled Fast Skill) |
|---|---:|---:|---:|---|---|
| `mountain_car` | `731,940` | `12,199×` | `0.0053` | fin `3/3` · score `-118.0±18.4` · `118f` | fin `3/3` · score `-122.0±16.3` · `122f` |
| `pendulum` | `509,477` | `25,474×` | `0.0057` | fin `3/3` · score `-80.4±56.8` · `52f` | fin `3/3` · score `-117.9±95.0` · `56f` |
| `reacher` | `224,554` | `4,491×` | `0.0057` | fin `3/3` · score `-5.6±1.4` · `17f` | fin `3/3` · score `-14.7±2.0` · `28f` |
| `hopper` | `74,047` | `592×` | `0.0066` | fin `0/3` · score `301.1±43.2` · `175f` | fin `0/3` · score `267.2±2.0` · `144f` |
| `half_cheetah` | `63,420` | `3,171×` | `0.0183` | fin `3/3` · score `444.8±18.8` · `250f` | fin `3/3` · score `494.3±35.0` · `250f` |
| `walker2d` | `37,391` | `299×` | `0.0197` | fin `1/3` · score `368.4±29.9` · `267f` | fin `0/3` · score `348.4±20.3` · `224f` |
| `ant` | `37,441` | `1,872×` | `0.0220` | fin `2/3` · score `304.0±154.4` · `364f` | fin `2/3` · score `314.5±228.0` · `337f` |
| `humanoid` | `36,375` | `545×` | `0.0227` | fin `0/3` · score `495.8±35.8` · `86f` | fin `0/3` · score `495.0±23.9` · `89f` |
| `pusher` | `35,127` | `1,756×` | `0.0193` | fin `0/3` · score `-36.4±5.5` · `100f` | fin `0/3` · score `-35.8±4.2` · `100f` |
| `franka_panda` | `23,244` | `465×` | `0.0218` | fin `3/3` · score `5.5±0.0` · `19f` | fin `3/3` · score `5.0±0.0` · `21f` |
| `unitree_go2` | `33,151` | `663×` | `0.0266` | fin `3/3` · score `330.1±0.0` · `250f` | fin `3/3` · score `329.7±0.0` · `250f` |
| `breakout` | `195,893` | `6,530×` | `0.0109` | fin `0/3` · score `373.0±19.8` · `4000f` | fin `0/3` · score `368.3±23.6` · `4000f` |
| `freeway` | `183,201` | `6,107×` | `0.0056` | fin `3/3` · score `16.3±0.9` · `4093f` | fin `3/3` · score `16.3±0.9` · `4093f` |
| `space_invaders` | `244,758` | `16,317×` | `0.0056` | fin `2/3` · score `375.0±173.8` · `562f` | fin `2/3` · score `206.7±89.6` · `462f` |
| `ms_pacman` | `47,348` | `3,156×` | `0.0057` | fin `3/3` · score `426.7±75.4` · `356f` | fin `3/3` · score `603.3±273.4` · `527f` |
| `asterix` | `304,154` | `20,277×` | `0.0063` | fin `3/3` · score `366.7±23.6` · `445f` | fin `3/3` · score `566.7±85.0` · `582f` |
| `riverraid` | `62,010` | `4,134×` | `0.0064` | fin `0/3` · score `496.7±4.7` · `219f` | fin `3/3` · score `960.0±206.1` · `406f` |
| `pong` | `493,198` | `8,220×` | `0.0058` | fin `3/3` · score `21.0±0.0` · `8676f` | fin `3/3` · score `21.0±0.0` · `9176f` |
| `smb` | `12,809` | `214×` | `0.0510` | fin `3/3` · score `600.0±0.0` · `2169f` | fin `3/3` · score `1500.0±0.0` · `3670f` |

> **Highlights:**
> - **19/19 domains run pure-NumPy Compiled Fast Skills (`0.0053–0.0510 ms/step`,
>   zero PyTorch at runtime)** — including **100%-offline `franka_panda`**
>   (`+5.5` in `19f` / `+5.0` in `21f` distilled; 10-distinct-seed `7/10`
>   IQL-Chunk on `Standard` & `HardwareReal`, `6/10` Stage 2, and color-free 3D
>   keypoints under `VisualShift` in [franka_panda.md](franka_panda.md)) and
>   **100%-offline 12-DOF `unitree_go2`** (`330.1` / `329.7` distilled;
>   10-distinct-seed `10/10` Standard, `9/10` `HardwareReal`, and **`7/10` under
>   `SlipperyPush` with `22 N` lateral kicks** in [unitree_go2.md](unitree_go2.md)).
> - All **seven** Atari domains plus camera-only `pendulum`, `reacher`, and
>   dual-camera `franka_panda` run with `--source pixels` / `--source keypoints`
>   (**zero RAM, zero vision CNN**), and both `asterix` (`304,154 fps`) and
>   scrolling `riverraid` (`62,010 fps`, `3/3` distilled `960.0±206.1`) use
>   **zero hand-coded game physics**.
> - See [results.md](results.md) and [paper.md](paper.md) for the visual
>   showcase strips, 2D & 3D multi-view self-supervised visual keypoints,
>   zero-code `onboard.py --train [--camera]` results on 7 unseen environments,
>   and closed-loop lifelong Stage 1 refinement.

## Reproducing the scorecard, demo reel & hardware bridge

```bash
# Full 19-domain multi-seed scorecard (mean ± std + non-aliased Atari starts)
python -m retroagi.framework.scorecard --runs 4 --out artifacts/scorecard.json

# Live TCP hardware-in-the-loop deployment (or --mode ros2 inside ROS 2)
python scripts/dev/robot_bridge_ros2.py --domain franka_panda --level HardwareReal --controller analytic --mode tcp --steps 100
python scripts/dev/robot_bridge_ros2.py --domain unitree_go2 --level SlipperyPush --controller distilled --mode tcp --steps 250

# Side-by-side raw-environment vs platonic & 3-layer robotics funnel showcase
python scripts/dev/make_showcase.py
MUJOCO_GL=egl python scripts/dev/make_funnel_reel.py
```
