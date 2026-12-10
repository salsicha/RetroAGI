# Ms. Pac-Man: 2D 4-way maze navigation and 4-ghost pursuit from raw RGB pixels

Ms. Pac-Man (Atari 2600 `ALE/MsPacman-v5`) is the eleventh domain the framework
plays, proving **unified unsupervised Stage 1 pixel discovery**
(`framework/world_distill.discover_pixel_world` and `extract_pixel_world`) on a
**2D 4-way maze with 4 simultaneous pursuing ghosts, collectible pellets, and
corridor junctions** — using **zero RAM reads** and **zero trained vision CNNs**.

## Why it tests 2D visual discovery and multi-pursuer planning

Every earlier Atari domain moved the player along a single 1D axis (`Pong` and
`Freeway` vertically; `Breakout` and `Space Invaders` horizontally). Ms. Pac-Man
requires **2D 4-way control** (`UP`, `RIGHT`, `LEFT`, `DOWN`) constrained by a
wall graph, collecting pellets scattered across corridors while four distinct
ghosts converge from multiple directions.

## Stage 1: unified `discover_pixel_world()` from raw RGB frames (zero RAM)

`retroagi/domains/ms_pacman/distill.py` passes bounded raw RGB interaction
directly to the domain-agnostic `discover_pixel_world(screens, actions, action_axes)`
in [world_distill.py](../retroagi/framework/world_distill.py), which handles all
five Atari visual topologies (`paddle_ball`, `brick_grid`, `traffic_lanes`,
`combat_formation`, and `maze_2d`) through one unified API:

1. **Auto-topology classification:** detects 2D 4-way action axes (`agent_dof = "2d_xy"`)
   and selects `topology = "maze_2d"` (`MazePixelLayout`).
2. **Walkable corridor & pellet grid discovery:** separates static dark corridor
   background from maze walls into a coarse walkable grid (`366` walkable cells)
   and detects small collectible pellets (`156` initial pellet cells) strictly
   from static color contrast inside walkable cells.
3. **Action-motion entity separation:** correlates 2D `(dx, dy)` pixel motion
   with 4-way actions across non-wall color clusters to lock onto Ms. Pac-Man's
   exact yellow RGB (`[210, 164, 74]`) and cluster the **4 pursuing ghost
   colors** separately from the player.
4. **Pure-NumPy block world & compiled 2D fast skill:** compiles into
   `artifacts/ms_pacman/distilled_world.json` (zero `ale_py`, `gymnasium`, or
   PyTorch imports) and distills a 13-D goal-conditioned pure-NumPy fast skill
   (`artifacts/ms_pacman/fast_skill.json`, `0.26s`, **`100.00%` action accuracy**,
   **`0.0095 ms/step`**).

| Metric | Result |
|---|---|
| Stage 1 unified `discover_pixel_world` time (raw RGB, zero RAM) | **`1.02s`** |
| Auto-classified visual topology & DOF | **`topology=maze_2d`**, **`agent_dof=2d_xy`** |
| Discovered entities | **`agent_rgb=[210, 164, 74]`**, **`4` ghost colors**, **`366` walkable cells**, **`156` pellets** |
| Compiled Block Ms. Pac-Man speed (1 CPU core) | **`49,959 fps` (`3,331×` real-time at 15 Hz)** |
| Compiled pure-NumPy 2D fast skill (`fast_skill.json`) | **`100.00%`** accuracy · **`0.0095 ms/step`** (105,000 steps/s) |

## Stage 2: unified pipeline & zero-shot real `ALE/MsPacman-v5` results

Running the unified `retroagi/framework/pipeline.py` inside Distilled Block
Ms. Pac-Man samples `28,405` choices in `4s` (**`24.71M choices/hr`**) and
trains an `OutcomeNetwork` attending over Ms. Pac-Man's 2D corridor openings,
nearest pellet, and all **4 ghost tokens** simultaneously:

- Validation: **`death_auc = 0.913`**, **`infeasible_right = 1.000`**,
  **`stuck_right = 0.997`**.
- Held-out practice exam: **`22/50`** practice runs finished, **`30/50`**
  ghost-evasion scenes passed.

Deployed **zero-shot** on real Atari `ALE/MsPacman-v5` from **raw RGB pixels
alone** (`--source pixels` powered by `extract_pixel_world()`, zero RAM reads,
zero vision CNN) across 6 diverse non-aliased post-intro starts (`wait = 68 + 5r`
past the intro freeze, 1,500-frame budget):

| Controller (`--source pixels`, zero RAM, zero CNN) | Mean score | Max score | Mean frames | Runs `≥ 200` | Per-run scores |
|---|---|---|---|---|---|
| Analytic 2D (`--use controller=analytic`) | **`526.7`** | **`1,030.0`** | `440.2` | **`6/6`** | `480, 480, 320, 470, 1030, 380` |
| Compiled 2D fast skill (`--use controller=distilled`, `0.0095 ms/step`) | **`658.3`** | **`1,510.0`** | `525.8` | **`6/6`** | `410, 410, 990, 320, 1510, 310` |

## Commands

```bash
# Stage 1: discover 2D maze, pellets, Ms. Pac-Man & 4 ghosts from raw RGB pixels + compile fast skill
python -m retroagi.domains.ms_pacman.distill

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real pixel play)
python -m retroagi.framework.pipeline --domain ms_pacman --name pac_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Start --real-source pixels --real-runs 4 --real-frames 1500

# Play real Atari ALE/MsPacman-v5 zero-shot from raw pixels alone with the compiled 2D fast skill
python -m retroagi.framework.play --domain ms_pacman --use controller=distilled --level Start --source pixels --runs 4 --frames 1500 --model artifacts/block_ms_pacman/outcome_pac_1_1/outcome.pt
```
