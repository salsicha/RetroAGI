# Unitree Go2: 100% Offline 12-DOF Quadruped Locomotion, Depth-Camera Obstacle Avoidance & Zero-PyTorch Edge Deployment

Unitree Go2 (`unitree_go2`) is the **nineteenth registered domain** in RetroAGI,
proving the **100% offline distillation + hardware-grade zero-PyTorch edge
deployment funnel** (`online_env_queries = 0`, `SafetyShield`, `20 ms` transport
latency, 12-channel passive RLS, onboard `64×64` depth-camera terrain sensing,
and live TCP / ROS 2 `RobotBridge --edge`) on a **free-floating, contact-rich
12-DOF legged quadruped**.

## Stage 1: 100% Offline World & IQL-Chunk Skill Distillation (`online_env_queries = 0`)

`retroagi/domains/unitree_go2/distill.py` records a fixed mixed-quality offline
locomotion log (`15,753` transitions across `160` episodes, only **`16.9%`** of
which finished without falling), closes MuJoCo completely, and runs strictly
offline:

1. **`distill_go2_world_offline()` (`1.14s`, `online_queries = 0`):** discovers
   separate upright-trot (`mode=0`) and low/tilted recovery (`mode=1`) 37-D
   dynamics matrices with live IMU quaternion renormalization and deterministic
   gait phase stepping, plus procedural `obstacles` practice scenes (randomized
   `2.4–3.0 cm` full-width curbs + `16–20 cm` narrow floor crates) and 5-D
   egocentric terrain tokens `(h_L, h_C, h_R, d_obs, y_obs)`. Compiles to
   pure-NumPy `artifacts/unitree_go2/distilled_world.json` at **`33,496 fps`**
   (`670×` real-time at 50 Hz).
2. **`framework/offline_distill.distill_offline_iql_chunked_skill()` (`9.9s`,
   `online_queries = 0`, `K=4` action chunking):** fits Twin-Q & expectile
   value `V(s)` strictly in-sample with spawn-invariant episode advantage
   `EpAdv = G_0 - V(s_0)`, exporting a 4-step chunked pure-NumPy
   `artifacts/unitree_go2/trot_skill.json` (`actor_mse = 0.00357`,
   **`0.0227 ms/step`**) executed via `ActionChunkExecutor`.
3. **Unified 7-Gait 12-DOF Compiled Fast Skill (`artifacts/unitree_go2/fast_skill.json`):**
   compiles all 7 macro-gaits (`trot`, `sprint`, `high_step`, `sidestep_left`,
   `sidestep_right`, `brace`, `recover`) + 12-D RLS scales + synthetic IMU,
   `0–20 ms` latency & lateral push DR purely inside `BlockGo2World` in `3.28s`
   (`MAE = 0.0306`, **`0.037 ms/step`**).

## Stage 2: Zero-PyTorch Edge Runtime, Terrain Obstacles & Onboard Depth Vision

Running `retroagi/framework/pipeline.py` inside randomized `BlockGo2World`
(`--use sim=noisy`, including `recover` and `obstacles` scenes, `1.15M
choices/hr`) trains the terrain-aware `OutcomeNetwork` (`go2_1`, `74.6s`) to
**`death_auc = 0.994`**, **`infeasible_right = 1.000`**, **`stuck_right =
1.000`**, and **`progress_error = 1.22`**.

Exporting via [export_edge.py](../retroagi/framework/export_edge.py) produces a
`1,479 KB` zero-PyTorch pure-NumPy edge bundle (`artifacts/unitree_go2/outcome_edge.npz`)
with **`max_abs_diff = 2.96e-5`** vs PyTorch, **`0.44 ms/pass`** (`4.37×` faster),
and **`"torch" not in sys.modules`** verified in live TCP hardware-in-the-loop
deployment (`0` deadline misses at 50 Hz!).

### Onboard Color-Free Depth-Camera Perception (`--source vision`)

Go2's nose-mounted `64×64` depth camera (`front_cam`) projects depth pixels
directly into 3D ego elevation `(x_ego, y_ego, z_ego)` via `depth_to_terrain()`
(**zero color thresholds, zero ground-truth obstacle coordinates**), achieving
**`3 mm` elevation accuracy** and **`1 mm` obstacle distance accuracy** across
curbs and tall crates.

### Zero-Shot Evaluation Across 4 Real 12-DOF MuJoCo Conditions (`10` eps, `250f`, `SafetyShield` active)

| Realistic 12-DOF Unitree Go2 condition (`10` eps, `250f`, `SafetyShield` active) | Blind offline `IQL-Chunk(K=4)` | Full Funnel (`analytic`, zero-PyTorch edge) | Full Funnel (`distilled`, zero-PyTorch edge) |
|---|---|---|---|
| `Standard` (`--source memory`) | `8/10` · `299.5` · `+1.36 m` | `8/10` · `207.0` · `+0.58 m` | `8/10` · `239.2` · `+0.75 m` |
| **`HardwareReal`** (`20 ms` delay, `+25%` damp, `-10%` droop) | `4/10` · `138.7` · `+0.28 m` | **`10/10` (`100%`)** · `256.9` · `+0.83 m` | **`10/10` (`100%`)** · **`288.5`** · **`+1.02 m`** |
| **`SlipperyPush`** (`0.45` ice, `+25%` payload, `20 ms`, **`22 N` kicks**) | **`0/10`** · `-7.7` · `-0.36 m` | `7/10` · `173.1` · `+0.36 m` | **`9/10` (`90%`)** · **`198.7`** · **`+0.40 m`** |
| **`ObstacleCourse`** (`20 ms` + randomized curbs & tall crates, `--source memory`) | `5/10` · `135.6` · `+0.24 m` | `7/10` · `173.2` · `+0.34 m` | **`8/10` (`80%`)** · **`200.7`** · **`+0.45 m`** |
| **`ObstacleCourse --source vision`** (onboard `64×64` depth cam, 0 GT coords) | `5/10` · `135.6` · `+0.24 m` | — | **`6/10`** · **`176.1`** · **`+0.36 m`** |
| **Live TCP `robot_bridge_ros2.py --edge` (`SlipperyPush`, 50 Hz, 0-PyTorch)** | — | — | **`fin=True` (250/250f)** · **`+208.8`** · **`0.81 ms` mean / `3.74 ms` max** · **`0` deadline misses** |

## Commands

```bash
# Stage 1 (100% offline after recording dataset; pass --skip-collect for zero simulator access)
python -m retroagi.domains.unitree_go2.distill --collect-episodes 160

# Stage 2: train terrain-aware OutcomeNetwork strictly inside randomized pure-NumPy Block Go2
python -m retroagi.framework.pipeline --domain unitree_go2 --use sim=noisy --rounds 2 --name go2_1 --levels 24 --scenes 24 --steps 1200 --width 128 --layers 2 --heads 4

# Export zero-PyTorch pure-NumPy edge bundle
python -m retroagi.framework.export_edge --model artifacts/block_unitree_go2/outcome_go2_1_2/outcome.pt --output artifacts/unitree_go2/outcome_edge.npz --verify-domain unitree_go2

# Live zero-PyTorch hard real-time TCP deployment (0 deadline misses, zero torch imported)
python scripts/dev/robot_bridge_ros2.py --domain unitree_go2 --level SlipperyPush --controller distilled --edge artifacts/unitree_go2/outcome_edge.npz --mode tcp --steps 250
```
