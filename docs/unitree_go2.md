# Unitree Go2: 100% Offline 12-DOF Quadruped Locomotion, Safety Shield & Slippery Push Recovery

Unitree Go2 (`unitree_go2`) is the **nineteenth registered domain** in RetroAGI,
proving the exact same **100% offline distillation + hardware-grade deployment
funnel** (`online_env_queries = 0`, `SafetyShield`, `20 ms` transport latency,
12-channel passive RLS, and live TCP / ROS 2 `RobotBridge`) on a **free-floating,
contact-rich 12-DOF legged quadruped**.

## Stage 1: 100% Offline World & IQL-Chunk Skill Distillation (`online_env_queries = 0`)

`retroagi/domains/unitree_go2/distill.py` records a fixed mixed-quality offline
locomotion log (`15,753` transitions across `160` episodes, only **`16.9%`** of
which finished without falling), closes MuJoCo completely, and runs strictly
offline:

1. **`distill_go2_world_offline()` (`1.14s`, `online_queries = 0`):** discovers
   separate upright-trot (`mode=0`) and low/tilted recovery (`mode=1`) 37-D
   dynamics matrices with live IMU quaternion renormalization and deterministic
   gait phase stepping, compiling to pure-NumPy
   `artifacts/unitree_go2/distilled_world.json` (zero `mujoco` or PyTorch
   imports) at **`33,496 fps` (`670×` real-time at 50 Hz)**.
2. **`framework/offline_distill.distill_offline_iql_chunked_skill()` (`9.9s`,
   `online_queries = 0`, `K=4` action chunking):** fits Twin-Q & expectile
   value `V(s)` strictly in-sample with spawn-invariant episode advantage
   `EpAdv = G_0 - V(s_0)`, exporting a 4-step chunked pure-NumPy
   `artifacts/unitree_go2/trot_skill.json` (`actor_mse = 0.00357`,
   **`0.0227 ms/step`**) executed via `ActionChunkExecutor`.
3. **Unified 12-DOF Compiled Fast Skill (`artifacts/unitree_go2/fast_skill.json`):**
   compiles all 4 macro-gaits (`trot`, `sprint`, `brace`, `recover`) + 12-D RLS
   scales + synthetic IMU, `0–20 ms` latency & lateral push DR purely inside
   `BlockGo2World` in `3.30s` (`MAE = 0.0283`, **`0.0258 ms/step`**).

## Stage 2: Zero-Shot Hardware, Slippery Terrain, 22 N Lateral Pushes & TCP Bridge

Running `retroagi/framework/pipeline.py` inside randomized `BlockGo2World`
(`--use sim=noisy`) trains `OutcomeNetwork` (`go2_1`, `75.0s`) to
**`death_auc = 0.995`**, **`infeasible_right = 1.000`**,
**`stuck_right = 1.000`**, and **`progress_error = 0.94`**.

Evaluated zero-shot across 10 real 12-DOF MuJoCo Unitree Go2 episodes (`250`
steps = 5.0 seconds each) with `SafetyShield` active (`0` E-stops across all 60
runs) — demonstrating textbook **3-layer error rejection**: while standalone
offline `IQL-Chunk(K=4)` collapses `0/10` (`-8.7`) under `SlipperyPush`, the
full funnel with its noise/push-DR compiled fast skill + 12-ch RLS achieves
**`7/10` (`+162.0`) zero-shot**:

| Realistic 12-DOF Unitree Go2 condition (`10` eps, `250f`, `SafetyShield` active) | Standalone offline `IQL-Chunk(K=4)` | Full Funnel (`--use controller=analytic`) | Full Funnel (`--use controller=distilled`, `0.0258 ms/step`) |
|---|---|---|---|
| Random baseline (`Standard`) | `0/10` · `-27.2 ± 19.5` · `-0.46 m` | — | — |
| `Standard` (`--source memory`) | `7/10` · `283.5 ± 159.3` · `+1.29 m` | **`10/10` (`100%`)** · **`316.7 ± 24.1`** · **`+1.32 m`** | **`9/10`** · **`297.1 ± 83.0`** · `+1.13 m` |
| `HardwareReal` (`20 ms` delay, `+25%` damp, `-10%` droop, noisy IMU) | `6/10` · `183.4 ± 136.7` · `+0.49 m` | `0/10` · `-10.0` | **`9/10` (`90%`)** · **`234.8 ± 75.6`** · **`+0.69 m`** |
| `SlipperyPush` (`0.45` friction, `+25%` payload, `20 ms` delay, **`22 N` lateral kicks**) | `0/10` · `-8.7 ± 4.6` · `-0.36 m` | `0/10` · `-15.8` | **`7/10` (`70%`)** · **`162.0 ± 97.3`** · **`+0.32 m`** |
| **Live TCP `robot_bridge_ros2.py` (`SlipperyPush` + `SafetyShield`, 50 Hz)** | — | — | **`fin=True` (250/250f)** · **`+225.7`–`+240.9`** · **`1.20–1.43 ms` mean** · `0` E-stops |

## Commands

```bash
# Stage 1 (100% offline after recording dataset; pass --skip-collect for zero simulator access)
python -m retroagi.domains.unitree_go2.distill --collect-episodes 160

# Stage 2: train OutcomeNetwork strictly inside randomized pure-NumPy Block Go2
python -m retroagi.framework.pipeline --domain unitree_go2 --use sim=noisy --name go2_1 --rounds 1 --levels 120 --scenes 120 --steps 2500 --real-runs 0

# Live TCP hardware-in-the-loop deployment (or --mode ros2 inside ROS 2)
python scripts/dev/robot_bridge_ros2.py --domain unitree_go2 --level SlipperyPush --controller distilled --mode tcp --steps 250
```
