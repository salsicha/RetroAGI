# Hardware-in-the-Loop (HIL) Readiness & Day-1 Bring-Up Guide

RetroAGI's deployment layer ([robot_bridge.py](../retroagi/framework/robot_bridge.py),
[hardware_adapters.py](../retroagi/framework/hardware_adapters.py),
[edge_runtime.py](../retroagi/framework/edge_runtime.py),
[lifelong.py](../retroagi/framework/lifelong.py), and
[language.py](../retroagi/framework/language.py)) runs **100% pure Python + NumPy**
(**zero PyTorch imports** verified via `"torch" not in sys.modules`), isolating
the 50–1000 Hz safety-critical loop from both deep learning frameworks and LLMs.

## Drop-In Hardware Bridge Adapters

| Robot | Adapter (`framework/hardware_adapters.py`) | Hardware Message Contract | Fail-Safe E-Stop Behavior |
|---|---|---|---|
| **Franka Emika Panda** (`7-DOF + 2-finger`) | `FrankaFCIAdapter` | `libfranka` / `franka_ros2` `JointState(q[7], dq[7], tau_J[7])` ↔ `tau_d[7]` (N·m, gravity-compensated) + `gripper_width_m` (`28–56 mm`) | Latches at ≤ 3 missed packets or NaN; outputs passive viscous damping `tau_d = -kd * dq` strictly opposing joint velocity |
| **Unitree Go2** (`12-DOF quadruped`) | `UnitreeGo2SDK2Adapter` | `unitree_sdk2` / CycloneDDS `LowState(imu_state, motor_state[12])` ↔ `LowCmd(mode=0x01, q, dq, kp, kd, tau)` | Latches at ≤ 3 missed packets or NaN; switches immediately to zero-stiffness damped stand (`kp = 0`, `kd = 3.5`) |

## Verified HIL Stress Suite (`scripts/dev/bench_hil_stress.py`, Zero PyTorch)

Stress-tested across nominal 50 Hz, moderate HIL faults (`8%` packet loss,
`20–60 ms` jitter, `5%` frozen sensor frames, `0.006 rad` bias), and severe HIL
faults (`15%` packet loss, `20–80 ms` variable jitter, `10%` sensor freezes,
`0.015 rad` encoder bias):

| Domain & HIL stress profile (`5` eps each, `"torch" not in sys.modules`) | Success / Survival | Metric | Mean drops / freezes | Loop p99 |
|---|---|---|---|---|
| `Franka Panda v3 PickPlace` — `nominal` (`0%` drop, `0` jitter) | **`5/5` (`100%`)** | `min_d = 4.0 cm` | `0.0 / 0.0` | `0.54 ms` |
| `Franka Panda v3 PickPlace` — `moderate_hil` (`8%` drop, `20–60 ms` jitter) | **`5/5` (`100%`)** | `min_d = 4.5 cm` | `5.4 / 5.2` | `0.47 ms` |
| `Franka Panda v3 PickPlace` — **`severe_hil`** (`15%` drop, `20–80 ms` jitter, `10%` freeze) | **`5/5` (`100%`)** | **`min_d = 4.4 cm`** | `12.2 / 17.0` | **`0.61 ms`** |
| `Unitree Go2 HardwareReal` — `nominal` | **`5/5` (`100%`)** | `x = +0.51 m`, `184.1` | `0.0 / 0.0` | — |
| `Unitree Go2 HardwareReal` — `moderate_hil` (`8%` drop, `20–60 ms` jitter) | **`5/5` (`100%`)** | `x = +0.29 m`, `159.1` | `11.6 / 8.8` | — |
| `Unitree Go2 HardwareReal` — **`severe_hil`** (`15%` drop, `20–80 ms` jitter, `10%` freeze) | **`5/5` (`100%`)** | `x = +0.21 m`, `151.2` | `22.6 / 18.0` | — |
| Catastrophic link-loss E-stop (`100%` link loss) | **Latched at drop #3** | Franka damping opposes vel (`True`); Go2 `kp=0, kd=3.5` (`True`) | — | — |

## 1000 Hz Zero-GC C99 Header-Only Edge Runtime (`retroagi_edge.h` & `export_c_edge.py`)

For hard real-time embedded targets where Python GC pauses cannot be tolerated
(Franka FCI `1000 Hz` / `1 ms`, Unitree Go2 `500 Hz` / `2 ms`, RT-PREEMPT Linux,
Jetson), [retroagi_edge.h](../retroagi/framework/c_edge/retroagi_edge.h) and
[export_c_edge.py](../retroagi/framework/export_c_edge.py) compile Layer 2
(`OutcomeNetwork`), Layer 3 (`CompiledSkillPolicy` + `MultiChannelRLS`), and
`SafetyShield` into a single dependency-free C99/C++17 header (`-O3 -march=native -lm`,
zero heap allocations in the hot loop).

Verified by [bench_c_edge.py](../scripts/dev/bench_c_edge.py) over 10,000
standalone zero-Python ticks (`"torch" not in sys.modules`):

| Domain | Layer 3 parity (`max_abs_diff`) | Layer 2 parity (`max_abs_diff`) | `SafetyShield` parity | Standalone C99 Layer 3 (skill+shield+RLS) | 1 kHz misses (`10k` ticks) | Standalone C99 Layer 2 (Transformer) | Closed-loop real MuJoCo |
|---|---|---|---|---|---:|---|---|
| **Franka Panda v3** | `1.13e-6` | `4.16e-5` | **`0.0`** | **`4.68 µs` mean** · `10.19 µs` p99.9 · `28.5 µs` max | **`0 / 10,000`** | **`129.7 µs` (`0.130 ms`)** · `196 µs` max | `PickPlace` **`10/10`** (`3.94 cm`) |
| **Unitree Go2 v2** | `1.06e-6` | `3.21e-5` | **`0.0`** | **`1.95 µs` mean** · `3.97 µs` p99.9 · `87.1 µs` max | **`0 / 10,000`** | **`183.1 µs` (`0.183 ms`)** · `281 µs` max | `HardwareReal` **`5/5`** (`268.2`) · `SlipperyPush` **`5/5`** (`192.4`) |
| **Bimanual Dual-Franka (16-DOF)** | `1.13e-6` | `2.86e-5` | **`0.0`** | **`4.45 µs` mean** · `8.85 µs` p99.9 · `149.1 µs` max | **`0 / 10,000`** | **`61.5 µs` (`0.062 ms`)** · `87.5 µs` max | `Handover` **`5/5`** (`0/5` died) |
| **Mobile Manipulator (11-DOF)** | — | `2.48e-5` | **`0.0`** | — | **`0`** | **`61.9 µs` (`0.062 ms`)** | `HardwareReal` **`3/5`** (`4/5` picks, `0` collisions) |

### Complete Python-Free C99 Robot Firmware & Online Lifelong ODE Refiner (`v1.7`)

In `v1.6–v1.7`, [retroagi_edge.h](../retroagi/framework/c_edge/retroagi_edge.h) includes Layer 1 perception (`ragi_vision_t` 3-ch RGB / 4-ch RGB-D CNN, `ragi_franka_fk()` `0.00 m`, `ragi_triangulate_two_views()` `6.94e-17 m`, `ragi_surprise_t`) AND zero-malloc online surprise-triggered Cholesky ridge-ODE adaptation (**`ragi_lifelong_t`**: **`2.36e-16` parity vs NumPy `np.linalg.solve`**, **`9.9 µs` (`0.0099 ms`) per refit — `60–90×` faster than Python!**). All three standalone firmware nodes compile cleanly with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`:

- **`examples/c99_franka_node.c` (`5,000` ticks):** Layer 3 (FK + 24-D PickSkill + SafetyShield + 7-DOF RLS + Surprise) **`7.26 µs` mean / `34.14 µs` max** (**`0 / 5,000` misses at 1 kHz**), Layer 2 **`188.0 µs`**, online RLS `1.000 → 0.650`.
- **`examples/c99_go2_node.c` (`5,000` ticks):** Layer 3 (12-DOF FastSkill + SafetyShield + 12-ch RLS + Surprise) **`2.71 µs` mean / `9.55 µs` max** (**`0 / 5,000` misses at 1 kHz**), Layer 2 **`279.6 µs`**, online 12-ch RLS `1.000 → 0.600`.
- **`examples/c99_bimanual_node.c` (`3,000` ticks):** Dual-arm 16-DOF FK + dual PickSkill + dual SafetyShield + 14-DOF RLS + live `ragi_lifelong_t` (`31.8–32.3 µs` L3 mean, `rls_b_j2 = 0.550`, automatic `lifelong_refits = 2`).

## Day-1 Physical Bring-Up Checklist

1. **Run the offline pre-flight suite** before powering motors:
   ```bash
   PYTHONPATH=$PWD MUJOCO_GL=egl python scripts/dev/bench_c_edge.py
   PYTHONPATH=$PWD MUJOCO_GL=egl python scripts/dev/bench_hil_stress.py
   PYTHONPATH=$PWD MUJOCO_GL=egl python scripts/dev/bench_robotics_lifelong.py
   ```
2. **Verify zero-PyTorch edge latency** (`< 2 ms` p99 vs `20 ms` 50 Hz budget)
   and confirm physical E-stop pendant + software `SafetyShield` are both active.
3. **Start at 50% torque scale** (`torque_scale * 0.5` on `FrankaFCIAdapter` or
   `kp = 18.0` on `UnitreeGo2SDK2Adapter`) with the live operator console
   ([mission_console.py](../scripts/dev/mission_console.py)) open for real-time
   Stage 2 risk-oracle bars, RLS gain monitoring, and one-click E-stop.
4. **Ramp to nominal torque** only after verifying encoder sign conventions,
   camera extrinsics (`franka_fk` vs stereo triangulation `< 10 mm`), and
   `EdgeLifelongAdapter` baseline residual stability over 20 warm-up ticks.
