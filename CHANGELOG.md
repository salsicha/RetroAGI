# Changelog

All notable releases of **RetroAGI** are documented in this file.

## [1.7.0] - 2026-12-11

### Added
- **Bimanual Dual-Franka v2 — Vision-Only RGB-D (`--source vision_edge`), Language Missions & Web Console:**
  - Added calibrated stereo RGB-D (`cam_overview` + `cam_top`) `BimanualVisionEdgeSource` (`artifacts/bimanual_franka/vision_edge.npz`, `269.7 KB`, `0.169/0.220 px` train MAE, `5.72e-6 px` C99 parity, exact dual-arm analytical FK + forearm-occlusion belief gating).
  - Wired `bimanual_franka` (and `mobile_manipulator`) into `InstructionCompiler` / `MissionExecutor` (`5/5` handovers, `3/5` full vision-only deliveries under gentle Option 4 motor style, `0/5` deaths, `"torch" not in sys.modules`) and the zero-dependency live operator web console ([mission_console.py](scripts/dev/mission_console.py)).
- **Pure-C99 Online Lifelong Ridge-ODE Refiner (`ragi_lifelong_t`) & Closed-Loop 3-Robot C99 Suite:**
  - Added zero-malloc C99 Cholesky ridge-ODE adaptation (`ragi_lifelong_t` / `CLifelongAdapter`) to [retroagi_edge.h](retroagi/framework/c_edge/retroagi_edge.h) & [export_c_edge.py](retroagi/framework/export_c_edge.py): **`2.36e-16` parity vs NumPy `np.linalg.solve`**, **`9.9 µs` (`0.0099 ms`) per refit (`60–90×` faster than Python!)**.
  - Added standalone zero-warning [examples/c99_bimanual_node.c](examples/c99_bimanual_node.c) and expanded [bench_c_edge.py](scripts/dev/bench_c_edge.py) to **closed-loop native C99 real MuJoCo benchmarks across all 3 robots**: Franka `PickPlace` **`10/10`** (`3.94 cm`), Unitree Go2 `HardwareReal` **`5/5`** (`268.2`) & `SlipperyPush` **`5/5`** (`192.4`), and Bimanual `Handover` **`5/5`** (`0/5` died) — `0/10,000` 1 kHz misses across all three!
- **21st Registered Domain — 100%-Offline 11-DOF Mobile Manipulator (`mobile_manipulator`):**
  - Whole-body 3-DOF holonomic base + mounted 7-DOF Franka Panda arm + 2-finger gripper navigating around a solid crimson floor pillar to fetch a blue puck and deliver it to a remote green pad ([docs/mobile_manipulator.md](docs/mobile_manipulator.md), [mobile_manipulator_showcase.png](docs/assets/mobile_manipulator_showcase.png)).
  - Pure-NumPy `BlockMobileManipWorld` (`29,842–44,147 fps`, `online_env_queries = 0`), zero-PyTorch real MuJoCo `HardwareReal` (`4/5` picks, `3/5` deliveries, `0/5` collisions) & `FetchDeliver` (`8/10` picks, `3/10` deliveries, `0/10` collisions), and C99 L2 parity `2.48e-5` (`61.9 µs`).
- **21-Domain Scorecard, Repo-Wide Framework Formatting & Wheel Verification:**
  - Formatted all 34 files in `retroagi/framework/` so BOTH `black --check retroagi/framework` and `ruff check retroagi/framework` pass with **0 issues**.
  - Refreshed [docs/scorecard.md](docs/scorecard.md) & [scorecard.py](retroagi/framework/scorecard.py) to 21 domains and verified `retroagi-1.7.0-py3-none-any.whl` bundles `retroagi/framework/c_edge/retroagi_edge.h` and all 21 domain packages.

## [1.6.0] - 2026-12-11

### Added
- **20th Registered Domain — 16-DOF Bimanual Dual-Franka Cooperative Handover (`bimanual_franka`):**
  - Two opposing 7-DOF Franka Emika Panda arms + 2-finger parallel grippers (`ACT_DIM = 16`, `OBS_DIM = 43`) across a `1.24 m` workbench executing collision-free cooperative handovers over an `8.4 cm` red barrier to a far green pad unreachable by Arm A ([docs/bimanual_franka.md](docs/bimanual_franka.md), [bimanual_handover_showcase.png](docs/assets/bimanual_handover_showcase.png)).
  - 100%-offline bidirectional (`+X` outward & `-X` inward) Stage 1 pick skill (`online_env_queries = 0`, `actor_mse = 0.00137`, `0.0208 ms/step`) reused symmetrically in Arm A's world frame and Arm B's `180°`-rotated local frame, plus pure-NumPy `BlockBimanualWorld` (`66,558 fps` / `1,331×` real-time).
  - Zero-shot, zero-PyTorch (`"torch" not in sys.modules`) real 16-DOF MuJoCo results: **`10/10` handovers / `9/10` (`90%`) full deliveries** on `Handover` (`0/10` inter-arm collisions) and **`5/5` (`100%`) full deliveries** on `HardwareReal` (`20 ms` latency + mismatch + noise), with **`2.81e-5` C99 parity** (`87.1 µs` L2 Transformer, `8.20 µs` L3 skill).
- **Complete Python-Free C99 Robot Firmware (`retroagi_edge.h` + `examples/c99_*.c`):**
  - Extended single-header C99 runtime ([retroagi_edge.h](retroagi/framework/c_edge/retroagi_edge.h)) with zero-malloc `ragi_vision_t` (`RAGIVIS1`, im2col AVX-friendly Conv2D + 2D Spatial-Softmax + presence head supporting both 3-ch RGB and 4-ch RGB-D), analytical `ragi_franka_fk()` (`0.00 m` error), exact `ragi_triangulate_two_views()` (`6.94e-17 m` error), and O(1) `ragi_surprise_t` sliding-window residual monitor.
  - Added `pack_vision_binary()`, `CVisionRunner`, `c_franka_fk()`, `c_triangulate_two_views()`, and `--vision-npz` export to [export_c_edge.py](retroagi/framework/export_c_edge.py).
  - Added standalone zero-warning (`-std=c99 -O3 -Wall -Wextra -Werror`) firmware nodes [examples/c99_franka_node.c](examples/c99_franka_node.c) (`7.26 µs` L3 mean, `0/5000` 1 kHz misses, `188.0 µs` L2, `rls_j3 = 0.650`) and [examples/c99_go2_node.c](examples/c99_go2_node.c) (`2.71 µs` L3 mean, `0/5000` 1 kHz misses, `279.6 µs` L2, `rls_fr_calf = 0.600`).
- **4-Channel RGB-D Cluttered-Tabletop `VisionEdge` v2 (`vision_edge.py`, `franka_panda/real.py`):**
  - Upgraded [vision_edge.py](retroagi/framework/vision_edge.py) to support optional 4th clipped z-normalized metric depth channel (`[lum, gx, gy, depth]`, backward-compatible with 3-ch RGB) and configurable channel widths (`32→48→48`, `271.0 KB` bundle).
  - Added `FrankaPandaWorld.render_cameras_rgbd()`, `apply_clutter_to_world()` (3 randomized tabletop clutter distractors), and `apply_camera_jitter_to_world()` (`±1.8 cm / ±1.8°` extrinsic perturbations) in [franka_panda/real.py](retroagi/domains/franka_panda/real.py).
  - Zero-PyTorch real MuJoCo results: **`10/10` (`100%`) `VisualShift + Clutter` `PickPlace`** (vs `1/10` RGB — `10×` higher!), **`3/5` BOTH (`4/5` puck, `3/5` block) `VisualShift + Clutter` `MultiObject`** (vs `0/5` RGB), **`9/10` Nominal** & **`8/10` `VisualShift` `PickPlace`** (`27/30 = 90%` overall vs `13/30` RGB), with **`3.81e-6 px` C99 parity** (`1.46 ms` / `686 Hz` stereo RGB-D in C99).
- **Packaging & Framework Hygiene:**
  - Cleaned all 8 pre-existing `ruff` lint issues across `retroagi/framework/` (`ruff check retroagi/framework` now exits with **0 errors**).
  - Bundled `c_edge/*.h` in `pyproject.toml` `[tool.setuptools.package-data]` and bumped version to `1.6.0`.

## [1.5.0] - 2026-12-11

- Added 1000 Hz zero-GC C99 header-only edge runtime (`retroagi_edge.h` & `export_c_edge.py`: `0.0` `SafetyShield`, `1.1e-6` skill, `3.2–4.2e-5` Transformer parity; `2.27–4.50 µs` L3 `0/10k` misses at 1 kHz; `10/10` closed-loop Franka `PickPlace`).
- Added zero-PyTorch color-free `[luminance, sobel_x, sobel_y]` 2D Spatial-Softmax `vision_edge.py` (`131 KB`, `1.83 ms/stereo-pair`: `10/10` Nominal, `8/10` `VisualShift` `PickPlace` vs `2/10` RGB; `3/5` `VisualShift` `MultiObject` vs `0/5` RGB).
- Synced technical paper, unified scorecard, and hardware readiness docs.

## [1.4.0] - 2026-12-10

- Added analytical 7-DOF Franka FK (`1.12e-16 m` accuracy) and closed-loop vision-only `--source pixels` (`10/10` `PickPlace`, `5/5` BOTH `MultiObject`).
- Added live zero-PyTorch `EdgeLifelongAdapter` (`+122%` Go2 fault progress in `0.96 ms`; `2×` Franka fault completion `3/10 → 6/10` in `0.66 ms`).
- Added `FrankaFCIAdapter`, `UnitreeGo2SDK2Adapter`, `HILFaultChannel`, and HIL stress suite (`5/5` Franka `PickPlace` & `5/5` Go2 under `15%` packet loss + `20–80 ms` jitter + `10%` freezes).
- Added zero-dependency live operator web console (`scripts/dev/mission_console.py`).

## [1.3.0] - 2026-12-10

- Added Options 1–4 language conditioning (`InstructionCompiler`, 16-D `instruction` token group, `MissionPlanner`/`MissionExecutor` risk oracle, Layer 3 continuous motor style modulation, and stdlib `LLMAdapter` for Gemini/OpenAI/Ollama).
- Upgraded Franka Panda v3 with 100%-offline `pick_skill.json` (`10/10` `PickPlace` lift-over-barrier & `5/5` BOTH `MultiObject` zero-PyTorch edge missions).

## [1.2.0] - 2026-12-09

- Added zero-PyTorch pure-NumPy `edge_runtime.py` & `export_edge.py` (`0` deadline misses over TCP/ROS 2 bridge, `"torch" not in sys.modules`).
- Added Unitree Go2 v2 onboard depth-camera obstacle locomotion (`8/10` `ObstacleCourse`, `6/10` DepthCam) and Franka Panda actuated 2-finger parallel gripper & tabletop barrier avoidance.

## [1.1.0] - 2026-12-09

- Added 18th & 19th domains: 100%-offline (`online_env_queries = 0`) hardware-grade 8-DOF Franka Emika Panda (`franka_panda`) and 12-DOF Unitree Go2 quadruped (`unitree_go2`) via IQL + Action Chunking (`offline_distill.py`), plus `SafetyShield` and TCP/ROS 2 hardware bridge shim.

## [1.0.0] - 2026-12-08

- Initial domain-agnostic two-stage distillation and three-layer error rejection funnel across 17 domains (SMB, 7 raw-RGB Atari 2600 games, MountainCar, Pendulum, Reacher, Hopper, HalfCheetah, Walker2d, Ant, Humanoid, Pusher), zero-code `onboard.py`, self-supervised spatial-softmax keypoints (`visual_keypoints.py`), and closed-loop lifelong Stage 1 refinement (`lifelong.py`).
