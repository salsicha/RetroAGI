# Mountain Car: the third unseen domain (Phase 5)

Mountain Car (Gymnasium `MountainCar-v0`) is the third domain the framework
plays, proving Phase 5 generality ([roadmap.md](roadmap.md)): a continuous,
nonlinear physics environment structurally different from both Super Mario Bros
and Pong, solved end-to-end by the two-stage distillation and error rejection
funnel with **zero changes to `retroagi/framework/`** and **zero hand-coded
domain physics constants**.

## Why it tests generality

An under-powered car sits in a sinusoidal valley (`x` in `[-1.2, 0.6]`,
velocity `v` in `[-0.07, 0.07]`) and must reach the flag at `x = 0.5`.
Pushing straight right fails every time because gravity exceeds the motor's
peak force: the agent must pump momentum back and forth across the valley to
escape the potential well.

## Stage 1: AI world distillation from bounded interaction

`retroagi/domains/mountain_car/distill.py` runs 18 short exploratory episodes
(3,432 steps, 1.14 seconds) in real Gymnasium `MountainCar-v0` using random
holds and generic alternating sweeps, with no prior knowledge of the ODE,
bounds, or goal threshold. Coarse-to-fine trigonometric basis identification
over interior transitions compiles `DistilledMountainCarModel`
(`retroagi/domains/mountain_car/distilled_world.py`, saved to
`artifacts/mountain_car/distilled_world.json`):

| Parameter | Real `MountainCar-v0` | Distilled (`artifacts/mountain_car/distilled_world.json`) |
|---|---|---|
| Motor force `force` | `0.001000` | `0.001000` |
| Gravity term `grav_cos` | `-0.002500` | `-0.002500` |
| Valley frequency `freq` (`cos(freq * x)`) | `3.0000` | `3.0000` |
| Position bounds and wall stop | `[-1.200, 0.600]`, stop=`True` | `[-1.200, 0.600]`, stop=`True` |
| Goal threshold `goal_x` | `0.500` | `0.501` |

On held-out real `MountainCar-v0` rollouts, the compiled block world matches
the real environment to **`1.63 × 10^-8` (1-step)** and **`1.48 × 10^-8`
(50-step open-loop)** while running in pure Python arithmetic at
**1,191,018 steps a second (19,850× real-time)** on one CPU core, with zero
`gymnasium` or deep-learning imports.

## Stage 2: hierarchical policy distillation and zero-shot real transfer

- **High-level policy (~2–5 Hz):** the unchanged `OutcomeNetwork` and
  `OutcomeChooser` (`retroagi/framework/`) choose among six macro-skills
  (`push_left` / `push_right` to apex or hold duration, `coast`) using the
  distilled ODE's mechanical energy (Hamiltonian) as platonic progress.
- **Low-level controller (<0.01 ms/step):** plain-arithmetic reactive skill
  execution (`retroagi/domains/mountain_car/controller.py`) paired with
  passive 2×2 Recursive Least Squares online dynamics identification
  (`OnlineCarDynamics`) that refines `(force, grav_cos)` live from
  step-to-step prediction residuals with zero policy updates.
- **Training in Distilled Block MountainCar (`--use sim=noisy`):** sampling
  800 randomized plays (24,192 choices, 5 seconds) and training for 6,000
  steps (~1 minute on GPU) achieves `death_auc = 0.9998`,
  `infeasible_right = 1.000`, and passes **100 of 100** random exam episodes
  and **100 of 100** climb skill scenes.

**Zero-shot deployment on real Gymnasium `MountainCar-v0` (50 fresh episodes each):**

| Real test condition | Solved | Mean steps |
|---|---|---|
| Standard `MountainCar-v0` (clean state) | **50 / 50 (100.0%)** | `120.1` |
| Standard `MountainCar-v0` (Gaussian sensor noise, `--source noisy`) | **50 / 50 (100.0%)** | `131.8` |
| Perturbed `MountainCar-v0` (`+25%` real gravity, `-10%` real force + online RLS ID) | **50 / 50 (100.0%)** | `139.1` |

## Commands

```bash
# Stage 1: distill MountainCar-v0 from bounded interaction (~1s)
python -m retroagi.domains.mountain_car.distill --output artifacts/mountain_car/distilled_world.json
# Stage 2: sample and train inside the distilled block world
python -m retroagi.framework.sampling --domain mountain_car --use sim=noisy --levels 400 --scenes 400 --then 0 --output data/datasets/block_mountain_car/outcomes_mc
python -m retroagi.framework.play --domain mountain_car --level Standard --source memory --runs 4 --frames 200 --model artifacts/block_mountain_car/outcome_mc_2/outcome.pt
```
