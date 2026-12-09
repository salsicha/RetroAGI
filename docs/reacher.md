# Reacher: multi-DOF MuJoCo robotics control (2-D continuous torque)

Reacher (MuJoCo `Reacher-v5`) is the fifth domain the framework plays, proving
the full two-stage distillation and error-rejection funnel on a **multi-DOF
articulated robot manipulator** with coupled nonlinear dynamics and a **2-D
continuous joint-torque action vector** (`u = [tau_1, tau_2]` in `[-1, +1]^2`)
with zero changes to `retroagi/framework/`.

## Why it tests robotics generality

A two-link planar robotic arm must swing its end-effector onto a random 2-D
target inside an annular workspace and hold within `25 mm` while minimizing
squared joint torque. Every reachable target admits two distinct
inverse-kinematics configurations (**elbow-up** vs **elbow-down**), and link
inertias couple the two joints nonlinearly (`cos(q2)` inertia modulation and
`sin(q2)` Coriolis/centrifugal forces).

## Stage 1: AI world distillation from bounded MuJoCo interaction

`retroagi/domains/reacher/distill.py` runs 24 short random-torque episodes
(1,200 transitions, `0.20s`) in real MuJoCo `Reacher-v5` with zero hand-coded
link lengths or manipulator constants:

- Linear regression over `(cos(q1), cos(q1+q2))` and `(sin(q1), sin(q1+q2))`
  recovers the exact arm link lengths: **`l1 = 0.10000`**, **`l2 = 0.11000`**
  (exact to 5 decimal places).
- Sparse ridge regression over a 10-term manipulator basis identifies the
  coupled 2-DOF joint dynamics (`b = (3.96, 3.76)`, `d = (0.05, 0.07)`).
- Compiles into pure-NumPy `DistilledReacherModel`
  (`retroagi/domains/reacher/distilled_world.py`, saved to
  `artifacts/reacher/distilled_world.json`, zero `mujoco` or PyTorch imports):

| Metric | Result |
|---|---|
| Stage 1 distillation time (24 random MuJoCo episodes) | **`0.20s`** |
| Discovered link lengths `(l1, l2)` (real: `0.100, 0.110`) | **`(0.10000, 0.11000)`** |
| Held-out real MuJoCo tip error (1-step / 10-step open-loop) | **`0.1 mm`** / **`5.7 mm`** |
| Compiled Block Reacher speed (one CPU core) | **`175,589 fps` (`3,512×` real-time at 50 Hz)** |

## Stage 2: unified pipeline, per-joint 2×2 RLS ID, and 2-DOF distilled fast skill

Running the unified `retroagi/framework/pipeline.py` inside randomized Distilled
Block Reacher (`--use sim=noisy`) samples 5,264 macro-skill outcomes in 3
seconds, trains an outcome network (`infeasible_right = 1.000`, `100/100` hold
skill scenes passed), and pairs it with per-joint passive 2×2 Recursive Least
Squares online identification (`OnlineReacherDynamics`, adapting link mass and
damping live from step-to-step residuals):

- **Analytic (`--use controller=analytic`, default):** exact 2-link IK +
  online-RLS-adapted 2-DOF joint-torque PD control in plain NumPy.
- **Distilled 2-DOF Fast Skill (`--use controller=distilled`):** a tiny 32×32
  pure-NumPy `CompiledSkillPolicy` (`artifacts/reacher/fast_skill.json`,
  distilled in **`0.38s`**, MAE `0.0242`, running in **`0.0100 ms/step`** =
  100,000 steps/s, zero PyTorch) conditioned on online RLS scales.

## Zero-shot real MuJoCo `Reacher-v5` results (50 fresh episodes each)

| Real MuJoCo `Reacher-v5` condition | Analytic (`--use controller=analytic`) | Distilled 2-DOF fast skill (`--use controller=distilled`, `0.010 ms/step`) |
|---|---|---|
| Standard (`--source memory`) | **50 / 50 (100.0%)** · `4.7 mm` · reward `-8.04` | **49 / 50 (98.0%)** · `7.4 mm` · reward `-11.22` |
| Standard (`--source noisy`) | **50 / 50 (100.0%)** · `4.8 mm` · reward `-8.72` | **49 / 50 (98.0%)** · `7.0 mm` · reward `-11.52` |
| Perturbed (`+50%` link mass, `+40%` joint damping + RLS ID) | **50 / 50 (100.0%)** · `5.0 mm` · reward `-7.78` | **48 / 50 (96.0%)** · `8.0 mm` · reward `-11.41` |

## Commands

```bash
# Stage 1: distill MuJoCo Reacher-v5 kinematics, dynamics, and 2-DOF fast skill (<1s)
python -m retroagi.domains.reacher.distill --output artifacts/reacher/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain reacher --use sim=noisy --name reach_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 60

# Play real MuJoCo Reacher-v5 zero-shot with the compiled pure-NumPy 2-DOF fast skill
python -m retroagi.framework.play --domain reacher --use controller=distilled --level Standard --source memory --runs 4 --frames 60 --model artifacts/block_reacher/outcome_reach_1_1/outcome.pt
```
