# Ant: 3D 8-DOF MuJoCo quadruped locomotion

Ant (MuJoCo `Ant-v5`) is the fourteenth domain the framework plays, scaling the
two-stage distillation and error-rejection funnel from planar 2D robots to
**3D spatial robotics**: **27-D 3D kinematics** (height `z`, 4-D orientation
quaternion, 8 leg joint angles, 6-D 3D torso velocities, 8 leg angular
velocities), **8 continuous joint torques** (`u ∈ [-1, +1]^8`), **4-leg
multi-contact switching**, fatal flip/collapse termination (`z < 0.20 m` or
`z > 1.00 m`), and **8-channel passive RLS online identification**
(`MultiChannelRLS`).

## Stage 1: SAC-MBPO 8-DOF stride skill, 3D hybrid ODE & unified fast skill

`retroagi/domains/ant/distill.py` composes three domain-agnostic framework
distillers with zero hand-coded gait tables:

1. **`framework/skill_distill.distill_mbpo_skill` (`124.0s`, 7-model
   probabilistic Gaussian ensemble, top-5 elites, entropy-regularized SAC):**
   exports the deterministic mean 8-DOF 3D stride skill bit-for-bit to
   pure-NumPy `artifacts/ant/stride_skill.json` (**`best_eval = 249.1`**,
   **`0.0059 ms/step`** = 170,000 steps/s, zero PyTorch at runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`1.02s`):** discovers
   separate upright-stance (`mode=1`) and tilted/airborne (`mode=0`) 27-D 3D
   dynamics matrices with live quaternion renormalization, compiling to
   pure-NumPy `artifacts/ant/distilled_world.json` (zero `mujoco` or PyTorch
   imports) at **`57,288 fps` (`2,864×` real-time at 20 Hz)**.
3. **Unified 8-DOF Compiled Fast Skill (`artifacts/ant/fast_skill.json`):**
   compiles all 4 macro-gaits (`sprint`, `cruise`, `recover`, `brake`) + 8-D
   online RLS torque-gain scales in `4.06s` (`MAE = 0.0240`,
   **`0.0252 ms/step`**).

## Stage 2: unified pipeline, 8-channel RLS online ID & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled 3D Block
Ant (`--use sim=noisy`) samples `24,230` gait choices in `13s`
(`6.84M choices/hr`) and trains an `OutcomeNetwork` (`ant_1`, `49.2s` total) to
**`infeasible_right = 1.000`**, **`stuck_right = 0.948`**, **`50/50` (`100%`)**
practice runs finished, and **`49/50` (`98%`)** recovery scenes passed.

Evaluated zero-shot across 10 real 3D MuJoCo `Ant-v5` episodes (250 steps each)
with passive 8-channel `MultiChannelRLS` online adaptation — the unified
pure-NumPy 8-DOF fast skill **outperforms** the analytic controller across all
three conditions:

| Real 3D MuJoCo `Ant-v5` condition | Analytic + `stride_skill` (`--use controller=analytic`) | Unified 8-DOF fast skill (`--use controller=distilled`, `0.0252 ms/step`) |
|---|---|---|
| Standard (`--source memory`) | mean `+58.7` · max `+141.6` · `143.6f` (`4/10` fin) | mean **`+82.3`** · max **`+247.1`** · `116.6f` (`4/10` fin) |
| Standard (`--source noisy`) | mean `+29.0` · max `+95.6` · `109.6f` (`2/10` fin) | mean **`+67.2`** · max **`+209.6`** · `143.6f` (`5/10` fin) |
| Perturbed (`+25%` mass, `+35%` damping + 8-ch RLS) | mean `+47.1` · max `+190.4` · `125.5f` (`4/10` fin) | mean **`+145.4`** · max **`+235.2`** · **`201.4f`** (**`7/10`** fin) |

## Commands

```bash
# Stage 1: distill 3D 8-DOF SAC-MBPO stride skill, hybrid 3D block world & unified fast skill
python -m retroagi.domains.ant.distill --rounds 40

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real 3D MuJoCo play)
python -m retroagi.framework.pipeline --domain ant --use sim=noisy --name ant_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 250
```
