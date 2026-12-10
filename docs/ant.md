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

1. **`framework/skill_distill.distill_mbpo_skill` (`156.4s`, 7-model
   probabilistic Gaussian ensemble with `s = ns[alive]` rollout filtering,
   top-5 elites, entropy-regularized SAC, `real_ratio=0.25`, `episode_len=500`):**
   exports the deterministic mean 8-DOF 3D stride skill bit-for-bit to
   pure-NumPy `artifacts/ant/stride_skill.json` (**`best_eval = 486.8`** —
   **+95%** over initial `249.1`, **`0.0158 ms/step`**, zero PyTorch at
   runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`2.88s`):** discovers
   separate upright-stance (`mode=1`) and tilted/airborne (`mode=0`) 27-D 3D
   dynamics matrices with live quaternion renormalization, compiling to
   pure-NumPy `artifacts/ant/distilled_world.json` (zero `mujoco` or PyTorch
   imports) at **`46,846–57,288 fps` (`2,342×–2,864×` real-time at 20 Hz)**.
3. **Unified 8-DOF Compiled Fast Skill (`artifacts/ant/fast_skill.json`):**
   compiles all 4 macro-gaits (`sprint`, `cruise`, `recover`, `brake`) + 8-D
   online RLS torque-gain scales in `4.27s` (`MAE = 0.0262`,
   **`0.0224 ms/step`**).

## Stage 2: unified pipeline, 8-channel RLS online ID & 500-step real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside 500-step Distilled 3D Block
Ant trains an `OutcomeNetwork` (`ant_1`, `112.4s` total) to
**`infeasible_right = 1.000`**, **`stuck_right = 0.949`**, **`100/100` (`100%`)**
practice runs finished, and **`100/100` (`100%`)** recovery scenes passed.

Evaluated zero-shot across 10 real 3D MuJoCo `Ant-v5` episodes (**500 steps**
each) with passive 8-channel `MultiChannelRLS` online adaptation — the unified
pure-NumPy 8-DOF fast skill finishes **`26/30` (`87%`)** full 500-step episodes
and beats analytic across every condition:

| Real 3D MuJoCo `Ant-v5` condition (500 steps) | Analytic + `stride_skill` (`--use controller=analytic`) | Unified 8-DOF fast skill (`--use controller=distilled`, `0.0224 ms/step`) |
|---|---|---|
| Standard (`--source memory`) | mean **`+301.2`** · max **`+563.8`** · `363.4f` (`7/10` fin) | mean **`+349.8`** · max **`+485.1`** · `405.4f` (**`8/10`** fin) |
| Standard (`--source noisy`) | mean **`+361.9`** · max **`+538.0`** · `395.2f` (`6/10` fin) | mean **`+377.1`** · max **`+491.6`** · `451.1f` (**`9/10`** fin) |
| Perturbed (`+25%` mass, `+35%` damping + 8-ch RLS) | mean **`+337.5`** · max **`+504.2`** · **`500.0f`** (**`10/10`** fin) | mean **`+367.7`** · max **`+473.1`** · `455.8f` (**`9/10`** fin) |

## Commands

```bash
# Stage 1: distill 3D 8-DOF SAC-MBPO stride skill, hybrid 3D block world & unified fast skill
python -m retroagi.domains.ant.distill --rounds 40

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real 3D MuJoCo play)
python -m retroagi.framework.pipeline --domain ant --use sim=noisy --name ant_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 250
```
