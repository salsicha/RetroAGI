# Humanoid: 17-DOF 3D MuJoCo bipedal locomotion

Humanoid (MuJoCo `Humanoid-v5`) is the sixteenth registered domain the
framework plays, pushing the two-stage distillation and error-rejection funnel
to **17-DOF 3D bipedal humanoid control**: **45-D 3D kinematics** (torso height
`z`, 4-D orientation quaternion, 17 joint angles, 6-D torso linear/angular
velocities, 17 joint angular velocities), **17 continuous joint torques**
(`u ∈ [-0.4, +0.4]^17`), fatal fall termination (`z < 1.00 m` or `z > 2.00 m`),
and **17-channel passive RLS online identification** (`MultiChannelRLS`).

## Stage 1: SAC-MBPO 17-DOF skill, 3D hybrid ODE & unified 17-DOF fast skill

`retroagi/domains/humanoid/distill.py` composes three domain-agnostic framework
distillers with zero hand-coded humanoid gait tables:

1. **`framework/skill_distill.distill_mbpo_skill` (`144.5s`, 7-model
   probabilistic Gaussian ensemble, top-5 elites, entropy-regularized SAC):**
   exports the deterministic mean 17-DOF skill bit-for-bit to pure-NumPy
   `artifacts/humanoid/stride_skill.json` (**`best_eval = 299.4`**,
   **`0.0234 ms/step`**, zero PyTorch at runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`3.78s`):** discovers
   separate upright-stance (`mode=1`) and tilted/falling (`mode=0`) 45-D 3D
   dynamics matrices with live quaternion renormalization, compiling to
   pure-NumPy `artifacts/humanoid/distilled_world.json` (zero `mujoco` or
   PyTorch imports) at **`53,653 fps` (`804×` real-time at 66.7 Hz)**.
3. **Unified 17-DOF Compiled Fast Skill (`artifacts/humanoid/fast_skill.json`):**
   compiles all 4 macro-gaits (`stride`, `balance`, `recover`, `brake`) + 17-D
   online RLS torque-gain scales in `3.68s` (`MAE = 0.0377`,
   **`0.0297 ms/step`**).

## Stage 2: unified pipeline, 17-channel RLS online ID & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled 3D Block
Humanoid (`--use sim=noisy`) trains an `OutcomeNetwork` (`hum_1`, `65.7s`
total) to **`death_auc = 0.921`**, **`infeasible_right = 1.000`**,
**`stuck_right = 0.940`**, and **`28/50` (`56%`)** recovery scenes passed.

Evaluated zero-shot across 10 real 3D MuJoCo `Humanoid-v5` episodes (250 steps
each) with passive 17-channel `MultiChannelRLS` online adaptation — the
hierarchical error-rejection funnel **lifts performance well above standalone
SAC-MBPO (`299.4`)** across Standard, Noisy, and heavily Perturbed (`+20%`
mass, `+30%` damping) robots:

| Real 3D MuJoCo `Humanoid-v5` condition | Analytic + `stride_skill` (`--use controller=analytic`) | Unified 17-DOF fast skill (`--use controller=distilled`, `0.0297 ms/step`) |
|---|---|---|
| Standalone SAC-MBPO `stride_skill.json` (`0.0234 ms/step`) | `best_eval = 299.4` | — |
| Standard (`--source memory`) | mean **`356.3`** · max **`426.9`** · `70.5f` | mean **`365.3`** · max **`466.3`** · `71.9f` |
| Standard (`--source noisy`) | mean **`359.1`** · max **`387.8`** · `72.2f` | mean **`365.3`** · max **`479.0`** · `72.2f` |
| Perturbed (`+20%` mass, `+30%` damping + 17-ch RLS) | mean **`363.7`** · max **`407.2`** · `73.3f` | mean **`336.6`** · max **`383.9`** · `65.6f` |

## Commands

```bash
# Stage 1: distill 17-DOF 3D SAC-MBPO skill, hybrid 3D block world & unified fast skill
python -m retroagi.domains.humanoid.distill --rounds 45

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real 3D MuJoCo play)
python -m retroagi.framework.pipeline --domain humanoid --use sim=noisy --name hum_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 250
```
