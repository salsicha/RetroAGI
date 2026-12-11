# Humanoid: 17-DOF 3D MuJoCo bipedal locomotion

Humanoid (MuJoCo `Humanoid-v5`) is the sixteenth registered domain the
framework plays, pushing the two-stage distillation and error-rejection funnel
to **17-DOF 3D bipedal humanoid control**: **45-D 3D kinematics** (torso height
`z`, 4-D orientation quaternion, 17 joint angles, 6-D torso linear/angular
velocities, 17 joint angular velocities), **17 continuous joint torques**
(`u ∈ [-0.4, +0.4]^17`), fatal fall termination (`z < 1.00 m` or `z > 2.00 m`),
and **17-channel passive RLS online identification** (`MultiChannelRLS`).

## Stage 1: SAC-MBPO 17-DOF skill (`H=3`), 3D hybrid ODE & unified 17-DOF fast skill

`retroagi/domains/humanoid/distill.py` composes three domain-agnostic framework
distillers with zero hand-coded humanoid gait tables:

1. **`framework/skill_distill.distill_mbpo_skill` (`404.2s`, 7-model
   probabilistic Gaussian ensemble with `s = ns[alive]` rollout filtering,
   top-5 elites, entropy-regularized SAC, short horizon `H=3`,
   `real_ratio=0.35`, `critic_hidden=384`, `episode_len=1000`, `75` rounds):**
   exports the deterministic mean 17-DOF skill bit-for-bit to pure-NumPy
   `artifacts/humanoid/stride_skill.json` (**`best_eval = 503.1`** — **+68%**
   over initial `299.4`, 10-ep standalone **`510.4 ± 44.4`** max **`612.1`**,
   **`0.0230 ms/step`**, zero PyTorch at runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`2.97s`):** discovers
   separate upright-stance (`mode=1`) and tilted/falling (`mode=0`) 45-D 3D
   dynamics matrices with live quaternion renormalization, compiling to
   pure-NumPy `artifacts/humanoid/distilled_world.json` (zero `mujoco` or
   PyTorch imports) at **`53,358 fps` (`800×` real-time at 66.7 Hz)**.
3. **Unified 17-DOF Compiled Fast Skill (`artifacts/humanoid/fast_skill.json`):**
   compiles all 4 macro-gaits (`stride`, `balance`, `recover`, `brake`) + 17-D
   online RLS torque-gain scales in `3.34s` (`MAE = 0.0414`,
   **`0.0235 ms/step`**).

## Stage 2: unified pipeline, 17-channel RLS online ID & real 3D MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled 3D Block
Humanoid (`--use sim=noisy`) samples `8,365` gait choices (`1.32M choices/hr`)
and trains an `OutcomeNetwork` (`hum_1`, `61.2s` total) to
**`death_auc = 0.947`**, **`infeasible_right = 1.000`**,
**`stuck_right = 0.958`**, and **`61/100` (`61%`)** recovery scenes passed.

Evaluated zero-shot across 10 real 3D MuJoCo `Humanoid-v5` episodes (`1,000`-step
budget) with passive 17-channel `MultiChannelRLS` online adaptation across
Standard, Noisy, and heavily Perturbed (`+20%` mass, `+30%` damping) robots —
the full hierarchical funnel **beats the standalone SAC-MBPO skill (`510.4` → `519.0`)**:

| Real 3D MuJoCo `Humanoid-v5` condition | Analytic + `stride_skill` (`--use controller=analytic`) | Unified 17-DOF fast skill (`--use controller=distilled`, `0.0235 ms/step`) |
|---|---|---|
| Standalone SAC-MBPO `stride_skill.json` (`0.0230 ms/step`) | `510.4 ± 44.4` (max `612.1`) Std · `508.6 ± 49.4` (max `615.7`) Pert | — |
| Standard (`--source memory`) | mean **`519.0 ± 51.3`** · max **`604.5`** · `89.6f` | mean **`414.0 ± 173.8`** · max **`622.2`** · `79.4f` |
| Standard (`--source noisy`) | mean **`473.4 ± 34.4`** · max **`548.6`** · `86.8f` | mean **`391.3 ± 130.2`** · max **`490.2`** · `69.7f` |
| Perturbed (`+20%` mass, `+30%` damping + 17-ch RLS) | mean **`478.9 ± 48.9`** · max **`594.5`** · `87.0f` | mean **`405.4 ± 105.0`** · max **`590.5`** · `79.3f` |

## Commands

```bash
# Stage 1: distill 17-DOF 3D SAC-MBPO skill (H=3), hybrid 3D block world & unified fast skill
python -m retroagi.domains.humanoid.distill --rounds 75

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real 3D MuJoCo play)
python -m retroagi.framework.pipeline --domain humanoid --use sim=noisy --name hum_1 --rounds 1 --levels 120 --scenes 120 --steps 2500 --real-level Standard --real-runs 4 --real-frames 1000
```
