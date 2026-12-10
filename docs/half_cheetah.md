# HalfCheetah: 6-DOF MuJoCo locomotion via reusable MBPO skill distillation

HalfCheetah (MuJoCo `HalfCheetah-v5`) is the ninth domain the framework plays,
scaling the two-stage distillation and error-rejection funnel to a **6-DOF
multi-contact planar quadruped** with **17-D observations**, **6-D continuous
joint torques** (`u ∈ [-1, +1]^6`), reusable GPU→NumPy MBPO skill compilation
(`retroagi/framework/skill_distill.py`), and **6-channel passive RLS online
identification** (`MultiChannelRLS`).

## Stage 1: reusable `skill_distill.py` + hybrid ODE world compilation

`retroagi/domains/half_cheetah/distill.py` composes two domain-agnostic
framework distillers with zero hand-coded gait tables:

1. **`framework/skill_distill.distill_mbpo_skill` (Probabilistic Gaussian
   Ensemble + Soft Actor-Critic):** trains a **7-model probabilistic Gaussian
   dynamics ensemble** (selecting the **top-5 elites** by held-out validation
   MSE) on GPU, runs short-horizon (`H = 1..5`) branched rollouts inside the
   elite ensemble to train an entropy-regularized **SAC** 6-DOF running skill,
   and exports the deterministic mean actor bit-for-bit to pure-NumPy
   `artifacts/half_cheetah/sprint_skill.json` (**`0.0058 ms/step`** = 172,000
   steps/s, zero PyTorch at runtime, reaching **mean `+636.4` / max `+697.4`**
   reward and `+36.25 m` in 250 steps — up **+55%** from `+410.5` under the
   earlier deterministic TD3 distiller).
2. **`framework/world_distill.distill_hybrid_ode` (`0.24s`):** compiles a
   2-regime hybrid (upright vs pitched/airborne) 17-D Block HalfCheetah model
   (`artifacts/half_cheetah/distilled_world.json`, zero `mujoco` or PyTorch
   imports) running at **`64,027 fps` (`3,201×` real-time at 20 Hz)**.
3. **Unified 6-DOF Compiled Fast Skill (`artifacts/half_cheetah/fast_skill.json`):**
   compiles all 4 macro-gaits (`sprint`, `cruise`, `recover`, `brake`) + 6-D
   online RLS scales from on-policy running trajectories (`0.0223 ms/step`).

## Stage 2: unified pipeline, 6-channel RLS online ID & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled Block
HalfCheetah (`--use sim=noisy`) samples `18,365` gait choices in `11s`
(`6.05M choices/hr`) and trains an `OutcomeNetwork` (`cheetah_3`, `46.9s` total)
to **`death_auc = 0.99998`**, **`infeasible_right = 1.000`**, **`50/50`
(`100%`)** practice runs finished, and **`47/50` (`94%`)** recovery scenes
passed.

Evaluated zero-shot across 10 real MuJoCo `HalfCheetah-v5` episodes (250 steps
each) with passive 6-channel `MultiChannelRLS` online adaptation:

| Real MuJoCo `HalfCheetah-v5` condition | Analytic + `sprint_skill` (`--use controller=analytic`) | Unified 6-DOF fast skill (`--use controller=distilled`) |
|---|---|---|
| Direct SAC-MBPO `sprint_skill.json` (`0.0058 ms/step`) | mean **`+636.4`** · max **`+697.4`** · `36.25 m` | — |
| Standard (`--source memory`) | mean **`+437.0`** · max **`+594.8`** · `28.63 m` | mean **`+475.0`** · max **`+561.0`** · `30.52 m` |
| Standard (`--source noisy`) | mean **`+484.0`** · max **`+557.3`** · `30.95 m` | mean **`+495.8`** · max **`+571.0`** · `31.62 m` |
| Perturbed (`+25%` mass, `+35%` damping + 6-ch RLS) | mean **`+398.0`** · max **`+477.7`** · `27.07 m` | mean **`+356.3`** · max **`+408.3`** · `24.62 m` |

## Commands

```bash
# Stage 1: distill 6-DOF SAC-MBPO sprint skill, hybrid block world, and unified fast skill
python -m retroagi.domains.half_cheetah.distill --rounds 40

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain half_cheetah --use sim=noisy --name cheetah_3 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 250
```
