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

1. **`framework/skill_distill.distill_mbpo_skill` (`50.2s`, 43,000 bounded
   transitions):** trains a 5-model dynamics ensemble on GPU, runs short-horizon
   (`H = 1..5`) branched rollouts inside the distilled ensemble to learn a
   64-unit 6-DOF running skill, and exports it bit-for-bit to pure-NumPy
   `artifacts/half_cheetah/sprint_skill.json` (**`0.0043 ms/step`** = 232,000
   steps/s, zero PyTorch at runtime, reaching **`+410.5`** reward in 250 steps).
2. **`framework/world_distill.distill_hybrid_ode` (`0.24s`):** compiles a
   2-regime hybrid (upright vs pitched/airborne) 17-D Block HalfCheetah model
   (`artifacts/half_cheetah/distilled_world.json`, zero `mujoco` or PyTorch
   imports) running at **`58,710 fps` (`2,935×` real-time at 20 Hz)**.
3. **Unified 6-DOF Compiled Fast Skill (`artifacts/half_cheetah/fast_skill.json`):**
   compiles all 4 macro-gaits (`sprint`, `cruise`, `recover`, `brake`) + 6-D
   online RLS scales from on-policy running trajectories in `5.3s` (`MAE 0.040`).

## Stage 2: unified pipeline, 6-channel RLS online ID & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled Block
HalfCheetah (`--use sim=noisy`) samples 21,310 gait choices in 13 seconds
(`5.76M choices/hr`) and trains an `OutcomeNetwork` to **`death_auc = 0.979`**,
**`infeasible_right = 1.000`**, **`50/50` (`100%`)** practice runs finished,
and **`50/50` (`100%`)** recovery scenes passed.

Evaluated zero-shot across 10 real MuJoCo `HalfCheetah-v5` episodes (250 steps
each) with passive 6-channel `MultiChannelRLS` online adaptation:

| Real MuJoCo `HalfCheetah-v5` condition | Analytic + `sprint_skill` (`--use controller=analytic`) | Unified 6-DOF fast skill (`--use controller=distilled`) |
|---|---|---|
| Direct MBPO `sprint_skill.json` (`0.0043 ms/step`) | mean **`+410.5`** (250 steps) | — |
| Standard (`--source memory`) | mean **`+112.6`** · max **`+320.7`** · `9.97 m` | mean `+66.9` · max **`+220.4`** · `8.94 m` |
| Standard (`--source noisy`) | mean **`+106.6`** · max **`+226.4`** · `10.25 m` | mean **`+122.2`** · max **`+226.2`** · `10.85 m` |
| Perturbed (`+25%` mass, `+35%` damping + 6-ch RLS) | mean **`+77.5`** (`+55%` over `online=off` `+50.1`) | mean `+68.9` · max **`+242.7`** · `8.15 m` |

## Commands

```bash
# Stage 1: distill 6-DOF MBPO sprint skill, hybrid block world, and unified fast skill
python -m retroagi.domains.half_cheetah.distill --rounds 40

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain half_cheetah --use sim=noisy --name cheetah_2 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 250
```
