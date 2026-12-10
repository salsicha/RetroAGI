# Walker2d: 6-DOF unstable MuJoCo bipedal locomotion

Walker2d (MuJoCo `Walker2d-v5`) is the twelfth domain the framework plays,
combining **6-DOF continuous multi-joint actuation** (`u ∈ [-1, +1]^6`, 17-D
observations) with **dynamically unstable bipedal balance and fatal fall
termination** (`z < 0.80 m`, `z > 2.0 m`, or `|pitch| > 1.0 rad`), powered by
the upgraded probabilistic-ensemble **SAC-MBPO** distiller
([skill_distill.py](../retroagi/framework/skill_distill.py)) and passive
**6-channel RLS online identification** (`MultiChannelRLS`).

## Stage 1: SAC-MBPO 6-DOF stride skill, hybrid flight/stance ODE & fast skill

`retroagi/domains/walker2d/distill.py` composes three domain-agnostic framework
distillers with zero hand-coded gait tables:

1. **`framework/skill_distill.distill_mbpo_skill` (`120.0s`, 7-model
   probabilistic Gaussian ensemble, top-5 elites, entropy-regularized SAC):**
   exports the deterministic mean 6-DOF stride skill bit-for-bit to pure-NumPy
   `artifacts/walker2d/stride_skill.json` (**`best_eval = 397.7`**,
   **`0.0056 ms/step`** = 178,000 steps/s, zero PyTorch at runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`0.39s`):** discovers
   separate flight (`mode=0`) and ground-stance (`mode=1`) 17-D dynamics
   matrices plus contact threshold (`contact_z = 1.212`) and fall limits,
   compiling to pure-NumPy `artifacts/walker2d/distilled_world.json` (zero
   `mujoco` or PyTorch imports) at **`62,853 fps` (`503×` real-time at 125 Hz)**.
3. **Unified 6-DOF Compiled Fast Skill (`artifacts/walker2d/fast_skill.json`):**
   compiles all 4 macro-gaits (`stride`, `cruise`, `recover`, `brake`) + 6-D
   online RLS torque-gain scales in `2.81s` (`MAE = 0.0357`, **`0.0194 ms/step`**).

## Stage 2: unified pipeline, 6-channel RLS online ID & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled Block
Walker2d (`--use sim=noisy`) samples `8,565` gait choices in `4s`
(`7.32M choices/hr`) and trains an `OutcomeNetwork` (`walk_1`, `36.9s` total)
to **`death_auc = 0.928`**, **`infeasible_right = 1.000`**, and
**`stuck_right = 0.975`**.

Evaluated zero-shot across 10 real MuJoCo `Walker2d-v5` episodes (300-step
budget) with passive 6-channel `MultiChannelRLS` online adaptation:

| Real MuJoCo `Walker2d-v5` condition | Analytic + `stride_skill` (`--use controller=analytic`) | Unified 6-DOF fast skill (`--use controller=distilled`, `0.0194 ms/step`) |
|---|---|---|
| Standard (`--source memory`) | mean **`371.5`** · max **`407.0`** · `255.2f` (`1/10` full 300f) | mean `310.1` · max **`397.0`** · **`268.2f`** (**`5/10`** full 300f) |
| Standard (`--source noisy`) | mean **`357.1`** · max **`410.5`** · `255.5f` (`2/10` full 300f) | mean **`356.7`** · max **`390.0`** · `241.9f` (`1/10` full 300f) |
| Perturbed (`+25%` mass, `+35%` damping + 6-ch RLS) | mean **`342.9`** · max **`369.0`** · `222.8f` | mean **`344.8`** · max **`356.1`** · `221.4f` |

## Commands

```bash
# Stage 1: distill 6-DOF SAC-MBPO stride skill, hybrid block world, and unified fast skill
python -m retroagi.domains.walker2d.distill --rounds 45

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain walker2d --use sim=noisy --name walk_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Standard --real-runs 4 --real-frames 300
```
