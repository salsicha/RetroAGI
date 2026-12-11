# Pusher: 7-DOF 3D MuJoCo tabletop object manipulation

Pusher (MuJoCo `Pusher-v5`) is the seventeenth registered domain the framework
plays, extending the two-stage distillation and error-rejection funnel from
locomotion into **contact-rich 3D non-prehensile tabletop manipulation**:
**23-D multi-object kinematics** (7 arm joint angles, 7 joint angular
velocities, 3D end-effector fingertip, 3D movable cylindrical puck, 3D goal),
**7 continuous joint torques** (`u ∈ [-2, +2]^7`), **arm-object contact regime
switching**, and **7-channel passive RLS online torque-gain identification**
(`MultiChannelRLS`).

## Stage 1: SAC-MBPO 7-DOF pushing skill, contact-switched Block Pusher & fast skill

`retroagi/domains/pusher/distill.py` composes three domain-agnostic framework
distillers with zero hand-coded inverse kinematics or pushing scripts:

1. **`framework/skill_distill.distill_mbpo_skill` (`88.5s`, 7-model
   probabilistic Gaussian ensemble, top-5 elites, entropy-regularized SAC,
   `real_ratio=0.25`):** exports the deterministic mean 7-DOF pushing skill
   bit-for-bit to pure-NumPy `artifacts/pusher/push_skill.json`
   (**`best_eval = -40.5`** vs random `-150`, zero PyTorch at runtime).
2. **`framework/world_distill.distill_hybrid_ode` (`1.09s`):** discovers
   separate free-space reach (`mode=0`, `||tip - obj|| > 0.15 m`) and
   arm-object pushing contact (`mode=1`, `||tip - obj|| <= 0.15 m`) 23-D
   dynamics matrices, compiling to pure-NumPy `artifacts/pusher/distilled_world.json`
   (zero `mujoco` or PyTorch imports) at **`64,618 fps` (`3,231×` real-time at
   20 Hz)**.
3. **Unified 7-DOF Compiled Fast Skill (`artifacts/pusher/fast_skill.json`):**
   compiles all 4 macro-skills (`push`, `approach`, `fine`, `hold`) + 7-D RLS
   scales with synthetic sensor-noise DR in `7.7s` (`MAE = 0.0229`,
   **`0.0311 ms/step`**).

## Stage 2: unified pipeline, 7-channel RLS & zero-shot real MuJoCo transfer

Running `retroagi/framework/pipeline.py` inside randomized Distilled Block
Pusher (`--use sim=noisy`) samples `11,490` manipulation choices (`1.36M
choices/hr`) and trains an `OutcomeNetwork` (`push_1`, `89.7s` total) to
**`death_auc = 1.000`**, **`infeasible_right = 1.000`**,
**`stuck_right = 0.9996`**, and **`progress_error = 1.20`**.

Evaluated zero-shot across 10 real 7-DOF MuJoCo `Pusher-v5` episodes (`100`
steps each) with passive 7-channel `MultiChannelRLS` — the hierarchical funnel
**lifts performance +17% above standalone SAC-MBPO (`-40.5`)** and transfers
cleanly under sensor noise and heavy physical perturbations (`+35%` arm &
object mass, `+40%` joint damping):

| Real 7-DOF MuJoCo `Pusher-v5` condition | Analytic + `push_skill` (`--use controller=analytic`) | Unified 7-DOF fast skill (`--use controller=distilled`, `0.0311 ms/step`) |
|---|---|---|
| Standalone SAC-MBPO `push_skill.json` | `best_eval = -40.5` | — |
| Standard (`--source memory`) | mean **`-33.8 ± 4.2`** · max **`-28.4`** · `23.1 cm` | mean **`-38.4 ± 4.0`** · max **`-30.2`** · `23.3 cm` |
| Standard (`--source noisy`) | mean **`-38.6 ± 7.0`** · max **`-28.7`** · `26.7 cm` | mean **`-40.2 ± 5.9`** · max **`-30.9`** · `26.4 cm` |
| Perturbed (`+35%` mass, `+40%` damping + 7-ch RLS) | mean **`-37.0 ± 4.5`** · max **`-29.0`** · `24.4 cm` | mean **`-40.9 ± 3.4`** · max **`-34.5`** · `24.8 cm` |

## Commands

```bash
# Stage 1: distill 7-DOF SAC-MBPO pushing skill, contact-switched Block Pusher & fast skill
python -m retroagi.domains.pusher.distill

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain pusher --use sim=noisy --name push_1 --rounds 1 --levels 120 --scenes 120 --steps 2500 --real-level Standard --real-runs 4 --real-frames 100
```
