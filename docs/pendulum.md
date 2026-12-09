# Pendulum: continuous-torque control & distilled fast skills (Track B & C)

Pendulum (Gymnasium `Pendulum-v1`) is the fourth domain the framework plays,
proving two major capabilities end-to-end:

1. **Continuous vector action spaces (Track C):** the framework's
   `World`, `StateSource`, `Controller`, and `Agent` accept arbitrary continuous
   action vectors (`np.ndarray([u], float32)` with torque `u` in `[-2, +2]`),
   not just discrete button indices.
2. **Generic Stage 1 distillation + compiled pure-NumPy fast skills (Item 2 & Track B):**
   the nonlinear pendulum ODE is discovered automatically by the generic SINDy
   distiller (`retroagi/framework/world_distill.py`), trained end-to-end via the
   unified `retroagi/framework/pipeline.py`, and executed either analytically or
   by a tiny compiled pure-NumPy neural fast skill
   (`retroagi/framework/fast_skill.py`, `< 0.01 ms/step`, zero PyTorch imports).

## Stage 1: generic SINDy ODE distillation

`retroagi/domains/pendulum/distill.py` collects 12 short random-torque episodes
(2,160 transitions, `0.06s`) in real Gymnasium `Pendulum-v1` and invokes
`retroagi/framework/world_distill.distill_sparse_ode`. With zero hand-coded
pendulum constants, SINDy identifies the exact sparse equation:

```text
dy0 = +0.15*u0 +0.75*sin(1*x0)
```

| Parameter | Real `Pendulum-v1` (`g=10, m=1, l=1, dt=0.05`) | Distilled (`artifacts/pendulum/distilled_world.json`) |
|---|---|---|
| Gravity coefficient `a_grav` (`3g/(2l) * dt`) | `0.750000` | `0.750000` |
| Torque gain `b_ctrl` (`3/(m*l^2) * dt`) | `0.150000` | `0.150000` |
| Step size `dt` | `0.0500` | `0.0500` |
| Held-out 1-step / 30-step real rollout error | — | **`1.49 × 10^-7`** / **`2.44 × 10^-7`** |
| Compiled block-world speed (one CPU core) | `20 Hz` real-time | **1,267,781 fps (63,389× real-time)** |

## Stage 2: unified pipeline, online RLS ID, and distilled fast skill

Running the unified domain-agnostic pipeline
(`python -m retroagi.framework.pipeline --domain pendulum --use sim=noisy`)
samples 74,844 choices across randomized distilled pendulums in 5 seconds,
trains a fresh outcome network (`death_auc = 0.9997`,
`infeasible_right = 1.000`), and passes **100 of 100** exam episodes and
**100 of 100** balance skill scenes in under 61 seconds total.

The low-level controller (`retroagi/domains/pendulum/controller.py`) pairs
passive 2×2 Recursive Least Squares online identification
(`OnlinePendulumDynamics`, adapting `(a_grav, b_ctrl)` live from step-to-step
residuals) with two interchangeable pure-NumPy execution backends:

- **Analytic (`--use controller=analytic`, default):** Hamiltonian energy
  pumping + model-based feedback-linearization PD stabilization derived directly
  from the online-identified `(a_grav, b_ctrl)`.
- **Distilled Fast Skill (`--use controller=distilled`):** a tiny 32×32
  goal-conditioned ReLU MLP (`artifacts/pendulum/fast_skill.json`) compiled to
  pure NumPy arithmetic via `retroagi/framework/fast_skill.py` in **0.30s**
  (conditioned on online-identified `a_grav` and `b_ctrl`, running in
  **0.0084 ms/step = 119,000 steps/s** with zero PyTorch imports).

## Zero-shot real Gymnasium `Pendulum-v1` results (50 fresh episodes each)

| Real test condition | Analytic controller (`--use controller=analytic`) | Distilled fast skill (`--use controller=distilled`, `0.0084 ms/step`) |
|---|---|---|
| Standard `Pendulum-v1` (`--source memory`) | **50 / 50 (100.0%)** · 64.2 steps · reward `-146.3` | **50 / 50 (100.0%)** · 60.1 steps · reward `-125.5` |
| Standard `Pendulum-v1` (`--source noisy`) | **50 / 50 (100.0%)** · 64.5 steps · reward `-146.5` | **50 / 50 (100.0%)** · 61.0 steps · reward `-127.7` |
| Perturbed (`+30%` gravity, `+18%` mass + 2×2 RLS) | **50 / 50 (100.0%)** · 74.9 steps · reward `-213.8` | **49 / 50 (98.0%)** · 82.7 steps · reward `-241.6` |

## Commands

```bash
# Stage 1: distill Pendulum-v1 ODE + pure-NumPy fast skill (<1s)
python -m retroagi.domains.pendulum.distill --output artifacts/pendulum/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real play)
python -m retroagi.framework.pipeline --domain pendulum --use sim=noisy --name pend_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 210

# Play real Pendulum-v1 zero-shot with the compiled pure-NumPy fast skill
python -m retroagi.framework.play --domain pendulum --use controller=distilled --level Standard --source memory --runs 4 --frames 210 --model artifacts/block_pendulum/outcome_pend_1_1/outcome.pt
```
