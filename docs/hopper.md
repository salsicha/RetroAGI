# Hopper: contact-rich unstable MuJoCo robotics (3-DOF continuous torque)

Hopper (MuJoCo `Hopper-v5`) is the sixth domain the framework plays, proving
the two-stage distillation and error-rejection funnel on a **contact-rich,
dynamically unstable bipedal robot** with **11-D observations**, **3-D
continuous joint torques** (`u = [tau_thigh, tau_leg, tau_foot]` in `[-1, +1]^3`),
**hybrid flight/stance ground contact switching**, and **fatal fall
termination** (`z < 0.70 m` or `|pitch| > 0.20 rad`).

## Why it tests contact-rich unstable robotics

Unlike stable or bounded manipulators (`Pendulum-v1`, `Reacher-v5`), Hopper is
an underactuated single-legged robot that falls permanently if torso height
drops below `0.70 m` or torso pitch exceeds `±0.20 rad`. Ground contact switches
the joint-acceleration physics discontinuously between ballistic flight and
stance, creating a sharp risk-vs-progress trade-off between aggressive forward
gaits and active recovery.

## Stage 1: hybrid ODE distillation from bounded MuJoCo interaction

`retroagi/domains/hopper/distill.py` runs 90 short exploratory episodes in real
MuJoCo `Hopper-v5` with zero hand-coded joint signs, contact thresholds, or gait
tables:

- `framework/world_distill.distill_hybrid_ode` identifies two sparse
  ridge-regularized 11-D dynamics matrices — one for **flight (`mode=0`)** and
  one for **ground stance (`mode=1`)** — plus the contact height threshold
  (`contact_z = 1.244`) and fall limits (`z_min = 0.700`, `pitch_max = 0.200`)
  directly from observed transitions.
- A 3×11 stance LQR feedback gain `K` is derived directly from the distilled
  stance `(A_stance, B_stance)` matrices via discrete algebraic Riccati
  equation (`scipy.linalg.solve_discrete_are`).
- Compiles into pure-NumPy `DistilledHopperModel`
  (`retroagi/domains/hopper/distilled_world.py`, saved to
  `artifacts/hopper/distilled_world.json`, zero `mujoco` or PyTorch imports):

| Metric | Result |
|---|---|
| Stage 1 hybrid distillation time (90 exploratory MuJoCo episodes) | **`0.28s–0.96s`** |
| Discovered hybrid regimes & limits | **`modes=[0, 1]`**, `contact_z=1.244`, `z_min=0.700`, `pitch_max=0.200` |
| Held-out real MuJoCo `Hopper-v5` pose error (1-step / 10-step open-loop) | **`0.0004`** / **`0.0209`** |
| Compiled Block Hopper speed (one CPU core) | **`75,029 fps` (`600×` real-time at 125 Hz)** |

## Stage 2: unified pipeline, 3-channel RLS online ID, and 3-DOF fast skill

Running the unified `retroagi/framework/pipeline.py` inside randomized Distilled
Block Hopper (`--use sim=noisy`) samples 41,993 gait choices in 31 seconds
(`4.85M choices/hr`), trains an outcome network (`death_auc = 0.946`,
`infeasible_right = 1.000`, `43/50` practice finishes, `40/50` recovery scenes),
and pairs it with passive 3-channel Recursive Least Squares online
identification (`OnlineHopperDynamics` backed by shared
`framework/online_id.MultiChannelRLS`, gated to smooth steady-stance frames):

- **Analytic + Ballistic Leap (`--use controller=analytic`, default):** distilled
  stance-LQR gait feedback adapted live by passive 3-channel RLS torque-gain
  scales in plain NumPy, paired with a pure-NumPy SAC-MBPO-distilled ballistic
  `leap_skill` (`artifacts/hopper/leap_skill.json`, 7-model probabilistic
  Gaussian ensemble + SAC exported to 64-unit `tanh` `CompiledSkillPolicy`,
  **`0.0057 ms/step`**, zero PyTorch, direct standalone mean **`415.6`** / max
  **`417.7`** over `144.4` steps, up from `233.6` under TD3 and `272.6` at 30
  rounds) powering the `"hop"` macro-skill for genuine flight↔stance leaps
  (alternating ballistic leaps with distilled stance-LQR landing catches reaches
  **`112.1` ballistic flight steps, `+1.23 m`, mean reward `341.2`, max
  `519.1`** on real MuJoCo `Hopper-v5`).
- **Distilled 3-DOF Fast Skill (`--use controller=distilled`):** a tiny 64×64
  pure-NumPy `CompiledSkillPolicy` (`artifacts/hopper/fast_skill.json`,
  distilled on on-policy Block Hopper trajectories in **`2.96s`**, MAE `0.0170`,
  running in **`0.0103 ms/step`** = 97,000 steps/s, zero PyTorch) conditioned
  on the 11-D state, 3-D online RLS scales, and 5-D gait choice.

## Zero-shot real MuJoCo `Hopper-v5` results (25 fresh episodes each)

Pure open-loop forward gaits (`stride` / `fast` / `hop`) pitch over in `88–123`
steps (`score 198–246`). Sequencing forward strides and recovery via the
distilled `OutcomeNetwork` extends survival and total MuJoCo reward across
standard, noisy, and heavily perturbed (`+25%` body mass / `+35%` joint
damping) robots, with the compiled pure-NumPy 3-DOF fast skill matching or
beating the analytic stance-LQR controller:

| Real MuJoCo `Hopper-v5` condition | Analytic (`--use controller=analytic`) | Distilled 3-DOF fast skill (`--use controller=distilled`, `0.0103 ms/step`) |
|---|---|---|
| Standard (`--source memory`) | `173.1` frames · `1.02 m` · reward **`298.9`** | **`214.9`** frames · `0.94 m` · reward **`331.5`** |
| Standard (`--source noisy`) | `205.2` frames · `1.01 m` · reward **`330.5`** | `190.1` frames · `0.99 m` · reward **`313.2`** |
| Perturbed (`+25%` mass, `+35%` damping + 3-ch RLS) | `188.4` frames · `1.01 m` · reward **`313.6`** | **`193.9`** frames (`2/25` full 300-step) · `0.98 m` · reward **`316.0`** |

## Commands

```bash
# Stage 1: distill hybrid flight/stance dynamics, stance LQR gain, and 3-DOF fast skill
python -m retroagi.domains.hopper.distill --output artifacts/hopper/distilled_world.json

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real MuJoCo play)
python -m retroagi.framework.pipeline --domain hopper --use sim=noisy --name hop_1 --distill --rounds 1 --levels 300 --scenes 300 --steps 4000 --real-level Standard --real-runs 4 --real-frames 300

# Play real MuJoCo Hopper-v5 zero-shot with the compiled pure-NumPy 3-DOF fast skill
python -m retroagi.framework.play --domain hopper --use controller=distilled --level Perturbed --source memory --runs 4 --frames 300 --model artifacts/block_hopper/outcome_hop_1_1/outcome.pt
```
