# Asterix: zero-code-physics Atari play via learned pixel interaction rules

Asterix (Atari 2600 `ALE/Asterix-v5`) is the thirteenth domain the framework
plays, proving **factored object-pair interaction-rule discovery**
(`discover_pixel_interactions` + generic `CompiledInteractionWorld` in
[world_distill.py](../retroagi/framework/world_distill.py)): **zero RAM reads**,
**zero trained vision CNNs**, and **zero hand-coded collision, hazard, or
scoring physics** in `retroagi/domains/asterix/`.

## Why it tests learned interaction rules

Unlike earlier visual domains whose per-game `distilled_world.py` still wrote
domain-specific collision/scoring rules (~200–300 lines), `ALE/Asterix-v5` has
**8 horizontal lanes** carrying **two opposing object classes simultaneously**
(deadly red lyres vs collectible cauldrons/prizes) while the agent moves in 2D.
Here the domain's `distilled_world.py` is a thin ~90-line `Practice` wrapper
delegating 100% of world simulation to the framework's generic
`CompiledInteractionWorld`.

## Stage 1: `discover_pixel_interactions()` + generic `CompiledInteractionWorld`

From 900 bounded exploratory raw-RGB frames + scalar `(reward, life_lost)`
events (`5.94s`, zero RAM):

1. **Lane & agent discovery:** detects all **8 horizontal lanes**, per-lane
   signed horizontal speeds, and locks onto Asterix's yellow RGB
   (`[182.0, 182.0, 42.0]`, `agent_speed_x = 8.0`) via signed 2D action–motion
   correlation.
2. **Learned contact rules (`hazard` vs `collectible`):** correlates non-agent
   moving RGB clusters adjacent to the agent (`offset ≥ 5 px` to ignore the
   agent's own multi-color sprite) right before observed `deaths[t]` vs
   `rewards[t] > 0` events — automatically separating hazard RGBs from
   collectible RGBs and discovering `reward_value = 50`.
3. **Generic compiled block world & 2D fast skill:** compiles directly into
   `framework/world_distill.CompiledInteractionWorld` (**`193,818–562,298 fps`**,
   `12,921×–37,487×` real-time at 15 Hz) and distills a 14-D pure-NumPy 2D fast
   skill (`artifacts/asterix/fast_skill.json`, **`100.00%`** accuracy,
   **`0.0148 ms/step`**).

## Stage 2: unified pipeline & zero-shot real `ALE/Asterix-v5` results

Running `retroagi/framework/pipeline.py` inside the generic
`CompiledInteractionWorld` samples `8,484` choices in `4s`
(`7.41M choices/hr`) and trains an `OutcomeNetwork` (`ast_1`, `death_auc = 0.883`,
`infeasible_right = 1.000`, `36/50` practice runs finished, `34/50` dodge
scenes passed).

Deployed **zero-shot** on real Atari `ALE/Asterix-v5` from **raw RGB pixels
alone** (`--source pixels` via `extract_interaction_entities`, zero RAM, zero
CNN) across 6 diverse non-aliased starts (`wait = 7r`, 1,500-frame budget):

| Controller (`--source pixels`, zero RAM, zero CNN) | Mean score | Max score | Mean frames | Runs `≥ 200` | Per-run scores |
|---|---|---|---|---|---|
| Analytic 2D (`--use controller=analytic`) | **`550.0`** | **`1,150.0`** | `610.7` | **`6/6`** | `350, 350, 400, 1150, 450, 600` |
| Compiled 2D fast skill (`--use controller=distilled`, `0.0148 ms/step`) | **`525.0`** | **`650.0`** | `507.8` | **`6/6`** | `600, 650, 450, 650, 350, 450` |

## Commands

```bash
# Stage 1: discover 8 lanes, hazard vs collectible contact rules & 2D fast skill from raw pixels
python -m retroagi.domains.asterix.distill

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real pixel play)
python -m retroagi.framework.pipeline --domain asterix --name ast_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Start --real-source pixels --real-runs 4 --real-frames 1500
```
