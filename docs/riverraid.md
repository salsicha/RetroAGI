# Riverraid: zero-code-physics scrolling corridor & shooter from raw RGB pixels

Riverraid (Atari 2600 `ALE/Riverraid-v5`) is the fifteenth domain the framework
plays, extending zero-RAM, zero-vision-CNN visual world distillation to
**vertically scrolling terrain, fuel management, and player-fired
projectile→enemy destruction** via `discover_scrolling_world()` and the
framework's generic `CompiledScrollingWorld`
([world_distill.py](../retroagi/framework/world_distill.py)) — with **zero
hand-coded game physics** in `retroagi/domains/riverraid/`.

## Stage 1: `discover_scrolling_world()` + generic `CompiledScrollingWorld`

From 360 bounded exploratory raw-RGB frames + actions + scalar rewards
(`1.40s`, zero RAM):

1. **Scrolling corridor & HUD discovery:** detects the playfield vertical span
   (`play_y = [10, 163]`, automatically excluding the bottom fuel/score HUD),
   separates outer-edge **green riverbank walls** (`[108, 156, 60]`) from
   center-channel **blue river water** (`[36, 60, 180]`), and measures exact
   vertical scrolling speed (`scroll_vy = 5.0`) via consecutive-frame
   cross-correlation.
2. **Agent & fuel/enemy separation:** correlates horizontal motion in the lower
   playfield with `RIGHT`/`LEFT` actions to lock onto the **yellow fighter jet**
   (`agent_rgb = [228, 228, 84]`, `agent_y_band = [141, 161]`), isolates warm
   reddish **fuel depots** (`[214, 92, 92]`) from other corridor enemy sprites,
   and identifies `reward_value = 60.0`.
3. **Generic compiled block world & fast skill:** compiles directly into
   `framework/world_distill.CompiledScrollingWorld` (**`85,018 fps = 5,668×`
   real-time** at 15 Hz, zero domain physics) and distills a 16-D pure-NumPy
   fast skill (`artifacts/riverraid/fast_skill.json`, `1.56s`, **`99.13%`**
   accuracy, **`0.0090 ms/step`**).

## Stage 2: unified pipeline & zero-shot real `ALE/Riverraid-v5` results

Running `retroagi/framework/pipeline.py` inside generic
`CompiledScrollingWorld` samples `16,446` choices in `2s`
(**`28.15M choices/hr`**) and trains an `OutcomeNetwork` (`rr_1`, `67.5s`
total, `infeasible_right = 1.000`, `33/50` dodge scenes passed).

Deployed **zero-shot** on real Atari `ALE/Riverraid-v5` from **raw RGB pixels
alone** (`--source pixels` via `extract_scrolling_entities`, zero RAM, zero
CNN) across 6 diverse non-aliased starts (`wait = 5r`, 1,500-frame budget):

| Controller (`--source pixels`, zero RAM, zero CNN) | Mean score | Max score | Mean frames | Runs `≥ 600` | Per-run scores |
|---|---|---|---|---|---|
| Analytic (`--use controller=analytic`) | `586.7` | `660.0` | `214.5` | `3/6` | `580, 660, 660, 560, 460, 600` |
| Compiled fast skill (`--use controller=distilled`, `0.0090 ms/step`) | **`1,081.7`** | **`1,890.0`** | **`370.5`** | **`6/6`** | `1020, 1020, 860, 680, 1890, 1020` |

## Commands

```bash
# Stage 1: discover scrolling riverbanks, jet, fuel depots & fast skill from raw RGB pixels
python -m retroagi.domains.riverraid.distill

# End-to-end unified pipeline (Stage 1 + Stage 2 sampling, training, exam, and zero-shot real pixel play)
python -m retroagi.framework.pipeline --domain riverraid --name rr_1 --rounds 1 --levels 200 --scenes 200 --steps 3500 --real-level Start --real-source pixels --real-runs 4 --real-frames 1500
```
