# Language Conditioning (Options 1–4, Pluggable LLM Adapter & Mission Showcase)

RetroAGI adds natural-language control across **all layers of the hierarchy** via
[retroagi/framework/language.py](../retroagi/framework/language.py) and
[retroagi/framework/llm_adapter.py](../retroagi/framework/llm_adapter.py) (zero
domain imports, **zero PyTorch imports**, stdlib-only HTTP — fully compatible
with the zero-PyTorch edge runtime [edge_runtime.py](../retroagi/framework/edge_runtime.py))
so the 50–1000 Hz plain-arithmetic Layer 3 controller never blocks on an LLM.

![Zero-PyTorch Language Mission Showcase: Franka v3 PickPlace lift-over-barrier, Franka v3 MultiObject, and Unitree Go2 depth-camera 3-step mission](assets/language_mission_showcase.png)

## Four Composable Layers

1. **Option 1 — Layer-0 Language-to-Objective / Constraint Compiler (`InstructionCompiler`, `TaskDirective`, `LanguageGuidedChooser`):**
   - Compiles free-form commands (locally in `< 0.05 ms` or via a pluggable
     `llm_fn` callback) into risk tolerance (`risk_scale`), pace scaling,
     negation constraints (`forbid_kinds`, e.g. *"do not sprint"*), rank-weighted
     preferred macro hints (`prefer_kinds`), semantic object/pad grounding
     (`target_object`, `target_pad`), and explicit `(x, y)` goal coordinates.
   - Applies preferences **strictly inside Layer 2's safety gate**: even if a
     human command requests a dangerous macro, `LanguageGuidedChooser` vetoes it
     whenever predicted `death` risk exceeds the safety envelope.
2. **Option 2 — Language-Conditioned `OutcomeNetwork` (`encode_instruction`, 16-D `instruction` `TokenGroup`):**
   - Encodes instructions deterministically in pure NumPy into a 16-D vector
     (8 signed semantic intent axes + 8 normalized lexical n-gram features) fed
     into a dedicated `instruction` token group inside `OutcomeNetwork`.
   - Trained **100% inside the fast block world** (`kind="instructed"` and
     `kind="instructed_dir"` scenes in `BlockGo2World` and `BlockFrankaWorld`,
     `online_env_queries = 0`) and exported bit-exactly (`max_abs_diff = 2.67e-5`)
     to zero-PyTorch `.npz` edge bundles (`0.62–0.66 ms/pass`, `3.8×–5.7×` faster
     than PyTorch).
3. **Option 3 — Hierarchical Multi-Step Mission Planner & Physical Safety Oracle (`MissionPlanner`, `MissionExecutor`):**
   - Decomposes multi-clause missions (*"First ..., then ..., finally ..."* or
     via a pluggable `planner_llm_fn`) into ordered `MissionStep` sub-goals,
     switching semantic object & target-pad bindings automatically between steps.
   - Queries the Stage 2 `OutcomeNetwork` / `NumPyOutcomePredictor` before and
     during every step as a learned **physical risk & feasibility oracle**: if a
     step's requested tactic exceeds `safety_veto_risk`, `MissionExecutor`
     automatically vetoes and replans to a safe alternative (e.g. switching
     `route_left → route_right` carefully).
4. **Option 4 — Continuous Language-Modulated Layer 3 Motor Style (`encode_motor_style`):**
   - Extracts a continuous 3-D motor-style vector
     `style = (speed_gain, softness, clearance)` directly into Layer 3's
     compiled pure-NumPy `fast_skill.json` and `Controller` (`0.02–0.03 ms/step`),
     continuously scaling motor torque authority, joint velocity damping, and
     foot/TCP lift clearance from adverbs (*"fast"*, *"gently"*, *"high"*).
5. **Pluggable Live LLM Front-End ([llm_adapter.py](../retroagi/framework/llm_adapter.py)):**
   - Zero-dependency stdlib HTTP adapter supporting **Gemini**, **OpenAI-compatible**,
     and local **Ollama** endpoints (`--llm auto|gemini|openai|ollama|off`),
     with strict schema validation against `available_kinds` and automatic
     fallback to the deterministic local compiler when no API key is configured.

## Verified Real MuJoCo Benchmarks (Zero PyTorch: `"torch" not in sys.modules`)

| Domain & test | Natural-language command / mission | Zero-PyTorch Edge Result |
|---|---|---|
| **`Franka Panda v3` (`PickPlace`, 10 eps, `--source memory` / `--source pixels`)** | *"pick up the blue puck and lift it over the barrier onto the green pad"* | **`10/10` (`100%`)** memory (`19.0 cm` / `3.9 cm`) · **`10/10` (`100%`) vision-only** (`18.9 cm` peak, `5.1 cm`, 0 GT obj/pad reads!) |
| **`Franka Panda v3` (`MultiObject`, 5 eps, `--source memory` / `--source pixels`)** | *"First pick up the blue puck and place it on the green pad, then pick up the amber block and place it on the purple pad"* | **`5/5` BOTH (`100%`)** memory · **`5/5` BOTH (`100%`) vision-only** (`133–227` steps, visual grasp verification & auto re-grasp!) |
| **Option 4 Motor Style (`Unitree Go2 HardwareReal`, 5 eps)** | *"trot forward fast"* vs *"trot gently and softly"* (`distilled` `fast_skill.json`) | **`5/5` vs `5/5` survived** · `mean_x = +0.27 m` vs `+0.10 m` · **`mean ||u|| = 1.057 → 0.650` (`-38.5%` torque)** |
| **Option 4 Motor Style (`Franka HardwareReal`, 5 eps)** | *"push straight fast"* vs *"push gently and softly"* | `mean ||u_arm|| = 0.372 → 0.248` (`-33.3%` torque, `4/5` both `analytic`) · `0.226 → 0.149` (`-34.1%`, `distilled`) |
| `Unitree Go2` (`HardwareReal`, 5 eps) | *"sidestep left to the left lane"* vs *"sidestep right to the right lane"* | **`5/5` survived** · **`mean_y = +0.33 m` vs `-0.38 m`** *(`0.71 m` split)* |
| `Unitree Go2` (`HardwareReal`, 5 eps) | *"walk carefully, do not sprint for 180 steps"* | **`5/5` survived** · `mean_x = +0.74 m` · **`0` sprint violations** |
| `Unitree Go2` (`ObstacleCourse --source vision`) | *"First step high over the curb, then sidestep left around hazards, finally walk carefully"* | **`completed=True`**, `died=False`, `x = +0.43 m`, **`y = +0.33 m`**, `score = 172.1`, `oracle_d = 0.0006` |
| Live TCP `robot_bridge_ros2.py --edge --instruction` | `franka_panda HardwareReal` / `unitree_go2 SlipperyPush` | **`fin=True`**, `+4.36` (`1.19 ms` mean, `0` misses) / **`+265.29`** (`1.07 ms` mean) |

## Usage

```bash
# Run any natural-language mission zero-PyTorch on real MuJoCo (optionally with --llm auto|gemini|openai|ollama)
MUJOCO_GL=egl python scripts/dev/run_language_mission.py \
  --domain franka_panda --level PickPlace --llm off \
  --mission "Pick up and lift the blue puck over the barrier onto the green pad"

MUJOCO_GL=egl python scripts/dev/run_language_mission.py \
  --domain franka_panda --level MultiObject --steps 260 \
  --mission "First pick up the blue puck and place it on the green pad, then pick up the amber block and place it on the purple pad"

# Regenerate annotated PNG + animated GIF visual showcase
MUJOCO_GL=egl python scripts/dev/run_language_mission.py --record-showcase

# Launch zero-dependency live operator web console (dual-cam / depth stream, risk oracle, fault injector, E-STOP)
MUJOCO_GL=egl python scripts/dev/mission_console.py --port 8765

# Live zero-PyTorch TCP robot bridge with natural-language instruction
python scripts/dev/robot_bridge_ros2.py \
  --domain franka_panda --level HardwareReal --controller analytic \
  --edge artifacts/franka_panda/outcome_edge.npz \
  --instruction "push gently to the goal" --mode tcp --steps 100
```
