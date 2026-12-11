# Language Conditioning (Options 1, 2 & 3)

RetroAGI adds natural-language control **above and alongside Layer 2** via
[retroagi/framework/language.py](../retroagi/framework/language.py) (zero domain
imports, **zero PyTorch imports** — fully compatible with the zero-PyTorch edge
runtime [edge_runtime.py](../retroagi/framework/edge_runtime.py)) so the
50–1000 Hz plain-arithmetic Layer 3 controller never blocks on an LLM.

## Three Composable Layers

1. **Option 1 — Layer-0 Language-to-Objective / Constraint Compiler (`InstructionCompiler`, `TaskDirective`, `LanguageGuidedChooser`):**
   - Compiles free-form commands (locally in `< 0.05 ms` or via a pluggable
     `llm_fn` callback) into risk tolerance (`risk_scale`), pace scaling,
     negation constraints (`forbid_kinds`, e.g. *"do not sprint"*), preferred
     macro hints (`prefer_kinds`), and explicit `(x, y)` goal coordinates.
   - Applies preferences **strictly inside Layer 2's safety gate**: even if a
     human command requests a dangerous macro, `LanguageGuidedChooser` vetoes it
     whenever predicted `death` risk exceeds the safety envelope.
2. **Option 2 — Language-Conditioned `OutcomeNetwork` (`encode_instruction`, 16-D `instruction` `TokenGroup`):**
   - Encodes instructions deterministically in pure NumPy into a 16-D vector
     (8 signed semantic intent axes + 8 normalized lexical n-gram features) fed
     into a dedicated `instruction` token group inside `OutcomeNetwork`.
   - Trained **100% inside the fast block world** (`kind="instructed"` scenes in
     `BlockGo2World` and `BlockFrankaWorld`, `online_env_queries = 0`) and
     exported bit-exactly (`max_abs_diff = 3.08e-5`) to zero-PyTorch `.npz` edge
     bundles (`0.66 ms/pass`, `5.73×` faster than PyTorch).
3. **Option 3 — Hierarchical Multi-Step Mission Planner & Physical Safety Oracle (`MissionPlanner`, `MissionExecutor`):**
   - Decomposes multi-clause missions (*"First ..., then ..., finally ..."* or
     via a pluggable `planner_llm_fn`) into ordered `MissionStep` sub-goals.
   - Queries the Stage 2 `OutcomeNetwork` / `NumPyOutcomePredictor` before and
     during every step as a learned **physical risk & feasibility oracle**: if a
     step's requested tactic exceeds `safety_veto_risk`, `MissionExecutor`
     automatically vetoes and replans to a safe alternative (e.g. switching
     `route_left → route_right` carefully).

## Verified Real MuJoCo Benchmarks (Zero PyTorch: `"torch" not in sys.modules`)

| Domain & test | Natural-language command / mission | Zero-PyTorch Edge Result |
|---|---|---|
| `Unitree Go2` (`HardwareReal`, 5 eps) | *"sidestep left to the left lane for 180 steps"* | **`5/5` survived** · `mean_x = +0.56 m` · **`mean_y = +0.33 m`** *(steered left)* |
| `Unitree Go2` (`HardwareReal`, 5 eps) | *"sidestep right to the right lane for 180 steps"* | **`5/5` survived** · `mean_x = +0.38 m` · **`mean_y = -0.38 m`** *(steered right; `0.71 m` split)* |
| `Unitree Go2` (`HardwareReal`, 5 eps) | *"walk carefully, do not sprint for 180 steps"* | **`5/5` survived** · `mean_x = +0.74 m` · **`0` sprint violations** |
| `Unitree Go2` (`ObstacleCourse --source vision`) | *"First step high over the curb for 70 steps, then sidestep left around hazards for 80 steps, finally walk carefully for 80 steps"* | **`completed=True`**, `died=False`, `x = +0.53 m`, `y = +0.36 m`, `score = 175.6`, `oracle_d = 0.001` |
| `Franka Panda` (`HardwareReal`, 8-DOF) | *"First deliver the puck gently to (0.62, 0.04) for 70 steps, then hold the puck firmly for 20 steps"* | **`completed=True`**, **`fin=True`**, `died=False`, `min_d = 6.5 cm` (`74` steps) |
| Live TCP `robot_bridge_ros2.py --edge --instruction` | `franka_panda HardwareReal` (*"push gently to the goal"*) | **`fin=True`**, **`+4.36`**, **`1.19 ms` mean / `8.38 ms` max**, **`0` deadline misses** |
| Live TCP `robot_bridge_ros2.py --edge --instruction` | `unitree_go2 SlipperyPush` (*"walk carefully, do not sprint"*) | **`fin=True`**, **`+265.29`**, **`1.07 ms` mean** (`250/250f`) |

## Usage

```bash
# Live zero-PyTorch TCP robot bridge with natural-language instruction
python scripts/dev/robot_bridge_ros2.py \
  --domain franka_panda --level HardwareReal --controller analytic \
  --edge artifacts/franka_panda/outcome_edge.npz \
  --instruction "push gently to the goal" --mode tcp --steps 100

python scripts/dev/robot_bridge_ros2.py \
  --domain unitree_go2 --level SlipperyPush --controller distilled \
  --edge artifacts/unitree_go2/outcome_edge.npz \
  --instruction "walk carefully, do not sprint" --mode tcp --steps 250
```
