"""Zero-Dependency Live Operator Web Console for RetroAGI (zero PyTorch, stdlib HTTP).

Runs a real-time browser operator dashboard connected directly to RetroAGI's
zero-PyTorch edge runtime (``edge_runtime.py``), Options 1-4 language
conditioning (``language.py``), pluggable LLM adapter (``llm_adapter.py``),
``EdgeLifelongAdapter`` (``lifelong.py``), and ``SafetyShield``.

Features:
  - Switch live between Franka Panda v3 (PickPlace / MultiObject / HardwareReal,
    memory or dual-camera RGB ``--source pixels``) and Unitree Go2 v2
    (ObstacleCourse live 64x64 DepthCam / HardwareReal / SlipperyPush).
  - Type natural-language multi-step missions (optional Gemini / OpenAI / Ollama).
  - Live camera viewport + real-time Stage 2 risk-oracle bars (death, infeasible,
    progress per macro choice), RLS gain bars, EdgeLifelongAdapter residual &
    refinement telemetry, mid-episode fault injector, and one-click E-STOP.

Usage:
    MUJOCO_GL=egl python scripts/dev/mission_console.py --port 8765
"""

import argparse
import base64
import io
import json
import queue
import sys
import threading
import time
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from retroagi.framework import registry
from retroagi.framework.edge_runtime import edge_choosers
from retroagi.framework.language import (
    InstructionCompiler,
    LanguageGuidedChooser,
    MissionPlanner,
    _default_step_done,
    _inject_instruction,
)
from retroagi.framework.lifelong import EdgeLifelongAdapter
from retroagi.framework.llm_adapter import (
    LLMConfig,
    make_llm_compiler_fn,
    make_llm_planner_fn,
    resolve_provider,
)

CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RetroAGI Zero-PyTorch Operator Console</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e;
          --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }
  * { box-sizing:border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 20px;
           background:var(--card); border-bottom:1px solid var(--border); }
  .badge { display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600;
           background:#1f2937; border:1px solid var(--border); margin-left:8px; }
  .badge.ok { color:var(--ok); border-color:var(--ok); }
  .badge.bad { color:var(--bad); border-color:var(--bad); }
  .grid { display:grid; grid-template-columns: 1.35fr 1fr; gap:14px; padding:14px 20px; max-width:1440px; margin:0 auto; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  h3 { margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:.04em; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; align-items:center; }
  select, input, button { background:#0d1117; color:var(--text); border:1px solid var(--border);
                          border-radius:6px; padding:7px 10px; font-size:13px; }
  input[type=text] { flex:1; min-width:260px; }
  button { cursor:pointer; font-weight:600; }
  button.primary { background:#1f6feb; border-color:#388bfd; }
  button.warn { background:#9e6a03; border-color:#d29922; }
  button.estop { background:#b91c1c; border-color:#f85149; font-size:14px; padding:8px 16px; }
  .presets { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
  .pill { font-size:12px; padding:4px 9px; background:#21262d; border-radius:999px; border:1px solid var(--border); cursor:pointer; }
  .pill:hover { border-color:var(--accent); }
  #cam { width:100%; border-radius:8px; border:1px solid var(--border); background:#000; display:block; }
  .bar-row { display:grid; grid-template-columns: 112px 1fr 125px; gap:8px; align-items:center; margin:5px 0; font-size:12px; }
  .bar-bg { height:12px; background:#0d1117; border-radius:6px; overflow:hidden; border:1px solid var(--border); }
  .bar-fill { height:100%; transition:width 0.08s; }
  .kv { display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin-top:8px; }
  .stat { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .stat .k { font-size:11px; color:var(--muted); }
  .stat .v { font-size:15px; font-weight:700; margin-top:2px; }
  .log { font-family:ui-monospace, monospace; font-size:12px; color:#c9d1d9; background:#0d1117;
         border:1px solid var(--border); border-radius:6px; padding:8px; height:120px; overflow:auto; }
</style>
</head>
<body>
<header>
  <div><strong>RetroAGI Live Operator Console</strong>
    <span id="torchBadge" class="badge ok">Zero-PyTorch Edge</span>
    <span id="statusBadge" class="badge">IDLE</span>
  </div>
  <div>
    <button class="warn" onclick="injectFault()">Inject Mid-Episode Fault</button>
    <button class="estop" onclick="triggerEstop()">E-STOP</button>
  </div>
</header>

<div class="grid">
  <div class="card">
    <h3>Live Robot Sensor Viewport & Language Mission</h3>
    <div class="controls">
      <select id="presetEnv">
        <option value="franka_panda:PickPlace:pixels">Franka v3 PickPlace (Dual-Cam Vision)</option>
        <option value="franka_panda:PickPlace:vision_edge">Franka v3 PickPlace (Color-Free VisionEdge)</option>
        <option value="franka_panda:MultiObject:pixels">Franka v3 MultiObject (Dual-Cam Vision)</option>
        <option value="franka_panda:MultiObject:vision_edge">Franka v3 MultiObject (Color-Free VisionEdge)</option>
        <option value="franka_panda:PickPlace:memory">Franka v3 PickPlace (Memory)</option>
        <option value="franka_panda:HardwareReal:memory">Franka v3 HardwareReal (40ms delay)</option>
        <option value="unitree_go2:ObstacleCourse:vision">Unitree Go2 ObstacleCourse (DepthCam)</option>
        <option value="unitree_go2:HardwareReal:memory">Unitree Go2 HardwareReal</option>
        <option value="unitree_go2:SlipperyPush:memory">Unitree Go2 SlipperyPush (22N kicks)</option>
        <option value="bimanual_franka:Handover:vision_edge">Bimanual Dual-Franka 16-DOF (RGB-D VisionEdge)</option>
        <option value="bimanual_franka:Handover:memory">Bimanual Dual-Franka 16-DOF (Memory)</option>
        <option value="bimanual_franka:HardwareReal:memory">Bimanual Dual-Franka HardwareReal (20ms delay)</option>
      </select>
      <select id="llmMode">
        <option value="off">LLM: Local (<0.05ms)</option>
        <option value="auto">LLM: Auto (Gemini/OpenAI/Ollama)</option>
      </select>
      <button onclick="resetEnv()">Reset</button>
    </div>
    <div class="controls">
      <input id="missionInput" type="text" value="Pick up the blue puck and lift it over the barrier onto the green pad"/>
      <button class="primary" onclick="runMission()">Run Mission</button>
      <button onclick="stepOnce()">Step x5</button>
    </div>
    <div class="presets">
      <span class="pill" onclick="setMission('franka_panda:PickPlace:pixels','Pick up the blue puck and lift it over the barrier onto the green pad')">Franka Vision PickPlace</span>
      <span class="pill" onclick="setMission('franka_panda:MultiObject:pixels','First pick up the blue puck and place it on the green pad, then pick up the amber block and place it on the purple pad')">Franka Vision MultiObject</span>
      <span class="pill" onclick="setMission('unitree_go2:ObstacleCourse:vision','First step high over the curb for 65 steps, then sidestep left around hazards for 75 steps, finally walk carefully for 70 steps')">Go2 DepthCam 3-Step</span>
      <span class="pill" onclick="setMission('franka_panda:HardwareReal:memory','Push the blue puck gently and softly to the green pad')">Option 4 Gentle Push</span>
      <span class="pill" onclick="setMission('bimanual_franka:Handover:vision_edge','First carefully lift the puck over the barrier with Arm A to the handover pad, then gently deliver it to the green pad with Arm B')">Bimanual 16-DOF Handover (RGB-D)</span>
    </div>
    <img id="cam" alt="Live camera feed"/>
    <div class="kv">
      <div class="stat"><div class="k">Step / Finished</div><div class="v" id="stSteps">0 / false</div></div>
      <div class="stat"><div class="k">Active Macro / Step</div><div class="v" id="stMacro">-</div></div>
      <div class="stat"><div class="k">Edge Latency</div><div class="v" id="stLat">0.0 ms</div></div>
    </div>
  </div>

  <div class="card">
    <h3>Stage 2 Physical Risk Oracle (Zero-PyTorch Edge)</h3>
    <div id="oracleBars"></div>
    <h3 style="margin-top:14px">Lifelong Surprise & Hardware SafetyShield</h3>
    <div class="kv">
      <div class="stat"><div class="k">Surprise Residual</div><div class="v" id="stErr">0.0000</div></div>
      <div class="stat"><div class="k">ODE Refinements</div><div class="v" id="stRef">0</div></div>
      <div class="stat"><div class="k">SafetyShield / E-Stop</div><div class="v" id="stShield">OK</div></div>
    </div>
    <h3 style="margin-top:14px">Mission Event Log</h3>
    <div id="log" class="log"></div>
  </div>
</div>

<script>
async function post(url, body) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body||{})});
  return await r.json();
}
function setMission(env, txt) {
  document.getElementById('presetEnv').value = env;
  document.getElementById('missionInput').value = txt;
  resetEnv().then(() => runMission());
}
async function resetEnv() {
  const [domain, level, source] = document.getElementById('presetEnv').value.split(':');
  const d = await post('/api/reset', {domain, level, source});
  render(d);
}
async function runMission() {
  const mission = document.getElementById('missionInput').value;
  const llm = document.getElementById('llmMode').value;
  await post('/api/mission', {mission, llm});
}
async function stepOnce() {
  const d = await post('/api/step', {steps: 5});
  render(d);
}
async function injectFault() {
  const d = await post('/api/fault', {});
  render(d);
}
async function triggerEstop() {
  const d = await post('/api/estop', {});
  render(d);
}
function render(s) {
  if (!s) return;
  document.getElementById('torchBadge').textContent = s.torch_loaded ? 'PyTorch Loaded!' : 'Zero-PyTorch Edge (torch=False)';
  document.getElementById('torchBadge').className = 'badge ' + (s.torch_loaded ? 'bad' : 'ok');
  const sb = document.getElementById('statusBadge');
  sb.textContent = s.estop ? 'E-STOP LATCHED' : (s.running ? 'RUNNING' : (s.finished ? 'FINISHED' : 'READY'));
  sb.className = 'badge ' + (s.estop ? 'bad' : (s.finished ? 'ok' : ''));
  if (s.frame_b64) document.getElementById('cam').src = 'data:image/jpeg;base64,' + s.frame_b64;
  document.getElementById('stSteps').textContent = `${s.steps} / fin=${s.finished}`;
  document.getElementById('stMacro').textContent = `${s.active_choice || '-'} (${s.active_intent || '-'})`;
  document.getElementById('stLat').textContent = `${s.last_step_ms.toFixed(2)} ms`;
  document.getElementById('stErr').textContent = `${s.lifelong.window_err.toFixed(4)} / ${s.lifelong.baseline_err.toFixed(4)}`;
  document.getElementById('stRef').textContent = `${s.lifelong.refinements} (fault=${s.lifelong.fault_active})`;
  document.getElementById('stShield').textContent = s.estop ? 'E-STOP' : `clips=${s.shield_clips}`;
  const bars = (s.oracle || []).map(o => {
    const pct = Math.min(100, Math.max(4, Math.round((o.progress + 10) * 3.2)));
    const col = o.death > 0.35 ? '#f85149' : (o.selected ? '#3fb950' : '#58a6ff');
    return `<div class="bar-row"><div>${o.selected ? '▶ ' : ''}${o.kind}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct}%;background:${col}"></div></div>
      <div>D=${o.death.toFixed(2)} P=${o.progress.toFixed(1)}</div></div>`;
  }).join('');
  document.getElementById('oracleBars').innerHTML = bars || '<div style="color:#8b949e;font-size:12px">Run a mission to inspect Stage 2 oracle predictions.</div>';
  document.getElementById('log').textContent = (s.logs || []).slice(-12).join('\\n');
}
setInterval(async () => {
  try { const r = await fetch('/api/state'); render(await r.json()); } catch (e) {}
}, 220);
</script>
</body>
</html>
"""


def _depth_colormap(depth: np.ndarray) -> np.ndarray:
    d = np.clip((depth - 0.15) / 1.45, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * d - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _encode_jpeg_b64(rgb: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ConsoleSession:
    """Thread-safe zero-PyTorch robot & mission session backed by a dedicated
    single actor thread (ensuring EGL/OpenGL rendering context thread affinity)."""

    def __init__(
        self,
        domain: str = "franka_panda",
        level: str = "PickPlace",
        source_name: str = "pixels",
        seed: int = 0,
        auto_step: bool = False,
    ):
        self._edge_cache: Dict[str, Any] = {}
        self.world = None
        self.dom = None
        self.src = None
        self.ctrl = None
        self.guided: Optional[LanguageGuidedChooser] = None
        self.adapter: Optional[EdgeLifelongAdapter] = None
        self.domain_name = domain
        self.level = level
        self.source_name = source_name
        self.seed = seed
        self.auto_step = bool(auto_step)
        self.plan: List[Any] = []
        self.step_idx: int = 0
        self.step_elapsed: int = 0
        self.running: bool = False
        self.estop: bool = False
        self.active_choice: str = ""
        self.active_intent: str = ""
        self.last_step_ms: float = 0.0
        self.oracle: List[dict] = []
        self.lifelong_tel: dict = {
            "window_err": 0.0,
            "baseline_err": 0.05,
            "refinements": 0,
            "fault_active": False,
        }
        self.logs: List[str] = []
        self._frame_b64: str = ""
        self._cached_snap: dict = {}
        self._cmd_q: "queue.Queue[Tuple[str, tuple, dict, threading.Event, list]]" = queue.Queue()
        self._stop_evt = threading.Event()
        self._worker = threading.Thread(target=self._actor_loop, daemon=True)
        self._worker.start()
        self.reset(domain, level, source_name, seed)

    def _actor_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                cmd, args, kwargs, done_evt, box = self._cmd_q.get(timeout=0.03)
            except queue.Empty:
                if self.auto_step and self.running and not self.estop:
                    self._do_step_n(2)
                continue
            try:
                if cmd == "close":
                    self._do_close()
                    box.append(None)
                else:
                    fn = getattr(self, f"_do_{cmd}")
                    box.append(fn(*args, **kwargs))
            except Exception as exc:  # pragma: no cover
                box.append({"error": str(exc)})
            finally:
                done_evt.set()
            if cmd == "close":
                break

    def _call(self, cmd: str, *args: Any, **kwargs: Any) -> Any:
        evt = threading.Event()
        box: list = []
        self._cmd_q.put((cmd, args, kwargs, evt, box))
        evt.wait(timeout=30.0)
        return box[0] if box else self._cached_snap

    def reset(
        self,
        domain: Optional[str] = None,
        level: Optional[str] = None,
        source_name: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict:
        return self._call("reset", domain, level, source_name, seed)

    def start_mission(self, mission_text: str, llm_provider: str = "off") -> dict:
        return self._call("start_mission", mission_text, llm_provider)

    def trigger_estop(self) -> dict:
        return self._call("trigger_estop")

    def inject_fault(self) -> dict:
        return self._call("inject_fault")

    def step_n(self, n: int = 1) -> dict:
        return self._call("step_n", n)

    def snapshot(self) -> dict:
        return dict(self._cached_snap)

    def close(self) -> None:
        if not self._stop_evt.is_set():
            self._call("close")
            self._stop_evt.set()
            self._worker.join(timeout=3.0)

    def _get_domain_and_choosers(self, domain_name: str) -> Tuple[Any, Any]:
        if domain_name not in self._edge_cache:
            dom = registry.load(domain_name)
            if "controller" in dom.parts and "distilled" in dom.parts["controller"]:
                dom = dom.using(controller="distilled")
            edge_path = Path(f"artifacts/{domain_name}/outcome_edge.npz")
            mc = edge_choosers(dom, edge_path)
            self._edge_cache[domain_name] = (dom, mc)
        return self._edge_cache[domain_name]

    def _render_frame(self) -> str:
        if self.world is None:
            return ""
        try:
            if self.domain_name == "franka_panda":
                f_front, f_side = self.world.render_cameras()
                img = np.hstack([f_front, f_side])
            elif self.domain_name == "bimanual_franka":
                f_ov, f_top = self.world.render_overview(200, 150)
                img = np.hstack([f_ov, f_top])
            else:
                rgb = self.world.render(size=160)
                depth = self.world.render_front_depth(size=160)
                d_rgb = _depth_colormap(depth)
                if d_rgb.shape[:2] != rgb.shape[:2]:
                    from PIL import Image

                    d_rgb = np.asarray(
                        Image.fromarray(d_rgb).resize(
                            (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                        )
                    )
                img = np.hstack([rgb, d_rgb])
            return _encode_jpeg_b64(img)
        except Exception:
            return ""

    def _do_reset(
        self,
        domain: Optional[str] = None,
        level: Optional[str] = None,
        source_name: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict:
        if self.world is not None:
            try:
                self.world.close()
            except Exception:
                pass
        self.domain_name = domain or self.domain_name
        self.level = level or self.level
        self.source_name = source_name or self.source_name
        if seed is not None:
            self.seed = int(seed)

        self.dom, mc = self._get_domain_and_choosers(self.domain_name)
        self.world = self.dom.real_world(self.level)
        if hasattr(self.world, "camera_size"):
            self.world.camera_size = 64 if self.source_name == "vision_edge" else 96
        self.world.reset(seed=self.seed)
        self.src = self.dom.source(self.source_name, self.level)
        self.src.reset()
        self.ctrl = self.dom.controller()
        base_ch = mc(self.dom.modes[0])
        self.guided = LanguageGuidedChooser(base_ch)
        if hasattr(self.ctrl.model, "predict_next"):
            act_dim = 7 if self.domain_name == "franka_panda" else 12
            self.adapter = EdgeLifelongAdapter(
                deepcopy(self.ctrl.model),
                act_dim=act_dim,
                threshold_ratio=1.35,
                window=12,
                min_buffer=18,
                warmup_steps=14,
            )
        else:
            self.adapter = None
        self.plan = []
        self.step_idx = 0
        self.step_elapsed = 0
        self.running = False
        self.estop = False
        self.active_choice = ""
        self.active_intent = ""
        self.oracle = []
        self.lifelong_tel = {
            "window_err": 0.0,
            "baseline_err": 0.05,
            "refinements": 0,
            "fault_active": False,
        }
        self.logs.append(f"[reset] {self.domain_name}/{self.level} ({self.source_name})")
        self._frame_b64 = self._render_frame()
        return self._snapshot_locked()

    def _do_start_mission(self, mission_text: str, llm_provider: str = "off") -> dict:
        if self.estop:
            self.logs.append("[blocked] E-STOP latched; click Reset first.")
            return self._snapshot_locked()
        cfg = LLMConfig(provider=llm_provider)
        use_llm = resolve_provider(cfg) != "off"
        comp = InstructionCompiler(llm_fn=make_llm_compiler_fn(cfg) if use_llm else None)
        planner = MissionPlanner(
            compiler=comp, planner_llm_fn=make_llm_planner_fn(cfg) if use_llm else None
        )
        st0 = self.src.read(self.world)
        avail = tuple(
            dict.fromkeys(str(getattr(c.choice, "kind", c)) for c in self.dom.space.candidates(st0))
        )
        self.plan = planner.plan(mission_text, available_kinds=avail, default_step_budget=130)
        self.step_idx = 0
        self.step_elapsed = 0
        self.running = True
        self._activate_step_locked()
        self.logs.append(f"[mission] {len(self.plan)} step(s): {mission_text}")
        return self._snapshot_locked()

    def _activate_step_locked(self) -> None:
        if self.step_idx >= len(self.plan):
            self.running = False
            return
        mstep = self.plan[self.step_idx]
        d = mstep.directive
        if (d.target_object is not None or d.target_pad is not None) and hasattr(
            self.world, "select_target"
        ):
            self.world.select_target(d.target_object, d.target_pad)
        self.guided.set_directive(d)
        self.ctrl.choice = None
        self.ctrl.event = None
        if hasattr(self.ctrl, "_pick_exec") and self.ctrl._pick_exec is not None:
            self.ctrl._pick_exec.reset()
        self.active_intent = d.intent
        self.step_elapsed = 0
        self.logs.append(f"[step {self.step_idx + 1}/{len(self.plan)}] {mstep.instruction}")

    def _do_trigger_estop(self) -> dict:
        self.estop = True
        self.running = False
        if getattr(self.world, "shield", None) is not None:
            self.world.shield.trigger_estop("operator_console_estop")
        for s_attr in ("shield_a", "shield_b"):
            sh = getattr(self.world, s_attr, None)
            if sh is not None:
                sh.trigger_estop("operator_console_estop")
        self.logs.append("[E-STOP] Operator E-STOP latched; passive damping enforced.")
        return self._snapshot_locked()

    def _do_inject_fault(self) -> dict:
        if self.world is None:
            return self._snapshot_locked()
        if self.domain_name == "franka_panda":
            self.world.torque_droop = 0.58
            self.world.model.dof_damping[6:13] *= 1.7
            self.world.model.dof_frictionloss[6:13] *= 1.9
            self.logs.append("[fault] Franka -42% torque droop + 1.9x joint drag injected!")
        elif self.domain_name == "bimanual_franka":
            self.world.torque_droop = 0.65
            self.logs.append("[fault] Bimanual -35% dual-arm torque droop injected!")
        else:
            self.world.torque_droop = 0.72
            self.world.model.geom_friction[0, 0] = 0.45
            self.world.push_force = 20.0
            self.logs.append("[fault] Go2 -28% droop + 0.45 ice + 20N lateral gusts injected!")
        return self._snapshot_locked()

    def _do_step_n(self, n: int = 1) -> dict:
        for _ in range(max(1, int(n))):
            if self.estop or self.world is None or getattr(self.world, "over", False):
                self.running = False
                break
            if self.plan and self.step_idx >= len(self.plan):
                self.running = False
                break
            t0 = time.perf_counter()
            mstep = self.plan[self.step_idx] if self.plan else None
            d = mstep.directive if mstep is not None else self.guided.directive
            st = _inject_instruction(self.src.read(self.world), d.embedding, d.style)
            if hasattr(self.ctrl, "observe"):
                self.ctrl.observe(st)
            if self.ctrl.choice is None or self.ctrl.event is not None:
                c = self.guided.decide(st, self.ctrl.event)
                self.active_choice = str(getattr(c, "kind", c))
                self.ctrl.start(c, st)
                if self.guided.last is not None:
                    opts, p, best_i = self.guided.last
                    self.oracle = [
                        {
                            "kind": str(getattr(o.choice, "kind", o)),
                            "death": round(float(row[0]), 3),
                            "infeasible": round(float(row[1]), 3),
                            "progress": round(float(row[4]), 2),
                            "selected": (i == best_i),
                        }
                        for i, (o, row) in enumerate(zip(opts, p))
                    ]
            u = self.ctrl.press(st)
            self.src.acted(u)
            step_res = self.world.step(u)
            self.step_elapsed += 1
            if self.adapter is not None:
                u_id = u[:7] if self.domain_name == "franka_panda" else u
                self.lifelong_tel = self.adapter.step(self.world.obs, u_id, ctrl=self.ctrl)
                if self.lifelong_tel.get("refined_now"):
                    self.logs.append(f"[lifelong] ODE refined #{self.lifelong_tel['refinements']}!")
            self.last_step_ms = (time.perf_counter() - t0) * 1000.0
            if step_res.died:
                self.running = False
                self.logs.append("[event] Episode terminated (died=True).")
                break
            if mstep is not None:
                st_post = _inject_instruction(self.src.read(self.world), d.embedding, d.style)
                if (
                    _default_step_done(self.world, st_post, mstep, self.step_elapsed)
                    or self.step_elapsed >= mstep.max_steps
                ):
                    self.step_idx += 1
                    self._activate_step_locked()
            if step_res.over:
                self.running = False
                self.logs.append(
                    f"[event] Episode over (finished={getattr(self.world, 'finished', False)})."
                )
                break
        self._frame_b64 = self._render_frame()
        return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        shield = getattr(self.world, "shield", None)
        if shield is not None:
            clips = int(shield.stats.torque_clips + shield.stats.slew_clips)
        else:
            clips = 0
            for s_attr in ("shield_a", "shield_b"):
                sh = getattr(self.world, s_attr, None)
                if sh is not None:
                    clips += int(sh.stats.torque_clips + sh.stats.slew_clips)
        snap = {
            "domain": self.domain_name,
            "level": self.level,
            "source": self.source_name,
            "steps": int(getattr(self.world, "steps", 0)),
            "finished": bool(getattr(self.world, "finished", False)),
            "died": bool(getattr(self.world, "died", False)),
            "running": self.running,
            "estop": self.estop,
            "active_choice": self.active_choice,
            "active_intent": self.active_intent,
            "last_step_ms": round(self.last_step_ms, 3),
            "oracle": self.oracle,
            "lifelong": self.lifelong_tel,
            "shield_clips": clips,
            "logs": self.logs[-25:],
            "frame_b64": self._frame_b64,
            "torch_loaded": "torch" in sys.modules,
        }
        self._cached_snap = snap
        return snap

    def _do_close(self) -> None:
        self.running = False
        if self.world is not None:
            try:
                self.world.close()
            except Exception:
                pass
            self.world = None


def make_console_server(
    session: ConsoleSession, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a stdlib ``ThreadingHTTPServer`` bound to ``session``."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: dict, code: int = 200) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = CONSOLE_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                self._send_json(session.snapshot())
            else:
                self._send_json({"error": "not_found"}, code=404)

        def do_POST(self) -> None:
            payload = self._read_json()
            if self.path == "/api/reset":
                self._send_json(
                    session.reset(
                        payload.get("domain"),
                        payload.get("level"),
                        payload.get("source"),
                        payload.get("seed"),
                    )
                )
            elif self.path == "/api/mission":
                self._send_json(
                    session.start_mission(
                        str(payload.get("mission", "")),
                        str(payload.get("llm", "off")),
                    )
                )
            elif self.path == "/api/step":
                self._send_json(session.step_n(int(payload.get("steps", 1))))
            elif self.path == "/api/estop":
                self._send_json(session.trigger_estop())
            elif self.path == "/api/fault":
                self._send_json(session.inject_fault())
            else:
                self._send_json({"error": "not_found"}, code=404)

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RetroAGI Zero-PyTorch Operator Web Console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--domain", default="franka_panda")
    parser.add_argument("--level", default="PickPlace")
    parser.add_argument("--source", default="pixels")
    args = parser.parse_args(argv)

    session = ConsoleSession(
        domain=args.domain, level=args.level, source_name=args.source, auto_step=True
    )
    srv = make_console_server(session, host=args.host, port=args.port)
    print(
        f"RetroAGI Zero-PyTorch Operator Console listening on http://{args.host}:{srv.server_address[1]} "
        f"(torch_loaded={'torch' in sys.modules})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
