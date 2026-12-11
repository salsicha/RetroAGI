"""Zero-dependency pluggable LLM adapter for RetroAGI Language Conditioning
(pure Python stdlib — zero domain imports, zero PyTorch imports, zero SDK deps).

Supports:
  - Google Gemini API (``GEMINI_API_KEY``)
  - OpenAI-compatible APIs / vLLM (``OPENAI_API_KEY``, optional ``OPENAI_BASE_URL``)
  - Local Ollama server (``OLLAMA_HOST`` or ``http://127.0.0.1:11434``)

When no provider is configured or a request fails/times out, callers
(``InstructionCompiler`` and ``MissionPlanner`` in ``framework/language.py``)
automatically fall back to RetroAGI's deterministic zero-latency local compiler
and planner so the real-time robot stack never stalls.
"""

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "auto"  # "auto", "gemini", "openai", "ollama", "off"
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout_s: float = 8.0


def resolve_provider(config: LLMConfig) -> str:
    """Resolve ``provider='auto'`` from environment variables without making
    any network calls."""
    p = (config.provider or "auto").lower().strip()
    if p != "auto":
        return p
    if config.api_key or os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OLLAMA_HOST"):
        return "ollama"
    return "off"


def _strip_json(raw: str):
    txt = (raw or "").strip()
    m = _JSON_BLOCK_RE.search(txt)
    if m is not None:
        txt = m.group(1).strip()
    return json.loads(txt)


def _http_post_json(url: str, payload: dict, headers: dict, timeout_s: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_llm_text(
    prompt: str,
    config: LLMConfig,
    transport: Optional[Callable[[str, dict, dict, float], dict]] = None,
) -> Optional[str]:
    prov = resolve_provider(config)
    if prov == "off":
        return None
    post = transport or _http_post_json

    if prov == "gemini":
        key = config.api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            return None
        model = config.model or "gemini-2.0-flash"
        base = (config.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base}/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        data = post(url, payload, {"Content-Type": "application/json"}, config.timeout_s)
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if prov == "openai":
        key = config.api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            return None
        model = config.model or "gpt-4o-mini"
        base = (
            config.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        url = f"{base}/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        data = post(url, payload, headers, config.timeout_s)
        return data["choices"][0]["message"]["content"]

    if prov == "ollama":
        model = config.model or "llama3.2"
        base = (
            config.base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        ).rstrip("/")
        url = f"{base}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [{"role": "user", "content": prompt}],
        }
        data = post(url, payload, {"Content-Type": "application/json"}, config.timeout_s)
        return data["message"]["content"]

    raise ValueError(f"Unsupported LLM provider: {prov}")


def make_llm_compiler_fn(
    config: Optional[LLMConfig] = None,
    transport: Optional[Callable[[str, dict, dict, float], dict]] = None,
) -> Callable[[str, Sequence[str]], dict]:
    """Create a pluggable ``llm_fn`` callback for ``InstructionCompiler``."""
    cfg = config or LLMConfig()

    def _compile_via_llm(text: str, available_kinds: Sequence[str]) -> dict:
        prompt = (
            "Compile the robot instruction into strict JSON with keys: "
            "intent (str), prefer_kinds (list[str]), forbid_kinds (list[str]), "
            "risk_scale (float 0.2..2.0), pace_scale (float 0.5..2.0), "
            "style ([speed_gain 0.6..1.4, softness 0..1, clearance 0..1]), "
            "goal_xy ([x,y] or null), target_object ('puck'|'block'|null), "
            "target_pad ('green'|'purple'|null), stop_condition "
            "('reached'|'cleared_obstacle'|'held'|'steps'), max_steps (int).\n"
            f"Available macro kinds: {list(available_kinds)}\n"
            f"Instruction: {text}\n"
            "Return JSON only."
        )
        raw = _call_llm_text(prompt, cfg, transport=transport)
        if not raw:
            raise RuntimeError("No LLM provider configured")
        parsed = _strip_json(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from LLM compiler")
        return parsed

    return _compile_via_llm


def make_llm_planner_fn(
    config: Optional[LLMConfig] = None,
    transport: Optional[Callable[[str, Sequence[str]], dict]] = None,
) -> Callable[[str, Sequence[str]], List[str]]:
    """Create a pluggable ``planner_llm_fn`` callback for ``MissionPlanner``."""
    cfg = config or LLMConfig()

    def _plan_via_llm(mission_text: str, available_kinds: Sequence[str]) -> List[str]:
        prompt = (
            "Decompose this robot mission into an ordered JSON object "
            '{"steps": ["step 1 ...", "step 2 ..."]} of concise executable sub-instructions.\n'
            f"Available macro kinds: {list(available_kinds)}\n"
            f"Mission: {mission_text}\n"
            "Return JSON only."
        )
        raw = _call_llm_text(prompt, cfg, transport=transport)
        if not raw:
            raise RuntimeError("No LLM provider configured")
        parsed = _strip_json(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
            return [str(s) for s in parsed["steps"]]
        if isinstance(parsed, list):
            return [str(s) for s in parsed]
        raise ValueError("Expected JSON list or {'steps': [...]} from LLM planner")

    return _plan_via_llm
