"""
Multi-Provider BYOK LLM Client for PitchIQ.

Supports local Ollama and cloud BYOK providers (OpenAI / OpenAI-compatible,
Google Gemini, and Anthropic Claude) using standard-library HTTP calls with
strict timeouts and safe fallback to PitchIQ's grounded deterministic engine.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": os.environ.get("OLLAMA_MODEL", "llama3.2"),
}


def resolve_llm_config(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Resolves explicit BYOK headers/params with environment fallbacks (never stores secrets on disk)."""
    prov = (provider or "").strip().lower()
    key = (api_key or "").strip()
    mdl = (model or "").strip()
    url = (base_url or "").strip().rstrip("/") or None

    if not prov or prov == "auto":
        if key:
            if key.startswith("sk-ant-"):
                prov = "anthropic"
            elif key.startswith("AIza"):
                prov = "gemini"
            else:
                prov = "openai"
        elif os.getenv("OPENAI_API_KEY", "").strip():
            prov = "openai"
            key = os.getenv("OPENAI_API_KEY", "").strip()
        elif os.getenv("GEMINI_API_KEY", "").strip():
            prov = "gemini"
            key = os.getenv("GEMINI_API_KEY", "").strip()
        elif os.getenv("ANTHROPIC_API_KEY", "").strip():
            prov = "anthropic"
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        else:
            prov = "ollama"
    elif not key:
        env_map = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        if prov in env_map:
            key = os.getenv(env_map[prov], "").strip()

    if not mdl:
        mdl = DEFAULT_MODELS.get(prov, "llama3.2")

    if not url and prov == "openai":
        url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    elif not url and prov == "ollama":
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")

    return {
        "provider": prov,
        "model": mdl,
        "api_key": key or None,
        "base_url": url,
    }


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "PitchIQ-AI/2.0", **headers}
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_ollama_health(base_url: Optional[str] = None, preferred_model: Optional[str] = None) -> Dict[str, Any]:
    url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    try:
        req = urllib.request.Request(f"{url}/api/tags", headers={"User-Agent": "PitchIQ-Copilot"})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name") for m in data.get("models", []) if m.get("name")]
                active = preferred_model or os.getenv("OLLAMA_MODEL", "llama3.2")
                if models and not any(active in m for m in models):
                    active = models[0]
                return {"available": True, "models": models, "active_model": active}
    except Exception:
        pass
    return {"available": False, "models": [], "active_model": preferred_model or os.getenv("OLLAMA_MODEL", "llama3.2")}


def generate_text(
    prompt: str,
    system: Optional[str] = None,
    config: Optional[Dict[str, Optional[str]]] = None,
    timeout: float = 8.0,
    max_tokens: int = 320,
    temperature: float = 0.2,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Generates completion from configured BYOK cloud LLM or local Ollama; returns (None, meta) offline."""
    cfg = config or resolve_llm_config()
    prov = (cfg.get("provider") or "ollama").lower()
    model = cfg.get("model") or DEFAULT_MODELS.get(prov, "llama3.2")
    api_key = cfg.get("api_key")
    base_url = cfg.get("base_url")

    meta: Dict[str, Any] = {"provider": prov, "model": model, "used_llm": False, "error": None}

    try:
        if prov == "openai":
            if not api_key:
                meta["error"] = "Missing OpenAI API key"
                return None, meta
            url = f"{(base_url or 'https://api.openai.com/v1').rstrip('/')}/chat/completions"
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": prompt})
            res = _http_post_json(
                url,
                {"model": model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=timeout,
            )
            txt = (res.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
            if txt:
                meta["used_llm"] = True
                return txt, meta

        elif prov == "gemini":
            if not api_key:
                meta["error"] = "Missing Gemini API key"
                return None, meta
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body: Dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            }
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            res = _http_post_json(url, body, headers={"x-goog-api-key": api_key}, timeout=timeout)
            parts = (((res.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            txt = "".join(str(p.get("text") or "") for p in parts).strip()
            if txt:
                meta["used_llm"] = True
                return txt, meta

        elif prov == "anthropic":
            if not api_key:
                meta["error"] = "Missing Anthropic API key"
                return None, meta
            url = "https://api.anthropic.com/v1/messages"
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                body["system"] = system
            res = _http_post_json(
                url,
                body,
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                timeout=timeout,
            )
            blocks = res.get("content") or []
            txt = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text").strip()
            if txt:
                meta["used_llm"] = True
                return txt, meta

        else:
            # Local Ollama
            ollama_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
            payload: Dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
            if system:
                payload["system"] = system
            res = _http_post_json(f"{ollama_url}/api/generate", payload, headers={}, timeout=min(timeout, 4.0))
            txt = str(res.get("response") or "").strip()
            if txt:
                meta["used_llm"] = True
                return txt, meta

    except Exception as exc:
        meta["error"] = str(exc)

    return None, meta


def get_provider_status(config: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    """Returns non-secret AI capability summary for UI & diagnostics."""
    cfg = config or resolve_llm_config()
    ollama = check_ollama_health(preferred_model=cfg.get("model") if cfg.get("provider") == "ollama" else None)
    prov = cfg.get("provider") or "ollama"
    has_cloud_key = bool(cfg.get("api_key")) and prov in ("openai", "gemini", "anthropic")
    is_llm_ready = has_cloud_key or bool(ollama.get("available"))
    env_providers = [
        p for p, env_var in (("openai", "OPENAI_API_KEY"), ("gemini", "GEMINI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"))
        if os.getenv(env_var, "").strip()
    ]
    if ollama.get("available"):
        env_providers.append("ollama")

    return {
        "active_provider": prov if is_llm_ready else "grounded_rule_engine",
        "configured_provider": prov,
        "active_model": (cfg.get("model") if has_cloud_key else ollama.get("active_model")) if is_llm_ready else "PitchIQ Grounded Engine",
        "is_llm_available": is_llm_ready,
        "is_ollama_available": bool(ollama.get("available")),
        "available_models": ollama.get("models", []),
        "configured_env_providers": env_providers,
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    }
