"""Provider adapters: the device does its real job through a real protocol.

A declared LLM device performs actual inference the way a physical device would:
it makes a real HTTP call to the inference endpoint its schema declares
(OpenAI-compatible or Google Gemini REST), receives real response JSON, and
parses the real tokens.  No weights on this machine, no download, no training
-- the model lives at the endpoint the device is bound to.

Endpoints and secrets come from environment variables:

    openai-compatible  OPENAI_API_KEY / OPENAI_BASE_URL (default api.openai.com/v1)
    gemini             GEMINI_API_KEY  (Google AI Studio / Vertex)
    anthropic-compatible  ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL
    xai-compatible     XAI_API_KEY / XAI_BASE_URL

If no key is configured, the device *has no power* -- it refuses to fake output
and tells you how to bind it.  A device never fabricates tokens.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


class ProviderBindingError(RuntimeError):
    """The declared provider could not be reached/authorized."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    model: str
    raw: object = None


def estimate_words(text: str) -> int:
    return max(1, len(text.split()))


class LLMBackend:
    provider = "abstract"

    def complete(self, prompt: str, max_tokens: int, temperature: float,
                 model: str) -> Completion:
        raise NotImplementedError


def _http_json(url: str, body: dict, headers: dict, timeout: float = 30.0):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise ProviderBindingError(
            f"{url} -> HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise ProviderBindingError(
            f"{url} -> unreachable: {e.reason}") from None


class OpenAICompatibleBackend(LLMBackend):
    """Speaks the OpenAI /chat/completions contract to any compatible endpooint."""

    def __init__(self, base_url: str, api_key: str, provider: str = "openai-compatible"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.provider = provider

    def complete(self, prompt, max_tokens, temperature, model) -> Completion:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        resp = _http_json(url, body, headers)
        try:
            text = resp["choices"][0]["message"]["content"]
            finish = resp["choices"][0].get("finish_reason", "stop")
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderBindingError(
                f"unexpected chat.completions shape from {url}") from e
        usage = resp.get("usage", {}) or {}
        p_in = usage.get("prompt_tokens") or estimate_words(prompt)
        p_out = usage.get("completion_tokens") or estimate_words(text or "")
        return Completion(
            text=text or "", prompt_tokens=int(p_in),
            completion_tokens=int(p_out),
            provider=self.provider, model=model,
            raw={"finish_reason": finish, "usage": usage})


class GeminiBackend(LLMBackend):
    """Speaks Google's generateContent REST contract."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.provider = "gemini"

    def complete(self, prompt, max_tokens, temperature, model) -> Completion:
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{model}:generateContent?key={self.api_key}")
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens,
                                 "temperature": temperature},
        }
        resp = _http_json(url, body, {"Content-Type": "application/json"})
        try:
            parts = resp["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as e:
            raise ProviderBindingError(
                f"unexpected generateContent shape from {url}") from e
        text = "".join(p.get("text", "") for p in parts)
        meta = resp.get("usageMetadata", {}) or {}
        p_in = meta.get("promptTokenCount") or estimate_words(prompt)
        p_out = meta.get("candidatesTokenCount") or estimate_words(text or "")
        return Completion(text=text or "", prompt_tokens=int(p_in),
                          completion_tokens=int(p_out),
                          provider=self.provider, model=model,
                          raw={"usage": meta})


# ---------------------------------------------------------------------------
# Provider registry + resolution (device schema -> real backend)
# ---------------------------------------------------------------------------
_ENV = {
    "openai-compatible": ("OPENAI_API_KEY", "OPENAI_BASE_URL",
                          "https://api.openai.com/v1"),
    "anthropic-compatible": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL",
                             "https://api.anthropic.com/v1"),
    "xai-compatible": ("XAI_API_KEY", "XAI_BASE_URL",
                       "https://api.x.ai/v1"),
}


def _env(name):
    return os.environ.get(name, "").strip()


# Optional wire override: when set, every LLM device binds to the local
# OpenAI-compatible endpoint (offline demo/test harness only).  Real binding
# is always preferred to declaring 'no power'.
_OVERRIDE_BASE = None
_OVERRIDE_KEY = None


def use_wire_override(base_url: str, api_key: str):
    global _OVERRIDE_BASE, _OVERRIDE_KEY
    _OVERRIDE_BASE = base_url
    _OVERRIDE_KEY = api_key


def clear_override():
    global _OVERRIDE_BASE, _OVERRIDE_KEY
    _OVERRIDE_BASE = None
    _OVERRIDE_KEY = None


def resolve_backend(device):
    """Bind a declared device to the real backend it declares."""
    if _OVERRIDE_BASE:
        return OpenAICompatibleBackend(_OVERRIDE_BASE,
                                       _OVERRIDE_KEY or "wire-sim-key",
                                       provider="openai-compatible (wire-sim)")
    provider = device.provider
    if provider == "gemini":
        key = _env("GEMINI_API_KEY")
        if not key:
            raise ProviderBindingError(
                "gemini device has no power: set GEMINI_API_KEY")
        return GeminiBackend(key)
    if provider == "internal":
        raise ProviderBindingError(
            f"{device.name} declares provider 'internal' but no internal "
            f"inference engine is mounted; bind it to a real endpoint.")
    spec = _ENV.get(provider)
    if spec is None:
        raise ProviderBindingError(
            f"{device.name} declares unknown provider {provider!r}")
    key_env, base_env, default_base = spec
    key = _env(key_env)
    base = _env(base_env) or default_base
    if not key and provider != "openai-compatible":
        raise ProviderBindingError(
            f"{device.name} has no power: set {key_env}")
    if not key and provider == "openai-compatible":
        raise ProviderBindingError(
            f"{device.name} has no power: set OPENAI_API_KEY (and optionally "
            f"OPENAI_BASE_URL to point at a private proxy)")
    return OpenAICompatibleBackend(base, key)


def wire_complete(device, prompt, max_tokens, temperature, base_url, api_key):
    """Helper used by the local wire-sim so an offline demo still exercises the
    full real HTTP adapter path."""
    b = OpenAICompatibleBackend(base_url, api_key)
    return b.complete(prompt, max_tokens, temperature, device.model_id)