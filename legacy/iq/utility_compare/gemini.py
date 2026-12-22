"""Small Gemini REST provider with credential-free provenance and bounded retries.

Uses GOOGLE_API_KEY from the environment. This module does not choose a billing
tier, enable billing, or guarantee that an account/model has a free quota.
No live request is made at import time. Cached prompts are identified by hashes;
API keys are never included in hashes, cache files, error messages or statistics.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request


DEFAULT_MODEL = "gemini-3.8-flash"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models/"
TIMEOUT_SECONDS = 45
MAX_RETRIES = 2
MAX_RETRY_DELAY_SECONDS = 8.0
_CACHE: dict[str, dict[str, Any]] = {}
_STATS: Counter = Counter()
_LAST_REQUEST_STARTED: float | None = None
_LAST_MODEL_VERSION: str | None = None


def _pace_requests() -> None:
    """Process-local pacing; actual account/project quotas can be lower.

    Applies only to real HTTP attempts, including retries. Cache hits never
    sleep. Separate processes or API consumers still share the project quota.
    """
    global _LAST_REQUEST_STARTED
    try:
        interval = float(os.environ.get("UTILITY_GEMINI_MIN_INTERVAL_SECONDS", "6"))
    except ValueError:
        raise ValueError("UTILITY_GEMINI_MIN_INTERVAL_SECONDS must be numeric") from None
    if not math.isfinite(interval) or interval < 0 or interval > 60:
        raise ValueError("UTILITY_GEMINI_MIN_INTERVAL_SECONDS must lie in [0, 60]")
    now = time.monotonic()
    if _LAST_REQUEST_STARTED is not None:
        delay = interval - (now - _LAST_REQUEST_STARTED)
        if delay > 0:
            time.sleep(delay)
    _LAST_REQUEST_STARTED = time.monotonic()


class GeminiError(RuntimeError):
    """Sanitized provider failure; no credential or raw response body."""


def _api_key() -> str:
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key or key == "GOOGLE_API_KEY":
        raise GeminiError("Set the GOOGLE_API_KEY environment variable from your Colab Secret before selecting Gemini.")
    return key


def require_key() -> bool:
    """Validate configuration without returning or logging a credential."""
    _api_key()
    return True


def _model_id(model_name: str) -> str:
    value = str(model_name).removeprefix("models/")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,127}", value):
        raise ValueError("Gemini model_name must be a plain model ID")
    return value


def stats() -> dict[str, Any]:
    """Return process-local call counts only; credentials are never exposed."""
    result = {name: int(_STATS[name]) for name in (
        "requests", "cache_hits", "retries_429", "errors", "prompt_tokens",
        "output_tokens", "thought_tokens", "total_tokens")}
    result["last_model_version"] = _LAST_MODEL_VERSION
    return result


def _cache_dir() -> Path | None:
    value = os.environ.get("UTILITY_GEMINI_CACHE_DIR")
    if not value:
        return None
    path = Path(value).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_cached(identity: str, cache_dir: Path | None) -> dict[str, Any] | None:
    if identity in _CACHE:
        return _CACHE[identity]
    if cache_dir is not None:
        path = cache_dir / (identity + ".json")
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if isinstance(value, dict) and isinstance(value.get("text"), str):
                _CACHE[identity] = value
                return value
    return None


def _save_cached(identity: str, value: dict[str, Any], cache_dir: Path | None) -> None:
    _CACHE[identity] = value
    if cache_dir is not None:
        path = cache_dir / (identity + ".json")
        # Only generated text and nonsensitive model metadata are persisted.
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)


def _schema_check(value: Any, schema: dict[str, Any], location: str = "response") -> None:
    """Validate the small JSON-schema subset used by this experiment.

    The service performs constrained generation, but caller-side validation is
    still necessary. This does not claim to implement every JSON Schema keyword.
    """
    kind = schema.get("type")
    expected = {"object": dict, "array": list, "string": str, "boolean": bool,
                "integer": int, "number": (int, float), "null": type(None)}
    if kind in expected:
        ok = isinstance(value, expected[kind])
        if kind in {"integer", "number"} and isinstance(value, bool):
            ok = False
        if not ok:
            raise GeminiError(f"Gemini JSON does not satisfy the required {location} type.")
    if "enum" in schema and value not in schema["enum"]:
        raise GeminiError(f"Gemini JSON does not satisfy the required {location} enum.")
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", [])):
            raise GeminiError(f"Gemini JSON is missing a required {location} field.")
        if schema.get("additionalProperties") is False:
            if any(key not in schema.get("properties", {}) for key in value):
                raise GeminiError(f"Gemini JSON contains an unexpected {location} field.")
        for key, child_schema in schema.get("properties", {}).items():
            if key in value:
                _schema_check(value[key], child_schema, location + "." + key)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", float("inf")):
            raise GeminiError(f"Gemini JSON has an invalid {location} length.")
        for item in value:
            _schema_check(item, schema.get("items", {}), location + "[]")
    if kind in {"integer", "number"}:
        if not math.isfinite(value):
            raise GeminiError(f"Gemini JSON has a nonfinite {location} number.")
        if "minimum" in schema and value < schema["minimum"]:
            raise GeminiError(f"Gemini JSON has an out-of-range {location} number.")
        if "maximum" in schema and value > schema["maximum"]:
            raise GeminiError(f"Gemini JSON has an out-of-range {location} number.")


def _request(prompt: str, model_name: str, seed: int,
             schema: dict[str, Any] | None) -> str:
    global _LAST_MODEL_VERSION
    key = _api_key()
    model = _model_id(model_name)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Gemini prompt must be nonempty text")
    generation: dict[str, Any] = {"temperature": 0, "seed": int(seed), "maxOutputTokens": 2048}
    if schema is not None:
        generation.update({"responseMimeType": "application/json", "responseJsonSchema": schema})
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation}
    serialized = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    identity = hashlib.sha256((model + "\n" + serialized).encode()).hexdigest()
    cache_dir = _cache_dir()
    cached = _load_cached(identity, cache_dir)
    if cached is not None:
        _STATS["cache_hits"] += 1
        _LAST_MODEL_VERSION = str(cached.get("model_version", cached.get("model", model)))
        return cached["text"]
    request = urllib.request.Request(
        API_ROOT + model + ":generateContent",
        data=serialized.encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    for attempt in range(MAX_RETRIES + 1):
        _pace_requests()
        _STATS["requests"] += 1
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                raw = response.read()
            payload = json.loads(raw)
            candidates = payload.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(part.get("text", "") for part in parts
                           if isinstance(part, dict) and not part.get("thought", False))
            if not text.strip():
                raise GeminiError("Gemini returned no usable response text; inspect model availability or blocked/limited output.")
            if schema is not None:
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise GeminiError("Gemini returned a JSON value instead of an object.")
                _schema_check(parsed, schema)
            usage = payload.get("usageMetadata", {})
            for source, destination in (("promptTokenCount", "prompt_tokens"),
                                        ("candidatesTokenCount", "output_tokens"),
                                        ("thoughtsTokenCount", "thought_tokens"),
                                        ("totalTokenCount", "total_tokens")):
                amount = usage.get(source, 0) if isinstance(usage, dict) else 0
                if type(amount) is int and amount >= 0:
                    _STATS[destination] += amount
            _LAST_MODEL_VERSION = str(payload.get("modelVersion", model))
            value = {"text": text, "model": model, "model_version": _LAST_MODEL_VERSION,
                     "requested_seed": int(seed), "cache_identity": identity,
                     "usage": {name: usage[name] for name in (
                         "promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount")
                         if isinstance(usage, dict) and type(usage.get(name)) is int}}
            _save_cached(identity, value, cache_dir)
            return text
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < MAX_RETRIES:
                _STATS["retries_429"] += 1
                retry = exc.headers.get("Retry-After", "") if exc.headers else ""
                try:
                    delay = float(retry)
                except (ValueError, TypeError):
                    delay = float(2 ** attempt)
                time.sleep(min(MAX_RETRY_DELAY_SECONDS, max(0.0, delay)))
                continue
            _STATS["errors"] += 1
            if exc.code == 429:
                raise GeminiError("Gemini rate limit reached after bounded retries. Check your project's model quota and retry later.") from None
            raise GeminiError(f"Gemini request failed with HTTP {int(exc.code)}. Check the configured model and project access.") from None
        except GeminiError:
            _STATS["errors"] += 1
            raise
        except Exception:
            _STATS["errors"] += 1
            # Do not echo exception strings or provider bodies: either could
            # contain sensitive headers, credentials, or raw application text.
            raise GeminiError("Gemini transport or response decoding failed; no raw provider error is logged.") from None
    raise GeminiError("Gemini request failed.")


def generate_json(prompt: str, schema: dict[str, Any],
                  model_name: str = DEFAULT_MODEL, seed: int = 0) -> dict[str, Any]:
    """Generate and validate a JSON object using the configured Gemini model."""
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError("generate_json requires an object JSON schema")
    text = _request(prompt, model_name, seed, schema)
    try:
        value = json.loads(text)
    except ValueError:
        raise GeminiError("Gemini returned invalid JSON.") from None
    if not isinstance(value, dict):
        raise GeminiError("Gemini returned a JSON value instead of an object.")
    _schema_check(value, schema)
    return value


def generate_text(prompt: str, model_name: str = DEFAULT_MODEL, seed: int = 0) -> str:
    """Generate text; caller validates question IDs, evidence and wording."""
    return _request(prompt, model_name, seed, None)
