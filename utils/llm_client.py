"""
LLM backend for phases 0-2, with two interchangeable implementations
behind one shared interface (complete / complete_json / get_usage_summary):

  - GeminiLLMClient  - hosted, via Google's Gemini API free tier (default)
  - OllamaLLMClient  - local, via a local Ollama server

Which one gets used is controlled by the LLM_BACKEND env var ("gemini" or
"ollama", default "gemini") and resolved once, at import time, by the
LLMClient() factory function at the bottom of this file. phase0/1/2's
generator modules only ever call `LLMClient()` with no arguments (dependency
injection with a default), so switching backends is a one-line .env change -
no code changes anywhere else in the project.

Why Gemini is the default: this project's schemas (especially Phase 1's
MasterScript and Phase 2's per-clip continuity state) need a model that can
reliably hold a large, multi-field nested schema together. A free-tier
hosted Flash-class model does this far more reliably than a small local
model squeezed onto a low-VRAM GPU, at no dollar cost for this project's
call volume (a handful of calls per run). Ollama is kept as a fully working
alternative for offline use or once you have more capable local hardware.

GEMINI FREE TIER NOTES (verify against the live source before relying on
any of this - Google has changed these terms multiple times through 2026):
  - Get a key at https://aistudio.google.com/apikey - no credit card needed.
  - Free-tier eligibility and exact rate limits are model- and time-specific;
    check https://ai.google.dev/gemini-api/docs/pricing (what's free right
    now) and https://aistudio.google.com/rate-limit (your project's live
    RPM/RPD numbers) rather than trusting a hardcoded number here.
  - Free-tier request/response content may be used by Google to improve
    their models (paid tier has different data terms) - fine for this
    project's fictional story content, but don't route anything sensitive
    or proprietary through the free tier.
  - Quota is per PROJECT, not per key - making more keys does not raise it.
"""

import json
import os
import re
import urllib.error
import urllib.request

import requests

from dotenv import load_dotenv

load_dotenv()  # safe to call repeatedly; does nothing if already loaded


class LLMClientError(RuntimeError):
    """Raised when a call to the configured LLM backend fails in a way the
    caller should see as a clear, actionable message rather than a raw
    traceback. `retryable` tells the caller whether trying again later has
    any chance of succeeding, vs. a config/setup problem that needs fixing
    first (missing API key, model not pulled, etc.)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


# --------------------------------------------------------------------------
# Gemini backend (default) - hosted, via the free tier of Google's Gemini API
# --------------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# The web pipeline begins with Google Search grounding. Use a model with
# both text-generation and Search-grounding quota in Google AI Studio.
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_GEMINI_MAX_OUTPUT_TOKENS = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "8192"))
DEFAULT_GEMINI_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", "300"))


class GeminiLLMClient:
    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        max_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
        api_key: str = GEMINI_API_KEY,
        timeout_seconds: int = DEFAULT_GEMINI_TIMEOUT_SECONDS,
    ):
        if not api_key:
            raise LLMClientError(
                "GEMINI_API_KEY is not set. Get a free key at "
                "https://aistudio.google.com/apikey (no credit card needed), "
                "then add GEMINI_API_KEY=... to your .env file.",
                retryable=False,
            )
        # Imported here, not at module level, so the Ollama backend doesn't
        # require google-genai to be installed if you never select Gemini.
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise LLMClientError(
                "Gemini support is not installed correctly in this virtual environment. "
                "Activate the project venv and run `python -m pip install --upgrade "
                "google-genai==2.16.0`. If a conflicting `google` package is installed, "
                "run `python -m pip uninstall google` first.",
                retryable=False,
            ) from error

        self._types = types
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_seconds * 1000),  # ms
        )

        self.call_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def get_usage_summary(self) -> dict:
        return {
            "model": self.model,
            "calls": self.call_count,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": None,
            "pricing_source": (
                "Gemini free tier - check live quota usage at "
                "https://aistudio.google.com/rate-limit"
            ),
        }

    def complete(self, system_prompt: str, messages: list) -> tuple[str, str]:
        return self._call(system_prompt, messages, want_json=False)

    def complete_json(self, system_prompt: str, messages: list) -> tuple[dict, str]:
        raw, stop_reason = self._call(system_prompt, messages, want_json=True)
        cleaned = _strip_fences(raw)
        try:
            return json.loads(cleaned), raw
        except json.JSONDecodeError as e:
            if stop_reason == "length":
                raise ValueError(
                    f"Response got cut off at max_tokens={self.max_tokens} before "
                    "the JSON was complete. Increase max_tokens when constructing "
                    "GeminiLLMClient or set GEMINI_MAX_OUTPUT_TOKENS higher, and "
                    "try again."
                ) from e
            raise ValueError(
                f"Model did not return valid JSON: {e}\n--- raw output ---\n{raw}"
            ) from e

    def research_with_google_search(self, topic: str) -> tuple[str, list[tuple[str, str]]]:
        """Return a concise, Google-Search-grounded factual brief and sources.

        This stays separate from ``complete_json`` because grounded research is
        source material for later creative phases, not a phase's schema-shaped
        model output. It also deliberately exposes sources so the web UI can
        present provenance instead of treating web research as opaque text.
        """
        types = self._types
        prompt = (
            f"Research this YouTube Short topic: {topic!r}. Use Google Search to "
            "produce a concise factual brief containing a strong hook, 4-7 accurate "
            "claims or explainers suitable for a 30-60 second Short, key caveats, and "
            "important dates or measurements when relevant. Do not invent facts. "
            "Write plain source material, not a final script, and do not use markdown."
        )
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            max_output_tokens=min(self.max_tokens, 3_000),
        )
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except Exception as error:
            raise LLMClientError(
                f"Couldn't complete Google Search-grounded research: {error}", retryable=True
            ) from error

        self.call_count += 1
        usage = response.usage_metadata
        if usage is not None:
            self.total_input_tokens += usage.prompt_token_count or 0
            self.total_output_tokens += usage.candidates_token_count or 0

        sources: list[tuple[str, str]] = []
        candidates = response.candidates or []
        metadata = getattr(candidates[0], "grounding_metadata", None) if candidates else None
        for chunk in getattr(metadata, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            title = getattr(web, "title", None) if web else None
            uri = getattr(web, "uri", None) if web else None
            if title and uri and (title, uri) not in sources:
                sources.append((title, uri))
        return response.text or "", sources

    def _call(self, system_prompt: str, messages: list, want_json: bool) -> tuple[str, str]:
        types = self._types
        role_map = {"user": "user", "assistant": "model"}
        contents = [
            types.Content(
                role=role_map.get(m["role"], m["role"]),
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json" if want_json else None,
        )

        from google.genai import errors

        try:
            response = self._client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except errors.ClientError as e:
            if e.code == 429:
                raise LLMClientError(
                    f"Gemini free-tier rate limit hit ({e.message or 'RESOURCE_EXHAUSTED'}). "
                    "This is usually a per-minute limit that clears in under a "
                    "minute - wait and retry. If it keeps happening, check your "
                    "live quota at https://aistudio.google.com/rate-limit (you may "
                    "have hit the daily request cap, which resets at midnight "
                    "Pacific Time).",
                    retryable=True,
                ) from e
            if e.code in (401, 403):
                raise LLMClientError(
                    f"Gemini API rejected the request ({e.code}: {e.message}). "
                    "Check that GEMINI_API_KEY is correct and active at "
                    "https://aistudio.google.com/apikey.",
                    retryable=False,
                ) from e
            if e.code == 404:
                raise LLMClientError(
                    f"Gemini model '{self.model}' was not found or is not "
                    "available on your account ({e.code}: {e.message}). Check "
                    "the current model list/free-tier status at "
                    "https://ai.google.dev/gemini-api/docs/pricing and set "
                    "GEMINI_MODEL to a valid, currently-supported model ID.",
                    retryable=False,
                ) from e
            raise LLMClientError(
                f"Gemini API returned a client error ({e.code}: {e.message}).",
                retryable=False,
            ) from e
        except errors.ServerError as e:
            raise LLMClientError(
                f"Gemini API had a server-side error ({e.code}: {e.message}). "
                "This is usually transient - retry.",
                retryable=True,
            ) from e
        except Exception as e:
            raise LLMClientError(
                f"Couldn't reach the Gemini API: {e}. Check your internet "
                "connection.",
                retryable=True,
            ) from e

        text = response.text or ""
        finish_reason = None
        if response.candidates:
            finish_reason = response.candidates[0].finish_reason
        stop_reason = "length" if str(finish_reason) in ("MAX_TOKENS", "FinishReason.MAX_TOKENS") else "stop"

        self.call_count += 1
        usage = response.usage_metadata
        if usage is not None:
            self.total_input_tokens += usage.prompt_token_count or 0
            self.total_output_tokens += usage.candidates_token_count or 0

        return text, stop_reason


# --------------------------------------------------------------------------
# Ollama backend (alternative) - local, via a local Ollama server
# --------------------------------------------------------------------------

DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
DEFAULT_OLLAMA_NUM_PREDICT = int(os.environ.get("OLLAMA_NUM_PREDICT", "8192"))
DEFAULT_OLLAMA_TIMEOUT_SECONDS = int(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "300"))

# qwen3 models emit a <think>...</think> reasoning block before the actual
# answer unless thinking is turned off. We ask the server to disable it
# (the "think" request field, supported by Ollama >= 0.9 for thinking-
# capable models) AND strip any such block defensively, since an older
# Ollama build will just ignore an unknown field and still emit one.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think_and_fences(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text).strip()
    return _strip_fences(text)


class OllamaLLMClient:
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        max_tokens: int = DEFAULT_OLLAMA_NUM_PREDICT,
        host: str = DEFAULT_OLLAMA_HOST,
        num_ctx: int = DEFAULT_OLLAMA_NUM_CTX,
        timeout_seconds: int = DEFAULT_OLLAMA_TIMEOUT_SECONDS,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.host = host
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self.call_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def get_usage_summary(self) -> dict:
        return {
            "model": self.model,
            "calls": self.call_count,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": 0.0,
            "pricing_source": "local Ollama - no per-token cost",
        }

    def complete(self, system_prompt: str, messages: list) -> tuple[str, str]:
        return self._call(system_prompt, messages, want_json=False)

    def complete_json(self, system_prompt: str, messages: list) -> tuple[dict, str]:
        raw, stop_reason = self._call(system_prompt, messages, want_json=True)
        cleaned = _strip_think_and_fences(raw)

        try:
            return json.loads(cleaned), raw
        except json.JSONDecodeError as e:
            if stop_reason == "length":
                raise ValueError(
                    f"Response got cut off at max_tokens={self.max_tokens} before "
                    "the JSON was complete. Increase max_tokens when constructing "
                    "OllamaLLMClient (e.g. OllamaLLMClient(max_tokens=16000)) or set "
                    "OLLAMA_NUM_PREDICT higher, and try again."
                ) from e
            raise ValueError(
                f"Model did not return valid JSON: {e}\n--- raw output ---\n{raw}"
            ) from e

    def _call(self, system_prompt: str, messages: list, want_json: bool) -> tuple[str, str]:
        full_messages = [{"role": "system", "content": system_prompt}] + list(messages)
        payload = {
            "model": self.model,
            "messages": full_messages,
            "stream": False,
            "think": False,  # ignored by older Ollama builds; harmless
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }
        if want_json:
            payload["format"] = "json"

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                raise LLMClientError(
                    f"Ollama returned 404 for model '{self.model}'. Pull it first: "
                    f"`ollama pull {self.model}` - then try again.",
                    retryable=False,
                ) from e
            raise LLMClientError(
                f"Ollama returned HTTP {e.code}: {error_body}",
                retryable=e.code >= 500,
            ) from e
        except urllib.error.URLError as e:
            raise LLMClientError(
                f"Couldn't reach Ollama at {self.host} ({e.reason}). Make sure "
                f"the server is running (`ollama serve`) and that OLLAMA_HOST "
                f"points at it if it's not on the default port.",
                retryable=True,
            ) from e
        except TimeoutError as e:
            raise LLMClientError(
                f"Ollama didn't respond within {self.timeout_seconds}s. Local "
                f"generation on a slow/CPU-only machine can take a while for "
                f"long prompts - try raising OLLAMA_TIMEOUT_SECONDS.",
                retryable=True,
            ) from e
        except json.JSONDecodeError as e:
            raise LLMClientError(
                f"Ollama's response wasn't valid JSON at the transport level: {e}",
                retryable=False,
            ) from e

        message = response_data.get("message") or {}
        text = message.get("content", "")
        # Older Ollama releases may ignore ``think: false`` for Qwen3. Do
        # not leak its reasoning block into research material or prompts.
        text = _THINK_BLOCK_RE.sub("", text).strip()
        stop_reason = "length" if response_data.get("done_reason") == "length" else "stop"

        self.call_count += 1
        self.total_input_tokens += response_data.get("prompt_eval_count", 0) or 0
        self.total_output_tokens += response_data.get("eval_count", 0) or 0

        return text, stop_reason


# --------------------------------------------------------------------------
# OpenAI-compatible backend - self-hosted or provider APIs such as Groq,
# OpenRouter, Together, and compatible gateways.
# --------------------------------------------------------------------------

class OpenAICompatibleLLMClient:
    def __init__(self, model: str, api_key: str, base_url: str, timeout_seconds: int = 300):
        if not api_key or not base_url or not model:
            raise LLMClientError(
                "A custom LLM needs its API key, base URL, and model name for this run.",
                retryable=False,
            )
        self.model, self.api_key = model, api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.call_count = self.total_input_tokens = self.total_output_tokens = 0

    def get_usage_summary(self) -> dict:
        return {"model": self.model, "calls": self.call_count, "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens, "estimated_cost_usd": None,
                "pricing_source": "your selected OpenAI-compatible provider"}

    def complete(self, system_prompt: str, messages: list) -> tuple[str, str]:
        return self._call(system_prompt, messages, want_json=False)

    def complete_json(self, system_prompt: str, messages: list) -> tuple[dict, str]:
        raw, stop_reason = self._call(system_prompt, messages, want_json=True)
        try:
            return json.loads(_strip_fences(raw)), raw
        except json.JSONDecodeError as error:
            if stop_reason == "length":
                raise ValueError("Custom LLM response was cut off before its JSON was complete.") from error
            raise ValueError(f"Custom LLM did not return valid JSON: {error}") from error

    def _call(self, system_prompt: str, messages: list, want_json: bool) -> tuple[str, str]:
        payload = {"model": self.model, "messages": [{"role": "system", "content": system_prompt}, *messages], "temperature": 0.4}
        if want_json:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload, timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as error:
            raise LLMClientError(f"Custom LLM API request failed: {error}", retryable=True) from error
        except ValueError as error:
            raise LLMClientError("Custom LLM API returned invalid JSON.", retryable=True) from error
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise LLMClientError("Custom LLM API response did not contain a chat completion.", retryable=False) from error
        usage = data.get("usage") or {}
        self.call_count += 1
        self.total_input_tokens += usage.get("prompt_tokens", 0) or 0
        self.total_output_tokens += usage.get("completion_tokens", 0) or 0
        return text, "length" if choice.get("finish_reason") == "length" else "stop"


# --------------------------------------------------------------------------
# Backend selection - the only thing phase0/1/2 generator code touches
# --------------------------------------------------------------------------

def LLMClient(*args, **kwargs):
    """
    Factory - NOT a class, but every call site in this project only ever
    calls it as `LLMClient()` (no args) via dependency-injected defaults
    like `client = client or LLMClient()`, so it's a drop-in replacement for
    what used to be a class here. Returns a GeminiLLMClient or
    OllamaLLMClient instance depending on LLM_BACKEND (default "gemini").
    Any args/kwargs are forwarded to that backend's constructor.
    """
    backend = os.environ.get("LLM_BACKEND", "gemini").strip().lower()
    if backend == "ollama":
        return OllamaLLMClient(*args, **kwargs)
    if backend == "gemini":
        return GeminiLLMClient(*args, **kwargs)
    if backend == "openai_compatible":
        return OpenAICompatibleLLMClient(*args, **kwargs)
    raise LLMClientError(
        f"Unknown LLM_BACKEND '{backend}' - set it to 'gemini', 'ollama', or 'openai_compatible' in .env.",
        retryable=False,
    )
