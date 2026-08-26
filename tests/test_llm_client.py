"""
Tests for utils/llm_client.py: GeminiLLMClient (hosted, default),
OllamaLLMClient (local, alternative), and the LLMClient() backend-selection
factory. All external calls are mocked - no real network/API key/Ollama
server needed to run this file.
"""

import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from utils.llm_client import (
    GeminiLLMClient,
    LLMClientError,
    OllamaLLMClient,
    _strip_fences,
    _strip_think_and_fences,
)


# ============================================================
# Shared helpers
# ============================================================

def test_strip_fences_removes_markdown_json_fence():
    assert _strip_fences('```json\n{"ok": true}\n```') == '{"ok": true}'


def test_strip_think_and_fences_removes_think_block():
    raw = "<think>reasoning</think>\n{\"ok\": true}"
    assert _strip_think_and_fences(raw) == '{"ok": true}'


# ============================================================
# GeminiLLMClient
# ============================================================

def _fake_gemini_response(text: str, prompt_tokens=100, output_tokens=50, finish_reason="STOP"):
    usage = MagicMock()
    usage.prompt_token_count = prompt_tokens
    usage.candidates_token_count = output_tokens
    candidate = MagicMock()
    candidate.finish_reason = finish_reason
    resp = MagicMock()
    resp.text = text
    resp.usage_metadata = usage
    resp.candidates = [candidate]
    return resp


def test_gemini_requires_api_key():
    with pytest.raises(LLMClientError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key="")


def test_gemini_complete_json_parses_clean_response():
    client = GeminiLLMClient(api_key="fake-key", model="gemini-3.1-flash-lite")
    fake_resp = _fake_gemini_response('{"key": "value"}')
    with patch.object(client._client.models, "generate_content", return_value=fake_resp):
        parsed, raw = client.complete_json("system", [{"role": "user", "content": "hi"}])
    assert parsed == {"key": "value"}
    assert raw == '{"key": "value"}'


def test_gemini_usage_accumulates_across_calls():
    client = GeminiLLMClient(api_key="fake-key")
    replies = [
        _fake_gemini_response('{"a":1}', 1000, 200),
        _fake_gemini_response('{"a":2}', 900, 150),
    ]
    with patch.object(client._client.models, "generate_content", side_effect=replies):
        client.complete("system", [{"role": "user", "content": "hi"}])
        client.complete("system", [{"role": "user", "content": "hi again"}])
    summary = client.get_usage_summary()
    assert summary["calls"] == 2
    assert summary["input_tokens"] == 1900
    assert summary["output_tokens"] == 350
    assert summary["estimated_cost_usd"] is None


def test_gemini_truncated_response_gives_actionable_error():
    client = GeminiLLMClient(api_key="fake-key")
    fake_resp = _fake_gemini_response('{"key": "incomple', finish_reason="MAX_TOKENS")
    with patch.object(client._client.models, "generate_content", return_value=fake_resp):
        with pytest.raises(ValueError, match="max_tokens"):
            client.complete_json("system", [{"role": "user", "content": "hi"}])


def test_gemini_rate_limit_is_retryable_and_actionable():
    from google.genai import errors
    client = GeminiLLMClient(api_key="fake-key")
    err = errors.ClientError(code=429, response_json={"error": {"message": "RESOURCE_EXHAUSTED"}})
    with patch.object(client._client.models, "generate_content", side_effect=err):
        with pytest.raises(LLMClientError) as exc_info:
            client.complete("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.retryable is True
    assert "rate limit" in str(exc_info.value).lower()


def test_gemini_auth_error_is_not_retryable():
    from google.genai import errors
    client = GeminiLLMClient(api_key="fake-key")
    err = errors.ClientError(code=401, response_json={"error": {"message": "invalid key"}})
    with patch.object(client._client.models, "generate_content", side_effect=err):
        with pytest.raises(LLMClientError) as exc_info:
            client.complete("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.retryable is False
    assert "GEMINI_API_KEY" in str(exc_info.value)


def test_gemini_model_not_found_is_not_retryable():
    from google.genai import errors
    client = GeminiLLMClient(api_key="fake-key", model="nonexistent-model")
    err = errors.ClientError(code=404, response_json={"error": {"message": "not found"}})
    with patch.object(client._client.models, "generate_content", side_effect=err):
        with pytest.raises(LLMClientError) as exc_info:
            client.complete("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.retryable is False


def test_gemini_server_error_is_retryable():
    from google.genai import errors
    client = GeminiLLMClient(api_key="fake-key")
    err = errors.ServerError(code=500, response_json={"error": {"message": "internal"}})
    with patch.object(client._client.models, "generate_content", side_effect=err):
        with pytest.raises(LLMClientError) as exc_info:
            client.complete("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.retryable is True


def test_gemini_request_shape_includes_system_instruction_and_json_mode():
    client = GeminiLLMClient(api_key="fake-key", model="gemini-3.1-flash-lite")
    fake_resp = _fake_gemini_response('{"ok": true}')
    captured = {}

    def _capture(*, model, contents, config):
        captured["model"] = model
        captured["contents"] = contents
        captured["config"] = config
        return fake_resp

    with patch.object(client._client.models, "generate_content", side_effect=_capture):
        client.complete_json("sys prompt", [{"role": "user", "content": "hello"}])

    assert captured["model"] == "gemini-3.1-flash-lite"
    assert captured["config"].system_instruction == "sys prompt"
    assert captured["config"].response_mime_type == "application/json"
    assert captured["contents"][0].role == "user"


def test_gemini_maps_assistant_role_to_model_role():
    client = GeminiLLMClient(api_key="fake-key")
    fake_resp = _fake_gemini_response('{"ok": true}')
    captured = {}

    def _capture(*, model, contents, config):
        captured["contents"] = contents
        return fake_resp

    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "follow-up"},
    ]
    with patch.object(client._client.models, "generate_content", side_effect=_capture):
        client.complete("system", messages)

    roles = [c.role for c in captured["contents"]]
    assert roles == ["user", "model", "user"]


# ============================================================
# OllamaLLMClient
# ============================================================

def _fake_http_response(body: dict):
    resp = MagicMock()
    resp.read.return_value = json.dumps(body).encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _ollama_reply(content: str, prompt_tokens=100, output_tokens=50, done_reason="stop"):
    return {
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": prompt_tokens,
        "eval_count": output_tokens,
    }


def test_ollama_zero_calls_reports_zero_usage_and_zero_cost():
    client = OllamaLLMClient(model="qwen3:4b")
    summary = client.get_usage_summary()
    assert summary["calls"] == 0
    assert summary["estimated_cost_usd"] == 0.0
    assert "local Ollama" in summary["pricing_source"]


def test_ollama_single_call_accumulates_tokens():
    client = OllamaLLMClient(model="qwen3:4b")
    fake = _fake_http_response(_ollama_reply('{"ok": true}', 1000, 500))
    with patch("urllib.request.urlopen", return_value=fake):
        text, stop_reason = client.complete("system", [{"role": "user", "content": "hi"}])
    assert text == '{"ok": true}'
    assert stop_reason == "stop"
    summary = client.get_usage_summary()
    assert summary["calls"] == 1
    assert summary["input_tokens"] == 1000
    assert summary["output_tokens"] == 500


def test_ollama_complete_json_strips_think_block():
    client = OllamaLLMClient(model="qwen3:4b")
    content = "<think>let me plan this out</think>{\"key\": \"value\"}"
    fake = _fake_http_response(_ollama_reply(content))
    with patch("urllib.request.urlopen", return_value=fake):
        parsed, raw = client.complete_json("system", [{"role": "user", "content": "hi"}])
    assert parsed == {"key": "value"}


def test_ollama_truncation_gives_actionable_error():
    client = OllamaLLMClient(model="qwen3:4b")
    fake = _fake_http_response(_ollama_reply('{"key": "incomple', done_reason="length"))
    with patch("urllib.request.urlopen", return_value=fake):
        with pytest.raises(ValueError, match="max_tokens"):
            client.complete_json("system", [{"role": "user", "content": "hi"}])


def test_ollama_invalid_json_includes_raw_output():
    client = OllamaLLMClient(model="qwen3:4b")
    fake = _fake_http_response(_ollama_reply("not json at all"))
    with patch("urllib.request.urlopen", return_value=fake):
        with pytest.raises(ValueError, match="did not return valid JSON"):
            client.complete_json("system", [{"role": "user", "content": "hi"}])


def test_ollama_model_not_found_raises_clear_pull_instruction():
    client = OllamaLLMClient(model="qwen3:4b")
    err = urllib.error.HTTPError(
        url="http://localhost:11434/api/chat", code=404, msg="not found",
        hdrs=None, fp=MagicMock(read=lambda: b"model not found"),
    )
    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(LLMClientError, match="ollama pull qwen3:4b"):
            client.complete("system", [{"role": "user", "content": "hi"}])


def test_ollama_connection_refused_is_retryable_with_actionable_message():
    client = OllamaLLMClient(model="qwen3:4b")
    err = urllib.error.URLError("Connection refused")
    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(LLMClientError, match="ollama serve") as exc_info:
            client.complete("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.retryable is True


def test_ollama_request_includes_model_messages_and_json_format():
    client = OllamaLLMClient(model="qwen3:4b")
    fake = _fake_http_response(_ollama_reply('{"ok": true}'))
    captured = {}

    def _capture(req, timeout=None):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return fake

    with patch("urllib.request.urlopen", side_effect=_capture):
        client.complete_json("sys prompt", [{"role": "user", "content": "hello"}])

    body = captured["body"]
    assert body["model"] == "qwen3:4b"
    assert body["format"] == "json"
    assert body["messages"][0] == {"role": "system", "content": "sys prompt"}
    assert body["messages"][1] == {"role": "user", "content": "hello"}


# ============================================================
# Backend-selection factory (LLMClient)
# ============================================================

def test_factory_defaults_to_gemini(monkeypatch):
    # Explicitly override the project's .env, which may select the local
    # backend for development/demo runs.
    monkeypatch.setenv("LLM_BACKEND", "gemini")
    import importlib
    import utils.llm_client as m
    importlib.reload(m)
    client = m.LLMClient(api_key="fake-key")
    assert isinstance(client, m.GeminiLLMClient)


def test_factory_selects_ollama_when_configured(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    import importlib
    import utils.llm_client as m
    importlib.reload(m)
    try:
        client = m.LLMClient(model="qwen3:4b")
        assert isinstance(client, m.OllamaLLMClient)
    finally:
        monkeypatch.delenv("LLM_BACKEND", raising=False)
        importlib.reload(m)


def test_factory_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "not-a-real-backend")
    import importlib
    import utils.llm_client as m
    importlib.reload(m)
    try:
        # Use m.LLMClientError, not the top-of-file import: importlib.reload()
        # above created a new class object, so the module-level import and
        # the reloaded module's class are no longer the same identity.
        with pytest.raises(m.LLMClientError, match="Unknown LLM_BACKEND"):
            m.LLMClient()
    finally:
        monkeypatch.delenv("LLM_BACKEND", raising=False)
        importlib.reload(m)
