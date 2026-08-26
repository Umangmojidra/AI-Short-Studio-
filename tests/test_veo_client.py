"""
Tests for utils/veo_client.py. All Gemini API calls mocked - no real key,
no real generation, no real cost. What's under test is our own polling
loop, timeout handling, and error translation logic, not the SDK itself.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import ClientError, ServerError

from utils.veo_client import VeoClient, VeoClientError


@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _fake_operation(done: bool, video_path: str = None):
    op = MagicMock()
    op.done = done
    if done:
        video = MagicMock()
        video.save = MagicMock()
        generated = MagicMock()
        generated.video = video
        op.response.generated_videos = [generated]
    return op


def _client_error(code: int, message: str = "error"):
    return ClientError(code, {"error": {"message": message}})


def _server_error(code: int, message: str = "error"):
    return ServerError(code, {"error": {"message": message}})


# ---------- happy path ----------

def test_generate_clip_polls_until_done_and_downloads(tmp_path):
    client = VeoClient(poll_interval_seconds=0)  # no real waiting in tests
    pending = _fake_operation(done=False)
    finished = _fake_operation(done=True)

    with patch.object(client.client.models, "generate_videos", return_value=pending), \
         patch.object(client.client.operations, "get", side_effect=[pending, finished]), \
         patch.object(client.client.files, "download") as mock_download:
        result = client.generate_clip(
            prompt="a dog waits at a train station",
            output_path=tmp_path / "clip.mp4",
            negative_prompt="no cartoon look",
        )

    mock_download.assert_called_once()
    finished.response.generated_videos[0].video.save.assert_called_once_with(str(tmp_path / "clip.mp4"))
    assert result["output_path"] == str(tmp_path / "clip.mp4")
    assert result["model"] == client.model
    assert result["resolution"] == client.resolution


def test_generate_clip_returns_immediately_if_already_done(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    finished = _fake_operation(done=True)

    with patch.object(client.client.models, "generate_videos", return_value=finished), \
         patch.object(client.client.operations, "get") as mock_get, \
         patch.object(client.client.files, "download"):
        client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")

    mock_get.assert_not_called()  # no polling needed if done on the first response


def test_negative_prompt_and_aspect_ratio_passed_to_config(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    finished = _fake_operation(done=True)

    with patch.object(client.client.models, "generate_videos", return_value=finished) as mock_gen, \
         patch.object(client.client.files, "download"):
        client.generate_clip(
            prompt="test prompt",
            output_path=tmp_path / "clip.mp4",
            negative_prompt="no watermarks",
            aspect_ratio="9:16",
        )

    _, kwargs = mock_gen.call_args
    assert kwargs["prompt"] == "test prompt"
    assert kwargs["config"].negative_prompt == "no watermarks"
    assert kwargs["config"].aspect_ratio == "9:16"
    assert kwargs["config"].duration_seconds == 8
    assert kwargs["config"].person_generation == "allow_all"


# ---------- timeout ----------

def test_generate_clip_raises_on_timeout(tmp_path):
    client = VeoClient(poll_interval_seconds=0, max_wait_seconds=0)
    pending = _fake_operation(done=False)

    with patch.object(client.client.models, "generate_videos", return_value=pending), \
         patch.object(client.client.operations, "get", return_value=pending):
        with pytest.raises(VeoClientError, match="max_wait_seconds"):
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")


# ---------- error translation ----------

def test_auth_error_translated_clearly(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    with patch.object(client.client.models, "generate_videos", side_effect=_client_error(401)):
        with pytest.raises(VeoClientError, match="GEMINI_API_KEY was rejected") as exc_info:
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")
    assert exc_info.value.retryable is False


def test_rate_limit_error_translated_and_marked_retryable(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    with patch.object(client.client.models, "generate_videos", side_effect=_client_error(429)):
        with pytest.raises(VeoClientError, match="Rate limited") as exc_info:
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")
    assert exc_info.value.retryable is True


def test_bad_request_error_translated_not_retryable(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    with patch.object(client.client.models, "generate_videos", side_effect=_client_error(400)):
        with pytest.raises(VeoClientError, match="rejected the request as malformed") as exc_info:
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")
    assert exc_info.value.retryable is False


def test_server_error_translated_and_marked_retryable(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    with patch.object(client.client.models, "generate_videos", side_effect=_server_error(503)):
        with pytest.raises(VeoClientError, match="server error") as exc_info:
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")
    assert exc_info.value.retryable is True


def test_error_during_polling_also_translated(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    pending = _fake_operation(done=False)
    with patch.object(client.client.models, "generate_videos", return_value=pending), \
         patch.object(client.client.operations, "get", side_effect=_server_error(500)):
        with pytest.raises(VeoClientError):
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")


def test_no_generated_videos_in_response_raises_clear_error(tmp_path):
    client = VeoClient(poll_interval_seconds=0)
    finished = MagicMock()
    finished.done = True
    finished.response.generated_videos = []

    with patch.object(client.client.models, "generate_videos", return_value=finished):
        with pytest.raises(VeoClientError, match="safety filter"):
            client.generate_clip(prompt="test", output_path=tmp_path / "clip.mp4")


# ---------- missing API key ----------

def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(VeoClientError, match="GEMINI_API_KEY is not set"):
        VeoClient()