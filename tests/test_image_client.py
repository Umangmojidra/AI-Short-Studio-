"""Tests for utils/image_client.py. All HTTP is mocked - no real network or
GPU calls happen in this suite."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from utils.image_client import ImageClient, ImageClientError, _fill_comfyui_workflow, _first_image_ref


def _fake_response(status_code=200, content=b"fake-png-bytes", headers=None, json_data=None, text=""):
    response = MagicMock()
    response.status_code = status_code
    response.content = content
    response.headers = headers or {"content-type": "image/png"}
    response.json.return_value = json_data or {}
    response.text = text
    return response


def test_unknown_backend_is_rejected_at_construction():
    with pytest.raises(ImageClientError):
        ImageClient(backend="dalle-e-4-turbo-pro")


def test_pollinations_writes_image_bytes_on_success(tmp_path):
    session = MagicMock()
    session.get.return_value = _fake_response(content=b"\x89PNG-fake-bytes")
    client = ImageClient(backend="pollinations", session=session)
    output_path = tmp_path / "scene_01.png"

    result = client.generate_image(prompt="a red fox in a snowy forest, vertical 9:16", output_path=output_path)

    assert output_path.read_bytes() == b"\x89PNG-fake-bytes"
    assert result["backend"] == "pollinations"
    assert result["output_path"] == str(output_path)


def test_pollinations_raises_on_non_image_content_type(tmp_path):
    session = MagicMock()
    session.get.return_value = _fake_response(headers={"content-type": "text/html"})
    client = ImageClient(backend="pollinations", session=session)

    with pytest.raises(ImageClientError) as exc_info:
        client.generate_image(prompt="anything", output_path=tmp_path / "out.png")

    assert exc_info.value.retryable is True


def test_pollinations_raises_categorized_error_on_rate_limit(tmp_path):
    session = MagicMock()
    session.get.return_value = _fake_response(status_code=429, text="rate limited")
    client = ImageClient(backend="pollinations", session=session)

    with pytest.raises(ImageClientError) as exc_info:
        client.generate_image(prompt="anything", output_path=tmp_path / "out.png")

    assert exc_info.value.retryable is True


def test_pollinations_raises_non_retryable_error_on_bad_request(tmp_path):
    session = MagicMock()
    session.get.return_value = _fake_response(status_code=400, text="bad prompt")
    client = ImageClient(backend="pollinations", session=session)

    with pytest.raises(ImageClientError) as exc_info:
        client.generate_image(prompt="anything", output_path=tmp_path / "out.png")

    assert exc_info.value.retryable is False


def test_comfyui_missing_workflow_file_gives_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr("utils.image_client.COMFYUI_WORKFLOW_FILE", str(tmp_path / "does_not_exist.json"))
    client = ImageClient(backend="comfyui", session=MagicMock())

    with pytest.raises(ImageClientError) as exc_info:
        client.generate_image(prompt="anything", output_path=tmp_path / "out.png")

    assert "workflow" in str(exc_info.value).lower()
    assert exc_info.value.retryable is False


def test_fill_comfyui_workflow_sets_positive_and_negative_text_and_dims():
    workflow = {
        "3": {"class_type": "KSampler", "inputs": {}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "placeholder positive"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "placeholder negative"}},
    }

    filled = _fill_comfyui_workflow(
        workflow, prompt="a fox in the snow", negative_prompt="blurry, low quality",
        width=768, height=1344, seed=42,
    )

    assert filled["6"]["inputs"]["text"] == "a fox in the snow"
    assert filled["7"]["inputs"]["text"] == "blurry, low quality"
    assert filled["5"]["inputs"]["width"] == 768
    assert filled["5"]["inputs"]["height"] == 1344
    assert filled["3"]["inputs"]["seed"] == 42
    # Original dict must be untouched (deep copy, not mutated in place).
    assert workflow["6"]["inputs"]["text"] == "placeholder positive"


def test_first_image_ref_finds_image_in_any_node_output():
    history_entry = {
        "outputs": {
            "9": {"images": []},
            "12": {"images": [{"filename": "ComfyUI_00001_.png", "subfolder": "", "type": "output"}]},
        }
    }

    ref = _first_image_ref(history_entry)

    assert ref["filename"] == "ComfyUI_00001_.png"


def test_first_image_ref_returns_none_when_no_images_present():
    assert _first_image_ref({"outputs": {"9": {"images": []}}}) is None
