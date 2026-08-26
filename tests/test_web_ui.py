"""Lightweight contract checks for the standalone Step 7 web UI."""

from pathlib import Path


WEB_ROOT = Path(__file__).parent.parent / "web"


def test_main_screen_has_the_required_simple_creation_controls():
    page = (WEB_ROOT / "index.html").read_text(encoding="utf-8")

    assert 'id="topic"' in page
    assert 'id="information"' in page
    assert 'required></textarea>' not in page
    assert 'name="duration"' in page
    assert 'id="visual-style"' in page
    assert "Generate your Short" in page
    assert 'name="llm-provider"' in page
    assert "Local Qwen3" in page
    assert "Gemini API" in page
    assert "Other API" in page
    assert 'value="gemini-3.5-flash-lite"' in page


def test_ui_has_progress_and_storyboard_result_surfaces():
    page = (WEB_ROOT / "index.html").read_text(encoding="utf-8")

    assert 'id="progress-view"' in page
    assert "Researching topic" in page
    assert 'id="results-view"' in page
    assert 'id="copy-all"' in page


def test_client_calls_only_the_local_generation_api_not_an_image_or_video_api():
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")

    assert "fetch('/api/generate'" in script
    assert "image generation" not in script.lower()
    assert "llm_provider:provider" in script
