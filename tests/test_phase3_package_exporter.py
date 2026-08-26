"""Tests for portable exports of final image-prompt packages."""

import json

from phase3.image_schemas import (
    ImagePromptPackage,
    ImagePromptProject,
    ImagePromptScene,
    PromptContinuity,
)
from phase3.package_exporter import export_package, render_package


def _package() -> ImagePromptPackage:
    return ImagePromptPackage(
        project=ImagePromptProject(
            title="Five Space Facts", topic="space facts", duration_seconds=45,
            visual_style="cinematic documentary",
        ),
        narration="Venus has a surprisingly long day.",
        scenes=[
            ImagePromptScene(
                scene_id="SHORTS001", parent_scene_id="SCENE001", scene_index=1,
                duration_seconds=5.8, narration="Venus has a surprisingly long day.",
                visual_concept="Venus fills the vertical frame.",
                image_prompt="Detailed cinematic Venus image, vertical 9:16 composition.",
                negative_prompt="no text, no watermark",
                continuity=PromptContinuity(characters=[], location="Deep space", objects=[]),
            ),
        ],
    )


def test_json_export_is_machine_readable_and_preserves_schema():
    rendered = render_package(_package(), "json")

    assert json.loads(rendered)["project"]["title"] == "Five Space Facts"


def test_text_export_is_cleanly_numbered_and_copy_ready():
    rendered = render_package(_package(), "txt")

    assert "SCENE 01" in rendered
    assert "Duration: 5.8 seconds" in rendered
    assert "Image Prompt:" in rendered
    assert "Negative Prompt:" in rendered


def test_markdown_export_has_scene_sections_and_code_blocks():
    rendered = render_package(_package(), "markdown")

    assert "# Five Space Facts" in rendered
    assert "## Scene 01" in rendered
    assert rendered.count("```text") == 2


def test_export_writes_requested_format(tmp_path):
    destination = tmp_path / "prompts.txt"

    export_package(_package(), destination, "txt")

    assert destination.read_text(encoding="utf-8").startswith("Five Space Facts")
