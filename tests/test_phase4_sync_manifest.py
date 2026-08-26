"""Tests for the deterministic narration-sync manifest (no image/LLM calls)."""

from phase3.image_schemas import ImagePromptPackage, ImagePromptProject, ImagePromptScene, PromptContinuity
from phase4_images.sync_manifest import build_sync_manifest, render_narration_script, render_srt


def _package() -> ImagePromptPackage:
    return ImagePromptPackage(
        project=ImagePromptProject(
            title="Five Space Facts", topic="space facts", duration_seconds=15.5,
            visual_style="cinematic documentary",
        ),
        narration="Venus has a surprisingly long day. Mars has the tallest volcano.",
        scenes=[
            ImagePromptScene(
                scene_id="SHORTS001", parent_scene_id="SCENE001", scene_index=1,
                duration_seconds=5.5, narration="Venus has a surprisingly long day.",
                visual_concept="Venus fills the vertical frame.",
                image_prompt="Detailed cinematic Venus image, vertical 9:16 composition, lots of detail here.",
                negative_prompt="no text, no watermark",
                continuity=PromptContinuity(characters=[], location="Deep space", objects=[]),
            ),
            ImagePromptScene(
                scene_id="SHORTS002", parent_scene_id="SCENE002", scene_index=2,
                duration_seconds=10.0, narration="Mars has the tallest volcano.",
                visual_concept="Olympus Mons towers over the Martian landscape.",
                image_prompt="Detailed cinematic Mars image, vertical 9:16 composition, lots of detail here.",
                negative_prompt="no text, no watermark",
                continuity=PromptContinuity(characters=[], location="Mars surface", objects=[]),
            ),
        ],
    )


def test_scenes_get_contiguous_non_overlapping_timestamps():
    manifest = build_sync_manifest(_package(), {"SHORTS001": "images/scene_01.png", "SHORTS002": "images/scene_02.png"})

    assert manifest.scenes[0].start_seconds == 0.0
    assert manifest.scenes[0].end_seconds == 5.5
    assert manifest.scenes[1].start_seconds == 5.5
    assert manifest.scenes[1].end_seconds == 15.5
    assert manifest.total_duration_seconds == 15.5


def test_failed_scene_is_excluded_from_timeline_and_reported():
    manifest = build_sync_manifest(_package(), {"SHORTS001": "images/scene_01.png"}, failed_scene_ids=["SHORTS002"])

    assert [s.scene_id for s in manifest.scenes] == ["SHORTS001"]
    assert manifest.failed_scene_ids == ["SHORTS002"]
    # Total duration reflects only what actually got rendered, not the
    # original plan's total - a manifest should never claim a runtime for
    # images that don't exist.
    assert manifest.total_duration_seconds == 5.5


def test_manifest_build_is_deterministic():
    package = _package()
    paths = {"SHORTS001": "images/scene_01.png", "SHORTS002": "images/scene_02.png"}

    first = build_sync_manifest(package, paths)
    second = build_sync_manifest(package, paths)

    assert first.model_dump() == second.model_dump()


def test_srt_uses_standard_timestamp_format_and_sequential_cues():
    manifest = build_sync_manifest(_package(), {"SHORTS001": "images/scene_01.png", "SHORTS002": "images/scene_02.png"})

    srt = render_srt(manifest)

    assert "1\n00:00:00,000 --> 00:00:05,500\nVenus has a surprisingly long day." in srt
    assert "2\n00:00:05,500 --> 00:00:15,500\nMars has the tallest volcano." in srt


def test_narration_script_includes_scene_timing_and_image_reference():
    manifest = build_sync_manifest(_package(), {"SHORTS001": "images/scene_01.png", "SHORTS002": "images/scene_02.png"})

    script = render_narration_script(manifest)

    assert "SCENE 01" in script
    assert "images/scene_01.png" in script
    assert "Venus has a surprisingly long day." in script
    assert "5.5s - 15.5s" in script


def test_narration_script_notes_failed_scenes():
    manifest = build_sync_manifest(_package(), {"SHORTS001": "images/scene_01.png"}, failed_scene_ids=["SHORTS002"])

    script = render_narration_script(manifest)

    assert "failed for scene(s): SHORTS002" in script
