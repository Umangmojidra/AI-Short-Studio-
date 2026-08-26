"""Tests for phase4_images/renderer.py using a fake ImageClient - no real
HTTP, no real image bytes needed to verify the orchestration logic."""

from pathlib import Path

from phase3.image_schemas import ImagePromptPackage, ImagePromptProject, ImagePromptScene, PromptContinuity
from phase4_images.renderer import render_image_package
from utils.image_client import ImageClientError


def _package(num_scenes: int = 2) -> ImagePromptPackage:
    scenes = [
        ImagePromptScene(
            scene_id=f"SHORTS00{i}", parent_scene_id=f"SCENE00{i}", scene_index=i,
            duration_seconds=5.0, narration=f"Narration for scene {i}.",
            visual_concept=f"Visual concept {i}.",
            image_prompt=f"Detailed image prompt {i}, vertical 9:16 composition, plenty of words here to pass validation.",
            negative_prompt="no text, no watermark",
            continuity=PromptContinuity(characters=[], location=f"Location {i}", objects=[]),
        )
        for i in range(1, num_scenes + 1)
    ]
    return ImagePromptPackage(
        project=ImagePromptProject(title="Test Project", topic="test topic", duration_seconds=10.0, visual_style="cinematic"),
        narration=" ".join(s.narration for s in scenes),
        scenes=scenes,
    )


class _FakeClient:
    """Always succeeds; writes a small placeholder file so callers can
    verify output_path was actually written to."""

    backend = "fake"

    def __init__(self, fail_scene_indices=frozenset()):
        self.fail_scene_indices = fail_scene_indices
        self.calls = []

    def generate_image(self, prompt, output_path, negative_prompt="", width=None, height=None, seed=None):
        self.calls.append({"prompt": prompt, "output_path": output_path, "seed": seed})
        index = int(Path(output_path).stem.split("_")[1])
        if index in self.fail_scene_indices:
            raise ImageClientError(f"simulated failure for scene {index}", retryable=True)
        Path(output_path).write_bytes(b"fake-image-bytes")
        return {"backend": "fake", "model": "fake-model", "wall_time_seconds": 0.1}


def test_renders_one_image_per_scene_and_writes_manifest(tmp_path):
    client = _FakeClient()

    result = render_image_package(_package(2), tmp_path, client=client)

    assert (tmp_path / "scene_01.png").exists()
    assert (tmp_path / "scene_02.png").exists()
    assert result.succeeded_scene_ids == ["SHORTS001", "SHORTS002"]
    assert result.failed_scene_ids == []
    assert (tmp_path / "sync_manifest.json").exists()
    assert (tmp_path / "narration.srt").exists()
    assert (tmp_path / "narration_script.txt").exists()


def test_one_scene_failing_does_not_abort_the_batch(tmp_path):
    client = _FakeClient(fail_scene_indices={2})

    result = render_image_package(_package(3), tmp_path, client=client)

    assert result.succeeded_scene_ids == ["SHORTS001", "SHORTS003"]
    assert result.failed_scene_ids == ["SHORTS002"]
    assert (tmp_path / "scene_01.png").exists()
    assert not (tmp_path / "scene_02.png").exists()
    assert (tmp_path / "scene_03.png").exists()
    # Manifest should reflect only what actually rendered.
    assert result.manifest.failed_scene_ids == ["SHORTS002"]
    assert [s.scene_id for s in result.manifest.scenes] == ["SHORTS001", "SHORTS003"]


def test_existing_image_is_skipped_without_a_new_client_call(tmp_path):
    client = _FakeClient()
    (tmp_path / "scene_01.png").write_bytes(b"already-here")

    result = render_image_package(_package(1), tmp_path, client=client)

    assert client.calls == []  # never called for the pre-existing scene
    assert (tmp_path / "scene_01.png").read_bytes() == b"already-here"
    assert result.succeeded_scene_ids == ["SHORTS001"]


def test_force_flag_regenerates_existing_images(tmp_path):
    client = _FakeClient()
    (tmp_path / "scene_01.png").write_bytes(b"stale")

    result = render_image_package(_package(1), tmp_path, client=client, force=True)

    assert len(client.calls) == 1
    assert (tmp_path / "scene_01.png").read_bytes() == b"fake-image-bytes"
    assert result.succeeded_scene_ids == ["SHORTS001"]


def test_seed_base_offsets_by_scene_index(tmp_path):
    client = _FakeClient()

    render_image_package(_package(2), tmp_path, client=client, seed_base=1000)

    assert client.calls[0]["seed"] == 1001
    assert client.calls[1]["seed"] == 1002
