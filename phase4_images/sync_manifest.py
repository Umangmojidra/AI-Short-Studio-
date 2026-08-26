"""
Build the artifacts that let a later voiceover sync to these images.

This module has no LLM call and no image-API call - it's pure arithmetic
over data Phase 3 already produced (each scene's duration_seconds and
narration, in order), plus the file paths Phase 4 wrote images to. Given
the same inputs it always produces the same output.

Three files come out of this, each read by something different downstream:
  - sync_manifest.json  - machine-readable; feed this to a video-assembly
    script (e.g. ffmpeg concat, MoviePy, CapCut import) so each image shows
    for exactly as long as its narration takes.
  - narration.srt        - standard subtitle format. Import into any video
    editor, or feed to a TTS/alignment tool that accepts SRT timing.
  - narration_script.txt - a plain, scene-numbered read-aloud script. Hand
    this to a narrator or a TTS engine one scene at a time; the per-scene
    timestamps double as a recording guide.
"""

from pathlib import Path

from phase3.image_schemas import ImagePromptPackage
from phase4_images.schemas import SyncManifest, SyncManifestScene


def build_sync_manifest(
    package: ImagePromptPackage,
    image_paths: dict[str, str],
    failed_scene_ids: list[str] | None = None,
) -> SyncManifest:
    """image_paths maps scene_id -> the image file actually written for it.
    A scene_id with no entry (generation failed) is skipped from the timed
    scene list and reported in failed_scene_ids instead, rather than
    silently shipping a manifest that points at a file that doesn't exist."""
    scenes: list[SyncManifestScene] = []
    cursor = 0.0
    for scene in package.scenes:
        image_path = image_paths.get(scene.scene_id)
        if image_path is None:
            continue
        start = cursor
        end = cursor + scene.duration_seconds
        scenes.append(SyncManifestScene(
            scene_id=scene.scene_id,
            scene_index=scene.scene_index,
            image_path=image_path,
            narration=scene.narration,
            start_seconds=round(start, 3),
            end_seconds=round(end, 3),
            duration_seconds=scene.duration_seconds,
        ))
        cursor = end

    return SyncManifest(
        title=package.project.title,
        topic=package.project.topic,
        total_duration_seconds=round(cursor, 3),
        aspect_ratio=package.project.aspect_ratio,
        scenes=scenes,
        failed_scene_ids=sorted(set(failed_scene_ids or [])),
    )


def _srt_timestamp(seconds: float) -> str:
    total_ms = round(seconds * 1000)
    hours, remainder_ms = divmod(total_ms, 3_600_000)
    minutes, remainder_ms = divmod(remainder_ms, 60_000)
    secs, ms = divmod(remainder_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(manifest: SyncManifest) -> str:
    lines = []
    for i, scene in enumerate(manifest.scenes, start=1):
        text = scene.narration or "(No narration for this scene - visual-only beat.)"
        lines.append(str(i))
        lines.append(f"{_srt_timestamp(scene.start_seconds)} --> {_srt_timestamp(scene.end_seconds)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_narration_script(manifest: SyncManifest) -> str:
    lines = [manifest.title, f"Total runtime: {manifest.total_duration_seconds:g}s", ""]
    for scene in manifest.scenes:
        lines.extend((
            f"SCENE {scene.scene_index:02d}  [{scene.start_seconds:g}s - {scene.end_seconds:g}s]"
            f"  ({scene.duration_seconds:g}s)",
            f"Image: {scene.image_path}",
            scene.narration or "(No narration for this scene - visual-only beat.)",
            "",
        ))
    if manifest.failed_scene_ids:
        lines.append(f"NOTE: image generation failed for scene(s): {', '.join(manifest.failed_scene_ids)}")
    return "\n".join(lines).rstrip() + "\n"


def export_sync_manifest(manifest: SyncManifest, output_dir: Path) -> dict[str, Path]:
    """Writes all three artifacts into output_dir. Returns their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "sync_manifest.json",
        "srt": output_dir / "narration.srt",
        "script": output_dir / "narration_script.txt",
    }
    paths["json"].write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    paths["srt"].write_text(render_srt(manifest), encoding="utf-8")
    paths["script"].write_text(render_narration_script(manifest), encoding="utf-8")
    return paths
