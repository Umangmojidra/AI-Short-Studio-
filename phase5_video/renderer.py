"""Create a narrated, vertical MP4 from a rendered image-prompt package."""

import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path

from phase3.image_schemas import ImagePromptPackage
from phase4_images.schemas import SyncManifest, SyncManifestScene
from phase4_images.sync_manifest import export_sync_manifest


class VideoRenderError(RuntimeError):
    """Raised when narration or final video assembly cannot complete."""


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _voice_for_package(package: ImagePromptPackage, requested_voice: str) -> str:
    """Use a matching neural voice unless the creator explicitly chose one."""
    narration = " ".join(scene.narration or "" for scene in package.scenes)
    if requested_voice == "en-US-AriaNeural" and _DEVANAGARI_RE.search(narration):
        return "hi-IN-SwaraNeural"
    return requested_voice


def _binary(name: str) -> str:
    binary = shutil.which(name)
    if not binary:
        raise VideoRenderError(f"{name} was not found on PATH. Install FFmpeg and restart the server.")
    return binary


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise VideoRenderError(result.stderr[-1_200:] or f"Command failed: {' '.join(command)}")


def _duration(path: Path) -> float:
    ffprobe = _binary("ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise VideoRenderError(f"Could not read duration for {path.name}: {result.stderr}")
    return max(float(result.stdout.strip()), 0.1)


async def _speak(text: str, output_path: Path, voice: str, rate: str) -> None:
    try:
        import edge_tts
    except ImportError as error:
        raise VideoRenderError(
            "Narration export requires edge-tts. Run `python -m pip install edge-tts`."
        ) from error
    await edge_tts.Communicate(text=text, voice=voice, rate=rate).save(str(output_path))


def render_narrated_video(
    package: ImagePromptPackage,
    image_paths: dict[str, Path],
    output_dir: Path,
    *,
    voice: str = "en-US-AriaNeural",
    rate: str = "+0%",
) -> tuple[Path, SyncManifest]:
    """Generate per-scene MP3 narration and compose a downloadable 9:16 MP4.

    Each image clip is exactly as long as its spoken narration, plus a short
    visual tail. This avoids cutting off speech and keeps the image visible
    throughout the scene's narration.
    """
    ffmpeg = _binary("ffmpeg")
    voice = _voice_for_package(package, voice)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir, clips_dir = output_dir / "audio", output_dir / "clips"
    audio_dir.mkdir(exist_ok=True)
    clips_dir.mkdir(exist_ok=True)

    timed_scenes: list[SyncManifestScene] = []
    clip_paths: list[Path] = []
    cursor = 0.0
    for scene in package.scenes:
        image_path = image_paths.get(scene.scene_id)
        narration = (scene.narration or "").strip()
        if not image_path or not image_path.exists() or not narration:
            continue
        audio_path = audio_dir / f"scene_{scene.scene_index:02d}.mp3"
        try:
            asyncio.run(_speak(narration, audio_path, voice, rate))
        except Exception as error:
            raise VideoRenderError(
                f"Narration generation failed for scene {scene.scene_index} with voice "
                f"'{voice}': {error}. Choose a voice that supports the narration language."
            ) from error
        duration = round(_duration(audio_path) + 0.35, 3)
        clip_path = clips_dir / f"scene_{scene.scene_index:02d}.mp4"
        # Slow zoom gives the otherwise static artwork a short-video feel.
        video_filter = (
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,zoompan=z='min(zoom+0.00045,1.08)':d=1:s=1080x1920:fps=30,"
            "format=yuv420p"
        )
        _run([
            ffmpeg, "-y", "-loop", "1", "-i", str(image_path), "-i", str(audio_path),
            "-t", str(duration), "-vf", video_filter, "-r", "30", "-c:v", "libx264", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(clip_path),
        ])
        start, end = cursor, cursor + duration
        timed_scenes.append(SyncManifestScene(
            scene_id=scene.scene_id, scene_index=scene.scene_index, image_path=str(image_path),
            narration=narration, start_seconds=round(start, 3), end_seconds=round(end, 3), duration_seconds=duration,
        ))
        cursor = end
        clip_paths.append(clip_path)

    if not clip_paths:
        raise VideoRenderError("No narrated scenes were available to assemble into an MP4.")

    concat_file = output_dir / "clips.txt"
    # FFmpeg resolves concat entries relative to the concat-list file. Use
    # absolute POSIX paths so Windows project-relative paths are not doubled.
    concat_file.write_text(
        "".join(f"file '{path.resolve().as_posix()}'\n" for path in clip_paths), encoding="utf-8"
    )
    video_path = output_dir / "final_short.mp4"
    _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(video_path)])

    manifest = SyncManifest(
        title=package.project.title, topic=package.project.topic, total_duration_seconds=round(cursor, 3),
        aspect_ratio=package.project.aspect_ratio, scenes=timed_scenes,
        failed_scene_ids=[scene.scene_id for scene in package.scenes if scene.scene_id not in {item.scene_id for item in timed_scenes}],
    )
    export_sync_manifest(manifest, output_dir)
    (output_dir / "video_export.json").write_text(json.dumps({"video_path": str(video_path), "voice": voice}, indent=2), encoding="utf-8")
    return video_path, manifest
