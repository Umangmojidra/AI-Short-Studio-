"""Phase 4 orchestration: turn a Phase 3 image-prompt package into actual
image files, one per scene, then build the narration-sync manifest."""

import logging
from pathlib import Path
from typing import NamedTuple, Optional

from phase3.image_schemas import ImagePromptPackage
from phase4_images.schemas import SyncManifest
from phase4_images.sync_manifest import build_sync_manifest, export_sync_manifest
from utils.image_client import ImageClient, ImageClientError

logger = logging.getLogger("phase4-images")


class RenderResult(NamedTuple):
    manifest: SyncManifest
    manifest_paths: dict[str, Path]
    succeeded_scene_ids: list[str]
    failed_scene_ids: list[str]


def render_image_package(
    package: ImagePromptPackage,
    output_dir: Path,
    client: Optional[ImageClient] = None,
    seed_base: Optional[int] = None,
    force: bool = False,
) -> RenderResult:
    """Renders package.scenes[i].image_prompt to output_dir/scene_NN.png for
    every scene, in order. A single scene's failure (a flaky hosted API, a
    ComfyUI node error, etc.) is logged and skipped rather than aborting the
    whole batch - you get every image that could be generated, plus a clear
    list of what to retry, instead of losing completed work over one bad
    scene. Existing files are left in place (idempotent re-runs) unless
    force=True."""
    client = client or ImageClient()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths: dict[str, str] = {}
    succeeded: list[str] = []
    failed: list[str] = []

    for scene in package.scenes:
        image_path = output_dir / f"scene_{scene.scene_index:02d}.png"
        if image_path.exists() and not force:
            logger.info(f"scene {scene.scene_id}: {image_path.name} already exists, skipping (use --force to redo)")
            image_paths[scene.scene_id] = str(image_path)
            succeeded.append(scene.scene_id)
            continue

        seed = None
        if seed_base is not None:
            seed = seed_base + scene.scene_index

        try:
            result = client.generate_image(
                prompt=scene.image_prompt,
                output_path=image_path,
                negative_prompt=scene.negative_prompt,
                seed=seed,
            )
        except ImageClientError as e:
            logger.warning(f"scene {scene.scene_id}: generation failed - {e}")
            failed.append(scene.scene_id)
            continue

        logger.info(
            f"scene {scene.scene_id}: wrote {image_path.name} "
            f"via {result.get('backend')}/{result.get('model')} in {result.get('wall_time_seconds')}s"
        )
        image_paths[scene.scene_id] = str(image_path)
        succeeded.append(scene.scene_id)

    manifest = build_sync_manifest(package, image_paths, failed_scene_ids=failed)
    manifest_paths = export_sync_manifest(manifest, output_dir)

    return RenderResult(
        manifest=manifest,
        manifest_paths=manifest_paths,
        succeeded_scene_ids=succeeded,
        failed_scene_ids=failed,
    )
