"""Defensive validation for Phase 3's deterministic image-prompt output."""

from phase3.image_schemas import ImagePromptPackage, Phase3ImageInput
from utils.common_validators import find_id_leaks, find_placeholder_values


MIN_PROMPT_WORDS = 70


def validate_image_prompt_package(
    package: ImagePromptPackage, input_data: Phase3ImageInput
) -> list[str]:
    errors: list[str] = []
    source_scenes = input_data.shorts_scene_plan.scenes
    package_scenes = package.scenes
    source_ids = [scene.scene_id for scene in source_scenes]
    output_ids = [scene.scene_id for scene in package_scenes]
    if output_ids != source_ids:
        errors.append("Image prompt scenes must cover the Shorts scenes exactly once and in order")
    for scene in package_scenes:
        if "vertical 9:16" not in scene.image_prompt.lower():
            errors.append(f"Scene {scene.scene_id} image_prompt is missing vertical 9:16 framing")
        if len(scene.image_prompt.split()) < MIN_PROMPT_WORDS:
            errors.append(f"Scene {scene.scene_id} image_prompt is insufficiently detailed")
        if not scene.negative_prompt.strip():
            errors.append(f"Scene {scene.scene_id} has no negative_prompt")
        leaked = find_id_leaks(scene.image_prompt)
        if leaked:
            errors.append(f"Scene {scene.scene_id} image_prompt contains raw ID token(s): {sorted(set(leaked))}")
    dump = package.model_dump()
    if not package.narration.strip():
        dump.pop("narration", None)
    errors += find_placeholder_values(dump, root_label="image_prompt_package")
    return errors


def invalid_scene_ids(errors: list[str]) -> set[str]:
    """Return scene IDs implicated in errors a prompt rebuild can repair."""
    return {
        error.split(maxsplit=2)[1]
        for error in errors
        if error.startswith("Scene ")
    }
