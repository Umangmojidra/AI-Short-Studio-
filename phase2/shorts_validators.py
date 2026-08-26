"""Semantic validation for the image-based Shorts Scene Plan."""

from phase2.schemas import ShortsScenePlan, ShortsScenePlanInput
from utils.common_validators import find_id_leaks, find_placeholder_values


_PROSE_FIELDS = ("narration", "narrative_beat", "scene_purpose", "visual_concept")
_CONTINUITY_PROSE_FIELDS = ("position", "emotion", "outfit_delta")


def validate_shorts_scene_plan(
    plan: ShortsScenePlan, input_data: ShortsScenePlanInput
) -> list[str]:
    """Return hard errors and warnings for a semantic Shorts plan."""
    errors: list[str] = []
    errors += _check_total_duration(plan)
    errors += _check_scene_coverage_and_order(plan, input_data)
    errors += _check_story_bible_references(plan, input_data)
    errors += _check_mode_content(plan, input_data)
    errors += _check_id_leakage(plan)
    errors += find_placeholder_values(plan.model_dump(), root_label="shorts_plan")
    return errors


def _check_total_duration(plan: ShortsScenePlan) -> list[str]:
    total = sum(scene.duration_seconds for scene in plan.scenes)
    if not total:
        return ["Shorts Scene Plan contains no positive scene durations"]
    if abs(total - plan.total_duration_seconds) / total > 0.10:
        return [
            f"plan.total_duration_seconds ({plan.total_duration_seconds}s) does not "
            f"match the sum of scene durations ({total}s)"
        ]
    return []


def _check_scene_coverage_and_order(
    plan: ShortsScenePlan, input_data: ShortsScenePlanInput
) -> list[str]:
    errors: list[str] = []
    source_scene_ids = [scene.scene_id for scene in input_data.master_script.scenes]
    parents = [scene.parent_scene_id for scene in plan.scenes]
    unknown = sorted(set(parents) - set(source_scene_ids))
    if unknown:
        errors.append(f"Shorts scenes reference unknown parent_scene_id values: {unknown}")
    missing = [scene_id for scene_id in source_scene_ids if scene_id not in parents]
    if missing:
        errors.append(f"Master Script scenes have no Shorts scenes: {missing}")
    indices = [scene.scene_index for scene in plan.scenes]
    expected_indices = list(range(1, len(plan.scenes) + 1))
    if indices != expected_indices:
        errors.append(
            f"scene_index values must be ordered and contiguous: got {indices}, "
            f"expected {expected_indices}"
        )
    parent_order = [source_scene_ids.index(parent) for parent in parents if parent in source_scene_ids]
    if parent_order != sorted(parent_order):
        errors.append("Shorts scenes are out of Master Script scene order")
    if len({scene.scene_id for scene in plan.scenes}) != len(plan.scenes):
        errors.append("Duplicate scene_id values found in Shorts Scene Plan")
    return errors


def _check_story_bible_references(
    plan: ShortsScenePlan, input_data: ShortsScenePlanInput
) -> list[str]:
    known_characters = {entry.character_id for entry in input_data.story_bible.characters}
    known_locations = {entry.location_id for entry in input_data.story_bible.locations}
    known_objects = {entry.object_id for entry in input_data.story_bible.objects}
    errors: list[str] = []
    for scene in plan.scenes:
        continuity = scene.continuity_state
        if continuity.location_id not in known_locations:
            errors.append(f"Scene {scene.scene_id} references an unknown location_id")
        unknown_characters = set(continuity.character_ids) - known_characters
        if unknown_characters:
            errors.append(f"Scene {scene.scene_id} references unknown character_ids: {sorted(unknown_characters)}")
        unknown_objects = set(continuity.held_objects) - known_objects
        if unknown_objects:
            errors.append(f"Scene {scene.scene_id} references unknown object_ids: {sorted(unknown_objects)}")
    return errors


def _check_mode_content(plan: ShortsScenePlan, input_data: ShortsScenePlanInput) -> list[str]:
    errors: list[str] = []
    script = input_data.master_script
    if plan.script_mode != script.script_mode:
        errors.append("plan.script_mode must match the source Master Script")
        return errors
    if plan.script_mode == "narration":
        for scene in plan.scenes:
            if not (scene.narration or "").strip():
                errors.append(f"Scene {scene.scene_id} has no narration in narration mode")
            if scene.dialogue_line_ids:
                errors.append(f"Scene {scene.scene_id} has dialogue_line_ids in narration mode")
        return errors

    known_lines = [line.line_id for line in script.dialogue.lines] if script.dialogue else []
    for scene in plan.scenes:
        if scene.narration is not None:
            errors.append(f"Scene {scene.scene_id} has narration in dialogue mode")
    actual_lines = [line_id for scene in plan.scenes for line_id in scene.dialogue_line_ids]
    if actual_lines != known_lines:
        errors.append("Dialogue line IDs must be covered exactly once and in original order")
    return errors


def _check_id_leakage(plan: ShortsScenePlan) -> list[str]:
    errors: list[str] = []
    for scene in plan.scenes:
        for field in _PROSE_FIELDS:
            leaked = find_id_leaks(getattr(scene, field) or "")
            if leaked:
                errors.append(f"Scene {scene.scene_id}.{field} contains raw ID token(s): {sorted(set(leaked))}")
        for field in _CONTINUITY_PROSE_FIELDS:
            leaked = find_id_leaks(getattr(scene.continuity_state, field) or "")
            if leaked:
                errors.append(
                    f"Scene {scene.scene_id}.continuity_state.{field} contains raw ID token(s): "
                    f"{sorted(set(leaked))}"
                )
    return errors
