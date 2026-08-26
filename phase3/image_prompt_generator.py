"""Resolve semantic Shorts scenes into ready-to-use image-generation prompts."""

from phase0.schemas import CharacterBibleEntry, LocationBibleEntry, ObjectBibleEntry
from phase2.schemas import ShortsScene
from phase3 import image_prompts
from phase3.image_schemas import (
    ImagePromptPackage,
    ImagePromptProject,
    ImagePromptScene,
    Phase3ImageInput,
    PromptContinuity,
)
from phase3.image_validators import invalid_scene_ids, validate_image_prompt_package


def generate_image_prompts(input_data: Phase3ImageInput) -> tuple[ImagePromptPackage, list[str]]:
    """Return a deterministic, provider-neutral image-prompt package."""
    bible = input_data.story_bible
    characters: dict[str, CharacterBibleEntry] = {entry.character_id: entry for entry in bible.characters}
    locations: dict[str, LocationBibleEntry] = {entry.location_id: entry for entry in bible.locations}
    objects: dict[str, ObjectBibleEntry] = {entry.object_id: entry for entry in bible.objects}
    plan = input_data.shorts_scene_plan
    visual_style = input_data.settings.visual_style or bible.settings.style or "cinematic"
    scenes: list[ImagePromptScene] = []

    for scene in plan.scenes:
        scenes.append(_build_image_prompt_scene(
            scene, characters, locations, objects, visual_style, input_data
        ))

    narration = " ".join(scene.narration.strip() for scene in plan.scenes if scene.narration).strip()
    package = ImagePromptPackage(
        project=ImagePromptProject(
            title=plan.source_video_title,
            topic=bible.settings.idea,
            duration_seconds=plan.total_duration_seconds,
            visual_style=visual_style,
        ),
        narration=narration,
        scenes=scenes,
    )
    problems = validate_image_prompt_package(package, input_data)
    repair_scene_ids = invalid_scene_ids(problems)
    if repair_scene_ids:
        # Phase 3 has no creative inference. Correct only invalid prompt
        # renderings by rebuilding them from the unchanged source scene and
        # Story Bible, instead of giving an LLM a chance to alter facts.
        package.scenes = [
            _build_image_prompt_scene(source, characters, locations, objects, visual_style, input_data)
            if source.scene_id in repair_scene_ids else generated
            for source, generated in zip(plan.scenes, package.scenes)
        ]
        problems = validate_image_prompt_package(package, input_data)
    if problems:
        raise ValueError("Image prompt package failed validation:\n- " + "\n- ".join(problems))
    return package, []


def _build_image_prompt_scene(
    scene: ShortsScene,
    characters: dict[str, CharacterBibleEntry],
    locations: dict[str, LocationBibleEntry],
    objects: dict[str, ObjectBibleEntry],
    visual_style: str,
    input_data: Phase3ImageInput,
) -> ImagePromptScene:
    """Resolve one source scene into a complete standalone image prompt."""
    continuity = scene.continuity_state
    missing = (
        set(continuity.character_ids) - set(characters)
        or ({continuity.location_id} - set(locations))
        or set(continuity.held_objects) - set(objects)
    )
    if missing:
        raise ValueError(f"Scene {scene.scene_id} contains unresolved Story Bible IDs: {sorted(missing)}")
    resolved_characters = [characters[identifier] for identifier in continuity.character_ids]
    resolved_location = locations[continuity.location_id]
    resolved_objects = [objects[identifier] for identifier in continuity.held_objects]
    character_text = [image_prompts.render_character(entry) for entry in resolved_characters]
    location_text = image_prompts.render_location(resolved_location)
    object_text = [image_prompts.render_object(entry) for entry in resolved_objects]
    return ImagePromptScene(
        scene_id=scene.scene_id,
        parent_scene_id=scene.parent_scene_id,
        scene_index=scene.scene_index,
        duration_seconds=scene.duration_seconds,
        narration=scene.narration,
        visual_concept=scene.visual_concept,
        image_prompt=image_prompts.render_image_prompt(
            visual_style=visual_style,
            visual_concept=scene.visual_concept,
            characters=character_text,
            location=location_text,
            objects=object_text,
            mood=continuity.emotion,
            scene_index=scene.scene_index,
        ),
        negative_prompt=image_prompts.render_negative_prompt(
            has_characters=bool(resolved_characters),
            has_objects=bool(resolved_objects),
            extra_terms=input_data.settings.extra_negative_prompts,
        ),
        continuity=PromptContinuity(
            characters=[entry.name for entry in resolved_characters],
            location=resolved_location.name,
            objects=[entry.name for entry in resolved_objects],
        ),
    )
