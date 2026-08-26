"""Tests for deterministic, provider-neutral Phase 3 image prompts."""

import copy

import pytest

from phase0.schemas import (
    CharacterBibleEntry,
    GlobalConstraints,
    GlobalStorySettings,
    LocationBibleEntry,
    ObjectBibleEntry,
    StoryBible,
)
from phase2.schemas import ContinuityState, ShortsScene, ShortsScenePlan
from phase3.image_prompt_generator import generate_image_prompts
from phase3.image_schemas import ImagePromptSettings, Phase3ImageInput
from phase3 import image_prompts


def _story_bible() -> StoryBible:
    return StoryBible(
        settings=GlobalStorySettings(idea="Why Venus is surprising", style="cinematic documentary"),
        characters=[
            CharacterBibleEntry(
                character_id="CHAR001", name="Dr. Maya Rao", role="space scientist",
                physical_description="A focused scientist with dark hair and expressive brown eyes.",
                wardrobe_base="A navy research jumpsuit with a mission patch.",
                personality_notes="Curious and composed.",
            ),
        ],
        locations=[
            LocationBibleEntry(
                location_id="LOC001", name="Orbital observatory",
                description="A glass-walled observatory suspended above Earth at night.",
                fixed_props=["glowing orbital map", "brushed-metal console"],
            ),
        ],
        objects=[
            ObjectBibleEntry(
                object_id="OBJ001", name="Venus hologram",
                description="A detailed glowing amber hologram of Venus with swirling cloud layers.",
            ),
        ],
        global_constraints=GlobalConstraints(content_constraints=["Suitable for a general audience."]),
    )


def _input_data() -> Phase3ImageInput:
    plan = ShortsScenePlan(
        source_video_title="Why Venus is surprising",
        total_duration_seconds=11.0,
        visual_style="cinematic documentary",
        scenes=[
            ShortsScene(
                scene_id="SHORTS001", parent_scene_id="SCENE001", scene_index=1,
                narrative_beat="Hook", scene_purpose="Reveal the surprising comparison.",
                duration_seconds=5.5, narration="A day on Venus lasts longer than its whole year.",
                visual_concept="A glowing Venus hologram rises in front of a scientist studying its slow rotation.",
                continuity_state=ContinuityState(
                    position="Standing beside the orbital console and studying the hologram.",
                    emotion="curious anticipation", held_objects=["OBJ001"], outfit_delta=None,
                    location_id="LOC001", character_ids=["CHAR001"],
                ),
            ),
            ShortsScene(
                scene_id="SHORTS002", parent_scene_id="SCENE002", scene_index=2,
                narrative_beat="Explanation", scene_purpose="Show the scale of the phenomenon.",
                duration_seconds=5.5, narration="Its clouds race around a world that turns incredibly slowly.",
                visual_concept="The Venus hologram fills the observatory window while its dense cloud bands swirl.",
                continuity_state=ContinuityState(
                    position="Leaning toward the hologram as it fills the window.",
                    emotion="scientific wonder", held_objects=["OBJ001"], outfit_delta=None,
                    location_id="LOC001", character_ids=["CHAR001"],
                ),
            ),
        ],
    )
    return Phase3ImageInput(
        shorts_scene_plan=plan,
        story_bible=_story_bible(),
        settings=ImagePromptSettings(extra_negative_prompts=["no inaccurate planet labels"]),
    )


def test_generates_one_detailed_vertical_image_prompt_per_scene():
    package, warnings = generate_image_prompts(_input_data())

    assert warnings == []
    assert len(package.scenes) == 2
    assert all("vertical 9:16" in scene.image_prompt.lower() for scene in package.scenes)
    assert all(len(scene.image_prompt.split()) >= 70 for scene in package.scenes)


def test_resolves_story_bible_descriptions_without_leaking_internal_ids():
    package, _ = generate_image_prompts(_input_data())
    prompt = package.scenes[0].image_prompt

    assert "Dr. Maya Rao" in prompt
    assert "Orbital observatory" in prompt
    assert "CHAR001" not in prompt
    assert "LOC001" not in prompt
    assert "OBJ001" not in prompt


def test_negative_prompt_is_context_aware_and_includes_user_terms():
    package, _ = generate_image_prompts(_input_data())
    negative_prompt = package.scenes[0].negative_prompt

    assert "no distorted anatomy" in negative_prompt
    assert "no duplicate objects" in negative_prompt
    assert "no inaccurate planet labels" in negative_prompt


def test_generation_is_deterministic():
    input_data = _input_data()
    first, _ = generate_image_prompts(input_data)
    second, _ = generate_image_prompts(copy.deepcopy(input_data))

    assert first.model_dump() == second.model_dump()


def test_unresolved_story_bible_id_fails_before_prompt_delivery():
    input_data = _input_data()
    input_data.shorts_scene_plan.scenes[0].continuity_state.character_ids = ["CHAR404"]

    with pytest.raises(ValueError, match="unresolved Story Bible IDs"):
        generate_image_prompts(input_data)


def test_correctable_scene_prompt_failure_is_rebuilt_without_changing_other_scenes(monkeypatch):
    input_data = _input_data()
    original = image_prompts.render_image_prompt
    calls = 0

    def _invalid_first_prompt(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "Too short and missing the required framing."
        return original(**kwargs)

    monkeypatch.setattr(image_prompts, "render_image_prompt", _invalid_first_prompt)
    package, _ = generate_image_prompts(input_data)

    assert calls == 3  # two initial renders, then only the failed first scene
    assert "vertical 9:16" in package.scenes[0].image_prompt.lower()
    assert "vertical 9:16" in package.scenes[1].image_prompt.lower()


def test_package_level_scene_order_failure_is_not_silently_repaired():
    input_data = _input_data()
    package, _ = generate_image_prompts(input_data)
    package.scenes.reverse()

    from phase3.image_validators import validate_image_prompt_package

    problems = validate_image_prompt_package(package, input_data)
    assert "Image prompt scenes must cover the Shorts scenes exactly once and in order" in problems
