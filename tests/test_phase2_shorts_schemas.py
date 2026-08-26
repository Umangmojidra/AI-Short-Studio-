"""Contract tests for the image-based Shorts Scene Plan schema.

These tests intentionally do not call an LLM.  Phase 2 will begin generating
this contract in the next implementation step; this step establishes the
stable hand-off Phase 3 will consume for image-prompt generation.
"""

import pytest
from pydantic import ValidationError

from phase2.schemas import ContinuityState, ShortsScene, ShortsScenePlan


def _continuity_state() -> ContinuityState:
    return ContinuityState(
        position="floating beside a glowing planet",
        emotion="curious anticipation",
        held_objects=[],
        outfit_delta=None,
        location_id="LOC001",
        character_ids=["CHAR001"],
    )


def _scene(**overrides) -> ShortsScene:
    values = {
        "scene_id": "SHORTS001",
        "parent_scene_id": "SCENE001",
        "scene_index": 1,
        "narrative_beat": "Hook",
        "scene_purpose": "Open with the central surprising fact.",
        "duration_seconds": 5.8,
        "narration": "A day on Venus lasts longer than its whole year.",
        "visual_concept": "Venus dominates the vertical frame against deep space.",
        "continuity_state": _continuity_state(),
    }
    values.update(overrides)
    return ShortsScene(**values)


def test_shorts_scene_plan_defaults_to_vertical_shorts_format():
    plan = ShortsScenePlan(
        source_video_title="Five unbelievable facts about space",
        total_duration_seconds=45.0,
        scenes=[_scene()],
    )

    assert plan.aspect_ratio == "9:16"
    assert plan.script_mode == "narration"
    assert plan.scenes[0].duration_seconds == 5.8


def test_shorts_scene_keeps_story_bible_references_out_of_visual_concept():
    scene = _scene()

    assert scene.continuity_state.character_ids == ["CHAR001"]
    assert scene.continuity_state.location_id == "LOC001"
    assert "CHAR001" not in scene.visual_concept
    assert "LOC001" not in scene.visual_concept


def test_shorts_scene_plan_supports_dialogue_mode_without_narration():
    plan = ShortsScenePlan(
        source_video_title="Alien Audit",
        total_duration_seconds=30.0,
        script_mode="dialogue",
        scenes=[_scene(narration=None, dialogue_line_ids=["LINE001", "LINE002"])],
    )

    assert plan.scenes[0].narration is None
    assert plan.scenes[0].dialogue_line_ids == ["LINE001", "LINE002"]


def test_shorts_scene_plan_rejects_non_vertical_aspect_ratio():
    with pytest.raises(ValidationError, match="9:16"):
        ShortsScenePlan(
            source_video_title="Space facts",
            total_duration_seconds=30.0,
            aspect_ratio="16:9",
            scenes=[_scene()],
        )


def test_shorts_scene_rejects_invalid_duration_or_scene_order():
    with pytest.raises(ValidationError):
        _scene(duration_seconds=0)

    with pytest.raises(ValidationError):
        _scene(scene_index=0)
