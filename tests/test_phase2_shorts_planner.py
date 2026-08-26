"""Tests for Phase 2's semantic Shorts planner, without external LLM calls."""

import json
from pathlib import Path

from phase0.schemas import StoryBible
from phase1.schemas import MasterScript
from phase2.schemas import ShortsScenePlanInput
from phase2.shorts_scene_planner import generate_shorts_scene_plan
from phase2.shorts_validators import validate_shorts_scene_plan


FIXTURES = Path(__file__).parent.parent / "outputs" / "generate1"


class _FakeClient:
    def __init__(self, response: dict):
        self.response = response
        self.calls = 0

    def complete_json(self, _system_prompt, _messages):
        self.calls += 1
        return self.response, json.dumps(self.response)


def _input_data() -> ShortsScenePlanInput:
    story_bible = StoryBible(**json.loads((FIXTURES / "generate1_story_bible.json").read_text()))
    master_script = MasterScript(**json.loads((FIXTURES / "generate1_master_script.json").read_text()))
    return ShortsScenePlanInput(master_script=master_script, story_bible=story_bible)


def _valid_response(input_data: ShortsScenePlanInput) -> dict:
    scenes = []
    for index, source_scene in enumerate(input_data.master_script.scenes, start=1):
        scenes.append({
            "scene_id": f"SHORTS{index:03d}",
            "parent_scene_id": source_scene.scene_id,
            "scene_index": index,
            "narrative_beat": source_scene.narrative_beat,
            "scene_purpose": source_scene.scene_title,
            "duration_seconds": source_scene.est_duration_seconds,
            "narration": source_scene.narration_segment,
            "dialogue_line_ids": [],
            "visual_concept": source_scene.visual_summary,
            "continuity_state": {
                "position": "The subjects continue the scene's central action.",
                "emotion": source_scene.mood,
                "held_objects": source_scene.object_ids,
                "outfit_delta": None,
                "location_id": source_scene.location_id,
                "character_ids": source_scene.character_ids,
            },
        })
    return {
        "source_video_title": input_data.master_script.meta.video_title,
        "total_duration_seconds": 1,
        "aspect_ratio": "9:16",
        "visual_style": "cinematic",
        "script_mode": "dialogue",
        "video_objective": "model text that must be overwritten",
        "narration_voice_persona": "model text that must be overwritten",
        "narration_style": "model text that must be overwritten",
        "dialogue": None,
        "scenes": scenes,
    }


def test_planner_generates_semantic_scenes_and_applies_deterministic_passthrough():
    input_data = _input_data()
    client = _FakeClient(_valid_response(input_data))

    plan, warnings = generate_shorts_scene_plan(input_data, client=client)

    assert client.calls == 1
    assert warnings == []
    assert plan.script_mode == "narration"
    assert plan.video_objective == input_data.master_script.meta.objective
    assert plan.narration_voice_persona == input_data.master_script.narration.voice_persona
    assert plan.total_duration_seconds == sum(scene.duration_seconds for scene in plan.scenes)
    assert [scene.parent_scene_id for scene in plan.scenes] == [
        scene.scene_id for scene in input_data.master_script.scenes
    ]


def test_shorts_validator_rejects_raw_story_bible_ids_in_visual_prose():
    input_data = _input_data()
    client = _FakeClient(_valid_response(input_data))
    plan, _ = generate_shorts_scene_plan(input_data, client=client)
    plan.scenes[0].visual_concept += " CHAR001 enters the frame."

    problems = validate_shorts_scene_plan(plan, input_data)

    assert any("visual_concept contains raw ID token" in problem for problem in problems)


def test_shorts_validator_requires_every_source_scene_to_be_represented():
    input_data = _input_data()
    response = _valid_response(input_data)
    response["scenes"].pop()
    client = _FakeClient(response)

    try:
        generate_shorts_scene_plan(input_data, client=client, max_retries=0)
    except RuntimeError as error:
        assert "have no Shorts scenes" in str(error)
    else:
        raise AssertionError("Expected missing source-scene coverage to fail validation")
