"""
Tests for Phase 2's ID-leakage validator (utils.common_validators.find_id_leaks
applied to Phase 2 clip prose fields). validate_scene_plan is pure (no LLM
call), so these exercise it directly against the project's real fixture
outputs plus deliberately-injected leaks.
"""

import json
from pathlib import Path

import pytest

from phase0.schemas import StoryBible
from phase1.schemas import MasterScript
from phase2.schemas import Phase2Input, Phase2Output, ChunkConstraints
from phase2.validators import validate_scene_plan

# Example outputs are organized by project.  Keep Phase 2's integration
# fixtures together so each artifact belongs to the same pipeline run.
FIXTURES = Path(__file__).parent.parent / "outputs" / "generate1"


@pytest.fixture(scope="module")
def story_bible() -> StoryBible:
    return StoryBible(**json.loads((FIXTURES / "generate1_story_bible.json").read_text()))


@pytest.fixture(scope="module")
def master_script() -> MasterScript:
    return MasterScript(**json.loads((FIXTURES / "generate1_master_script.json").read_text()))


@pytest.fixture(scope="module")
def scene_plan() -> Phase2Output:
    return Phase2Output(**json.loads((FIXTURES / "generate1_scene_plan.json").read_text()))


@pytest.fixture()
def phase2_input(master_script, story_bible) -> Phase2Input:
    return Phase2Input(
        master_script=master_script,
        story_bible=story_bible,
        constraints=ChunkConstraints(),
    )


def _id_leak_problems(problems):
    return [p for p in problems if "raw ID token" in p]


# ---------- no false positives against real data ----------

def test_real_fixture_has_no_id_leaks(scene_plan, phase2_input):
    """The existing good sample output must not trip the new check - a false
    positive here would mean the detector is too aggressive."""
    problems = validate_scene_plan(scene_plan, phase2_input)
    assert _id_leak_problems(problems) == []


def test_legitimate_id_reference_fields_are_not_flagged(scene_plan, phase2_input):
    """character_ids / location_id / held_objects legitimately hold raw IDs -
    the detector must never flag those dedicated reference fields."""
    problems = validate_scene_plan(scene_plan, phase2_input)
    assert not any("character_ids" in p and "raw ID token" in p for p in problems)
    assert not any("location_id" in p and "raw ID token" in p for p in problems)
    assert not any("held_objects" in p and "raw ID token" in p for p in problems)


# ---------- detection actually works ----------

def test_detects_leak_in_visual_summary(scene_plan, phase2_input):
    corrupted = scene_plan.model_copy(deep=True)
    corrupted.clips[0].visual_summary += " She picks up OBJ003 from the table."
    problems = validate_scene_plan(corrupted, phase2_input)
    leaks = _id_leak_problems(problems)
    assert leaks, "expected an id-leak problem to be reported"
    assert corrupted.clips[0].clip_id in leaks[0]
    assert "visual_summary" in leaks[0]
    assert "OBJ003" in leaks[0]


def test_detects_leak_in_camera_notes(scene_plan, phase2_input):
    corrupted = scene_plan.model_copy(deep=True)
    corrupted.clips[0].camera_notes += " Push in toward CHAR002."
    problems = validate_scene_plan(corrupted, phase2_input)
    leaks = _id_leak_problems(problems)
    assert any("camera_notes" in p and "CHAR002" in p for p in leaks)


def test_detects_leak_in_continuity_state_position(scene_plan, phase2_input):
    corrupted = scene_plan.model_copy(deep=True)
    corrupted.clips[0].continuity_state.position += " standing near LOC002"
    problems = validate_scene_plan(corrupted, phase2_input)
    leaks = _id_leak_problems(problems)
    assert any("continuity_state.position" in p and "LOC002" in p for p in leaks)


def test_detects_leak_in_continuity_state_outfit_delta(scene_plan, phase2_input):
    corrupted = scene_plan.model_copy(deep=True)
    corrupted.clips[0].continuity_state.outfit_delta = "holding OBJ005 in one hand"
    problems = validate_scene_plan(corrupted, phase2_input)
    leaks = _id_leak_problems(problems)
    assert any("outfit_delta" in p and "OBJ005" in p for p in leaks)


def test_multiple_leaked_tokens_in_one_field_all_reported(scene_plan, phase2_input):
    corrupted = scene_plan.model_copy(deep=True)
    corrupted.clips[0].narration += " CHAR001 hands the beaker OBJ003 to CHAR002."
    problems = validate_scene_plan(corrupted, phase2_input)
    leaks = _id_leak_problems(problems)
    assert leaks
    assert "CHAR001" in leaks[0] and "CHAR002" in leaks[0] and "OBJ003" in leaks[0]
