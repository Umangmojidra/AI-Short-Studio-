"""
Regression tests for Phase 3's dialogue-mode support. Built from minimal
inline fixtures (no LLM call anywhere in Phase 3 - it's fully deterministic),
covering the bug caught against the real Alien Audit run: an intentionally
blank `voice_reference` in dialogue mode was wrongly flagged as a forgotten
placeholder field.
"""

import pytest

from phase0.schemas import (
    StoryBible, GlobalStorySettings, CharacterBibleEntry, LocationBibleEntry,
    ObjectBibleEntry, GlobalConstraints,
)
from phase1.schemas import Dialogue, DialogueLine
from phase2.schemas import Phase2Output, Clip, ContinuityState
from phase3.schemas import Phase3Input, VeoSettings
from phase3.video_prompt_generator import generate_video_prompts
from phase3.validators import validate_video_prompts


def _story_bible() -> StoryBible:
    return StoryBible(
        settings=GlobalStorySettings(idea="Zip: Hello! Orin: Hi."),
        characters=[
            CharacterBibleEntry(character_id="CHAR001", name="Zip", role="Alien",
                                 physical_description="A small blue alien with big eyes.",
                                 wardrobe_base="A silver bodysuit.",
                                 personality_notes="Playful.", voice_notes="high-pitched and chirpy"),
            CharacterBibleEntry(character_id="CHAR002", name="Orin", role="Alien",
                                 physical_description="A tall indigo alien.",
                                 wardrobe_base="A navy coat.",
                                 personality_notes="Deadpan.", voice_notes="deep and measured"),
        ],
        locations=[LocationBibleEntry(location_id="LOC001", name="Deck", description="A spacecraft deck.")],
        objects=[ObjectBibleEntry(object_id="OBJ001", name="Popcorn", description="Glowing popcorn.",
                                   owner_character_id="CHAR001")],
        global_constraints=GlobalConstraints(),
    )


def _dialogue_scene_plan() -> Phase2Output:
    lines = [
        DialogueLine(line_id="LINE001", speaker_character_id="CHAR001", text="Hello!", parenthetical=None),
        DialogueLine(line_id="LINE002", speaker_character_id="CHAR002", text="Hi.", parenthetical=None),
    ]
    clip1 = Clip(
        clip_id="CLIP001", parent_scene_id="SC001", clip_index_in_scene=1,
        scene_purpose="p", narrative_beat="b", est_duration_seconds=8.0,
        narration=None, dialogue_line_ids=["LINE001", "LINE002"],
        visual_summary="Zip greets Orin.",
        continuity_state=ContinuityState(
            position="standing", emotion="happy", held_objects=["OBJ001"],
            outfit_delta=None, location_id="LOC001", character_ids=["CHAR001", "CHAR002"],
        ),
        camera_notes="Wide shot.",
    )
    # A silent clip with no dialogue lines at all (mirrors the real Alien
    # Audit run's CLIP006 - a visual-only beat after the last line lands).
    clip2 = Clip(
        clip_id="CLIP002", parent_scene_id="SC001", clip_index_in_scene=2,
        scene_purpose="p", narrative_beat="b", est_duration_seconds=5.0,
        narration=None, dialogue_line_ids=[],
        visual_summary="The scene holds on both aliens in silence.",
        continuity_state=ContinuityState(
            position="standing", emotion="content", held_objects=["OBJ001"],
            outfit_delta=None, location_id="LOC001", character_ids=["CHAR001", "CHAR002"],
        ),
        camera_notes="Hold on wide shot.",
    )
    return Phase2Output(
        source_video_title="t", total_duration_seconds=13.0, target_video_model=None,
        script_mode="dialogue", video_objective="o",
        narration_voice_persona=None, narration_style=None,
        dialogue=Dialogue(lines=lines), clips=[clip1, clip2],
    )


@pytest.fixture()
def phase3_input() -> Phase3Input:
    return Phase3Input(scene_plan=_dialogue_scene_plan(), story_bible=_story_bible())


# ---------- regression: blank voice_reference wrongly flagged as placeholder ----------

def test_dialogue_mode_blank_voice_reference_is_not_flagged(phase3_input):
    output, warnings = generate_video_prompts(phase3_input)
    assert output.voice_reference == ""
    problems = validate_video_prompts(output, phase3_input)
    assert not any("voice_reference" in p for p in problems)


def test_narration_mode_blank_voice_reference_would_still_be_caught():
    """Make sure the fix didn't overcorrect: a genuinely blank voice_reference
    in NARRATION mode (where one is required) must still be caught."""
    from phase2.schemas import Phase2Output as P2Output

    narration_plan = _dialogue_scene_plan().model_copy(
        update={"script_mode": "narration", "dialogue": None}
    )
    story_bible = _story_bible()
    phase3_input = Phase3Input(scene_plan=narration_plan, story_bible=story_bible)
    output, _ = generate_video_prompts(phase3_input)
    # Force it blank as if narration_voice_persona/style were both missing,
    # simulating the "forgot to set it" case this check exists to catch.
    output.voice_reference = ""
    problems = validate_video_prompts(output, phase3_input)
    assert any("voice_reference" in p for p in problems)


# ---------- dialogue mode produces attributed, verbatim audio ----------

def test_dialogue_lines_attributed_to_correct_speaker_voice(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    clip1_prompt = next(p for p in output.prompts if p.clip_id == "CLIP001")
    assert "high-pitched and chirpy" in clip1_prompt.prompt_text
    assert "deep and measured" in clip1_prompt.prompt_text
    assert '"Hello!"' in clip1_prompt.prompt_text
    assert '"Hi."' in clip1_prompt.prompt_text


def test_silent_dialogue_clip_has_no_audio_line(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    clip2_prompt = next(p for p in output.prompts if p.clip_id == "CLIP002")
    assert clip2_prompt.audio is None


def test_full_dialogue_pipeline_passes_validation_with_no_hard_errors(phase3_input):
    output, warnings = generate_video_prompts(phase3_input)
    problems = validate_video_prompts(output, phase3_input)
    hard_errors = [p for p in problems if not p.startswith("WARNING:")]
    assert hard_errors == []
