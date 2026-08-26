"""
Tests for Phase 1's two-script-mode support (narration vs dialogue): mode
consistency, dialogue verbatim fidelity, scene coverage/ordering, and
deterministic line-ID stamping. All of these are pure functions (no LLM call
needed), so fixtures are built directly rather than loaded from disk.
"""

import pytest

from phase0.schemas import (
    StoryBible, GlobalStorySettings, CharacterBibleEntry, LocationBibleEntry, GlobalConstraints,
)
from phase1.schemas import (
    MasterScript, Meta, NarrativeStructure, Beat, Narration, Dialogue, DialogueLine, Scene,
    AudioGuidelines, EditingStyle, EmotionalBeat, SeoMetadata,
)
from phase1.validators import validate_master_script
from phase1.script_generator import _assign_line_ids

SOURCE_SCRIPT = (
    "Zip: (Laughing) Orin... Orin... come look at this!\n"
    "Orin: (Without looking up) What happened this time?\n"
    "Zip: This human watched a 30-second motivational reel... and now he thinks "
    "tomorrow his entire life is changing!\n"
)


def _story_bible() -> StoryBible:
    return StoryBible(
        settings=GlobalStorySettings(idea=SOURCE_SCRIPT),
        characters=[
            CharacterBibleEntry(character_id="CHAR001", name="Zip", role="Alien Auditor",
                                 physical_description="x", wardrobe_base="x",
                                 personality_notes="x", voice_notes="high-pitched, gleeful"),
            CharacterBibleEntry(character_id="CHAR002", name="Orin", role="Senior Auditor",
                                 physical_description="x", wardrobe_base="x",
                                 personality_notes="x", voice_notes="flat, weary monotone"),
        ],
        locations=[LocationBibleEntry(location_id="LOC001", name="Observation Deck", description="x")],
        objects=[],
        global_constraints=GlobalConstraints(),
    )


def _meta() -> Meta:
    return Meta(video_title="t", objective="o", target_audience="a", video_style="s",
                tone="t", duration_seconds=20.0, language="en")


def _common_kwargs(scenes, **overrides):
    kwargs = dict(
        meta=_meta(),
        narrative_structure=NarrativeStructure(
            framework="f", beats=[Beat(beat_name="B1", purpose="p", est_duration_seconds=20.0)]
        ),
        scenes=scenes,
        visual_consistency_notes="n",
        audio_guidelines=AudioGuidelines(music_style="m", music_reference_mood="m", sound_effects=[], mix_notes="m"),
        editing_style=EditingStyle(pacing="p", transition_types=["cut"], cut_frequency="c"),
        emotional_journey=[EmotionalBeat(point="p", emotion="e")],
        seo_metadata=SeoMetadata(title_options=["t"], description="d", tags=["t"]),
        production_notes="n",
        output_quality_requirements="q",
    )
    kwargs.update(overrides)
    return kwargs


def _scene(scene_id, **overrides):
    kwargs = dict(
        scene_id=scene_id, scene_title="s", narrative_beat="B1", est_duration_seconds=10.0,
        location_id="LOC001", character_ids=["CHAR001", "CHAR002"], object_ids=[],
        camera_style="c", camera_angles=["wide"], camera_motion=["static"], lighting="l",
        color_palette=["blue"], mood="m", visual_summary="v", continuity_notes="c",
    )
    kwargs.update(overrides)
    return Scene(**kwargs)


def _dialogue_lines():
    return [
        DialogueLine(line_id="1", speaker_character_id="CHAR001",
                     text="Orin... Orin... come look at this!", parenthetical="Laughing"),
        DialogueLine(line_id="2", speaker_character_id="CHAR002",
                     text="What happened this time?", parenthetical="Without looking up"),
        DialogueLine(line_id="3", speaker_character_id="CHAR001",
                     text="This human watched a 30-second motivational reel... and now "
                          "he thinks tomorrow his entire life is changing!"),
    ]


# ---------- narration mode: backward compatibility ----------

def test_narration_mode_is_the_default_and_passes_consistency(): 
    story_bible = _story_bible()
    scene = _scene("SCENE001", narration_segment="Two aliens observe a human.", dialogue_line_ids=[])
    script = MasterScript(**_common_kwargs(
        scenes=[scene],
        narration=Narration(full_script="Two aliens observe a human.", narration_style="wry", voice_persona="dry narrator"),
    ))
    assert script.script_mode == "narration"
    assert script.dialogue is None
    problems = validate_master_script(script, story_bible)
    assert not any("script_mode" in p for p in problems)


# ---------- mode-consistency validation ----------

def test_both_narration_and_dialogue_populated_is_invalid():
    story_bible = _story_bible()
    scene = _scene("SCENE001", narration_segment="x", dialogue_line_ids=[])
    script = MasterScript(**_common_kwargs(
        scenes=[scene],
        script_mode="narration",
        narration=Narration(full_script="x", narration_style="x", voice_persona="x"),
        dialogue=Dialogue(lines=_dialogue_lines()),
    ))
    problems = validate_master_script(script, story_bible)
    assert any("also populated" in p for p in problems)


def test_neither_narration_nor_dialogue_is_invalid():
    story_bible = _story_bible()
    scene = _scene("SCENE001", narration_segment=None, dialogue_line_ids=[])
    script = MasterScript(**_common_kwargs(scenes=[scene], script_mode="narration"))
    problems = validate_master_script(script, story_bible)
    assert any("narration is null" in p for p in problems)


# ---------- dialogue verbatim fidelity ----------

def test_verbatim_dialogue_lines_pass():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    scene = _scene("SCENE001", narration_segment=None,
                    dialogue_line_ids=[l.line_id for l in lines])
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert not any("does not appear verbatim" in p for p in problems)


def test_paraphrased_dialogue_line_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    lines[1].text = "What's going on now?"  # paraphrased, not verbatim
    scene = _scene("SCENE001", narration_segment=None,
                    dialogue_line_ids=[l.line_id for l in lines])
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("does not appear verbatim" in p for p in problems)


def test_unknown_speaker_character_id_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    lines[0].speaker_character_id = "CHAR_FAKE"
    scene = _scene("SCENE001", narration_segment=None,
                    dialogue_line_ids=[l.line_id for l in lines])
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("unknown speaker_character_id" in p for p in problems)


# ---------- scene coverage / ordering ----------

def test_scene_coverage_missing_line_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    ids = [l.line_id for l in lines]
    scene = _scene("SCENE001", narration_segment=None, dialogue_line_ids=ids[:-1])  # drop last line
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("aren't assigned to any scene" in p for p in problems)


def test_scene_coverage_duplicate_line_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    ids = [l.line_id for l in lines]
    scene1 = _scene("SCENE001", narration_segment=None, dialogue_line_ids=ids)
    scene2 = _scene("SCENE002", narration_segment=None, dialogue_line_ids=[ids[0]])  # duplicated
    script = MasterScript(**_common_kwargs(
        scenes=[scene1, scene2], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("more than one scene" in p for p in problems)


def test_scene_coverage_reordered_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    ids = [l.line_id for l in lines]
    scene = _scene("SCENE001", narration_segment=None, dialogue_line_ids=list(reversed(ids)))
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("original order" in p for p in problems)


def test_speaker_not_in_scene_character_ids_fails():
    story_bible = _story_bible()
    lines = _dialogue_lines()
    ids = [l.line_id for l in lines]
    # Scene omits CHAR001 from character_ids even though CHAR001 speaks in it.
    scene = _scene("SCENE001", narration_segment=None, dialogue_line_ids=ids, character_ids=["CHAR002"])
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    problems = validate_master_script(script, story_bible)
    assert any("isn't in the scene's character_ids" in p for p in problems)


# ---------- deterministic line-ID stamping ----------

def test_assign_line_ids_stamps_sequentially_and_remaps_scene_refs():
    lines = _dialogue_lines()
    lines[0].line_id = "whatever_the_model_wrote"
    lines[1].line_id = "L2"
    lines[2].line_id = ""
    scene = _scene("SCENE001", narration_segment=None,
                    dialogue_line_ids=["whatever_the_model_wrote", "L2"])
    script = MasterScript(**_common_kwargs(
        scenes=[scene], script_mode="dialogue", dialogue=Dialogue(lines=lines),
    ))
    _assign_line_ids(script)
    assert [l.line_id for l in script.dialogue.lines] == ["LINE001", "LINE002", "LINE003"]
    assert script.scenes[0].dialogue_line_ids == ["LINE001", "LINE002"]
