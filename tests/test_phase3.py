"""
Tests for Phase 3 (Video Prompt Generator). Uses the project's real
outputs/story_bible.json and outputs/scene_plan.json as fixtures rather than
hand-built minimal ones, since the whole point of Phase 3 is resolving IDs
that only make sense in relation to each other.
"""

import copy
import json
from pathlib import Path

import pytest

from phase0.schemas import StoryBible
from phase2.schemas import Phase2Output
from phase3.schemas import Phase3Input, VeoSettings
from phase3.video_prompt_generator import generate_video_prompts
from phase3 import prompts as p3prompts
from phase3.validators import validate_video_prompts

# Example outputs are organized by project.  Use one complete narration-mode
# run so Story Bible and scene-plan IDs always come from the same source.
FIXTURES = Path(__file__).parent.parent / "outputs" / "generate1"


@pytest.fixture(scope="module")
def story_bible() -> StoryBible:
    return StoryBible(**json.loads((FIXTURES / "generate1_story_bible.json").read_text()))


@pytest.fixture(scope="module")
def scene_plan() -> Phase2Output:
    return Phase2Output(**json.loads((FIXTURES / "generate1_scene_plan.json").read_text()))


@pytest.fixture()
def phase3_input(story_bible, scene_plan) -> Phase3Input:
    return Phase3Input(scene_plan=scene_plan, story_bible=story_bible)


# ---------- end-to-end ----------

def test_generates_one_prompt_per_clip(phase3_input):
    output, warnings = generate_video_prompts(phase3_input)
    assert len(output.prompts) == len(phase3_input.scene_plan.clips)
    assert {p.clip_id for p in output.prompts} == {c.clip_id for c in phase3_input.scene_plan.clips}


def test_output_is_deterministic(phase3_input):
    """No LLM involved - same input must always produce the same output."""
    out1, _ = generate_video_prompts(phase3_input)
    out2, _ = generate_video_prompts(copy.deepcopy(phase3_input))
    assert out1.model_dump() == out2.model_dump()


def test_total_duration_matches_scene_plan(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    assert output.total_duration_seconds == phase3_input.scene_plan.total_duration_seconds


def test_character_reference_sheet_covers_every_character_used_in_clips(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    used_ids = {cid for c in phase3_input.scene_plan.clips for cid in c.continuity_state.character_ids}
    ref_ids = {ref.character_id for ref in output.character_reference_sheet}
    assert used_ids == ref_ids


def test_prompt_text_contains_no_raw_ids(phase3_input):
    from phase3.validators import ID_LEAK_PATTERN
    output, _ = generate_video_prompts(phase3_input)
    for prompt in output.prompts:
        assert not ID_LEAK_PATTERN.findall(prompt.prompt_text), (
            f"{prompt.clip_id} prompt_text leaked a raw Story Bible ID"
        )


def test_full_pipeline_passes_validation_with_no_hard_errors(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    problems = validate_video_prompts(output, phase3_input)
    hard_errors = [p for p in problems if not p.startswith("WARNING:")]
    assert hard_errors == []


# ---------- resolution correctness ----------

def test_character_description_is_resolved_not_left_as_id(phase3_input, story_bible):
    output, _ = generate_video_prompts(phase3_input)
    first_char = story_bible.characters[0]
    matching = [p for p in output.prompts if any(
        first_char.character_id == cid
        for c in phase3_input.scene_plan.clips if c.clip_id == p.clip_id
        for cid in c.continuity_state.character_ids
    )]
    assert matching, "fixture should have at least one clip featuring the first character"
    assert first_char.name in matching[0].subject_and_action


def test_outfit_delta_is_appended_not_replacing_baseline_wardrobe(story_bible):
    char = story_bible.characters[0]
    anchor = p3prompts.render_character_anchor(char, outfit_delta="sleeves rolled up", concise=True)
    assert "sleeves rolled up" in anchor
    # baseline wardrobe words should still be present (at least the first word)
    assert char.wardrobe_base.split()[0].lower() in anchor.lower() or char.wardrobe_base.split(",")[0].split()[0].lower() in anchor.lower()


def test_content_guidelines_reflects_story_bible_constraints(phase3_input, story_bible):
    output, _ = generate_video_prompts(phase3_input)
    if story_bible.global_constraints.content_constraints:
        assert output.content_guidelines != ""


# ---------- defensive / data-integrity checks ----------

def test_unresolved_character_id_raises(phase3_input):
    corrupted = copy.deepcopy(phase3_input)
    corrupted.scene_plan.clips[0].continuity_state.character_ids = ["CHAR_DOES_NOT_EXIST"]
    with pytest.raises(ValueError):
        generate_video_prompts(corrupted)


def test_unresolved_location_id_raises(phase3_input):
    corrupted = copy.deepcopy(phase3_input)
    corrupted.scene_plan.clips[0].continuity_state.location_id = "LOC_DOES_NOT_EXIST"
    with pytest.raises(ValueError):
        generate_video_prompts(corrupted)


# ---------- template helpers ----------

def test_truncate_words_shortens_long_text():
    long_text = " ".join(["word"] * 50)
    result = p3prompts.truncate_words(long_text, 10)
    assert len(result.split()) == 10


def test_truncate_words_leaves_short_text_untouched():
    short_text = "a short phrase"
    assert p3prompts.truncate_words(short_text, 10) == short_text


def test_negative_prompt_dedupes_case_insensitively():
    result = p3prompts.render_negative_prompt(extra_negative_prompts=["No Watermarks", "no watermarks"])
    assert result.lower().count("no watermarks") == 1


def test_negative_prompt_no_longer_contains_policy_prose():
    """Regression guard: content_constraints (affirmative policy statements)
    must never end up inside the negative prompt - they read as noise."""
    result = p3prompts.render_negative_prompt(extra_negative_prompts=[])
    assert "must be" not in result.lower()


# ---------- CLI-level settings plumbing ----------

def test_no_audio_setting_omits_audio_line(story_bible, scene_plan):
    input_data = Phase3Input(
        scene_plan=scene_plan, story_bible=story_bible,
        veo_settings=VeoSettings(include_audio=False),
    )
    output, _ = generate_video_prompts(input_data)
    assert all(p.audio is None for p in output.prompts)
    assert all("Audio:" not in p.prompt_text for p in output.prompts)


def test_aspect_ratio_flows_through_to_output(story_bible, scene_plan):
    input_data = Phase3Input(
        scene_plan=scene_plan, story_bible=story_bible,
        veo_settings=VeoSettings(aspect_ratio="9:16"),
    )
    output, _ = generate_video_prompts(input_data)
    assert output.aspect_ratio == "9:16"


# ---------- voice / narrative / transition consistency ----------

def test_voice_reference_identical_across_every_clip(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    for prompt in output.prompts:
        if prompt.audio:
            assert output.voice_reference in prompt.audio


def test_voice_falls_back_gracefully_when_narration_voice_persona_missing(story_bible, scene_plan):
    scene_plan_no_voice = scene_plan.model_copy(deep=True)
    scene_plan_no_voice.narration_voice_persona = None
    scene_plan_no_voice.narration_style = None
    input_data = Phase3Input(scene_plan=scene_plan_no_voice, story_bible=story_bible)
    output, _ = generate_video_prompts(input_data)
    assert output.voice_reference  # never empty, even without source data


def test_every_clip_has_narrative_context_mentioning_its_position(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    total = len(output.prompts)
    for i, prompt in enumerate(output.prompts, start=1):
        assert f"Clip {i} of {total}" in prompt.narrative_context
        assert prompt.narrative_context in prompt.prompt_text


def test_middle_clips_get_transition_guidance_both_directions(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    if len(output.prompts) >= 3:
        middle = output.prompts[1]
        assert "Transition:" in middle.cinematography
        assert "prior shot" in middle.cinematography
        assert "next shot" in middle.cinematography


def test_first_clip_has_no_prior_shot_reference(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    first = output.prompts[0]
    assert "prior shot" not in first.cinematography


def test_last_clip_has_no_next_shot_reference(phase3_input):
    output, _ = generate_video_prompts(phase3_input)
    last = output.prompts[-1]
    assert "next shot" not in last.cinematography


def test_story_logline_falls_back_to_title_when_objective_missing(story_bible, scene_plan):
    scene_plan_no_objective = scene_plan.model_copy(deep=True)
    scene_plan_no_objective.video_objective = None
    input_data = Phase3Input(scene_plan=scene_plan_no_objective, story_bible=story_bible)
    output, _ = generate_video_prompts(input_data)
    assert output.story_logline == scene_plan.source_video_title


# ---------- regression: multi-character outfit_delta misattribution ----------

def test_shared_outfit_delta_not_duplicated_across_every_character(phase3_input):
    """
    Regression guard: continuity_state.outfit_delta is ONE shared field, but
    when a clip has multiple characters, Phase 2 packs deltas for all of them
    into that single string. Each individual character's wardrobe line must
    NOT contain the full combined blob (that would make Priya's description
    claim Ananya's and Arjun's wardrobe changes too) - it should appear once,
    as a separate shared note.
    """
    output, _ = generate_video_prompts(phase3_input)
    for prompt in output.prompts:
        if prompt.subject_and_action.count("This clip's wardrobe notes:") > 1:
            pytest.fail(f"{prompt.clip_id}: wardrobe note duplicated across characters")


def test_single_character_clip_gets_delta_folded_into_its_own_anchor(story_bible):
    """With exactly one character in a clip, the delta IS unambiguous and can
    be folded directly into that character's own wardrobe line."""
    char = story_bible.characters[0]
    anchor = p3prompts.render_character_anchor(char, outfit_delta="hat removed", concise=True)
    assert "hat removed" in anchor


# ---------- regression: broken mid-clause truncation ----------

def test_concise_character_anchor_is_not_cut_mid_clause(story_bible):
    """Regression guard: a prior bug hard-truncated physical_description /
    wardrobe_base at a fixed word count regardless of sentence boundaries,
    producing grammatically broken fragments like '...shoulder-length dark
    hair with.' Concise mode must still end at a real word/clause boundary,
    never mid-phrase on a dangling preposition or article."""
    char = story_bible.characters[0]
    anchor = p3prompts.render_character_anchor(char, outfit_delta=None, concise=True)
    dangling_endings = (" with.", " and.", " a.", " the.", " of.", " in.", " on.")
    assert not anchor.endswith(dangling_endings), f"anchor ends mid-clause: {anchor!r}"


def test_concise_location_is_not_cut_mid_clause(story_bible):
    loc = story_bible.locations[0]
    rendered = p3prompts.render_location(loc, concise=True)
    dangling_endings = (" with.", " and.", " a.", " the.", " of.", " in.", " on.")
    assert not rendered.split(" Set details:")[0].endswith(dangling_endings), (
        f"location description ends mid-clause: {rendered!r}"
    )


def test_concise_object_is_not_cut_mid_clause(story_bible):
    for obj in story_bible.objects:
        rendered = p3prompts.render_object(obj, concise=True)
        assert not rendered.rstrip(")").endswith((" with", " and", " in", " of", " on")), (
            f"object description ends mid-clause: {rendered!r}"
        )


def test_no_double_periods_in_full_character_anchor(story_bible):
    """Regression guard: Story Bible fields already end with '.', and the
    template used to append another unconditionally, producing '..'."""
    char = story_bible.characters[0]
    anchor = p3prompts.render_character_anchor(char, outfit_delta=None, concise=False)
    assert ".." not in anchor, f"double period found: {anchor!r}"


def test_wardrobe_leading_article_is_lowercased_after_wearing(story_bible):
    """Regression guard: 'Wearing A traditional...' read like two sentences
    squished together because wardrobe_base is authored to stand alone with
    a capitalized leading article."""
    char = story_bible.characters[0]
    anchor = p3prompts.render_character_anchor(char, outfit_delta=None, concise=True)
    assert "Wearing A " not in anchor
    assert "Wearing An " not in anchor
