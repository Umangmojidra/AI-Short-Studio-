"""
Post-generation validation for the Phase 3 video prompt set.

Unlike phase2's validators, these are all defensive checks rather than
"is the LLM's creative output good enough" checks - Phase 3 has no LLM,
so a hard error here almost always means the input scene_plan.json or
story_bible.json was hand-edited between phases and now disagrees with
itself.
"""

from typing import List

from phase0.schemas import StoryBible
from phase3.schemas import Phase3Output
from utils.common_validators import find_placeholder_values, find_id_leaks, ID_LEAK_PATTERN

MAX_RECOMMENDED_WORDS = 260  # prompting guides note long-winded prompts perform worse;
# ensemble clips with several characters will run longer than solo-subject
# shots even after condensing - this is a soft warning, not a hard error.


def validate_video_prompts(output: Phase3Output, input_data) -> List[str]:
    errors: List[str] = []
    errors += _check_coverage(output, input_data)
    errors += _check_story_bible_references(output, input_data.story_bible)
    errors += _check_id_leakage(output)
    errors += _check_total_duration(output)
    errors += _check_prompt_length(output)
    errors += _check_dialogue_fidelity(output, input_data)
    errors += _check_placeholders(output, input_data)
    return errors


def _check_placeholders(output: Phase3Output, input_data) -> List[str]:
    dump = output.model_dump()
    # content_guidelines is a one-time summary of Story Bible constraints.
    # An empty list of constraints legitimately renders as an empty string;
    # it is not an omitted prompt field and must not block otherwise valid
    # prompt packages.
    if not output.content_guidelines.strip():
        dump.pop("content_guidelines", None)
    if input_data.scene_plan.script_mode == "dialogue":
        # voice_reference describes a single narrator's voice - in dialogue
        # mode there is no single narrator (each line is attributed to its
        # own speaking character instead), so it's intentionally blank here,
        # not a forgotten field.
        dump.pop("voice_reference", None)
    return find_placeholder_values(dump, root_label="output")


def _check_coverage(output: Phase3Output, input_data) -> List[str]:
    known_clip_ids = {c.clip_id for c in input_data.scene_plan.clips}
    produced_clip_ids = {p.clip_id for p in output.prompts}
    missing = known_clip_ids - produced_clip_ids
    errors = []
    if missing:
        errors.append(f"No prompt was produced for clip(s): {sorted(missing)}")
    extra = produced_clip_ids - known_clip_ids
    if extra:
        errors.append(f"Prompts reference clip_id(s) not in the scene plan: {sorted(extra)}")
    return errors


def _check_story_bible_references(output: Phase3Output, bible: StoryBible) -> List[str]:
    known_char_ids = {c.character_id for c in bible.characters}
    errors = []
    for ref in output.character_reference_sheet:
        if ref.character_id not in known_char_ids:
            errors.append(
                f"character_reference_sheet references unknown character_id '{ref.character_id}'"
            )
    for p in output.prompts:
        for note in p.continuity_notes:
            if note.startswith("WARNING: unresolved"):
                errors.append(f"Clip {p.clip_id}: {note[len('WARNING: '):]}")
    return errors


def _check_id_leakage(output: Phase3Output) -> List[str]:
    """A raw Story Bible ID token (e.g. 'CHAR001') showing up inside the
    prose prompt_text means resolution silently failed for that field -
    Veo would be handed a meaningless token instead of a description."""
    errors = []
    for p in output.prompts:
        leaked = find_id_leaks(p.prompt_text)
        if leaked:
            errors.append(
                f"Clip {p.clip_id}: prompt_text contains unresolved ID token(s) {sorted(set(leaked))}"
            )
    return errors


def _check_dialogue_fidelity(output: Phase3Output, input_data) -> List[str]:
    """Closes the loop end-to-end: Phase 1 validated each line matches the
    source script; Phase 2 passed IDs through untouched; this confirms the
    final resolution step in Phase 3 actually placed that exact text into
    prompt_text, rather than dropping, truncating, or altering it."""
    scene_plan = input_data.scene_plan
    if scene_plan.script_mode != "dialogue" or not scene_plan.dialogue:
        return []
    line_by_id = {l.line_id: l for l in scene_plan.dialogue.lines}
    clip_by_id = {c.clip_id: c for c in scene_plan.clips}

    errors = []
    for p in output.prompts:
        clip = clip_by_id.get(p.clip_id)
        if clip is None:
            continue
        for lid in clip.dialogue_line_ids:
            line = line_by_id.get(lid)
            if line is None:
                continue
            if line.text.strip() not in p.prompt_text:
                errors.append(
                    f"Clip {p.clip_id}: dialogue line '{lid}' text does not appear "
                    "verbatim in prompt_text - resolution may have altered or dropped it"
                )
    return errors


def _check_total_duration(output: Phase3Output) -> List[str]:
    summed = sum(p.est_duration_seconds for p in output.prompts)
    if summed <= 0:
        return ["Sum of prompt durations is zero or negative"]
    delta = abs(summed - output.total_duration_seconds) / summed
    if delta > 0.10:
        return [
            f"output.total_duration_seconds ({output.total_duration_seconds}s) doesn't "
            f"match the sum of prompt durations ({summed}s) - {delta:.0%} off"
        ]
    return []


def _check_prompt_length(output: Phase3Output) -> List[str]:
    warnings = []
    for p in output.prompts:
        word_count = len(p.prompt_text.split())
        if word_count > MAX_RECOMMENDED_WORDS:
            warnings.append(
                f"WARNING: Clip {p.clip_id}'s prompt_text is {word_count} words "
                f"(recommended max ~{MAX_RECOMMENDED_WORDS}) - consider trimming "
                "scene_context or subject_and_action before pasting into Veo"
            )
    return warnings
