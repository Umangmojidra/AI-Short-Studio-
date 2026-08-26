"""
Post-generation validation for the Master Script.

Pydantic already enforces shape/types when MasterScript(**data) is called.
This module adds the semantic checks that pydantic can't express on its own:
duration budgets, cross-references against the Story Bible, mode consistency
(narration XOR dialogue), dialogue verbatim fidelity, and a placeholder-text
sweep.
"""

from typing import List

from phase0.schemas import StoryBible
from phase1.schemas import MasterScript
from utils.common_validators import find_placeholder_values

DURATION_TOLERANCE = 0.20  # ±20% — Phase 2 handles exact normalization, not Phase 1
WORDS_PER_SECOND = 2.3  # rough spoken-pace sanity check
NARRATION_TOLERANCE = 0.20  # ±20% — narration must plausibly fit the runway, not just be "close"
_PLACEHOLDER_STRINGS = {"tbd", "n/a", "na", "none", "unknown", ""}


def validate_master_script(script: MasterScript, story_bible: StoryBible) -> List[str]:
    """Return a list of human-readable problems. Empty list == passes."""
    errors: List[str] = []

    errors += _check_script_mode_consistency(script)
    errors += _check_duration_budget(script)
    errors += _check_story_bible_references(script, story_bible)
    errors += _check_beat_references(script)
    errors += _check_placeholders(script)

    if script.script_mode == "narration":
        errors += _check_every_scene_has_narration(script)
        errors += _check_narration_length(script)
    elif script.script_mode == "dialogue" and script.dialogue is not None:
        # Only run these once mode consistency itself has confirmed dialogue
        # exists - avoids a confusing pile-up of secondary errors when the
        # real problem is just "dialogue is null".
        errors += _check_dialogue_speaker_ids(script, story_bible)
        errors += _check_dialogue_verbatim(script, story_bible)
        errors += _check_dialogue_scene_coverage(script)
        errors += _check_dialogue_speakers_in_scene_character_ids(script)

    return errors


def _check_script_mode_consistency(script: MasterScript) -> List[str]:
    """Valid: narration only, or dialogue only. Invalid: both, or neither."""
    errors = []
    if script.script_mode == "narration":
        if script.narration is None:
            errors.append(
                "script_mode is 'narration' but narration is null - narration "
                "is required in this mode"
            )
        if script.dialogue is not None:
            errors.append(
                "script_mode is 'narration' but dialogue is also populated - "
                "only one script mode may be active at a time; set dialogue to null"
            )
    elif script.script_mode == "dialogue":
        if script.dialogue is None or not script.dialogue.lines:
            errors.append(
                "script_mode is 'dialogue' but dialogue is null or has no lines"
            )
        if script.narration is not None:
            errors.append(
                "script_mode is 'dialogue' but narration is also populated - "
                "only one script mode may be active at a time; set narration to null"
            )
    return errors


def _check_duration_budget(script: MasterScript) -> List[str]:
    total = sum(s.est_duration_seconds for s in script.scenes)
    target = script.meta.duration_seconds
    if target <= 0:
        return ["meta.duration_seconds must be > 0"]
    delta = abs(total - target) / target
    if delta > DURATION_TOLERANCE:
        return [
            f"Scene durations sum to {total}s, which is {delta:.0%} off the "
            f"target {target}s (tolerance is ±{DURATION_TOLERANCE:.0%})"
        ]
    return []


def _check_story_bible_references(script: MasterScript, story_bible: StoryBible) -> List[str]:
    known_char_ids = {c.character_id for c in story_bible.characters}
    known_loc_ids = {l.location_id for l in story_bible.locations}
    known_obj_ids = {o.object_id for o in story_bible.objects}

    errors = []
    for scene in script.scenes:
        if scene.location_id not in known_loc_ids:
            errors.append(
                f"Scene {scene.scene_id} references unknown location_id "
                f"'{scene.location_id}' (not in Story Bible locations[])"
            )
        for char_ref in scene.character_ids:
            if char_ref not in known_char_ids:
                errors.append(
                    f"Scene {scene.scene_id} references unknown character_id "
                    f"'{char_ref}' (not in Story Bible characters[])"
                )
        for obj_ref in scene.object_ids:
            if obj_ref not in known_obj_ids:
                errors.append(
                    f"Scene {scene.scene_id} references unknown object_id "
                    f"'{obj_ref}' (not in Story Bible objects[])"
                )
    return errors


def _check_beat_references(script: MasterScript) -> List[str]:
    known_beats = {b.beat_name for b in script.narrative_structure.beats}
    errors = []
    for scene in script.scenes:
        if scene.narrative_beat not in known_beats:
            errors.append(
                f"Scene {scene.scene_id} references unknown narrative_beat "
                f"'{scene.narrative_beat}' (not in narrative_structure.beats)"
            )
    return errors


def _check_placeholders(script: MasterScript) -> List[str]:
    return find_placeholder_values(script.model_dump(), root_label="script")


def _check_every_scene_has_narration(script: MasterScript) -> List[str]:
    """Narration-mode version of the old 'no silent scenes' rule. Needed as an
    explicit check now that narration_segment is Optional[str] - a None value
    isn't a string, so find_placeholder_values() wouldn't catch it."""
    errors = []
    for scene in script.scenes:
        seg = (scene.narration_segment or "").strip()
        if not seg or seg.lower().strip(".") in _PLACEHOLDER_STRINGS:
            errors.append(
                f"Scene {scene.scene_id} has no narration_segment - every scene "
                "needs a real spoken line in narration mode"
            )
    return errors


def _check_narration_length(script: MasterScript) -> List[str]:
    if script.narration is None:
        return []
    word_count = len(script.narration.full_script.split())
    expected_seconds = word_count / WORDS_PER_SECOND
    target = script.meta.duration_seconds
    if target <= 0:
        return []
    delta = abs(expected_seconds - target) / target
    if delta > NARRATION_TOLERANCE:
        return [
            f"narration.full_script has {word_count} words, which at natural "
            f"spoken pace (~{WORDS_PER_SECOND} words/sec) implies ~{expected_seconds:.0f}s "
            f"of voiceover — {delta:.0%} off the {target}s target (tolerance is "
            f"±{NARRATION_TOLERANCE:.0%}). Rewrite the narration to actually fit "
            f"the video's duration: aim for approximately {target * WORDS_PER_SECOND:.0f} words."
        ]
    return []


def _normalize(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _check_dialogue_speaker_ids(script: MasterScript, story_bible: StoryBible) -> List[str]:
    known_char_ids = {c.character_id for c in story_bible.characters}
    errors = []
    for i, line in enumerate(script.dialogue.lines, start=1):
        if line.speaker_character_id not in known_char_ids:
            errors.append(
                f"Dialogue line {i} ('{line.text[:40]}') has unknown "
                f"speaker_character_id '{line.speaker_character_id}' (not in "
                "Story Bible characters[])"
            )
    return errors


def _check_dialogue_verbatim(script: MasterScript, story_bible: StoryBible) -> List[str]:
    """Hard fidelity guarantee: every line's text must be an exact (whitespace-
    normalized) substring of the original source script. This is what actually
    enforces "never rewrite/paraphrase" - not just the prompt instruction."""
    source = _normalize(story_bible.settings.idea)
    errors = []
    for i, line in enumerate(script.dialogue.lines, start=1):
        normalized_line = _normalize(line.text)
        if normalized_line and normalized_line not in source:
            errors.append(
                f"Dialogue line {i} ('{line.text[:60]}') does not appear "
                "verbatim in the source script - dialogue text must be copied "
                "exactly, never rewritten, paraphrased, condensed, or corrected."
            )
    return errors


def _check_dialogue_scene_coverage(script: MasterScript) -> List[str]:
    """Every dialogue line must be assigned to exactly one scene, in original
    speaking order, across the whole script - no line skipped, duplicated, or
    reordered across scene boundaries."""
    all_line_ids = [l.line_id for l in script.dialogue.lines]
    covered: List[str] = []
    for scene in script.scenes:
        covered.extend(scene.dialogue_line_ids)

    if covered == all_line_ids:
        return []

    errors = []
    covered_set = set(covered)
    all_set = set(all_line_ids)
    missing = [lid for lid in all_line_ids if lid not in covered_set]
    extra = [lid for lid in covered if lid not in all_set]
    dupes = sorted({lid for lid in covered if covered.count(lid) > 1})
    if missing:
        errors.append(f"These dialogue line_id(s) aren't assigned to any scene: {missing}")
    if extra:
        errors.append(f"Scenes reference dialogue line_id(s) that don't exist: {sorted(set(extra))}")
    if dupes:
        errors.append(f"These dialogue line_id(s) are assigned to more than one scene: {dupes}")
    if not missing and not extra and not dupes:
        errors.append(
            "Scenes' dialogue_line_ids cover all lines but out of original "
            "order - dialogue must stay in its original spoken order across scenes."
        )
    return errors


def _check_dialogue_speakers_in_scene_character_ids(script: MasterScript) -> List[str]:
    line_by_id = {l.line_id: l for l in script.dialogue.lines}
    errors = []
    for scene in script.scenes:
        for lid in scene.dialogue_line_ids:
            line = line_by_id.get(lid)
            if line and line.speaker_character_id not in scene.character_ids:
                errors.append(
                    f"Scene {scene.scene_id} includes dialogue line '{lid}' "
                    f"spoken by '{line.speaker_character_id}', but that character "
                    "isn't in the scene's character_ids"
                )
    return errors
