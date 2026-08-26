"""
Post-generation validation for the Phase 2 clip plan.
"""

from typing import List

from phase2.schemas import Phase2Output, Phase2Input
from utils.common_validators import find_placeholder_values, find_id_leaks
from utils.continuity_checker import check_continuity

MAX_CLIP_OVERAGE = 0.10  # clips may exceed max_clip_seconds by up to 10% before failing
TOTAL_DURATION_TOLERANCE = 0.10  # ±10% vs the sum of clip durations reported

# Prose fields only - never the dedicated ID reference fields (character_ids,
# location_id, held_objects, clip_id, parent_scene_id), where these tokens are
# expected and correct.
CLIP_PROSE_FIELDS = ["scene_purpose", "narrative_beat", "narration", "visual_summary", "camera_notes"]
CONTINUITY_PROSE_FIELDS = ["position", "emotion", "outfit_delta"]


def validate_scene_plan(plan: Phase2Output, phase2_input: Phase2Input) -> List[str]:
    errors: List[str] = []
    errors += _check_clip_durations(plan, phase2_input)
    errors += _check_total_duration(plan)
    errors += _check_scene_references(plan, phase2_input)
    errors += _check_clip_indexing(plan)
    errors += _check_story_bible_references(plan, phase2_input)
    errors += _check_continuity(plan)
    errors += _check_id_leakage(plan)
    if phase2_input.master_script.script_mode == "dialogue":
        errors += _check_dialogue_clip_coverage(plan, phase2_input)
    errors += find_placeholder_values(plan.model_dump(), root_label="plan")
    return errors


def _check_clip_durations(plan: Phase2Output, phase2_input: Phase2Input) -> List[str]:
    min_required = phase2_input.constraints.min_clip_seconds
    max_allowed = phase2_input.constraints.max_clip_seconds * (1 + MAX_CLIP_OVERAGE)
    errors = []
    for clip in plan.clips:
        if clip.est_duration_seconds <= 0:
            errors.append(f"Clip {clip.clip_id} has non-positive duration")
        elif clip.est_duration_seconds < min_required:
            errors.append(
                f"Clip {clip.clip_id} is {clip.est_duration_seconds}s, under "
                f"min_clip_seconds={min_required}s (Veo/Flow requires >= {min_required}s "
                f"per clip). Merge it into an adjacent clip in the same scene rather "
                f"than leaving a short leftover clip."
            )
        elif clip.est_duration_seconds > max_allowed:
            errors.append(
                f"Clip {clip.clip_id} is {clip.est_duration_seconds}s, exceeding "
                f"max_clip_seconds={phase2_input.constraints.max_clip_seconds}s "
                f"(+{MAX_CLIP_OVERAGE:.0%} tolerance = {max_allowed:.1f}s). Split it further."
            )
    return errors


def _check_total_duration(plan: Phase2Output) -> List[str]:
    summed = sum(c.est_duration_seconds for c in plan.clips)
    if summed <= 0:
        return ["Sum of clip durations is zero or negative"]
    delta = abs(summed - plan.total_duration_seconds) / summed
    if delta > TOTAL_DURATION_TOLERANCE:
        return [
            f"plan.total_duration_seconds ({plan.total_duration_seconds}s) doesn't "
            f"match the sum of clip durations ({summed}s) — {delta:.0%} off"
        ]
    return []


def _check_scene_references(plan: Phase2Output, phase2_input: Phase2Input) -> List[str]:
    known_scene_ids = {s.scene_id for s in phase2_input.master_script.scenes}
    errors = []
    for clip in plan.clips:
        if clip.parent_scene_id not in known_scene_ids:
            errors.append(
                f"Clip {clip.clip_id} references unknown parent_scene_id "
                f"'{clip.parent_scene_id}' (not in the source master script)"
            )
    covered = {c.parent_scene_id for c in plan.clips}
    missing = known_scene_ids - covered
    if missing:
        errors.append(
            f"These master-script scenes have no clips at all: {sorted(missing)}"
        )
    return errors


def _check_clip_indexing(plan: Phase2Output) -> List[str]:
    errors = []
    by_scene = {}
    for clip in plan.clips:
        by_scene.setdefault(clip.parent_scene_id, []).append(clip.clip_index_in_scene)
    for scene_id, indices in by_scene.items():
        expected = list(range(1, len(indices) + 1))
        if sorted(indices) != expected:
            errors.append(
                f"Scene {scene_id}'s clips have clip_index_in_scene values "
                f"{sorted(indices)}, expected a clean sequence {expected}"
            )
    return errors


def _check_story_bible_references(plan: Phase2Output, phase2_input: Phase2Input) -> List[str]:
    known_char_ids = {c.character_id for c in phase2_input.story_bible.characters}
    known_loc_ids = {l.location_id for l in phase2_input.story_bible.locations}
    known_obj_ids = {o.object_id for o in phase2_input.story_bible.objects}

    errors = []
    for clip in plan.clips:
        cs = clip.continuity_state
        if cs.location_id not in known_loc_ids:
            errors.append(
                f"Clip {clip.clip_id} continuity_state.location_id '{cs.location_id}' "
                f"is not in Story Bible locations[]"
            )
        for char_ref in cs.character_ids:
            if char_ref not in known_char_ids:
                errors.append(
                    f"Clip {clip.clip_id} continuity_state.character_ids references "
                    f"unknown character_id '{char_ref}'"
                )
        for obj_ref in cs.held_objects:
            if obj_ref not in known_obj_ids:
                errors.append(
                    f"Clip {clip.clip_id} continuity_state.held_objects references "
                    f"unknown object_id '{obj_ref}'"
                )
    return errors


def _check_id_leakage(plan: Phase2Output) -> List[str]:
    """A raw Story Bible ID token (e.g. 'OBJ003') showing up as literal text
    inside a clip's prose fields means the model over-generalized "reference
    by ID" into places it shouldn't have. Caught here (with a retry) instead
    of downstream in Phase 3, where there's no retry loop - only a hard fail."""
    errors = []
    for clip in plan.clips:
        for field in CLIP_PROSE_FIELDS:
            leaked = find_id_leaks(getattr(clip, field, "") or "")
            if leaked:
                errors.append(
                    f"Clip {clip.clip_id}.{field} contains raw ID token(s) "
                    f"{sorted(set(leaked))} as literal text - describe it in plain "
                    "language instead of writing the ID."
                )
        for field in CONTINUITY_PROSE_FIELDS:
            leaked = find_id_leaks(getattr(clip.continuity_state, field, "") or "")
            if leaked:
                errors.append(
                    f"Clip {clip.clip_id}.continuity_state.{field} contains raw ID "
                    f"token(s) {sorted(set(leaked))} as literal text - describe it in "
                    "plain language instead of writing the ID."
                )
    return errors


def _check_dialogue_clip_coverage(plan: Phase2Output, phase2_input: Phase2Input) -> List[str]:
    """Within each scene, its clips' dialogue_line_ids (in clip_index_in_scene
    order) must together exactly equal that scene's own dialogue_line_ids -
    same partition-check pattern as phase1's script-level coverage check, one
    level down. A scene's dialogue lines must never be skipped, duplicated,
    reordered, or silently dropped when it gets split into multiple clips."""
    scene_dialogue_ids = {s.scene_id: s.dialogue_line_ids for s in phase2_input.master_script.scenes}
    known_line_ids = {l.line_id for l in phase2_input.master_script.dialogue.lines} \
        if phase2_input.master_script.dialogue else set()

    clips_by_scene: dict = {}
    for clip in plan.clips:
        clips_by_scene.setdefault(clip.parent_scene_id, []).append(clip)

    errors = []
    for clip in plan.clips:
        for lid in clip.dialogue_line_ids:
            if lid not in known_line_ids:
                errors.append(
                    f"Clip {clip.clip_id}.dialogue_line_ids references unknown "
                    f"dialogue line_id '{lid}' (not in the source dialogue)"
                )

    for scene_id, expected in scene_dialogue_ids.items():
        clips = sorted(clips_by_scene.get(scene_id, []), key=lambda c: c.clip_index_in_scene)
        actual = [lid for c in clips for lid in c.dialogue_line_ids]
        if actual == expected:
            continue
        expected_set, actual_set = set(expected), set(actual)
        missing = [lid for lid in expected if lid not in actual_set]
        extra = [lid for lid in actual if lid not in expected_set]
        dupes = sorted({lid for lid in actual if actual.count(lid) > 1})
        if missing:
            errors.append(
                f"Scene {scene_id}: dialogue_line_ids {missing} aren't covered by any of its clips"
            )
        if extra:
            errors.append(
                f"Scene {scene_id}: clips reference dialogue_line_ids {sorted(set(extra))} "
                "that don't belong to this scene"
            )
        if dupes:
            errors.append(
                f"Scene {scene_id}: dialogue_line_ids {dupes} appear in more than one clip"
            )
        if not missing and not extra and not dupes:
            errors.append(
                f"Scene {scene_id}: its clips cover all dialogue lines but out of "
                "original order - dialogue must stay in original spoken order across clips"
            )
    return errors


def _check_continuity(plan: Phase2Output) -> List[str]:
    """Runs the deterministic, rule-based continuity checker (no LLM)."""
    issues = check_continuity(plan.clips)
    errors = []
    for issue in issues:
        prefix = "" if issue["severity"] == "error" else "WARNING: "
        errors.append(f"{prefix}[{issue['code']}] {issue['message']}")
    return errors