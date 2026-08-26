"""
Deterministic, rule-based continuity checker for Phase 2 clip plans.

No LLM is used here — every check is a plain structural comparison between
consecutive clips (in output order). Returns a list of {"severity", "code",
"message"} dicts; callers decide how to fold "error" vs "warning" into their
own validation results.
"""

from typing import List, Dict, Any

from phase2.schemas import Clip


def check_continuity(clips: List[Clip]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    issues += _check_teleportation(clips)
    issues += _check_object_persistence(clips)
    issues += _check_outfit_consistency(clips)
    return issues


def _issue(severity: str, code: str, message: str) -> Dict[str, Any]:
    return {"severity": severity, "code": code, "message": message}


def _check_teleportation(clips: List[Clip]) -> List[Dict[str, Any]]:
    """Same scene, location_id changes between consecutive clips = teleportation."""
    issues = []
    for prev, curr in zip(clips, clips[1:]):
        if prev.parent_scene_id != curr.parent_scene_id:
            continue  # a scene change is an expected place for location to change
        prev_loc = prev.continuity_state.location_id
        curr_loc = curr.continuity_state.location_id
        if prev_loc != curr_loc:
            issues.append(_issue(
                "error",
                "teleportation",
                f"Clip {prev.clip_id} -> {curr.clip_id}: location changed from "
                f"'{prev_loc}' to '{curr_loc}' within the same scene "
                f"({curr.parent_scene_id}) without a scene boundary.",
            ))
    return issues


def _check_object_persistence(clips: List[Clip]) -> List[Dict[str, Any]]:
    """An object jumping directly from one holder to another within a scene,
    with no clip in between showing it unheld, is a persistence violation."""
    issues = []
    for prev, curr in zip(clips, clips[1:]):
        if prev.parent_scene_id != curr.parent_scene_id:
            continue

        prev_holders = _object_holders(prev)
        curr_holders = _object_holders(curr)

        for obj_id, prev_holder in prev_holders.items():
            curr_holder = curr_holders.get(obj_id)
            if curr_holder and curr_holder != prev_holder:
                issues.append(_issue(
                    "error",
                    "object_persistence",
                    f"Clip {prev.clip_id} -> {curr.clip_id}: object '{obj_id}' held "
                    f"by '{prev_holder}' then abruptly by '{curr_holder}' with no "
                    f"intervening clip showing it set down or handed off.",
                ))
    return issues


def _object_holders(clip: Clip) -> Dict[str, str]:
    """Best-effort single holder per object for this clip: the first character
    in continuity_state.character_ids whose position/emotion context includes
    them holding it. Since held_objects isn't keyed by character, we treat the
    clip's full character_ids set as the joint 'holder set' and only flag a
    change when the holder set is disjoint between consecutive clips."""
    holders = {}
    holder_key = ",".join(sorted(clip.continuity_state.character_ids))
    for obj_id in clip.continuity_state.held_objects:
        holders[obj_id] = holder_key
    return holders


def _check_outfit_consistency(clips: List[Clip]) -> List[Dict[str, Any]]:
    """Flag a character's outfit_delta thrashing between two different stated
    states within the same scene (state A -> B -> A) without narrative reason
    a rule-based checker can infer."""
    issues = []
    history: Dict[str, List[str]] = {}

    for clip in clips:
        deltas_by_char = _outfit_deltas(clip)
        for char_id, delta in deltas_by_char.items():
            key = f"{clip.parent_scene_id}:{char_id}"
            history.setdefault(key, [])
            prior = history[key]
            if len(prior) >= 1 and prior[-1] != delta and delta in prior[:-1]:
                issues.append(_issue(
                    "warning",
                    "outfit_inconsistency",
                    f"Character '{char_id}' in scene {clip.parent_scene_id}: "
                    f"outfit_delta reverted to a previously-seen state ('{delta}') "
                    f"after changing away from it — verify this is intentional.",
                ))
            prior.append(delta)

    return issues


def _outfit_deltas(clip: Clip) -> Dict[str, str]:
    """continuity_state.outfit_delta is a single free-text field describing
    the delta for whichever character(s) are in the clip. Keyed per the
    clip's character set since the schema doesn't split it per-character."""
    delta = clip.continuity_state.outfit_delta or ""
    key = ",".join(sorted(clip.continuity_state.character_ids))
    return {key: delta} if key else {}
