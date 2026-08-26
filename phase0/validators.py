"""
Post-generation validation for the Story Bible.

Pydantic already enforces shape/types when StoryBible(**data) is called.
This module adds semantic checks pydantic can't express: ID uniqueness,
placeholder sweeps, and unresolved object ownership references.
"""

from typing import List

from phase0.schemas import StoryBible
from utils.common_validators import find_placeholder_values


def validate_story_bible(bible: StoryBible) -> List[str]:
    """Return a list of human-readable problems. Empty list == passes."""
    errors: List[str] = []

    errors += _check_id_uniqueness(bible)
    errors += _check_ids_assigned(bible)
    errors += _check_object_ownership(bible)
    errors += _check_placeholders(bible)
    errors += _check_non_empty(bible)

    return errors


def _check_id_uniqueness(bible: StoryBible) -> List[str]:
    errors = []
    char_ids = [c.character_id for c in bible.characters]
    if len(char_ids) != len(set(char_ids)):
        errors.append("Duplicate character_id values found in characters[]")

    loc_ids = [l.location_id for l in bible.locations]
    if len(loc_ids) != len(set(loc_ids)):
        errors.append("Duplicate location_id values found in locations[]")

    obj_ids = [o.object_id for o in bible.objects]
    if len(obj_ids) != len(set(obj_ids)):
        errors.append("Duplicate object_id values found in objects[]")

    return errors


def _check_ids_assigned(bible: StoryBible) -> List[str]:
    errors = []
    for c in bible.characters:
        if not c.character_id:
            errors.append(f"Character '{c.name}' has no character_id assigned")
    for l in bible.locations:
        if not l.location_id:
            errors.append(f"Location '{l.name}' has no location_id assigned")
    for o in bible.objects:
        if not o.object_id:
            errors.append(f"Object '{o.name}' has no object_id assigned")
    return errors


def _check_object_ownership(bible: StoryBible) -> List[str]:
    known_char_ids = {c.character_id for c in bible.characters}
    errors = []
    for o in bible.objects:
        if o.owner_character_id and o.owner_character_id not in known_char_ids:
            errors.append(
                f"WARNING: Object '{o.name}' ({o.object_id}) has unresolved "
                f"owner_character_id '{o.owner_character_id}' (not in characters[])"
            )
    return errors


def _check_placeholders(bible: StoryBible) -> List[str]:
    return find_placeholder_values(bible.model_dump(), root_label="story_bible")


def _check_non_empty(bible: StoryBible) -> List[str]:
    errors = []
    if not bible.characters:
        errors.append("Story Bible has no characters")
    if not bible.locations:
        errors.append("Story Bible has no locations")
    return errors
