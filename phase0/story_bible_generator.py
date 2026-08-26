"""
Orchestrates a single Phase 0 run: build the prompt, call the LLM, parse the
draft, deterministically assign immutable IDs, resolve name-based object
ownership references to IDs, validate, and retry once if validation fails.

ID assignment is intentionally NOT left to the LLM: IDs are stamped on by
this module after parsing so every ID in the Story Bible is guaranteed
unique and stable, regardless of what the model returns.
"""

import json

from phase0.schemas import Phase0Input, StoryBible
from phase0 import prompts
from phase0.validators import validate_story_bible
from utils.llm_client import LLMClient

STORY_BIBLE_JSON_SCHEMA = json.dumps(StoryBible.model_json_schema(), indent=2)


def _assign_ids(bible: StoryBible) -> StoryBible:
    """Stamp deterministic, immutable IDs and resolve object ownership by name."""
    name_to_char_id = {}
    for i, c in enumerate(bible.characters, start=1):
        c.character_id = f"CHAR{i:03d}"
        name_to_char_id[c.name.strip().lower()] = c.character_id

    for i, l in enumerate(bible.locations, start=1):
        l.location_id = f"LOC{i:03d}"

    for i, o in enumerate(bible.objects, start=1):
        o.object_id = f"OBJ{i:03d}"
        if o.owner_character_id:
            resolved = name_to_char_id.get(o.owner_character_id.strip().lower())
            o.owner_character_id = resolved  # None if unresolved

    return bible


def generate_story_bible(
    input_data: Phase0Input, client: LLMClient = None, max_retries: int = 2
) -> tuple[StoryBible, list[str]]:
    """
    Returns (story_bible, warnings). Raises RuntimeError if the model can't
    produce a valid Story Bible within max_retries + 1 attempts.
    """
    client = client or LLMClient()
    user_message = prompts.build_user_message(
        input_json=input_data.model_dump_json(indent=2),
        schema_json=STORY_BIBLE_JSON_SCHEMA,
    )
    messages = [{"role": "user", "content": user_message}]

    last_errors: list[str] = []
    for attempt in range(max_retries + 1):
        raw_json, raw_text = client.complete_json(prompts.SYSTEM_PROMPT, messages)
        try:
            bible = StoryBible(**raw_json)
        except Exception as e:
            last_errors = [f"Schema validation failed: {e}"]
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": f"That wasn't valid against the schema: {e}\n"
                           "Return the corrected full JSON object. Keep the same "
                           "characters, locations, objects, and creative direction — "
                           "only fix the structural problem.",
            })
            continue

        bible = _assign_ids(bible)
        problems = validate_story_bible(bible)
        hard_errors = [p for p in problems if not p.startswith("WARNING:")]
        warnings = [p for p in problems if p.startswith("WARNING:")]

        if not hard_errors:
            return bible, warnings

        last_errors = hard_errors
        messages.append({"role": "assistant", "content": raw_text})
        messages.append({
            "role": "user",
            "content": (
                "That output had these specific problems:\n- " + "\n- ".join(hard_errors) +
                "\n\nReturn the corrected full JSON object. Keep the same characters, "
                "locations, objects, and every other creative decision exactly as "
                "they were — change ONLY what's needed to fix the problems listed above. "
                "Leave all *_id fields blank as instructed."
            ),
        })

    raise RuntimeError(
        f"Failed to generate a valid Story Bible after {max_retries + 1} "
        f"attempt(s). Last errors:\n- " + "\n- ".join(last_errors)
    )
