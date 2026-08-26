"""
Orchestrates a single Phase 1 run: build the prompt, call the LLM, parse and
validate the result, and retry once if validation fails.
"""

import json

from phase1.schemas import Phase1Input, MasterScript
from phase1 import prompts
from phase1.validators import validate_master_script
from utils.llm_client import LLMClient

MASTER_SCRIPT_JSON_SCHEMA = json.dumps(MasterScript.model_json_schema(), indent=2)


def _assign_line_ids(script: MasterScript) -> None:
    """Stamp deterministic, immutable dialogue line IDs (mirrors phase0's
    character/location/object ID stamping in _assign_ids) and remap every
    scene's dialogue_line_ids from the LLM's own temporary IDs (e.g. "1",
    "2", ...) to these stamped ones, based on original list order. The LLM
    is only trusted to keep its own temporary IDs distinct within a single
    response (needed so scenes can reference specific lines at all); the
    canonical LINE001/LINE002/... format is never trusted from the model."""
    if script.dialogue is None:
        return
    old_to_new = {}
    for i, line in enumerate(script.dialogue.lines, start=1):
        new_id = f"LINE{i:03d}"
        if line.line_id:
            old_to_new[line.line_id] = new_id
        line.line_id = new_id
    for scene in script.scenes:
        scene.dialogue_line_ids = [old_to_new.get(lid, lid) for lid in scene.dialogue_line_ids]


def generate_master_script(
    input_data: Phase1Input, client: LLMClient = None, max_retries: int = 2
) -> tuple[MasterScript, list[str]]:
    """
    Returns (master_script, warnings). Raises RuntimeError if the model
    can't produce a valid script within max_retries + 1 attempts.
    """
    client = client or LLMClient()
    user_message = prompts.build_user_message(
        input_json=input_data.model_dump_json(indent=2),
        schema_json=MASTER_SCRIPT_JSON_SCHEMA,
    )
    messages = [{"role": "user", "content": user_message}]

    last_errors: list[str] = []
    for attempt in range(max_retries + 1):
        try:
            raw_json, raw_text = client.complete_json(prompts.SYSTEM_PROMPT, messages)
        except ValueError as error:
            # Provider JSON modes can still occasionally return almost-valid
            # JSON (commonly an unquoted title/tag string). Treat this like
            # any other recoverable generation defect and let the model retry
            # rather than aborting the complete web pipeline.
            last_errors = [f"JSON parsing failed: {error}"]
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. Regenerate the COMPLETE "
                    "object from scratch. Every string value, including every item in "
                    "arrays such as seo_metadata.title_options and tags, MUST be enclosed "
                    "in double quotes. Do not emit markdown or explanatory text."
                ),
            })
            continue
        try:
            script = MasterScript(**raw_json)
        except Exception as e:
            last_errors = [f"Schema validation failed: {e}"]
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": f"That wasn't valid against the schema: {e}\n"
                           "Return the corrected full JSON object. Keep the same "
                           "story, characters, title, and creative direction — "
                           "only fix the structural problem.",
            })
            continue

        # Stamp deterministic line IDs (and remap scene references to them)
        # before validation - line_id is a label, not content, so it's safe
        # to always overwrite regardless of what the LLM produced.
        _assign_line_ids(script)

        problems = validate_master_script(script, input_data.story_bible)
        hard_errors = [p for p in problems if not p.startswith("WARNING:")]
        warnings = [p for p in problems if p.startswith("WARNING:")]

        if not hard_errors:
            return script, warnings

        last_errors = hard_errors
        hint = ""
        if any("narration_segment" in e for e in hard_errors):
            hint = (
                "\n\nSpecific hint: a narration_segment was left empty or placeholder. "
                "This format has no silent scenes — every scene needs a real spoken "
                "line, even for a visual/reaction beat. Write a short bridging or "
                "reflective line for it instead of leaving it blank."
            )
        elif any("does not appear verbatim" in e for e in hard_errors):
            hint = (
                "\n\nSpecific hint: one or more dialogue lines were altered from the "
                "source script. Dialogue text must be copied EXACTLY, character-for-"
                "character, from the original script - fix the wording to match the "
                "source precisely. Do not improve, condense, or correct it."
            )
        elif any("narration.full_script has" in e for e in hard_errors):
            target_words = round(input_data.constraints.max_duration_seconds * 2.3) if input_data.constraints.max_duration_seconds else 104
            hint = (
                f"\n\nSpecific timing correction: rewrite `narration.full_script` to about "
                f"{target_words} words (not more than ±4). Rewrite each scene's "
                "narration_segment to match its portion of that concise narration. "
                "Keep the story beats, but remove unnecessary adjectives, repetition, "
                "and visual-direction phrases from the spoken words."
            )
        elif any(
            ("aren't assigned to any scene" in e or "don't exist" in e
             or "more than one scene" in e or "original order" in e)
            for e in hard_errors
        ):
            hint = (
                "\n\nSpecific hint: every dialogue line must be assigned to exactly "
                "one scene, in its original spoken order, with no line skipped, "
                "duplicated, or reordered across scenes."
            )
        messages.append({"role": "assistant", "content": raw_text})
        messages.append({
            "role": "user",
            "content": (
                "That output had these specific problems:\n- " + "\n- ".join(hard_errors) +
                hint +
                "\n\nReturn the corrected full JSON object. Keep the same story, "
                "title, characters, tone, and every other creative decision exactly "
                "as they were — change ONLY what's needed to fix the problems listed above."
            ),
        })

    raise RuntimeError(
        f"Failed to generate a valid master script after {max_retries + 1} "
        f"attempt(s). Last errors:\n- " + "\n- ".join(last_errors)
    )
