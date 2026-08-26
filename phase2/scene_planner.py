"""
Orchestrates a single Phase 2 run: build the prompt from a Phase1 MasterScript,
call the LLM, parse and validate the resulting clip plan, retry on failure.
"""

import json

from phase2.schemas import Phase2Input, Phase2Output
from phase2 import prompts
from phase2.validators import validate_scene_plan
from utils.llm_client import LLMClient

PHASE2_OUTPUT_JSON_SCHEMA = json.dumps(Phase2Output.model_json_schema(), indent=2)


def generate_scene_plan(
    input_data: Phase2Input, client: LLMClient = None, max_retries: int = 2
) -> tuple[Phase2Output, list[str]]:
    """
    Returns (scene_plan, warnings). Raises RuntimeError if the model can't
    produce a valid plan within max_retries + 1 attempts.
    """
    client = client or LLMClient()
    user_message = prompts.build_user_message(
        input_json=input_data.model_dump_json(indent=2),
        schema_json=PHASE2_OUTPUT_JSON_SCHEMA,
    )
    messages = [{"role": "user", "content": user_message}]

    last_errors: list[str] = []
    for attempt in range(max_retries + 1):
        raw_json, raw_text = client.complete_json(prompts.SYSTEM_PROMPT, messages)
        try:
            plan = Phase2Output(**raw_json)
        except Exception as e:
            last_errors = [f"Schema validation failed: {e}"]
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": f"That wasn't valid against the schema: {e}\n"
                           "Return the corrected full JSON object. Keep the same "
                           "clip breakdown, content, and creative direction — only "
                           "fix the structural problem.",
            })
            continue

        # Deterministic pass-through, not model output: these must be word-for-word
        # identical to Phase 1's values (never paraphrased) so Phase 3 can reuse them
        # verbatim in every clip for narration voice / story-throughline consistency.
        plan.video_objective = input_data.master_script.meta.objective
        plan.script_mode = input_data.master_script.script_mode
        # Never trust the model's arithmetic here - compute it from its own
        # clips instead of asking it to self-report and cross-check the total.
        plan.total_duration_seconds = sum(c.est_duration_seconds for c in plan.clips)
        if input_data.master_script.script_mode == "dialogue":
            plan.dialogue = input_data.master_script.dialogue
            plan.narration_voice_persona = None
            plan.narration_style = None
            # LLM sometimes writes "" instead of null for a dialogue-mode
            # clip's unused narration field - coerce it so the placeholder
            # scanner doesn't flag it every retry.
            for clip in plan.clips:
                if not clip.narration:
                    clip.narration = None
        else:
            plan.narration_voice_persona = input_data.master_script.narration.voice_persona
            plan.narration_style = input_data.master_script.narration.narration_style
            plan.dialogue = None

        problems = validate_scene_plan(plan, input_data)
        hard_errors = [p for p in problems if not p.startswith("WARNING:")]
        warnings = [p for p in problems if p.startswith("WARNING:")]

        if not hard_errors:
            return plan, warnings

        last_errors = hard_errors
        hint = ""
        if any("raw ID token" in e for e in hard_errors):
            hint = (
                "\n\nSpecific hint: one or more clips wrote a raw Story Bible ID "
                "(like 'OBJ003' or 'CHAR002') as literal text inside a prose field "
                "(visual_summary, camera_notes, narration, position, emotion, etc). "
                "ID tokens belong ONLY in the dedicated reference fields — "
                "character_ids, location_id, held_objects — never inside a sentence. "
                "Rewrite the affected text in plain descriptive language instead."
            )
        elif any(
            ("dialogue_line_ids" in e and ("aren't covered" in e or "don't belong" in e
             or "more than one clip" in e or "original order" in e))
            for e in hard_errors
        ):
            hint = (
                "\n\nSpecific hint: within each scene, its clips' dialogue_line_ids "
                "must together cover exactly that scene's own dialogue_line_ids, in "
                "original order, with no line skipped, duplicated, or split across "
                "two clips. Cut between lines, never mid-line."
            )
        elif any("object_persistence" in e for e in hard_errors):
            hint = (
                "\n\nSpecific hint: an object's held_objects changed which characters "
                "hold it between two consecutive clips with no clip in between showing "
                "it being set down, handed off, or picked up. Either add that "
                "intervening handoff moment as its own clip, or keep the same holding "
                "character(s) consistent across the clips until a handoff is actually "
                "shown."
            )
        elif any("min_clip_seconds" in e for e in hard_errors):
            hint = (
                "\n\nSpecific hint: one or more clips is shorter than the required "
                "minimum clip duration. If that scene has multiple clips, merge the "
                "short one into the preceding clip in that same scene. If the scene "
                "is only one clip total (its own narrative duration is under the "
                "minimum), do NOT merge it with a different scene — instead set that "
                "single clip's est_duration_seconds to exactly min_clip_seconds and "
                "extend the depicted camera work/action to plausibly fill that "
                "duration (e.g. hold the shot longer, let the camera move complete). "
                "A clip's est_duration_seconds is production timing, not a copy of "
                "the scene's narrative duration."
            )
        messages.append({"role": "assistant", "content": raw_text})
        messages.append({
            "role": "user",
            "content": (
                "That output had these specific problems:\n- " + "\n- ".join(hard_errors) +
                hint +
                "\n\nReturn the corrected full JSON object. Keep every clip's content, "
                "narration, and creative direction exactly as they were — change ONLY "
                "what's needed to fix the problems listed above."
            ),
        })

    raise RuntimeError(
        f"Failed to generate a valid scene plan after {max_retries + 1} "
        f"attempt(s). Last errors:\n- " + "\n- ".join(last_errors)
    )