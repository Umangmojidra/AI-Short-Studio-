"""Phase 2 orchestration for semantic, image-based Shorts scenes."""

import json

from phase2 import shorts_prompts
from phase2.schemas import ShortsScenePlan, ShortsScenePlanInput
from phase2.shorts_validators import validate_shorts_scene_plan
from utils.llm_client import LLMClient


SHORTS_SCENE_PLAN_JSON_SCHEMA = json.dumps(ShortsScenePlan.model_json_schema(), indent=2)


def generate_shorts_scene_plan(
    input_data: ShortsScenePlanInput, client: LLMClient = None, max_retries: int = 2
) -> tuple[ShortsScenePlan, list[str]]:
    """Generate semantic Shorts scenes and retry only schema/validation defects."""
    client = client or LLMClient()
    messages = [{
        "role": "user",
        "content": shorts_prompts.build_user_message(
            input_data.model_dump_json(indent=2), SHORTS_SCENE_PLAN_JSON_SCHEMA
        ),
    }]
    last_errors: list[str] = []

    for _attempt in range(max_retries + 1):
        raw_json, raw_text = client.complete_json(shorts_prompts.SYSTEM_PROMPT, messages)
        try:
            plan = ShortsScenePlan(**raw_json)
        except Exception as error:
            last_errors = [f"Schema validation failed: {error}"]
        else:
            _apply_master_script_passthrough(plan, input_data)
            problems = validate_shorts_scene_plan(plan, input_data)
            hard_errors = [problem for problem in problems if not problem.startswith("WARNING:")]
            warnings = [problem for problem in problems if problem.startswith("WARNING:")]
            if not hard_errors:
                return plan, warnings
            last_errors = hard_errors

        messages.extend((
            {"role": "assistant", "content": raw_text},
            {
                "role": "user",
                "content": (
                    "Correct only these validation problems and return the full JSON object:\n- "
                    + "\n- ".join(last_errors)
                ),
            },
        ))

    raise RuntimeError(
        "Failed to generate a valid Shorts Scene Plan after "
        f"{max_retries + 1} attempt(s). Last errors:\n- " + "\n- ".join(last_errors)
    )


def _apply_master_script_passthrough(
    plan: ShortsScenePlan, input_data: ShortsScenePlanInput
) -> None:
    """Overwrite values the model must not paraphrase or calculate itself."""
    script = input_data.master_script
    plan.script_mode = script.script_mode
    plan.video_objective = script.meta.objective
    plan.total_duration_seconds = sum(scene.duration_seconds for scene in plan.scenes)
    if script.script_mode == "dialogue":
        plan.dialogue = script.dialogue
        plan.narration_voice_persona = None
        plan.narration_style = None
        for scene in plan.scenes:
            if not scene.narration:
                scene.narration = None
    else:
        plan.dialogue = None
        plan.narration_voice_persona = script.narration.voice_persona
        plan.narration_style = script.narration.narration_style
