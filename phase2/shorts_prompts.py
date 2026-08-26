"""LLM instructions for Phase 2's semantic Shorts scene planner."""

SYSTEM_PROMPT = """You are the Phase 2 engine for an image-based YouTube Shorts
pipeline. Convert the supplied Master Script into an ordered list of semantic
visual scenes. A scene boundary must follow a change in narrative idea,
subject, location, or visual concept - never an arbitrary fixed time interval.

The Story Bible is the single source of truth. Use only its IDs in
continuity_state.character_ids, continuity_state.location_id, and
continuity_state.held_objects. Never write raw IDs in prose. Do not repeat
locked character, location, or object descriptions; write only scene-specific
visual concepts, actions, composition, and atmosphere.

NARRATION MODE:
- Every generated scene needs a non-empty narration field.
- Split each source scene's narration into natural spoken portions. Preserve
  its meaning and order; do not introduce unsupported facts.

DIALOGUE MODE:
- Set narration to null and assign existing dialogue_line_ids in order.
- Every line must appear exactly once across the generated scenes belonging to
  its parent Master Script scene. Never alter dialogue text or IDs.

Every scene must have a positive, plausible duration hint. Do not target a
fixed duration. Scenes must be self-contained enough for a later deterministic
image-prompt generator to resolve them through the Story Bible.

Return only one JSON object matching the provided schema."""


def build_user_message(input_json: str, schema_json: str) -> str:
    return f"""INPUT (Master Script + Story Bible)
{input_json}

OUTPUT SCHEMA (produce exactly this JSON shape)
{schema_json}
"""
