"""
Phase 3 has no LLM system prompt, because there is nothing for a model to
decide - every fact is already locked in the Story Bible and the Clip.
This module instead holds the *template rules* that phase0-2 would have
put in a natural-language SYSTEM_PROMPT, but expressed as deterministic
Python string templates so the same input always produces the same output.

STRUCTURE
Follows Google's current (2026) official Veo prompt formula:
    [Cinematography] + [Subject/Action] + [Context] + [Style & Ambiance]
plus a trailing Audio line and Negative prompt line, which is the de-facto
standard across Veo/Kling prompting guides.

DEFAULT_NEGATIVE_PROMPTS are generic artifact-avoidance terms that apply to
almost any live-action-style clip; Story Bible content_constraints and any
CLI --negative-prompt-extra values are appended on top, never replace these.
"""

from typing import List, Optional

from phase0.schemas import CharacterBibleEntry, LocationBibleEntry, ObjectBibleEntry

DEFAULT_NEGATIVE_PROMPTS: List[str] = [
    "no text overlays",
    "no watermarks",
    "no distorted or extra fingers",
    "no morphing faces",
    "no continuity errors in clothing or props",
]


def truncate_words(text: str, max_words: int) -> str:
    """Word-budget truncation rather than sentence-count truncation, because
    Story Bible fields are frequently a single long comma-heavy sentence
    (e.g. "Woman in her mid-40s with a warm, radiant face, shoulder-length
    dark hair with a few silver streaks, ..."), so cutting at the first
    period wouldn't shorten anything. Cutting mid-clause is fine here since
    prompt_text is a descriptive fragment, not prose that needs to parse as
    a full grammatical sentence."""
    words = text.replace("\n", " ").split()
    if len(words) <= max_words:
        return text.strip().rstrip(".")
    return " ".join(words[:max_words]).rstrip(",.")


def _lead_sentence(text: str, max_words: int) -> str:
    """Prefer a Story Bible field's first complete sentence over a hard
    word-count cut. Unlike the short style/voice/beat fields truncate_words()
    handles, character/location/object descriptions are written as a lead
    sentence carrying the core identifying details, followed by supporting
    detail in further sentences - cutting mid-clause (as a raw word-count
    truncation would) throws away the identity information Phase 3 exists to
    repeat, and produces a grammatically broken fragment like "...shoulder-
    length dark hair with." Falls back to comma/word-boundary truncation only
    if that first sentence alone exceeds the budget."""
    text = text.strip()
    first_sentence = text.split(". ")[0].rstrip(".").strip()
    words = first_sentence.split()
    if len(words) <= max_words:
        return first_sentence
    truncated = " ".join(words[:max_words])
    last_comma = truncated.rfind(",")
    if last_comma > len(truncated) * 0.4:
        truncated = truncated[:last_comma]
    return truncated.rstrip(",.")


def render_character_anchor(
    char: CharacterBibleEntry, outfit_delta: Optional[str], concise: bool = False
) -> str:
    """
    Self-contained identity description for one character in one clip.
    Always includes the Story Bible baseline (physical_description +
    wardrobe_base) - never just the delta - because Veo has no memory of
    earlier clips and needs the picture every single time. concise=True
    (used inside prompt_text) trims each field to its lead sentence;
    concise=False (used in the reference sheet) keeps it in full.
    """
    physical = _lead_sentence(char.physical_description, 35) if concise else char.physical_description.rstrip(".")
    outfit = _lead_sentence(char.wardrobe_base, 30) if concise else char.wardrobe_base.rstrip(".")
    if outfit_delta:
        outfit = f"{outfit} — this clip: {outfit_delta.rstrip('.')}"
    # Story Bible wardrobe_base is authored to stand alone (e.g. "A deep
    # burgundy silk saree..."), so its leading article is capitalized - but
    # here it continues the sentence "Wearing ...", so lowercase it to avoid
    # "Wearing A traditional..." reading like two sentences squished together.
    if outfit and outfit[0].isupper() and outfit.split(" ", 1)[0].lower() in ("a", "an", "the"):
        outfit = outfit[0].lower() + outfit[1:]
    return f"{char.name} ({char.role}): {physical}. Wearing {outfit}."


def render_location(loc: LocationBibleEntry, concise: bool = False) -> str:
    description = _lead_sentence(loc.description, 30) if concise else loc.description.rstrip(".")
    max_props = 3 if concise else len(loc.fixed_props)
    props = f" Set details: {', '.join(loc.fixed_props[:max_props])}." if loc.fixed_props else ""
    return f"{loc.name}: {description}.{props}"


def render_object(obj: ObjectBibleEntry, concise: bool = False) -> str:
    description = _lead_sentence(obj.description, 40) if concise else obj.description.rstrip(".")
    return f"{obj.name} ({description})"


def render_style_and_ambiance(
    visual_style_rules: List[str],
    mood: Optional[str],
    tone: Optional[str],
    style: Optional[str],
    extra_style_notes: Optional[str],
) -> str:
    parts = []
    if style:
        parts.append(style)
    if mood:
        parts.append(f"{mood} mood")
    if tone:
        parts.append(f"{tone} tone")
    # Each rule truncated to a short phrase - these are meant as style
    # anchors, not full sentences repeated verbatim in every clip.
    if visual_style_rules:
        parts.append("; ".join(truncate_words(r, 12) for r in visual_style_rules[:5]))
    if extra_style_notes:
        parts.append(extra_style_notes)
    return ", ".join(parts) if parts else "Natural cinematic lighting, true-to-life color grading."


def render_negative_prompt(extra_negative_prompts: List[str]) -> str:
    """
    Only artifact-avoidance terms belong here (things Veo should NOT render).
    Story Bible content_constraints (e.g. "must be respectful and
    family-friendly") are policy statements, not negative-prompt terms, so
    they're surfaced separately via content_guidelines rather than stuffed
    in here verbatim - a negative prompt full of prose sentences reads as
    noise to the model, not direction.
    """
    all_terms = DEFAULT_NEGATIVE_PROMPTS + list(extra_negative_prompts)
    seen = set()
    deduped = []
    for term in all_terms:
        key = term.strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(term.strip())
    return ", ".join(deduped)


def render_dialogue_line(
    speaker_name: str, voice_notes: Optional[str], parenthetical: Optional[str], text: str
) -> str:
    """
    One spoken line, attributed to its speaking character with a voice
    descriptor pulled straight from the Story Bible - same cross-clip
    consistency principle as render_voice_direction, just per-character
    instead of a single narrator.

    CRITICAL: `text` is NEVER passed through truncate_words() or
    _lead_sentence(). Dialogue is source material, already validated
    verbatim in Phase 1 - it must reach the final prompt completely
    unaltered, not trimmed or reworded.
    """
    voice_desc = voice_notes or "a natural voice consistent with this character's established identity"
    direction = f" ({parenthetical.strip()})" if parenthetical else ""
    return f'{speaker_name}, voice: {voice_desc}{direction}: "{text.strip()}"'


def render_voice_direction(voice_persona: Optional[str], narration_style: Optional[str]) -> str:
    """
    A single, word-for-word-identical voice descriptor reused in every clip's
    Audio line. Veo can't clone a voice across independent generations, but
    giving it the exact same descriptive anchor every time (age/gender/tone/
    accent, delivery style) is the text-only lever available to reduce drift -
    the same principle already used for character appearance.
    """
    if not voice_persona:
        return "Warm, neutral narrator voice, consistent across all clips"
    persona = truncate_words(voice_persona, 18)
    if narration_style:
        return f"{persona}, {truncate_words(narration_style, 8)} delivery"
    return persona


def render_narrative_context(
    logline: str, clip_position: int, total_clips: int, narrative_beat: str, scene_purpose: str
) -> str:
    """
    A short throughline anchor repeated (in condensed form) in every clip, so
    each independently-generated Veo clip is told it's one part of a single
    continuous story rather than an isolated shot - directly countering
    "these all feel like separate clips."
    """
    beat = truncate_words(narrative_beat, 8)
    purpose = truncate_words(scene_purpose, 12)
    story = truncate_words(logline, 16) if logline else "a single continuous story"
    return f"Clip {clip_position} of {total_clips} in {story}. This beat: {beat} — {purpose}."


def render_transition_guidance(prev_clip, next_clip) -> Optional[str]:
    """
    Deterministic shot-matching hint built from the actual neighboring clips'
    camera notes and continuity state - no LLM needed, this is exactly the
    resolve-and-format work Phase 3 already does. Addresses "transitions
    aren't smooth" by telling Veo how this shot should begin/end relative to
    what comes before/after it.
    """
    parts = []
    if prev_clip is not None:
        prev_pos = truncate_words(prev_clip.continuity_state.position, 10)
        parts.append(f"begin continuing the motion/framing from the prior shot ({prev_pos})")
    if next_clip is not None:
        next_pos = truncate_words(next_clip.continuity_state.position, 10)
        parts.append(f"end on a frame that leads naturally into the next shot ({next_pos})")
    if not parts:
        return None
    return "Transition: " + "; ".join(parts) + "."


def render_content_guidelines(content_constraints: List[str]) -> str:
    """A short, human-readable compliance summary shown once at the top of
    Phase3Output (not repeated in every prompt_text) so the person pasting
    prompts into Flow still sees what the Story Bible requires."""
    return " ".join(truncate_words(c, 10) + "." for c in content_constraints)


def assemble_prompt_text(
    narrative_context: str,
    cinematography: str,
    subject_and_action: str,
    scene_context: str,
    style_and_ambiance: str,
    audio: Optional[str],
    negative_prompt: Optional[str],
) -> str:
    body = (
        f"{narrative_context} {cinematography} {subject_and_action} "
        f"{scene_context} {style_and_ambiance}"
    ).strip()
    lines = [body]
    if audio:
        lines.append(f"\nAudio: {audio}")
    if negative_prompt:
        lines.append(f"\nNegative prompt: {negative_prompt}")
    return "\n".join(lines)
