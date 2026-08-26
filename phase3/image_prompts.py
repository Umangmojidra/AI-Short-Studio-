"""Deterministic prompt templates for provider-neutral image generation."""

from typing import Iterable

from phase0.schemas import CharacterBibleEntry, LocationBibleEntry, ObjectBibleEntry


BASE_NEGATIVE_PROMPTS = (
    "no text",
    "no typography",
    "no subtitles",
    "no watermark",
    "no logo",
    "no UI elements",
)


def _sentence(value: str) -> str:
    return value.strip().rstrip(".")


def render_character(character: CharacterBibleEntry) -> str:
    return (
        f"{character.name}, {character.role}: {_sentence(character.physical_description)}. "
        f"Wearing {_sentence(character.wardrobe_base).lower()}."
    )


def render_location(location: LocationBibleEntry) -> str:
    props = f" Visible setting details: {', '.join(location.fixed_props[:4])}." if location.fixed_props else ""
    return f"{location.name}: {_sentence(location.description)}.{props}"


def render_object(obj: ObjectBibleEntry) -> str:
    return f"{obj.name}: {_sentence(obj.description)}."


def render_image_prompt(
    *,
    visual_style: str,
    visual_concept: str,
    characters: Iterable[str],
    location: str | None,
    objects: Iterable[str],
    mood: str,
    scene_index: int,
) -> str:
    """Create a complete, generic-image-model prompt without hidden IDs."""
    character_text = " ".join(characters) or "No recurring character is visible in this scene."
    location_text = location or "A setting that supports the visual concept."
    object_text = " ".join(objects)
    composition = (
        "Place the main subject prominently in the center third of the vertical frame, "
        "with strong foreground-to-background depth and clear negative space for a clean focal point"
        if scene_index == 1
        else "Use a layered vertical composition with a clear focal subject, environmental depth, and natural leading lines"
    )
    object_clause = f" Important visible objects: {object_text}" if object_text else ""
    return (
        f"Create a production-ready {visual_style} image for a YouTube Short. "
        f"Visual concept: {_sentence(visual_concept)}. "
        f"Primary subjects: {character_text} "
        f"Environment: {location_text}{object_clause} "
        f"Composition: {composition}. "
        "Camera: cinematic vertical framing, a deliberate documentary-style perspective, "
        "natural lens depth, crisp subject separation, and a balanced foreground, midground, and background. "
        "Lighting: cinematic directional key light, subtle rim light, realistic shadows, "
        "and atmospheric depth appropriate to the environment. "
        f"Mood: {_sentence(mood) or 'focused and visually compelling'}. "
        "Detail: physically believable textures, natural materials, realistic scale, refined color grading, "
        "high detail, no empty background, and a polished editorial finish. "
        "Vertical 9:16 composition, designed for a mobile-first YouTube Short."
    )


def render_negative_prompt(
    *, has_characters: bool, has_objects: bool, extra_terms: Iterable[str]
) -> str:
    terms = list(BASE_NEGATIVE_PROMPTS)
    if has_characters:
        terms.extend(("no distorted anatomy", "no extra limbs", "no duplicate people", "no malformed faces"))
    if has_objects:
        terms.extend(("no duplicate objects", "no floating objects", "no warped props"))
    terms.extend(term.strip() for term in extra_terms if term.strip())
    unique_terms = []
    seen = set()
    for term in terms:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            unique_terms.append(term)
    return ", ".join(unique_terms)
