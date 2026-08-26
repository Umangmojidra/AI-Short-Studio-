"""
Input/output schemas for Phase 3 (Video Prompt Generator).

Unlike Phase 0-2, Phase 3 is deterministic: every fact it needs (character
appearance, location, objects, continuity state) already exists in the
Story Bible and the Phase 2 Clip. There is nothing to invent, only IDs to
resolve and text to assemble in the target video model's prompt syntax.
So there is no LLM call and no ANTHROPIC_API_KEY requirement here.

Because AI video models generate each clip independently (no memory of
prior clips), every VideoPrompt.prompt_text is fully self-contained: it
always carries the complete resolved character/location description, never
just a delta, so pasting clip 5 into the web UI on its own still produces
a consistent character.
"""

from typing import List, Optional
from pydantic import BaseModel, Field

from phase0.schemas import StoryBible
from phase2.schemas import Phase2Output


# ---------- INPUT ----------

class VeoSettings(BaseModel):
    """Rendering/format knobs. These don't change the resolved facts, only
    how the final prompt text is framed."""
    aspect_ratio: str = "16:9"
    resolution: Optional[str] = None  # e.g. "1080p", "4K" - omit if not relevant
    include_audio: bool = True  # append an Audio: line (dialogue/SFX/ambience)
    # NARRATION MODE ONLY: whether the narrator's voiceover should be framed as
    # spoken on-camera dialogue vs. off-camera ambient narration. Renamed from
    # the old `include_dialogue` to avoid colliding with the unrelated
    # narration-vs-dialogue SCRIPT MODE concept (Phase2Output.script_mode) -
    # this flag has no effect at all in dialogue mode, where every line is
    # already attributed to a specific speaking character regardless.
    narration_as_dialogue: bool = True
    extra_negative_prompts: List[str] = Field(default_factory=list)
    extra_style_notes: Optional[str] = None  # e.g. "match Veo 3.1 8-second clip limit"


class Phase3Input(BaseModel):
    scene_plan: Phase2Output
    story_bible: StoryBible
    target_video_model: str = "veo"
    veo_settings: VeoSettings = Field(default_factory=VeoSettings)


# ---------- OUTPUT ----------

class CharacterReference(BaseModel):
    """One-time reference sheet entry so the user can sanity-check the
    resolved identity being repeated into every clip. Not itself pasted
    into Veo - the full text lives inline in each VideoPrompt instead."""
    character_id: str
    name: str
    anchor_description: str  # physical_description + wardrobe_base, combined


class VideoPrompt(BaseModel):
    clip_id: str
    parent_scene_id: str
    est_duration_seconds: float

    # The building blocks (kept separate so the user/tooling can inspect or
    # tweak one section without re-deriving the rest)
    narrative_context: str  # this clip's place in the whole story - counters "feels like separate clips"
    cinematography: str  # shot type, lens, camera movement, transition guidance in/out
    subject_and_action: str  # who is in frame, full resolved appearance, what they're doing
    scene_context: str  # resolved location + relevant fixed_props/held objects
    style_and_ambiance: str  # visual style, lighting, mood, from Story Bible + settings
    audio: Optional[str] = None  # voice-consistent dialogue / narration / SFX / ambience
    negative_prompt: Optional[str] = None

    # Final camera-ready text: paste this directly into the Veo web UI.
    prompt_text: str

    continuity_notes: List[str] = Field(default_factory=list)  # warnings, not errors


class Phase3Output(BaseModel):
    source_video_title: str
    target_video_model: str
    total_duration_seconds: float
    aspect_ratio: str
    story_logline: str = ""  # one-time throughline, condensed into every clip's narrative_context
    voice_reference: str = ""  # the exact narrator voice description reused in every clip's audio line
    character_reference_sheet: List[CharacterReference]
    content_guidelines: str = ""  # from Story Bible content_constraints - shown once, not per-clip
    prompts: List[VideoPrompt]
