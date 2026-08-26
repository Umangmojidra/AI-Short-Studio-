"""
Input/output schemas for Phase 1 (Master Script Generator).

These mirror the schemas defined in the project design doc. Pydantic gives us
free validation, JSON (de)serialization, and clear error messages when the
model's output doesn't match spec.

Phase 1 now consumes the Phase 0 Story Bible as its source of truth: static
character/location/object descriptions live ONLY in the Story Bible. Scenes
here reference those entries by ID and never redefine appearance.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from phase0.schemas import StoryBible


# ---------- INPUT ----------

class Enrichment(BaseModel):
    target_audience: Optional[str] = None
    pacing: Optional[str] = None
    realism: Optional[str] = None
    cinematic_style: Optional[str] = None
    emotional_tone: Optional[str] = None
    narration_style: Optional[str] = None
    storytelling_approach: Optional[str] = None
    production_quality: Optional[str] = None
    estimated_duration_seconds: Optional[float] = None


class Constraints(BaseModel):
    max_duration_seconds: Optional[float] = None
    target_platform: Optional[str] = None
    target_video_model: Optional[str] = None
    language: str = "en"
    brand_guidelines: Optional[str] = None


class Phase1Input(BaseModel):
    user_request: str
    story_bible: StoryBible
    script_mode: Literal["narration", "dialogue"] = "narration"
    enrichment: Enrichment = Field(default_factory=Enrichment)
    constraints: Constraints = Field(default_factory=Constraints)


# ---------- OUTPUT ----------

class Meta(BaseModel):
    video_title: str
    objective: str
    target_audience: str
    video_style: str
    tone: str
    duration_seconds: float
    language: str


class Beat(BaseModel):
    beat_name: str
    purpose: str
    est_duration_seconds: float


class NarrativeStructure(BaseModel):
    framework: str
    beats: List[Beat]


class Narration(BaseModel):
    full_script: str
    narration_style: str
    voice_persona: str


class DialogueLine(BaseModel):
    # A temporary id assigned by the LLM during generation (any format, e.g.
    # "1", "2", "3", in order) so scenes can reference specific lines within
    # the same response. Restamped into canonical "LINE001", "LINE002", ...
    # form by script_generator.py after generation (mirrors phase0's
    # character/location/object ID stamping) - the exact value the LLM uses
    # doesn't matter, only that it's unique within this response and that
    # scene.dialogue_line_ids references it correctly.
    line_id: str = ""
    speaker_character_id: str  # must reference StoryBible.characters[].character_id
    # Spoken words ONLY - preserved verbatim from the source script. Never
    # rewritten, paraphrased, condensed, or corrected. Validated against the
    # original source text in phase1/validators.py; this is source material,
    # not something this phase is allowed to author.
    text: str
    # Stage direction / performance note (e.g. "Laughing", "Without looking
    # up") kept separate from the spoken text itself.
    parenthetical: Optional[str] = None


class Dialogue(BaseModel):
    lines: List[DialogueLine]


class Scene(BaseModel):
    scene_id: str
    scene_title: str
    narrative_beat: str
    # Exactly one of these two is populated, matching MasterScript.script_mode
    # (see _check_script_mode_consistency) - narration mode uses
    # narration_segment; dialogue mode uses dialogue_line_ids instead.
    narration_segment: Optional[str] = None
    dialogue_line_ids: List[str] = Field(default_factory=list)  # ordered subset of Dialogue.lines[].line_id
    est_duration_seconds: float
    location_id: str  # references StoryBible.locations[].location_id
    character_ids: List[str]  # references StoryBible.characters[].character_id
    object_ids: List[str] = Field(default_factory=list)  # references StoryBible.objects[].object_id
    camera_style: str
    camera_angles: List[str]
    camera_motion: List[str]
    lighting: str
    color_palette: List[str]
    mood: str
    visual_summary: str
    continuity_notes: str


class AudioGuidelines(BaseModel):
    music_style: str
    music_reference_mood: str
    sound_effects: List[str]
    mix_notes: str


class EditingStyle(BaseModel):
    pacing: str
    transition_types: List[str]
    cut_frequency: str


class EmotionalBeat(BaseModel):
    point: str
    emotion: str


class SeoMetadata(BaseModel):
    title_options: List[str]
    description: str
    tags: List[str]


class MasterScript(BaseModel):
    meta: Meta
    narrative_structure: NarrativeStructure
    # Exactly one of these two is populated - see _check_script_mode_consistency.
    # script_mode defaults to "narration" so pre-existing master_script.json
    # files (from before dialogue mode existed) still load without changes.
    script_mode: Literal["narration", "dialogue"] = "narration"
    narration: Optional[Narration] = None
    dialogue: Optional[Dialogue] = None
    scenes: List[Scene]
    visual_consistency_notes: str
    audio_guidelines: AudioGuidelines
    editing_style: EditingStyle
    emotional_journey: List[EmotionalBeat]
    seo_metadata: SeoMetadata
    production_notes: str
    output_quality_requirements: str
