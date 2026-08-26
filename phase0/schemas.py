"""
Input/output schemas for Phase 0 (Story Bible Generator).

The Story Bible is the single source of truth for the entire pipeline.
Every character, location, and object gets an immutable unique ID here.
Downstream phases (1 and 2) reference these IDs and must never redefine
or regenerate the descriptions living in this file's models.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ---------- INPUT ----------

class GlobalStorySettings(BaseModel):
    idea: str
    genre: Optional[str] = None
    style: Optional[str] = None
    animation_style: Optional[str] = None
    target_audience: Optional[str] = None
    mood: Optional[str] = None
    tone: Optional[str] = None
    voice_gender: Optional[str] = None
    music_style: Optional[str] = None
    estimated_duration_seconds: Optional[float] = None


class Phase0Input(BaseModel):
    settings: GlobalStorySettings
    num_characters: Optional[int] = None


# ---------- OUTPUT ----------

class CharacterBibleEntry(BaseModel):
    # Assigned/normalized by story_bible_generator after the LLM call — the
    # LLM should leave this blank. Never re-derive or overwrite it downstream.
    character_id: str = ""
    name: str
    role: str
    physical_description: str
    wardrobe_base: str
    personality_notes: str
    voice_notes: Optional[str] = None


class LocationBibleEntry(BaseModel):
    location_id: str = ""
    name: str
    description: str
    fixed_props: List[str] = Field(default_factory=list)


class ObjectBibleEntry(BaseModel):
    object_id: str = ""
    name: str
    description: str
    # Character ID (not name) of the character who owns/starts with this
    # object, if any. Normalized to an ID by the generator.
    owner_character_id: Optional[str] = None


class GlobalConstraints(BaseModel):
    visual_style_rules: List[str] = Field(default_factory=list)
    content_constraints: List[str] = Field(default_factory=list)
    continuity_rules: List[str] = Field(default_factory=list)
    time_period: Optional[str] = None
    technology_level: Optional[str] = None


class StoryBible(BaseModel):
    settings: GlobalStorySettings
    characters: List[CharacterBibleEntry]
    locations: List[LocationBibleEntry]
    objects: List[ObjectBibleEntry] = Field(default_factory=list)
    global_constraints: GlobalConstraints
