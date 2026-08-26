"""Schemas for Phase 3's provider-neutral image-prompt package."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from phase0.schemas import StoryBible
from phase2.schemas import ShortsScenePlan


class ImagePromptSettings(BaseModel):
    """Optional rendering preferences; no image API is called in this phase."""

    aspect_ratio: Literal["9:16"] = "9:16"
    visual_style: Optional[str] = None
    extra_negative_prompts: List[str] = Field(default_factory=list)


class Phase3ImageInput(BaseModel):
    shorts_scene_plan: ShortsScenePlan
    story_bible: StoryBible
    settings: ImagePromptSettings = Field(default_factory=ImagePromptSettings)


class PromptContinuity(BaseModel):
    """Human-readable identity anchors; never exposes internal Story Bible IDs."""

    characters: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    objects: List[str] = Field(default_factory=list)


class ImagePromptScene(BaseModel):
    scene_id: str
    parent_scene_id: str
    scene_index: int
    duration_seconds: float
    narration: Optional[str] = None
    visual_concept: str
    image_prompt: str
    negative_prompt: str
    continuity: PromptContinuity


class ImagePromptProject(BaseModel):
    title: str
    topic: str
    duration_seconds: float
    aspect_ratio: Literal["9:16"] = "9:16"
    visual_style: str


class ImagePromptPackage(BaseModel):
    project: ImagePromptProject
    narration: str = ""
    scenes: List[ImagePromptScene]
