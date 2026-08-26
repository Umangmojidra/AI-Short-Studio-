"""Schemas for the Phase 4 output: rendered images + a narration-sync manifest."""

from typing import List, Optional

from pydantic import BaseModel, Field


class SyncManifestScene(BaseModel):
    """One scene, timed against the full narration track. start_seconds/
    end_seconds are cumulative offsets into the eventual voiceover audio -
    once you generate that audio (TTS or a human read), these numbers are
    exactly where each image should cut in a video editor or slideshow
    script, with no manual re-timing."""

    scene_id: str
    scene_index: int
    image_path: str
    narration: Optional[str] = None
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    duration_seconds: float = Field(gt=0)


class SyncManifest(BaseModel):
    title: str
    topic: str
    total_duration_seconds: float
    aspect_ratio: str
    scenes: List[SyncManifestScene]
    failed_scene_ids: List[str] = Field(default_factory=list)
