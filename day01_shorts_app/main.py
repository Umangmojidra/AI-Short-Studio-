"""Web API that orchestrates the existing structured Shorts pipeline."""

import logging
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from phase0.schemas import GlobalStorySettings, Phase0Input
from phase0.story_bible_generator import generate_story_bible
from phase1.schemas import Constraints, Enrichment, Phase1Input
from phase1.script_generator import generate_master_script
from phase2.schemas import ShortsScenePlanInput
from phase2.shorts_scene_planner import generate_shorts_scene_plan
from phase3.image_prompt_generator import generate_image_prompts
from phase3.image_schemas import ImagePromptPackage, ImagePromptSettings, Phase3ImageInput
from day01_shorts_app.research import ResearchSource, research_topic
from day01_shorts_app.demo import build_demo_package, write_demo_visuals
from phase4_images.renderer import render_image_package
from phase5_video.renderer import VideoRenderError, render_narrated_video
from utils.image_client import ImageClient
from utils.llm_client import GeminiLLMClient, LLMClientError, OllamaLLMClient, OpenAICompatibleLLMClient


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = PROJECT_ROOT / "web"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "web_projects"
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="AI Shorts Studio", version="0.1.0")
app.mount("/assets", StaticFiles(directory=WEB_ROOT), name="assets")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/generated", StaticFiles(directory=OUTPUT_ROOT), name="generated")


class GenerateShortRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    information: str = Field(default="", max_length=20_000)
    duration_seconds: Literal[30, 45, 60] = 45
    visual_style: str = Field(default="Cinematic", min_length=2, max_length=100)
    # API callers can still use the inexpensive prompt-only workflow. The UI
    # explicitly opts in to rendering the actual scene artwork.
    render_images: bool = False
    demo_mode: bool = False
    llm_provider: Literal["gemini", "ollama", "openai_compatible", "demo"] = "ollama"
    llm_api_key: str | None = Field(default=None, max_length=1_024)
    llm_base_url: str | None = Field(default=None, max_length=500)
    llm_model: str | None = Field(default=None, max_length=200)
    render_video: bool = True
    narration_voice: str = Field(default="en-US-AriaNeural", max_length=100)


class RenderedScene(BaseModel):
    scene_id: str
    image_url: str


class GenerateShortResponse(BaseModel):
    package: ImagePromptPackage
    research_sources: list[ResearchSource] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rendered_scenes: list[RenderedScene] = Field(default_factory=list)
    video_url: str | None = None


def _project_directory(topic: str) -> Path:
    """Create a filesystem-safe, isolated folder for one browser run."""
    safe_topic = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:48] or "short"
    return OUTPUT_ROOT / f"{safe_topic}-{uuid.uuid4().hex[:8]}"


def _client_for_request(request: GenerateShortRequest):
    """Create one isolated client, without persisting browser-supplied keys."""
    if request.llm_provider == "gemini":
        return GeminiLLMClient(
            api_key=request.llm_api_key or os.environ.get("GEMINI_API_KEY", ""),
            model=request.llm_model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        )
    if request.llm_provider == "ollama":
        return OllamaLLMClient(model=request.llm_model or os.environ.get("OLLAMA_MODEL", "qwen3:1.7b"))
    if request.llm_provider == "openai_compatible":
        return OpenAICompatibleLLMClient(
            model=request.llm_model or "", api_key=request.llm_api_key or "", base_url=request.llm_base_url or "",
        )
    raise LLMClientError("Choose an AI engine before generating.", retryable=False)


def _creator_language(request: GenerateShortRequest) -> str:
    """Keep LLM narration and its final TTS voice aligned with creator input."""
    combined = f"{request.topic}\n{request.information}"
    return "hi" if re.search(r"[\u0900-\u097F]", combined) else "en"


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.post("/api/generate", response_model=GenerateShortResponse)
def generate_short(request: GenerateShortRequest) -> GenerateShortResponse:
    """Run all planning phases, then render the resulting visual storyboard."""
    if request.demo_mode or request.llm_provider == "demo":
        package = build_demo_package(request.topic, request.duration_seconds, request.visual_style)
        project_dir = _project_directory(request.topic)
        image_filenames = write_demo_visuals(package, project_dir)
        image_paths = {scene_id: project_dir / filename for scene_id, filename in image_filenames.items()}
        warnings = ["Demo mode is active: local presentation visuals were used; no external AI API was called."]
        video_url = _render_video_if_requested(package, image_paths, project_dir, request, warnings)
        return GenerateShortResponse(
            package=package,
            warnings=warnings,
            rendered_scenes=[RenderedScene(scene_id=scene_id, image_url=f"/generated/{project_dir.name}/{filename}") for scene_id, filename in image_filenames.items()],
            video_url=video_url,
        )
    try:
        client = _client_for_request(request)
        research = research_topic(request.topic, client=client)
        source_material = f"Topic: {request.topic}\n\nText-generated source brief:\n{research.content}"
        if request.information.strip():
            source_material += f"\n\nCreator-provided context:\n{request.information.strip()}"
        story_bible, phase0_warnings = generate_story_bible(Phase0Input(
            settings=GlobalStorySettings(
                idea=source_material,
                style=request.visual_style,
                target_audience="YouTube Shorts viewers",
                estimated_duration_seconds=request.duration_seconds,
            ),
        ), client=client)
        master_script, phase1_warnings = generate_master_script(Phase1Input(
            user_request=source_material,
            story_bible=story_bible,
            enrichment=Enrichment(
                target_audience="YouTube Shorts viewers",
                estimated_duration_seconds=request.duration_seconds,
                emotional_tone="engaging and concise",
                cinematic_style=request.visual_style,
            ),
            constraints=Constraints(
                max_duration_seconds=request.duration_seconds,
                target_platform="YouTube Shorts",
                language=_creator_language(request),
            ),
        ), client=client)
        shorts_plan, phase2_warnings = generate_shorts_scene_plan(ShortsScenePlanInput(
            master_script=master_script,
            story_bible=story_bible,
        ), client=client)
        package, phase3_warnings = generate_image_prompts(Phase3ImageInput(
            shorts_scene_plan=shorts_plan,
            story_bible=story_bible,
            settings=ImagePromptSettings(visual_style=request.visual_style),
        ))
        rendered_scenes: list[RenderedScene] = []
        render_warnings: list[str] = []
        if request.render_images:
            project_dir = _project_directory(request.topic)
            render_result = render_image_package(
                package, project_dir, client=ImageClient(backend="huggingface")
            )
            rendered_scenes = [
                RenderedScene(
                    scene_id=scene.scene_id,
                    image_url=f"/generated/{project_dir.name}/scene_{scene.scene_index:02d}.png",
                )
                for scene in package.scenes
                if scene.scene_id in render_result.succeeded_scene_ids
            ]
            if render_result.failed_scene_ids:
                render_warnings.append(
                    "Some scene images could not be rendered: " + ", ".join(render_result.failed_scene_ids)
                )
            video_url = _render_video_if_requested(
                package,
                {scene.scene_id: project_dir / f"scene_{scene.scene_index:02d}.png" for scene in package.scenes if scene.scene_id in render_result.succeeded_scene_ids},
                project_dir,
                request,
                render_warnings,
            )
        else:
            video_url = None
    except (RuntimeError, ValueError, LLMClientError) as error:
        logger.exception("Short generation failed")
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected Short generation failure")
        raise HTTPException(
            status_code=502,
            detail="The AI generation service could not complete this request. Please try again.",
        ) from error
    return GenerateShortResponse(
        package=package,
        research_sources=research.sources,
        warnings=phase0_warnings + phase1_warnings + phase2_warnings + phase3_warnings + render_warnings,
        rendered_scenes=rendered_scenes,
        video_url=video_url,
    )


def _render_video_if_requested(package, image_paths, project_dir, request, warnings: list[str]) -> str | None:
    """Try MP4 export without discarding successful pipeline assets on failure."""
    if not request.render_video:
        return None
    try:
        video_path, _manifest = render_narrated_video(
            package, image_paths, project_dir, voice=request.narration_voice,
        )
    except VideoRenderError as error:
        logger.warning("MP4 export was not completed: %s", error)
        warnings.append(f"MP4 export was not completed: {error}")
        return None
    return f"/generated/{project_dir.name}/{video_path.name}"
