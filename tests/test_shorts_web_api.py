"""API tests for the UI-to-pipeline orchestration layer."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from day01_shorts_app import main
from day01_shorts_app.research import ResearchBrief, ResearchSource, research_topic
from phase0.schemas import StoryBible
from phase1.schemas import MasterScript
from phase2.schemas import ContinuityState, ShortsScene, ShortsScenePlan
from phase3.image_schemas import (
    ImagePromptPackage,
    ImagePromptProject,
    ImagePromptScene,
    PromptContinuity,
)


def _package() -> ImagePromptPackage:
    return ImagePromptPackage(
        project=ImagePromptProject(
            title="Ocean facts", topic="Ocean facts", duration_seconds=45, visual_style="Cinematic"
        ),
        narration="The ocean remains mysterious.",
        scenes=[ImagePromptScene(
            scene_id="SHORTS001", parent_scene_id="SCENE001", scene_index=1,
            duration_seconds=6, narration="The ocean remains mysterious.",
            visual_concept="A deep ocean descent.", image_prompt="A detailed vertical 9:16 ocean image.",
            negative_prompt="no text", continuity=PromptContinuity(location="Deep ocean"),
        )],
    )


def _phase_outputs() -> tuple[StoryBible, MasterScript, ShortsScenePlan]:
    fixtures = Path(__file__).parent.parent / "outputs" / "generate1"
    story_bible = StoryBible(**json.loads((fixtures / "generate1_story_bible.json").read_text()))
    master_script = MasterScript(**json.loads((fixtures / "generate1_master_script.json").read_text()))
    shorts_plan = ShortsScenePlan(
        source_video_title="Ocean facts", total_duration_seconds=6,
        scenes=[ShortsScene(
            scene_id="SHORTS001", parent_scene_id=master_script.scenes[0].scene_id, scene_index=1,
            narrative_beat="Hook", scene_purpose="Open the story.", duration_seconds=6,
            narration="The ocean remains mysterious.", visual_concept="A deep ocean descent.",
            continuity_state=ContinuityState(
                position="Looking toward the horizon.", emotion="curious",
                location_id=story_bible.locations[0].location_id,
                character_ids=[story_bible.characters[0].character_id],
            ),
        )],
    )
    return story_bible, master_script, shorts_plan


def test_home_serves_the_connected_web_interface():
    client = TestClient(main.app)

    response = client.get("/")

    assert response.status_code == 200
    assert "AI SHORTS" in response.text
    assert "/assets/app.js" in response.text


def test_generate_endpoint_orchestrates_pipeline_and_returns_package(monkeypatch):
    captured = {}
    story_bible, master_script, shorts_plan = _phase_outputs()

    def fake_phase0(input_data):
        captured["phase0"] = input_data
        return story_bible, ["phase0 warning"]

    def fake_phase1(input_data):
        captured["phase1"] = input_data
        return master_script, ["phase1 warning"]

    def fake_phase2(input_data):
        captured["phase2"] = input_data
        return shorts_plan, ["phase2 warning"]

    def fake_phase3(input_data):
        captured["phase3"] = input_data
        return _package(), []

    monkeypatch.setattr(main, "generate_story_bible", fake_phase0)
    monkeypatch.setattr(main, "generate_master_script", fake_phase1)
    monkeypatch.setattr(main, "generate_shorts_scene_plan", fake_phase2)
    monkeypatch.setattr(main, "generate_image_prompts", fake_phase3)
    monkeypatch.setattr(main, "research_topic", lambda topic, client=None: ResearchBrief(
        topic=topic,
        content="A grounded research brief about ocean exploration.",
        sources=[ResearchSource(title="Example source", url="https://example.com")],
    ))
    client = TestClient(main.app)

    response = client.post("/api/generate", json={
        "topic": "Ocean facts",
        "information": "Humans have explored only a small portion of the deep ocean.",
        "duration_seconds": 45,
        "visual_style": "Documentary",
    })

    assert response.status_code == 200
    assert response.json()["package"]["project"]["title"] == "Ocean facts"
    assert response.json()["warnings"] == ["phase0 warning", "phase1 warning", "phase2 warning"]
    assert response.json()["research_sources"][0]["url"] == "https://example.com"
    assert captured["phase0"].settings.estimated_duration_seconds == 45
    assert captured["phase0"].settings.style == "Documentary"
    assert "Ocean facts" in captured["phase1"].user_request


def test_generate_endpoint_rejects_incomplete_creation_request():
    client = TestClient(main.app)

    response = client.post("/api/generate", json={
        "topic": "Hi",
        "information": "Too short",
        "duration_seconds": 15,
        "visual_style": "Cinematic",
    })

    assert response.status_code == 422


def test_generate_endpoint_returns_a_clear_pipeline_failure(monkeypatch):
    monkeypatch.setattr(main, "research_topic", lambda topic, client=None: ResearchBrief(topic=topic, content="Research"))
    monkeypatch.setattr(main, "generate_story_bible", lambda _input: (_ for _ in ()).throw(RuntimeError("model unavailable")))
    client = TestClient(main.app)

    response = client.post("/api/generate", json={
        "topic": "Ocean facts",
        "information": "Humans have explored only a small portion of the deep ocean.",
        "duration_seconds": 45,
        "visual_style": "Cinematic",
    })

    assert response.status_code == 422
    assert response.json()["detail"] == "model unavailable"


def test_topic_research_uses_local_llm_without_claiming_web_grounding():
    class LocalOnlyClient:
        def complete(self, _system_prompt, _messages):
            return "A local model brief.", "stop"

    brief = research_topic("deep ocean", client=LocalOnlyClient())

    assert brief.content == "A local model brief."
    assert brief.sources == []
