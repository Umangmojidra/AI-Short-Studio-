"""Research/source material preparation for the Shorts pipeline."""

from pydantic import BaseModel, Field

from utils.llm_client import LLMClient, LLMClientError


class ResearchSource(BaseModel):
    title: str
    url: str


class ResearchBrief(BaseModel):
    topic: str
    content: str
    sources: list[ResearchSource] = Field(default_factory=list)


def research_topic(topic: str, client=None) -> ResearchBrief:
    """Build a text-only source brief with the configured LLM.

    This intentionally does not call Google Search grounding. The whole web
    pipeline therefore uses only the creator's selected text-generation
    provider and avoids separate search-tool quotas.
    """
    client = client or LLMClient()
    content, _ = client.complete(
        "You prepare concise source material for a YouTube Short. Do not claim "
        "to have browsed the web. State uncertainty rather than inventing facts.",
        [{"role": "user", "content": (
            f"Create a compact creative brief for this topic: {topic!r}. Include "
            "a strong hook, 4 to 6 broadly reliable explainer points, and an "
            "important caveat. This will be transformed into a short video script."
        )}],
    )
    if not content.strip():
        raise LLMClientError(
            "Video Information to guide the Short.",
            "Text generation returned no usable source brief. Please try again or provide "
            "Video Information to guide the Short.",
            "Video Information to guide the Short.",
            retryable=True,
        )
    return ResearchBrief(
        topic=topic,
        content=content,
        sources=[],
    )
