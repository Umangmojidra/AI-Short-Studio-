"""
Thin wrapper around Google's Gemini API for Veo 3.1 video generation.

Fundamentally different shape from utils/llm_client.py: video generation is
asynchronous. A request returns an `operation` handle immediately; the
actual video isn't ready until that operation's `done` flag flips, which the
docs put anywhere from 11 seconds to 6 minutes out. This client owns that
submit -> poll -> download lifecycle so callers just get a finished .mp4
path back (or a clear error).

Auth: reads GEMINI_API_KEY (or GOOGLE_API_KEY, which the SDK checks first)
from the environment - same .env-based pattern as ANTHROPIC_API_KEY.

Videos are stored server-side for only 2 days per Google's docs, so this
always downloads immediately after generation completes rather than
returning a reference to fetch later.
"""

import os
import time
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError, ServerError

DEFAULT_MODEL = os.environ.get("VEO_MODEL", "veo-3.1-generate-preview")
DEFAULT_RESOLUTION = os.environ.get("VEO_RESOLUTION", "1080p")
DEFAULT_POLL_INTERVAL_SECONDS = 10
# Docs cite up to 6 minutes at peak; leave real headroom rather than cutting
# it close on a model whose latency Google itself describes as variable.
DEFAULT_MAX_WAIT_SECONDS = 600


class VeoClientError(RuntimeError):
    """Mirrors LLMClientError's shape (utils/llm_client.py): a clear,
    categorized message plus a `retryable` flag, instead of a raw SDK
    exception the caller has to decode."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class VeoClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        resolution: str = DEFAULT_RESOLUTION,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        max_wait_seconds: int = DEFAULT_MAX_WAIT_SECONDS,
    ):
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            raise VeoClientError(
                "GEMINI_API_KEY is not set. Add it to .env (see .env.example). "
                "Get a key at https://aistudio.google.com/apikey",
                retryable=False,
            )
        self.client = genai.Client()
        self.model = model
        self.resolution = resolution
        self.poll_interval_seconds = poll_interval_seconds
        self.max_wait_seconds = max_wait_seconds

    def generate_clip(
        self,
        prompt: str,
        output_path: Path,
        negative_prompt: Optional[str] = None,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
    ) -> dict:
        """
        Submits a generation request, polls until done, downloads the result
        to output_path. Returns a small result dict (wall_time_seconds,
        resolution, model) for logging/cost-tracking by the caller.
        Raises VeoClientError on failure - see _translate_error.
        """
        config = types.GenerateVideosConfig(
            aspect_ratio=aspect_ratio,
            resolution=self.resolution,
            duration_seconds=duration_seconds,
            person_generation="allow_all",  # only valid value for Veo 3.1 text-to-video
            negative_prompt=negative_prompt or None,
        )

        started = time.monotonic()
        try:
            operation = self.client.models.generate_videos(
                model=self.model, prompt=prompt, config=config,
            )
        except (ClientError, ServerError, APIError) as e:
            raise self._translate_error(e) from e

        while not operation.done:
            if time.monotonic() - started > self.max_wait_seconds:
                raise VeoClientError(
                    f"Generation exceeded max_wait_seconds={self.max_wait_seconds}s "
                    f"without completing. The operation may still finish server-side - "
                    f"check the Gemini API / AI Studio if you want to recover it manually.",
                    retryable=True,
                )
            time.sleep(self.poll_interval_seconds)
            try:
                operation = self.client.operations.get(operation)
            except (ClientError, ServerError, APIError) as e:
                raise self._translate_error(e) from e

        if not operation.response or not operation.response.generated_videos:
            raise VeoClientError(
                "Generation finished but returned no video - it may have been "
                "blocked by a safety filter (Google notes this is unbilled when "
                "it happens). Check the operation's error details if available.",
                retryable=False,
            )

        generated_video = operation.response.generated_videos[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.files.download(file=generated_video.video)
            generated_video.video.save(str(output_path))
        except (ClientError, ServerError, APIError) as e:
            raise self._translate_error(e) from e

        return {
            "wall_time_seconds": round(time.monotonic() - started, 1),
            "resolution": self.resolution,
            "model": self.model,
            "output_path": str(output_path),
        }

    def _translate_error(self, e: Exception) -> VeoClientError:
        code = getattr(e, "code", None)
        if code == 401 or code == 403:
            return VeoClientError(
                "GEMINI_API_KEY was rejected as invalid, expired, or lacking access "
                "to Veo models. Check the key at https://aistudio.google.com/apikey",
                retryable=False,
            )
        if code == 429:
            return VeoClientError(
                "Rate limited by the Gemini API. Wait before retrying, or check "
                "your quota at https://aistudio.google.com/rate-limit",
                retryable=True,
            )
        if code == 400:
            return VeoClientError(
                f"The API rejected the request as malformed: {e}\nThis usually "
                f"means a prompt/config value is out of the documented bounds "
                f"(e.g. duration_seconds must be 8 for 1080p/4k) rather than "
                f"something a retry fixes.",
                retryable=False,
            )
        if isinstance(e, ServerError) or (code and code >= 500):
            return VeoClientError(
                f"Gemini API returned a server error (code {code}). This is "
                f"usually transient - try again shortly. ({e})",
                retryable=True,
            )
        return VeoClientError(f"Veo API error: {e}", retryable=False)