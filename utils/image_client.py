"""
Provider-neutral image-generation client for Phase 4 (actually rendering the
pixels for each scene's image_prompt from Phase 3).

Two interchangeable backends, switched via IMAGE_BACKEND in .env - the same
switchable-backend pattern as utils/llm_client.py's LLM_BACKEND:

  - "pollinations" (default) - hosted, free, no API key, no GPU needed.
    Good default for a bootstrapped MVP with no paid-API budget and no
    local GPU headroom.
  - "comfyui" - fully local, talks to a ComfyUI server you run yourself
    (http://127.0.0.1:8188 by default). Needs ComfyUI installed with a
    checkpoint that fits your VRAM (e.g. SD1.5/SDXL-Turbo on a 4GB card)
    and an exported API-format workflow - see README's hardware note.

Both backends return the same result shape so callers (phase4_images/) never
branch on which backend produced an image.
"""

import json
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import requests

DEFAULT_BACKEND = os.environ.get("IMAGE_BACKEND", "pollinations")
DEFAULT_TIMEOUT_SECONDS = int(os.environ.get("IMAGE_TIMEOUT_SECONDS", "120"))

# --- Pollinations (hosted, free, no key) -----------------------------------
POLLINATIONS_BASE_URL = os.environ.get(
    "POLLINATIONS_BASE_URL", "https://image.pollinations.ai/prompt"
)
POLLINATIONS_MODEL = os.environ.get("POLLINATIONS_MODEL", "flux")
POLLINATIONS_WIDTH = int(os.environ.get("POLLINATIONS_WIDTH", "768"))
POLLINATIONS_HEIGHT = int(os.environ.get("POLLINATIONS_HEIGHT", "1344"))  # ~9:16

# --- ComfyUI (local, self-hosted) -------------------------------------------
COMFYUI_HOST = os.environ.get("COMFYUI_HOST", "http://127.0.0.1:8188")
COMFYUI_WORKFLOW_FILE = os.environ.get(
    "COMFYUI_WORKFLOW_FILE", "utils/comfyui_workflow.api.json"
)
COMFYUI_POLL_INTERVAL_SECONDS = float(os.environ.get("COMFYUI_POLL_INTERVAL_SECONDS", "2"))
COMFYUI_TIMEOUT_SECONDS = int(os.environ.get("COMFYUI_TIMEOUT_SECONDS", "300"))

# --- Hugging Face Inference Providers ---------------------------------------
# The token is deliberately read when a request is made, not when this module
# is imported. This keeps the client usable from FastAPI and from tests where
# dotenv/environment setup happens after import time.
HF_TOKEN_ENV_NAMES = ("HF_TOKEN", "HUGGINGFACE_API_KEY")
HF_IMAGE_MODEL = os.environ.get("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")

VALID_BACKENDS = ("pollinations", "comfyui", "huggingface")


class ImageClientError(RuntimeError):
    """Mirrors LLMClientError/VeoClientError's shape: a clear, categorized
    message plus a `retryable` flag, instead of a raw exception the caller
    has to decode."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class ImageClient:
    def __init__(
        self,
        backend: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        session: Optional[requests.Session] = None,
    ):
        self.backend = backend or DEFAULT_BACKEND
        if self.backend not in VALID_BACKENDS:
            raise ImageClientError(
                f"Unknown IMAGE_BACKEND {self.backend!r}. Must be one of {VALID_BACKENDS}.",
                retryable=False,
            )
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        negative_prompt: str = "",
        width: int = POLLINATIONS_WIDTH,
        height: int = POLLINATIONS_HEIGHT,
        seed: Optional[int] = None,
    ) -> dict:
        """Render one image to output_path. Returns a small result dict
        (backend, model, wall_time_seconds, output_path) for logging.
        Raises ImageClientError on failure."""
        started = time.monotonic()
        if self.backend == "pollinations":
            meta = self._generate_pollinations(prompt, negative_prompt, output_path, width, height, seed)
        elif self.backend == "comfyui":
            meta = self._generate_comfyui(prompt, negative_prompt, output_path, width, height, seed)
        else:
            meta = self._generate_huggingface(prompt, negative_prompt, output_path, width, height, seed)
        meta["wall_time_seconds"] = round(time.monotonic() - started, 1)
        meta["output_path"] = str(output_path)
        return meta

    # -- pollinations --------------------------------------------------

    def _generate_pollinations(self, prompt, negative_prompt, output_path, width, height, seed) -> dict:
        import urllib.parse

        encoded_prompt = urllib.parse.quote(prompt.strip())
        url = f"{POLLINATIONS_BASE_URL}/{encoded_prompt}"
        params = {
            "model": POLLINATIONS_MODEL,
            "width": width,
            "height": height,
            "nologo": "true",
            "safe": "false",
        }
        if negative_prompt:
            params["negative_prompt"] = negative_prompt
        if seed is not None:
            params["seed"] = seed

        try:
            response = self.session.get(url, params=params, timeout=self.timeout_seconds)
        except requests.RequestException as e:
            raise ImageClientError(
                f"Could not reach Pollinations ({POLLINATIONS_BASE_URL}): {e}. "
                "Check your internet connection.",
                retryable=True,
            ) from e

        self._raise_for_http_status(response, "Pollinations")

        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("image/"):
            raise ImageClientError(
                f"Pollinations returned non-image content ({content_type!r}). "
                "This usually means the prompt was rejected or the service is "
                "temporarily degraded - try again shortly.",
                retryable=True,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        return {"backend": "pollinations", "model": POLLINATIONS_MODEL}

    # -- Hugging Face -----------------------------------------------------

    def _generate_huggingface(self, prompt, negative_prompt, output_path, width, height, seed) -> dict:
        """Generate through huggingface_hub.InferenceClient.

        This follows the supported SDK workflow instead of manually posting
        to a provider router URL. It returns a PIL image, which we save in
        the same way regardless of the selected Hugging Face model.
        """
        token = next((os.environ.get(name) for name in HF_TOKEN_ENV_NAMES if os.environ.get(name)), None)
        if not token:
            raise ImageClientError(
                "Hugging Face image rendering needs HF_TOKEN (or HUGGINGFACE_API_KEY) in .env.",
                retryable=False,
            )
        try:
            from huggingface_hub import InferenceClient
        except ImportError as error:
            raise ImageClientError(
                "Hugging Face image rendering requires huggingface-hub. Run "
                "`python -m pip install huggingface-hub` in the project virtual environment.",
                retryable=False,
            ) from error

        try:
            client = InferenceClient(api_key=token, timeout=self.timeout_seconds)
            image = client.text_to_image(
                prompt=prompt,
                model=HF_IMAGE_MODEL,
                negative_prompt=negative_prompt or None,
                width=width,
                height=height,
                seed=seed,
            )
        except Exception as error:
            message = str(error)
            retryable = "429" in message or "5" in message[:40] or "timeout" in message.lower()
            raise ImageClientError(f"Hugging Face image generation failed: {message}", retryable=retryable) from error

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG")
        return {"backend": "huggingface", "model": HF_IMAGE_MODEL}

    # -- comfyui ---------------------------------------------------------

    def _generate_comfyui(self, prompt, negative_prompt, output_path, width, height, seed) -> dict:
        workflow_path = Path(COMFYUI_WORKFLOW_FILE)
        if not workflow_path.exists():
            raise ImageClientError(
                f"ComfyUI workflow file not found at {workflow_path}. Export your "
                "loaded workflow with ComfyUI's 'Save (API Format)' button and "
                "point COMFYUI_WORKFLOW_FILE at it (see .env.example).",
                retryable=False,
            )
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        workflow = _fill_comfyui_workflow(
            workflow, prompt=prompt, negative_prompt=negative_prompt,
            width=width, height=height, seed=seed if seed is not None else int(uuid.uuid4().int % (2**32)),
        )

        client_id = str(uuid.uuid4())
        try:
            queue_response = self.session.post(
                f"{COMFYUI_HOST}/prompt",
                json={"prompt": workflow, "client_id": client_id},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as e:
            raise ImageClientError(
                f"Could not reach ComfyUI at {COMFYUI_HOST}: {e}. Is `python main.py` "
                "(ComfyUI's server) running locally?",
                retryable=True,
            ) from e
        self._raise_for_http_status(queue_response, "ComfyUI")
        prompt_id = queue_response.json().get("prompt_id")
        if not prompt_id:
            raise ImageClientError(f"ComfyUI did not return a prompt_id: {queue_response.text}", retryable=False)

        started = time.monotonic()
        history = None
        while time.monotonic() - started < COMFYUI_TIMEOUT_SECONDS:
            try:
                history_response = self.session.get(f"{COMFYUI_HOST}/history/{prompt_id}", timeout=self.timeout_seconds)
            except requests.RequestException as e:
                raise ImageClientError(f"Lost connection to ComfyUI while polling: {e}", retryable=True) from e
            self._raise_for_http_status(history_response, "ComfyUI")
            payload = history_response.json()
            if prompt_id in payload:
                history = payload[prompt_id]
                break
            time.sleep(COMFYUI_POLL_INTERVAL_SECONDS)

        if history is None:
            raise ImageClientError(
                f"ComfyUI generation exceeded COMFYUI_TIMEOUT_SECONDS={COMFYUI_TIMEOUT_SECONDS}s "
                "without completing. It may still finish server-side - check the ComfyUI "
                "queue/console to recover it manually.",
                retryable=True,
            )

        image_ref = _first_image_ref(history)
        if image_ref is None:
            raise ImageClientError(
                "ComfyUI finished but produced no image output. Check the ComfyUI console "
                "for a node error (most commonly a missing checkpoint/model file).",
                retryable=False,
            )

        try:
            image_response = self.session.get(
                f"{COMFYUI_HOST}/view",
                params={"filename": image_ref["filename"], "subfolder": image_ref.get("subfolder", ""),
                        "type": image_ref.get("type", "output")},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as e:
            raise ImageClientError(f"Could not download the rendered image from ComfyUI: {e}", retryable=True) from e
        self._raise_for_http_status(image_response, "ComfyUI")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(image_response.content)
        return {"backend": "comfyui", "model": str(workflow_path.name)}

    # -- shared ------------------------------------------------------------

    def _raise_for_http_status(self, response: requests.Response, provider: str) -> None:
        if response.status_code == 200:
            return
        retryable = response.status_code == 429 or response.status_code >= 500
        raise ImageClientError(
            f"{provider} returned HTTP {response.status_code}: {response.text[:300]}",
            retryable=retryable,
        )


def _fill_comfyui_workflow(workflow: dict, *, prompt: str, negative_prompt: str, width: int, height: int, seed: int) -> dict:
    """Best-effort fill of a ComfyUI API-format workflow graph. Looks for the
    conventional node class_types (CLIPTextEncode / EmptyLatentImage /
    KSampler) rather than hardcoded node IDs, since node IDs differ between
    exported workflows. Nodes not matching a known class_type are left
    untouched - this only ever fills in obviously-relevant fields."""
    filled = json.loads(json.dumps(workflow))  # deep copy, keep input untouched
    text_encode_nodes = [
        node for node in filled.values()
        if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode"
    ]
    # Convention: the first CLIPTextEncode node found is positive, second is
    # negative. Most exported txt2img workflows follow this order; if yours
    # doesn't, edit the workflow JSON's node titles/order to match.
    if len(text_encode_nodes) >= 1:
        text_encode_nodes[0].setdefault("inputs", {})["text"] = prompt
    if len(text_encode_nodes) >= 2 and negative_prompt:
        text_encode_nodes[1].setdefault("inputs", {})["text"] = negative_prompt

    for node in filled.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") == "EmptyLatentImage":
            node.setdefault("inputs", {})["width"] = width
            node["inputs"]["height"] = height
        if node.get("class_type") == "KSampler":
            node.setdefault("inputs", {})["seed"] = seed
    return filled


def _first_image_ref(history_entry: dict) -> Optional[dict]:
    outputs = history_entry.get("outputs", {})
    for node_output in outputs.values():
        images = node_output.get("images") or []
        if images:
            return images[0]
    return None
