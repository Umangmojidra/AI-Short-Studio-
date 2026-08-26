"""
Lightweight idempotency for LLM-calling phases.

LLM output is inherently stochastic - re-running a phase with the exact same
input won't necessarily produce a byte-identical result, so this isn't
"caching" in the pure-function sense. What it actually protects against:
(a) accidentally burning another expensive LLM call when nothing about the
request changed, and (b) accidentally clobbering a good existing output with
a re-run you didn't really mean to make. If the input truly hasn't changed,
the existing output is treated as still valid and reused as-is.

Convention: for an output at path `X`, the input hash used to produce it is
stored in a tiny sidecar file at `X.inputhash`. Both files live under
outputs/, which is already gitignored, so no extra gitignore entry is needed.
"""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel


def compute_input_hash(input_data: BaseModel) -> str:
    """Stable hash of the input, independent of dict key order."""
    canonical = json.dumps(input_data.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _marker_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".inputhash")


def is_cached(output_path: Path, input_hash: str) -> bool:
    """True only if the output file exists AND its recorded input hash
    matches exactly. Missing/unreadable sidecar (e.g. an output file that
    predates this feature) is treated as NOT cached, never as an error -
    it just means this phase will run normally, same as before this
    feature existed."""
    if not output_path.exists():
        return False
    marker = _marker_path(output_path)
    if not marker.exists():
        return False
    try:
        return marker.read_text(encoding="utf-8").strip() == input_hash
    except OSError:
        return False


def write_cache_marker(output_path: Path, input_hash: str) -> None:
    _marker_path(output_path).write_text(input_hash, encoding="utf-8")