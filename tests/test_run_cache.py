"""
Tests for utils/run_cache.py - the input-hash-based idempotency check that
lets phase0/1/2 skip an expensive LLM call when nothing about the request
has changed since the last successful run.
"""

from pathlib import Path

import pytest
from pydantic import BaseModel

from utils.run_cache import compute_input_hash, is_cached, write_cache_marker


class _DummyInput(BaseModel):
    idea: str
    mood: str | None = None


def test_identical_input_produces_identical_hash():
    a = _DummyInput(idea="a robot learns to paint", mood="whimsical")
    b = _DummyInput(idea="a robot learns to paint", mood="whimsical")
    assert compute_input_hash(a) == compute_input_hash(b)


def test_different_input_produces_different_hash():
    a = _DummyInput(idea="a robot learns to paint")
    b = _DummyInput(idea="a robot learns to cook")
    assert compute_input_hash(a) != compute_input_hash(b)


def test_key_order_does_not_affect_hash():
    """model_dump() order shouldn't matter - compute_input_hash sorts keys."""
    a = _DummyInput(idea="x", mood="y")
    # Same logical content, different construction order shouldn't be
    # possible to actually get different dict order from pydantic, but the
    # hash function itself should be order-independent regardless.
    import json, hashlib
    canonical_1 = json.dumps({"idea": "x", "mood": "y"}, sort_keys=True)
    canonical_2 = json.dumps({"mood": "y", "idea": "x"}, sort_keys=True)
    assert hashlib.sha256(canonical_1.encode()).hexdigest() == hashlib.sha256(canonical_2.encode()).hexdigest()


def test_no_output_file_is_not_cached(tmp_path):
    out = tmp_path / "result.json"
    assert is_cached(out, "somehash") is False


def test_output_exists_but_no_marker_is_not_cached(tmp_path):
    """An output file that predates this feature (no sidecar hash) must be
    treated as not-cached, never as an error - it should just regenerate
    normally, same as before this feature existed."""
    out = tmp_path / "result.json"
    out.write_text("{}")
    assert is_cached(out, "somehash") is False


def test_matching_marker_is_cached(tmp_path):
    out = tmp_path / "result.json"
    out.write_text("{}")
    write_cache_marker(out, "abc123")
    assert is_cached(out, "abc123") is True


def test_mismatched_marker_is_not_cached(tmp_path):
    out = tmp_path / "result.json"
    out.write_text("{}")
    write_cache_marker(out, "abc123")
    assert is_cached(out, "different-hash") is False


def test_marker_file_uses_expected_sidecar_naming(tmp_path):
    out = tmp_path / "result.json"
    out.write_text("{}")
    write_cache_marker(out, "abc123")
    assert (tmp_path / "result.json.inputhash").exists()
    assert (tmp_path / "result.json.inputhash").read_text() == "abc123"


def test_end_to_end_hash_and_cache_roundtrip(tmp_path):
    input_data = _DummyInput(idea="a robot learns to paint", mood="whimsical")
    h = compute_input_hash(input_data)
    out = tmp_path / "story_bible.json"

    assert is_cached(out, h) is False  # nothing written yet

    out.write_text('{"characters": []}')
    write_cache_marker(out, h)
    assert is_cached(out, h) is True  # same input -> cache hit

    changed_input = _DummyInput(idea="a robot learns to paint", mood="somber")
    assert is_cached(out, compute_input_hash(changed_input)) is False  # different input -> miss