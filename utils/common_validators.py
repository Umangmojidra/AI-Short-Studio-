"""
Shared validation helpers used across phases.
"""

import re
from typing import List

PLACEHOLDER_EXACT_VALUES = {"tbd", "n/a", "na", "...", "none", "unknown", "todo", ""}

# Story Bible ID tokens (CHAR001, LOC002, OBJ003, SCENE004, ...) that should
# only ever appear in dedicated reference fields (character_ids, location_id,
# held_objects, parent_scene_id, etc.) - never as literal text inside prose.
# NOTE: the group must be non-capturing (?:...) - a capturing group here makes
# re.findall() return only the matched group text (e.g. "OBJ") instead of the
# full token (e.g. "OBJ003"), silently breaking every error message that
# reports what leaked.
ID_LEAK_PATTERN = re.compile(r"\b(?:CHAR|LOC|OBJ|SCENE|LINE)\d+\b")


def find_id_leaks(text: str) -> List[str]:
    """Return any raw Story Bible ID tokens found as literal text within a
    prose string. Callers should only run this against fields that are meant
    to hold natural-language description - never against the ID reference
    fields themselves, where these tokens are expected and correct."""
    return ID_LEAK_PATTERN.findall(text or "")


def find_placeholder_values(data: dict, root_label: str = "script") -> List[str]:
    """
    Recursively scan a dict/list/str structure for fields whose ENTIRE value
    is a placeholder token (e.g. "TBD"), not fields that merely mention the
    word inside legitimate longer text (e.g. a requirements field that says
    "no TBD fields allowed").
    """
    errors: List[str] = []

    def scan(value, path):
        if isinstance(value, str):
            normalized = value.strip().strip(".").lower()
            if normalized in PLACEHOLDER_EXACT_VALUES:
                errors.append(f"Placeholder value found at {path}: '{value}'")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                scan(item, f"{path}[{i}]")
        elif isinstance(value, dict):
            for k, v in value.items():
                scan(v, f"{path}.{k}")

    scan(data, root_label)
    return errors
