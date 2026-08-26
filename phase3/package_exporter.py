"""Export a validated image-prompt package in portable user-facing formats."""

import json
from typing import Literal

from phase3.image_schemas import ImagePromptPackage


ExportFormat = Literal["json", "txt", "markdown"]


def render_package(package: ImagePromptPackage, export_format: ExportFormat) -> str:
    """Render a package without mutating it or requiring any model/API call."""
    if export_format == "json":
        return package.model_dump_json(indent=2) + "\n"
    if export_format == "txt":
        return _render_text(package)
    if export_format == "markdown":
        return _render_markdown(package)
    raise ValueError(f"Unsupported export format: {export_format}")


def _render_text(package: ImagePromptPackage) -> str:
    lines = [
        package.project.title,
        f"Duration: {package.project.duration_seconds:g} seconds",
        f"Aspect Ratio: {package.project.aspect_ratio}",
        f"Visual Style: {package.project.visual_style}",
    ]
    if package.narration:
        lines.extend(("", "FULL NARRATION", package.narration))
    for scene in package.scenes:
        lines.extend((
            "",
            "--------------------------------",
            "",
            f"SCENE {scene.scene_index:02d}",
            f"Duration: {scene.duration_seconds:g} seconds",
            "",
            "Narration:",
            scene.narration or "(Dialogue-driven scene; see the source script.)",
            "",
            "Visual Concept:",
            scene.visual_concept,
            "",
            "Image Prompt:",
            scene.image_prompt,
            "",
            "Negative Prompt:",
            scene.negative_prompt,
        ))
    return "\n".join(lines).rstrip() + "\n"


def _render_markdown(package: ImagePromptPackage) -> str:
    lines = [
        f"# {package.project.title}",
        "",
        f"- Duration: {package.project.duration_seconds:g} seconds",
        f"- Aspect ratio: `{package.project.aspect_ratio}`",
        f"- Visual style: {package.project.visual_style}",
    ]
    if package.narration:
        lines.extend(("", "## Full narration", "", package.narration))
    for scene in package.scenes:
        lines.extend((
            "",
            f"## Scene {scene.scene_index:02d}",
            "",
            f"**Duration:** {scene.duration_seconds:g} seconds",
            "",
            "**Narration**",
            "",
            scene.narration or "_Dialogue-driven scene; see the source script._",
            "",
            "**Visual concept**",
            "",
            scene.visual_concept,
            "",
            "**Image prompt**",
            "",
            "```text",
            scene.image_prompt,
            "```",
            "",
            "**Negative prompt**",
            "",
            "```text",
            scene.negative_prompt,
            "```",
        ))
    return "\n".join(lines).rstrip() + "\n"


def export_package(package: ImagePromptPackage, output_path, export_format: ExportFormat) -> None:
    """Write one explicit, caller-selected export artifact."""
    from pathlib import Path

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_package(package, export_format), encoding="utf-8")
