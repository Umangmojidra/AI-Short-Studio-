#!/usr/bin/env python3
"""
CLI entry point for the AI video generation pipeline.

Workflow:
    Phase 0 -> Story Bible
        python cli.py phase0 --idea "..." --duration 45 --output outputs/story_bible.json

    Phase 1 -> Master Script
        python cli.py phase1 --idea "..." --story-bible outputs/story_bible.json --output outputs/master_script.json

    Phase 2 -> Scene Plan
        python cli.py phase2 --input outputs/master_script.json --story-bible outputs/story_bible.json --output outputs/scene_plan.json

    Phase 3 -> Video Prompts (Veo-ready, no API key required)
        python cli.py phase3 --input outputs/scene_plan.json --story-bible outputs/story_bible.json --output outputs/video_prompts.json

    Scene-wise image workflow (idea -> narrated, syncable images):
        python cli.py phase0 --idea "..." --output outputs/story_bible.json
        python cli.py phase1 --idea "..." --story-bible outputs/story_bible.json --output outputs/master_script.json
        python cli.py phase2-shorts --input outputs/master_script.json --story-bible outputs/story_bible.json --output outputs/shorts_scene_plan.json
        python cli.py phase3-images --input outputs/shorts_scene_plan.json --story-bible outputs/story_bible.json --output outputs/image_prompts.json
        python cli.py phase4-images --input outputs/image_prompts.json --output-dir outputs/images
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load variables from .env into the process environment. Works the same way
# on Windows PowerShell, bash, zsh, etc. — no shell-specific export needed.
load_dotenv()

from phase0.schemas import Phase0Input, GlobalStorySettings, StoryBible
from phase0.story_bible_generator import generate_story_bible
from phase1.schemas import Phase1Input, Enrichment, Constraints, MasterScript
from phase1.script_generator import generate_master_script
from phase2.schemas import Phase2Input, ChunkConstraints, Phase2Output
from phase2.scene_planner import generate_scene_plan
from phase2.schemas import ShortsScenePlanInput
from phase2.shorts_scene_planner import generate_shorts_scene_plan
from phase3.schemas import Phase3Input, VeoSettings
from phase3.video_prompt_generator import generate_video_prompts
from phase3.image_schemas import ImagePromptSettings, Phase3ImageInput
from phase3.image_prompt_generator import generate_image_prompts
from phase3.image_schemas import ImagePromptPackage
from phase3.package_exporter import export_package
from phase4_images.renderer import render_image_package
from utils.image_client import ImageClient, ImageClientError

# phase4 (automated Veo rendering) isn't part of this build - only
# utils/veo_client.py exists as a standalone provider wrapper, with no
# orchestrator wired up yet. Import it lazily, inside cmd_phase4(), so
# phases 0-3 keep working regardless of whether phase4 exists.


def _load_story_bible(path: str) -> StoryBible:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return StoryBible(**data)


def _load_source_dialogue(path: str) -> list:
    """
    Loads a JSON file containing a list of {"speaker": ..., "text": ...}
    objects — the verbatim source dialogue, authored by a human writer, that
    Phase 1 is only allowed to place into scenes, never rewrite. Returned as
    plain dicts; Phase1Input's pydantic validation turns them into
    RawDialogueLine instances and will raise a clear error if the shape is
    wrong (e.g. a missing "speaker" key).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        print(
            f"error: {path} must contain a JSON array of "
            f'{{"speaker": ..., "text": ...}} objects, got {type(data).__name__}',
            file=sys.stderr,
        )
        sys.exit(1)
    return data


def cmd_phase0(args: argparse.Namespace) -> None:
    if args.input_json:
        data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        input_data = Phase0Input(**data)
    else:
        idea = args.idea
        if args.idea_file:
            idea = Path(args.idea_file).read_text(encoding="utf-8")
        if not idea:
            print("error: --idea or --idea-file is required unless --input-json is given", file=sys.stderr)
            sys.exit(1)
        input_data = Phase0Input(
            settings=GlobalStorySettings(
                idea=idea,
                genre=args.genre,
                style=args.style,
                animation_style=args.animation_style,
                target_audience=args.audience,
                mood=args.mood,
                tone=args.tone,
                voice_gender=args.voice_gender,
                music_style=args.music_style,
                estimated_duration_seconds=args.duration,
            ),
            num_characters=args.num_characters,
        )

    print(f"[phase0] generating story bible for: {input_data.settings.idea!r}", file=sys.stderr)
    bible, warnings = generate_story_bible(input_data)

    for w in warnings:
        print(f"[phase0] {w}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(bible.model_dump_json(indent=2), encoding="utf-8")

    print(f"[phase0] wrote story bible -> {output_path}", file=sys.stderr)
    print(f"[phase0] characters: {len(bible.characters)}", file=sys.stderr)
    print(f"[phase0] locations: {len(bible.locations)}", file=sys.stderr)
    print(f"[phase0] objects: {len(bible.objects)}", file=sys.stderr)


def cmd_phase1(args: argparse.Namespace) -> None:
    story_bible = _load_story_bible(args.story_bible)

    if args.input_json:
        data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        data["story_bible"] = story_bible.model_dump()
        input_data = Phase1Input(**data)
    else:
        idea = args.idea
        if args.idea_file:
            idea = Path(args.idea_file).read_text(encoding="utf-8")
        if not idea:
            print("error: --idea or --idea-file is required unless --input-json is given", file=sys.stderr)
            sys.exit(1)

        source_dialogue = None
        if args.script_mode == "dialogue":
            if not args.source_dialogue_file:
                print(
                    "error: --source-dialogue-file is required when --script-mode dialogue "
                    "is used without --input-json (dialogue is supplied by you, never "
                    "generated by the model)",
                    file=sys.stderr,
                )
                sys.exit(1)
            source_dialogue = _load_source_dialogue(args.source_dialogue_file)
        elif args.source_dialogue_file:
            print(
                "error: --source-dialogue-file only applies with --script-mode dialogue",
                file=sys.stderr,
            )
            sys.exit(1)

        input_data = Phase1Input(
            user_request=idea,
            story_bible=story_bible,
            script_mode=args.script_mode,
            source_dialogue=source_dialogue,
            enrichment=Enrichment(
                target_audience=args.audience,
                estimated_duration_seconds=args.duration,
                emotional_tone=args.tone,
            ),
            constraints=Constraints(
                max_duration_seconds=args.duration,
                target_platform=args.platform,
                target_video_model=args.video_model,
            ),
        )

    print(f"[phase1] generating master script ({input_data.script_mode} mode) for: {input_data.user_request!r}", file=sys.stderr)
    script, warnings = generate_master_script(input_data)

    for w in warnings:
        print(f"[phase1] {w}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

    print(f"[phase1] wrote master script -> {output_path}", file=sys.stderr)
    print(f"[phase1] title: {script.meta.video_title}", file=sys.stderr)
    print(f"[phase1] scenes: {len(script.scenes)}", file=sys.stderr)
    if script.dialogue is not None:
        print(f"[phase1] dialogue lines: {len(script.dialogue.lines)}", file=sys.stderr)


def cmd_phase2(args: argparse.Namespace) -> None:
    master_script_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    master_script = MasterScript(**master_script_data)
    story_bible = _load_story_bible(args.story_bible)

    input_data = Phase2Input(
        master_script=master_script,
        story_bible=story_bible,
        constraints=ChunkConstraints(
            min_clip_seconds=args.min_clip,
            max_clip_seconds=args.max_clip,
            target_video_model=args.video_model,
        ),
    )

    print(
        f"[phase2] planning clips for '{master_script.meta.video_title}' "
        f"({len(master_script.scenes)} scenes -> {args.min_clip}-{args.max_clip}s clips)",
        file=sys.stderr,
    )
    plan, warnings = generate_scene_plan(input_data)

    for w in warnings:
        print(f"[phase2] {w}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    print(f"[phase2] wrote clip plan -> {output_path}", file=sys.stderr)
    print(f"[phase2] clips: {len(plan.clips)}", file=sys.stderr)
    print(f"[phase2] total duration: {plan.total_duration_seconds}s", file=sys.stderr)


def cmd_phase2_shorts(args: argparse.Namespace) -> None:
    """Create semantic scenes for the image-prompt Shorts workflow."""
    master_script_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    master_script = MasterScript(**master_script_data)
    story_bible = _load_story_bible(args.story_bible)
    input_data = ShortsScenePlanInput(
        master_script=master_script,
        story_bible=story_bible,
    )

    print(
        f"[phase2-shorts] planning semantic Shorts scenes for "
        f"'{master_script.meta.video_title}'",
        file=sys.stderr,
    )
    plan, warnings = generate_shorts_scene_plan(input_data)
    for warning in warnings:
        print(f"[phase2-shorts] {warning}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    print(f"[phase2-shorts] wrote scene plan -> {output_path}", file=sys.stderr)
    print(f"[phase2-shorts] scenes: {len(plan.scenes)}", file=sys.stderr)
    print(f"[phase2-shorts] total duration: {plan.total_duration_seconds}s", file=sys.stderr)


def cmd_phase3(args: argparse.Namespace) -> None:
    scene_plan_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    scene_plan = Phase2Output(**scene_plan_data)
    story_bible = _load_story_bible(args.story_bible)

    input_data = Phase3Input(
        scene_plan=scene_plan,
        story_bible=story_bible,
        target_video_model=args.video_model,
        veo_settings=VeoSettings(
            aspect_ratio=args.aspect_ratio,
            resolution=args.resolution,
            include_audio=not args.no_audio,
            include_dialogue=not args.no_dialogue,
            extra_negative_prompts=[s.strip() for s in args.negative_prompt_extra.split(",") if s.strip()]
            if args.negative_prompt_extra else [],
            extra_style_notes=args.style_notes,
        ),
    )

    print(
        f"[phase3] resolving {len(scene_plan.clips)} clip(s) into "
        f"{args.video_model}-ready prompts (no API call - deterministic)",
        file=sys.stderr,
    )
    output, warnings = generate_video_prompts(input_data)

    for w in warnings:
        print(f"[phase3] {w}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")

    print(f"[phase3] wrote video prompts -> {output_path}", file=sys.stderr)
    print(f"[phase3] prompts: {len(output.prompts)}", file=sys.stderr)
    print(f"[phase3] characters in reference sheet: {len(output.character_reference_sheet)}", file=sys.stderr)


def cmd_phase3_images(args: argparse.Namespace) -> None:
    """Resolve a semantic Shorts plan into provider-neutral image prompts."""
    from phase2.schemas import ShortsScenePlan

    scene_plan_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    scene_plan = ShortsScenePlan(**scene_plan_data)
    story_bible = _load_story_bible(args.story_bible)
    input_data = Phase3ImageInput(
        shorts_scene_plan=scene_plan,
        story_bible=story_bible,
        settings=ImagePromptSettings(
            visual_style=args.visual_style,
            extra_negative_prompts=[term.strip() for term in args.negative_prompt_extra.split(",") if term.strip()]
            if args.negative_prompt_extra else [],
        ),
    )

    print(
        f"[phase3-images] resolving {len(scene_plan.scenes)} semantic scene(s) into image prompts",
        file=sys.stderr,
    )
    package, warnings = generate_image_prompts(input_data)
    for warning in warnings:
        print(f"[phase3-images] {warning}", file=sys.stderr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(package.model_dump_json(indent=2), encoding="utf-8")
    print(f"[phase3-images] wrote image prompts -> {output_path}", file=sys.stderr)
    print(f"[phase3-images] prompts: {len(package.scenes)}", file=sys.stderr)


def cmd_export_prompts(args: argparse.Namespace) -> None:
    """Export an existing image-prompt package as JSON, TXT, or Markdown."""
    package_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    package = ImagePromptPackage(**package_data)
    export_package(package, args.output, args.format)
    print(f"[export-prompts] wrote {args.format} -> {args.output}", file=sys.stderr)


def cmd_phase4_images(args: argparse.Namespace) -> None:
    """Render one image per scene from a Phase 3 image-prompt package, then
    build the narration-sync manifest (JSON + SRT + read-aloud script) that
    lines each image up against where it should fall once you add a
    voiceover."""
    package_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    package = ImagePromptPackage(**package_data)

    try:
        client = ImageClient(backend=args.backend)
    except ImageClientError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    print(
        f"[phase4-images] rendering {len(package.scenes)} scene(s) for "
        f"'{package.project.title}' via {client.backend} (output -> {output_dir})",
        file=sys.stderr,
    )

    result = render_image_package(
        package, output_dir, client=client, seed_base=args.seed, force=args.force,
    )

    print(
        f"[phase4-images] succeeded: {len(result.succeeded_scene_ids)}  "
        f"failed: {len(result.failed_scene_ids)}  (total: {len(package.scenes)})",
        file=sys.stderr,
    )
    for name, path in result.manifest_paths.items():
        print(f"[phase4-images] wrote {name} -> {path}", file=sys.stderr)

    if result.failed_scene_ids:
        print(
            f"[phase4-images] failed scene(s): {', '.join(result.failed_scene_ids)} - "
            "re-run the same command to retry only these (already-rendered scenes "
            "are left in place; use --force to redo everything).",
            file=sys.stderr,
        )
        sys.exit(1)


def cmd_phase4(args: argparse.Namespace) -> None:
    try:
        from phase4.schemas import Phase3VideoPrompts, Phase4Config, Phase4Input
        from phase4.renderer import render_all_clips
    except ModuleNotFoundError:
        print(
            "error: phase4 (automated video rendering) is not implemented in "
            "this build. Phases 0-3 (Story Bible -> Master Script -> Scene "
            "Plan -> Prompts) work standalone; paste outputs/*/*_video_prompts.json "
            "into Google Flow manually, or use utils/veo_client.py directly.",
            file=sys.stderr,
        )
        sys.exit(1)

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    video_prompts = Phase3VideoPrompts(**data)

    config = Phase4Config(
        model=args.model,
        resolution=args.resolution,
        poll_interval_seconds=args.poll_interval,
        max_wait_seconds=args.max_wait,
        max_parallel=args.max_parallel,
        max_retries_per_clip=args.max_retries,
        retry_backoff_seconds=args.retry_backoff,
        retry_backoff_max_seconds=args.retry_backoff_max,
        skip_existing=not args.no_resume,
    )
    input_data = Phase4Input(video_prompts=video_prompts, output_dir=args.output, config=config)

    print(
        f"[phase4] rendering {len(video_prompts.prompts)} clip(s) for "
        f"'{video_prompts.source_video_title}' via Veo (output -> {args.output})",
        file=sys.stderr,
    )
    output = render_all_clips(input_data)

    manifest_path = Path(args.output) / "manifest.json"
    manifest_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")

    print(f"[phase4] wrote manifest -> {manifest_path}", file=sys.stderr)
    print(
        f"[phase4] succeeded: {output.succeeded}  skipped: {output.skipped}  "
        f"failed: {output.failed}  (total: {output.total_clips})",
        file=sys.stderr,
    )

    if output.failed > 0:
        print(
            "[phase4] one or more clips failed - see manifest.json for per-clip "
            "errors. Re-run the same command to retry only the failed/missing "
            "clips (skip_existing leaves already-succeeded clips alone).",
            file=sys.stderr,
        )
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p0 = subparsers.add_parser("phase0", help="Generate the Story Bible")
    p0.add_argument("--idea", help="Raw user idea (rough one-liner)")
    p0.add_argument("--idea-file", help="Path to a text file containing the idea/script (use for multi-line scripts with dialogue)")
    p0.add_argument("--input-json", help="Path to a full Phase0Input JSON file instead of --idea")
    p0.add_argument("--duration", type=float, default=None, help="Target duration in seconds")
    p0.add_argument("--genre", default=None, help="Genre, e.g. 'family/festival'")
    p0.add_argument("--style", default=None, help="Overall style, e.g. 'Bollywood-cinematic'")
    p0.add_argument("--animation-style", default=None, help="e.g. 'live-action realism'")
    p0.add_argument("--audience", default=None, help="Target audience")
    p0.add_argument("--mood", default=None, help="Overall mood")
    p0.add_argument("--tone", default=None, help="Overall tone")
    p0.add_argument("--voice-gender", default=None, help="Narration voice gender")
    p0.add_argument("--music-style", default=None, help="Music style")
    p0.add_argument("--num-characters", type=int, default=None, help="Exact number of characters to generate")
    p0.add_argument("--output", default="outputs/story_bible.json", help="Where to write the result")
    p0.set_defaults(func=cmd_phase0)

    p1 = subparsers.add_parser("phase1", help="Generate a master script")
    p1.add_argument("--idea", help="Raw user idea (rough one-liner)")
    p1.add_argument("--idea-file", help="Path to a text file containing the idea/script (use for multi-line scripts)")
    p1.add_argument("--input-json", help="Path to a full Phase1Input JSON file instead of --idea")
    p1.add_argument("--story-bible", required=True, help="Path to the Phase 0 story_bible.json")
    p1.add_argument(
        "--script-mode", choices=["narration", "dialogue"], default="narration",
        help="'narration' (default): the model writes narration. 'dialogue': you supply "
             "verbatim dialogue via --source-dialogue-file; the model only places it into "
             "scenes and never rewrites it. Ignored if --input-json already sets script_mode."
    )
    p1.add_argument(
        "--source-dialogue-file",
        help='Path to a JSON file: a list of {"speaker": "<character_id>", "text": "..."} '
             "objects, in speaking order. Required with --script-mode dialogue unless "
             "--input-json is used (in which case source_dialogue belongs in that JSON instead)."
    )
    p1.add_argument("--audience", default=None, help="Target audience")
    p1.add_argument("--tone", default=None, help="Emotional tone")
    p1.add_argument("--duration", type=float, default=None, help="Target duration in seconds")
    p1.add_argument("--platform", default=None, help="Target platform, e.g. YouTube Shorts, TikTok")
    p1.add_argument("--video-model", default=None, help="Target video model, e.g. veo, kling, sora")
    p1.add_argument("--output", default="outputs/master_script.json", help="Where to write the result")
    p1.set_defaults(func=cmd_phase1)

    p2 = subparsers.add_parser("phase2", help="Plan and chunk scenes into model-ready clips")
    p2.add_argument("--input", required=True, help="Path to a Phase 1 master_script.json file")
    p2.add_argument("--story-bible", required=True, help="Path to the Phase 0 story_bible.json")
    p2.add_argument("--min-clip", type=float, default=8.0, help="Minimum clip duration in seconds (Google Flow/Veo requires >= 8s)")
    p2.add_argument("--max-clip", type=float, default=8.0, help="Maximum clip duration in seconds")
    p2.add_argument("--video-model", default=None, help="Target video model, e.g. veo, kling, sora")
    p2.add_argument("--output", default="outputs/scene_plan.json", help="Where to write the result")
    p2.set_defaults(func=cmd_phase2)

    p2_shorts = subparsers.add_parser(
        "phase2-shorts", help="Create semantic scenes for image-based Shorts prompts"
    )
    p2_shorts.add_argument("--input", required=True, help="Path to a Phase 1 master_script.json file")
    p2_shorts.add_argument("--story-bible", required=True, help="Path to the Phase 0 story_bible.json")
    p2_shorts.add_argument(
        "--output", default="outputs/shorts_scene_plan.json", help="Where to write the semantic scene plan"
    )
    p2_shorts.set_defaults(func=cmd_phase2_shorts)

    p3 = subparsers.add_parser("phase3", help="Resolve clips into camera-ready video-model prompts (no API key needed)")
    p3.add_argument("--input", required=True, help="Path to a Phase 2 scene_plan.json file")
    p3.add_argument("--story-bible", required=True, help="Path to the Phase 0 story_bible.json")
    p3.add_argument("--video-model", default="veo", help="Target video model prompt syntax, e.g. veo, kling, sora")
    p3.add_argument("--aspect-ratio", default="16:9", help="Output aspect ratio, e.g. 16:9, 9:16")
    p3.add_argument("--resolution", default=None, help="e.g. 1080p, 4K")
    p3.add_argument("--no-audio", action="store_true", help="Omit the Audio: line from prompts")
    p3.add_argument("--no-dialogue", action="store_true", help="Render narration as ambient context instead of spoken voiceover")
    p3.add_argument("--negative-prompt-extra", default=None, help="Comma-separated extra negative-prompt terms")
    p3.add_argument("--style-notes", default=None, help="Extra style/ambiance note appended to every prompt, e.g. model-specific clip-length reminder")
    p3.add_argument("--output", default="outputs/video_prompts.json", help="Where to write the result")
    p3.set_defaults(func=cmd_phase3)

    p3_images = subparsers.add_parser(
        "phase3-images", help="Resolve Shorts scenes into provider-neutral image-generation prompts"
    )
    p3_images.add_argument("--input", required=True, help="Path to a Phase 2 Shorts scene-plan JSON file")
    p3_images.add_argument("--story-bible", required=True, help="Path to the Phase 0 story_bible.json")
    p3_images.add_argument("--visual-style", default=None, help="Optional visual style override")
    p3_images.add_argument(
        "--negative-prompt-extra", default=None, help="Comma-separated additional negative prompt terms"
    )
    p3_images.add_argument("--output", default="outputs/image_prompts.json", help="Where to write the prompt package")
    p3_images.set_defaults(func=cmd_phase3_images)

    exporter = subparsers.add_parser(
        "export-prompts", help="Export an image-prompt package as JSON, TXT, or Markdown"
    )
    exporter.add_argument("--input", required=True, help="Path to a Phase 3 image-prompt package JSON file")
    exporter.add_argument("--format", choices=["json", "txt", "markdown"], required=True)
    exporter.add_argument("--output", required=True, help="Path for the exported file")
    exporter.set_defaults(func=cmd_export_prompts)

    p4_images = subparsers.add_parser(
        "phase4-images",
        help="Render actual images (one per scene) from a Phase 3 image-prompt package, "
             "and build the narration-sync manifest",
    )
    p4_images.add_argument("--input", required=True, help="Path to a Phase 3 image_prompts.json file")
    p4_images.add_argument(
        "--output-dir", default="outputs/images",
        help="Directory to write scene_NN.png files + sync_manifest.json/narration.srt/narration_script.txt",
    )
    p4_images.add_argument(
        "--backend", default=None, choices=["pollinations", "comfyui"],
        help="Image backend to use; defaults to IMAGE_BACKEND in .env (pollinations if unset)",
    )
    p4_images.add_argument("--seed", type=int, default=None, help="Base seed; scene N uses seed+N for reproducibility")
    p4_images.add_argument("--force", action="store_true", help="Re-render every scene even if its image file already exists")
    p4_images.set_defaults(func=cmd_phase4_images)

    p4 = subparsers.add_parser("phase4", help="Render clips via Google Veo (requires GEMINI_API_KEY)")
    p4.add_argument("--input", required=True, help="Path to a Phase 3 video_prompts.json file")
    p4.add_argument("--output", default="outputs/videos", help="Directory to write rendered .mp4 clips + manifest.json")
    p4.add_argument("--model", default=None, help="Veo model override, e.g. veo-3.1-generate-preview")
    p4.add_argument("--resolution", default=None, help="e.g. 1080p, 4k")
    p4.add_argument("--poll-interval", type=int, default=None, help="Seconds between operation status polls")
    p4.add_argument("--max-wait", type=int, default=None, help="Max seconds to wait for one clip before failing it")
    p4.add_argument("--max-parallel", type=int, default=1, help="Number of clips to render concurrently")
    p4.add_argument("--max-retries", type=int, default=1, help="Retries per clip on a retryable error (e.g. 429, 5xx)")
    p4.add_argument("--retry-backoff", type=float, default=30.0, help="Seconds to wait before the first retry; doubles each subsequent retry")
    p4.add_argument("--retry-backoff-max", type=float, default=300.0, help="Cap on the backoff delay in seconds")
    p4.add_argument("--no-resume", action="store_true", help="Re-render every clip even if its output file already exists")
    p4.set_defaults(func=cmd_phase4)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
