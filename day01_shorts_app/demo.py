"""Local, dependency-free assets for reliable product demonstrations."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from phase3.image_schemas import ImagePromptPackage, ImagePromptProject, ImagePromptScene, PromptContinuity

SCENE_BEATS = (
    ("The hook", "Open on a striking, cinematic first impression."),
    ("The context", "Reveal the world and make the idea immediately clear."),
    ("The discovery", "Move closer to the detail that changes the story."),
    ("The turning point", "Build momentum with a bold visual shift."),
    ("The payoff", "Deliver the key insight in a memorable composition."),
    ("The close", "End with a confident image that lingers."),
)
PALETTES = (("#ff875f", "#43234b", "#121326"), ("#8bd8ff", "#243a75", "#101426"), ("#f5c561", "#a5444a", "#22172c"), ("#b09bff", "#405388", "#12192d"), ("#83e4b6", "#17646c", "#10202b"), ("#ff9eba", "#694282", "#1e1731"))


def build_demo_package(topic: str, duration_seconds: int, visual_style: str) -> ImagePromptPackage:
    """Build a presentation-ready package with the same shape as Phase 3."""
    scene_duration = round(duration_seconds / len(SCENE_BEATS), 1)
    scenes = []
    for index, (title, direction) in enumerate(SCENE_BEATS, start=1):
        narration = f"{topic}. {direction} This is the {title.lower()} of our visual story."
        scenes.append(ImagePromptScene(
            scene_id=f"DEMO{index:03d}", parent_scene_id=f"DEMO_SCENE{index:03d}", scene_index=index,
            duration_seconds=scene_duration, narration=narration, visual_concept=f"{title}: {direction}",
            image_prompt=f"{visual_style} vertical 9:16 cinematic concept art for {topic}; {direction.lower()} Rich lighting, editorial composition, no text.",
            negative_prompt="text, watermark, logo, low quality, distorted anatomy",
            continuity=PromptContinuity(location="A cohesive cinematic visual world"),
        ))
    return ImagePromptPackage(project=ImagePromptProject(title=topic, topic=topic, duration_seconds=duration_seconds, visual_style=visual_style), narration=" ".join(scene.narration or "" for scene in scenes), scenes=scenes)


def write_demo_visuals(package: ImagePromptPackage, output_dir: Path) -> dict[str, str]:
    """Write polished local SVG scene cards and return scene-id-to-filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames: dict[str, str] = {}
    for scene, palette in zip(package.scenes, PALETTES, strict=True):
        title, beat = package.project.title[:46], scene.visual_concept.split(":", 1)[0]
        color_a, color_b, color_c = palette
        canvas = Image.new("RGB", (1080, 1920), color_c)
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.ellipse((530, 100, 1200, 770), fill=color_a + "A0")
        draw.ellipse((-250, 1150, 500, 1900), fill=color_b + "B0")
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay.filter(ImageFilter.GaussianBlur(55)))
        draw = ImageDraw.Draw(canvas)
        regular = ImageFont.truetype("arial.ttf", 32)
        heading = ImageFont.truetype("arialbd.ttf", 74)
        subheading = ImageFont.truetype("arial.ttf", 46)
        draw.rounded_rectangle((74, 78, 1006, 1842), radius=28, outline=(255, 255, 255, 90), width=3)
        draw.text((124, 150), "AI SHORTS STUDIO · DEMO", fill=(255, 255, 255, 210), font=regular)
        draw.multiline_text((124, 810), title, fill="white", font=heading, spacing=12)
        draw.text((124, 1010), beat, fill=(255, 255, 255, 220), font=subheading)
        draw.text((124, 1715), f"SCENE {scene.scene_index:02d} / {len(package.scenes):02d}", fill=(255, 255, 255, 190), font=regular)
        filename = f"scene_{scene.scene_index:02d}.png"
        canvas.convert("RGB").save(output_dir / filename, "PNG")
        filenames[scene.scene_id] = filename
    return filenames
