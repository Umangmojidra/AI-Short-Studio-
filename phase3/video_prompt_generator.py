"""
Orchestrates a single Phase 3 run: resolve every clip's Story Bible IDs +
continuity_state into a self-contained, camera-ready prompt in the target
video model's syntax.

No LLM, no retry loop - this is a pure resolve-and-format step. If a clip
references an ID that isn't in the Story Bible, that's a data integrity
problem (Phase 2 should have caught it already), so we raise immediately
rather than retrying, and validate_video_prompts is there to catch it
defensively in case scene_plan.json was hand-edited between phases.

Because Veo generates every clip independently with no memory of prior
clips, three things are deliberately repeated *identically, word-for-word*
in every single prompt rather than stated once: the narrator voice
descriptor, a story-throughline anchor, and full character identity. That
repetition is the only lever text-only prompting has for cross-clip
consistency - it's not redundancy, it's compensating for Veo's statelessness.
"""

from typing import Dict, List, Optional

from phase0.schemas import CharacterBibleEntry, LocationBibleEntry, ObjectBibleEntry
from phase2.schemas import Clip
from phase3 import prompts
from phase3.schemas import Phase3Input, Phase3Output, VideoPrompt, CharacterReference
from phase3.validators import validate_video_prompts


def generate_video_prompts(input_data: Phase3Input) -> tuple[Phase3Output, list[str]]:
    """Returns (output, warnings). Raises ValueError on unresolved ID references."""
    bible = input_data.story_bible
    char_by_id: Dict[str, CharacterBibleEntry] = {c.character_id: c for c in bible.characters}
    loc_by_id: Dict[str, LocationBibleEntry] = {l.location_id: l for l in bible.locations}
    obj_by_id: Dict[str, ObjectBibleEntry] = {o.object_id: o for o in bible.objects}

    clips = input_data.scene_plan.clips
    total_clips = len(clips)
    script_mode = input_data.scene_plan.script_mode

    # Computed once, reused identically in every clip - see module docstring.
    # In dialogue mode there is no single narrator, so voice_reference is left
    # blank; each line is instead attributed to its own speaking character's
    # Story Bible voice_notes (see _build_clip_prompt).
    voice_reference = (
        prompts.render_voice_direction(
            input_data.scene_plan.narration_voice_persona,
            input_data.scene_plan.narration_style,
        )
        if script_mode == "narration"
        else ""
    )
    story_logline = input_data.scene_plan.video_objective or input_data.scene_plan.source_video_title

    # Verbatim pass-through from Phase 2 (itself a verbatim pass-through of
    # Phase 1's validated dialogue) - keyed for O(1) lookup by clip.dialogue_line_ids.
    dialogue_lines_by_id = (
        {line.line_id: line for line in input_data.scene_plan.dialogue.lines}
        if input_data.scene_plan.dialogue else {}
    )

    video_prompts: List[VideoPrompt] = []
    used_char_ids: set = set()

    for i, clip in enumerate(clips):
        prev_clip = clips[i - 1] if i > 0 else None
        next_clip = clips[i + 1] if i < total_clips - 1 else None
        video_prompts.append(
            _build_clip_prompt(
                clip, i + 1, total_clips, prev_clip, next_clip,
                input_data, char_by_id, loc_by_id, obj_by_id,
                voice_reference, story_logline, dialogue_lines_by_id,
            )
        )
        used_char_ids.update(clip.continuity_state.character_ids)

    reference_sheet = [
        CharacterReference(
            character_id=cid,
            name=char_by_id[cid].name,
            anchor_description=prompts.render_character_anchor(
                char_by_id[cid], outfit_delta=None, concise=False
            ),
        )
        for cid in sorted(used_char_ids)
        if cid in char_by_id
    ]

    output = Phase3Output(
        source_video_title=input_data.scene_plan.source_video_title,
        target_video_model=input_data.target_video_model,
        total_duration_seconds=input_data.scene_plan.total_duration_seconds,
        aspect_ratio=input_data.veo_settings.aspect_ratio,
        story_logline=story_logline,
        voice_reference=voice_reference,
        character_reference_sheet=reference_sheet,
        content_guidelines=prompts.render_content_guidelines(bible.global_constraints.content_constraints),
        prompts=video_prompts,
    )

    warnings = validate_video_prompts(output, input_data)
    hard_errors = [w for w in warnings if not w.startswith("WARNING:")]
    if hard_errors:
        raise ValueError(
            "Phase 3 produced prompts with unresolved/invalid references:\n- "
            + "\n- ".join(hard_errors)
        )
    return output, [w for w in warnings if w.startswith("WARNING:")]


def _build_clip_prompt(
    clip: Clip,
    clip_position: int,
    total_clips: int,
    prev_clip: Optional[Clip],
    next_clip: Optional[Clip],
    input_data: Phase3Input,
    char_by_id: Dict[str, CharacterBibleEntry],
    loc_by_id: Dict[str, LocationBibleEntry],
    obj_by_id: Dict[str, ObjectBibleEntry],
    voice_reference: str,
    story_logline: str,
    dialogue_lines_by_id: Dict[str, object],
) -> VideoPrompt:
    cs = clip.continuity_state
    bible = input_data.story_bible
    settings = bible.settings
    veo = input_data.veo_settings
    continuity_notes: List[str] = []

    # --- Narrative context (story cohesion) ---
    narrative_context = prompts.render_narrative_context(
        story_logline, clip_position, total_clips, clip.narrative_beat, clip.scene_purpose
    )

    # --- Subject / Action ---
    # continuity_state.outfit_delta is a single shared field, not per-character.
    # With multiple characters in a clip, Phase 2 packs deltas for ALL of them
    # into one combined string (e.g. "Priya: sleeves rolled up; Ananya: ...").
    # Attributing that whole blob to every individual character's wardrobe line
    # would put Ananya's and Arjun's changes inside Priya's description too -
    # confusing Veo about who actually changed what. So: only fold outfit_delta
    # into the character anchor when there's exactly one character (unambiguous);
    # otherwise it's stated once, separately, as a shared clip-level note.
    unambiguous_delta = cs.outfit_delta if len(cs.character_ids) == 1 else None
    char_descs = []
    for cid in cs.character_ids:
        char = char_by_id.get(cid)
        if char is None:
            continuity_notes.append(f"WARNING: unresolved character_id '{cid}' - skipped")
            continue
        char_descs.append(prompts.render_character_anchor(char, unambiguous_delta, concise=True))
    subject_and_action = " ".join(char_descs)
    if cs.outfit_delta and unambiguous_delta is None:
        subject_and_action += f" This clip's wardrobe notes: {prompts.truncate_words(cs.outfit_delta, 30)}."
    subject_and_action += (
        f" Positioned: {cs.position}. Emotion: {cs.emotion}. Action: {clip.visual_summary}"
    )

    # --- Context ---
    location = loc_by_id.get(cs.location_id)
    if location is None:
        continuity_notes.append(f"WARNING: unresolved location_id '{cs.location_id}' - skipped")
        location_text = ""
    else:
        location_text = prompts.render_location(location, concise=True)

    held_object_descs = []
    for oid in cs.held_objects:
        obj = obj_by_id.get(oid)
        if obj is None:
            continuity_notes.append(f"WARNING: unresolved object_id '{oid}' - skipped")
            continue
        held_object_descs.append(prompts.render_object(obj, concise=True))
    objects_text = f" In frame/held: {', '.join(held_object_descs)}." if held_object_descs else ""
    scene_context = f"{location_text}{objects_text}"

    # --- Cinematography (+ transition guidance for smooth cuts) ---
    cinematography = clip.camera_notes.strip()
    transition_guidance = prompts.render_transition_guidance(prev_clip, next_clip)
    if transition_guidance:
        cinematography = f"{cinematography} {transition_guidance}"

    # --- Style & Ambiance ---
    style_and_ambiance = prompts.render_style_and_ambiance(
        visual_style_rules=bible.global_constraints.visual_style_rules,
        mood=settings.mood,
        tone=settings.tone,
        style=settings.style,
        extra_style_notes=veo.extra_style_notes,
    )

    # --- Audio (voice-consistent narration OR attributed character dialogue) ---
    audio = None
    if input_data.scene_plan.script_mode == "dialogue":
        if veo.include_audio and clip.dialogue_line_ids:
            rendered_lines = []
            for lid in clip.dialogue_line_ids:
                line = dialogue_lines_by_id.get(lid)
                if line is None:
                    continuity_notes.append(f"WARNING: unresolved dialogue line_id '{lid}' - skipped")
                    continue
                speaker = char_by_id.get(line.speaker_character_id)
                if speaker is None:
                    continuity_notes.append(
                        f"WARNING: dialogue line '{lid}' has unresolved "
                        f"speaker_character_id '{line.speaker_character_id}' - skipped"
                    )
                    continue
                rendered_lines.append(
                    prompts.render_dialogue_line(speaker.name, speaker.voice_notes, line.parenthetical, line.text)
                )
            if rendered_lines:
                audio = "Dialogue (verbatim - do not alter wording):\n" + "\n".join(rendered_lines)
    else:
        if veo.include_audio and clip.narration:
            if veo.narration_as_dialogue:
                audio = f'Voiceover narration, in this exact voice - {voice_reference}: "{clip.narration}"'
            else:
                audio = (
                    f"Ambient sound fitting the scene; narration (not spoken on-camera, "
                    f"voice reference {voice_reference}): {clip.narration}"
                )

    # --- Negative prompt ---
    negative_prompt = prompts.render_negative_prompt(
        extra_negative_prompts=veo.extra_negative_prompts,
    )

    prompt_text = prompts.assemble_prompt_text(
        narrative_context=narrative_context,
        cinematography=cinematography,
        subject_and_action=subject_and_action,
        scene_context=scene_context,
        style_and_ambiance=style_and_ambiance,
        audio=audio,
        negative_prompt=negative_prompt,
    )

    if cs.outfit_delta:
        continuity_notes.append(
            f"NOTE: outfit_delta applied this clip only ('{cs.outfit_delta}') - "
            "not part of the Story Bible baseline wardrobe."
        )

    return VideoPrompt(
        clip_id=clip.clip_id,
        parent_scene_id=clip.parent_scene_id,
        est_duration_seconds=clip.est_duration_seconds,
        narrative_context=narrative_context,
        cinematography=cinematography,
        subject_and_action=subject_and_action,
        scene_context=scene_context,
        style_and_ambiance=style_and_ambiance,
        audio=audio,
        negative_prompt=negative_prompt,
        prompt_text=prompt_text,
        continuity_notes=continuity_notes,
    )
