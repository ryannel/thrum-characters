"""Structured prompt compiler wiring Character DNA, Looks, Reference bindings, and proven 10-point rotation prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .models import (
    COVERAGE_MODES,
    POSE_PRESETS,
    VIEW_BY_ID,
    CharacterDNA,
    CharacterProject,
    LookPreset,
)

TOKEN_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")

AVAILABLE_TOKENS: list[dict[str, str]] = [
    {"token": "{{name}}", "label": "Name", "desc": "Character name"},
    {"token": "{{identity}}", "label": "Identity", "desc": "Age, presentation, height, complexion & build"},
    {"token": "{{face}}", "label": "Face", "desc": "Face structure, eyes, nose & lips"},
    {"token": "{{marks}}", "label": "Marks", "desc": "Freckles, moles, scars & skin texture"},
    {"token": "{{build}}", "label": "Build", "desc": "Body proportions & height"},
    {"token": "{{hair}}", "label": "Hair", "desc": "Active hairstyle, hair colour & facial hair"},
    {"token": "{{outfit}}", "label": "Outfit", "desc": "Active wardrobe, footwear & accessories"},
    {"token": "{{pose}}", "label": "Pose", "desc": "Selected pose preset"},
    {"token": "{{camera_angle}}", "label": "Camera Angle", "desc": "Exact view angle instruction (for 10-pt rotation)"},
    {"token": "{{lighting}}", "label": "Lighting", "desc": "Studio lighting setup"},
    {"token": "{{background}}", "label": "Background", "desc": "Studio backdrop"},
    {"token": "{{style}}", "label": "Art Style", "desc": "Photographic / art direction"},
]


@dataclass(frozen=True)
class ReferenceBinding:
    role: str  # pose_guide | anchor_front | anchor_back | anchor_west | anchor_east | face | body | outfit | hair | style
    label: str
    path: str


@dataclass(frozen=True)
class CompiledPrompt:
    positive: str
    negative: str
    provider_style: str  # minimax_h3 | nano_banana | generic
    variables: dict[str, str]
    reference_bindings: list[dict[str, str]]
    warnings: list[str]


def effective_dna_with_look(dna: CharacterDNA, look: LookPreset | None) -> CharacterDNA:
    if look is None:
        return dna
    d = dna.to_dict()
    d["hair_style"] = look.hair_style
    d["hair_color"] = look.hair_color
    d["facial_hair"] = look.facial_hair
    d["outfit"] = look.outfit
    d["footwear"] = look.footwear
    d["accessories"] = look.accessories
    return CharacterDNA.from_dict(d)


def build_variable_map(
    dna: CharacterDNA,
    *,
    pose_preset: str = "makehuman_forward_w",
    view_id: str = "front",
    coverage_mode: str = "clothed_turnaround",
    look: LookPreset | None = None,
) -> dict[str, str]:
    eff = effective_dna_with_look(dna, look)
    pose_info = POSE_PRESETS.get(pose_preset, POSE_PRESETS["makehuman_forward_w"])
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    cov_info = COVERAGE_MODES.get(coverage_mode, COVERAGE_MODES["feathered_blue_pigment"])

    hair_parts = [p.strip() for p in (eff.hair_color, eff.hair_style) if p and p.strip().lower() != "none"]
    if eff.facial_hair and eff.facial_hair.strip().lower() != "none":
        hair_parts.append(f"with {eff.facial_hair.strip()}")
    hair_phrase = " ".join(hair_parts)

    outfit_parts = [p.strip() for p in (eff.outfit, eff.footwear) if p and p.strip().lower() != "none"]
    if eff.accessories and eff.accessories.strip().lower() not in ("none", "none, no jewelry or glasses"):
        outfit_parts.append(eff.accessories.strip())
    outfit_phrase = ", ".join(outfit_parts)

    id_parts: list[str] = []
    if eff.age.strip() and eff.gender_presentation.strip():
        id_parts.append(f"fictional {eff.age.strip()}-year-old {eff.gender_presentation.strip()}")
    elif eff.gender_presentation.strip():
        id_parts.append(f"fictional {eff.gender_presentation.strip()}")
    elif eff.age.strip():
        id_parts.append(f"fictional {eff.age.strip()}-year-old adult")
    if eff.height_cm and (eff.build.strip() or id_parts):
        id_parts.append(f"{eff.height_cm} cm tall")
    if eff.ancestry_complexion.strip():
        id_parts.append(eff.ancestry_complexion.strip())
    if eff.build.strip():
        id_parts.append(eff.build.strip())
    identity = ", ".join(id_parts)

    face_parts = [p.strip() for p in (eff.face_structure, eff.eyes, eff.nose_lips) if p and p.strip()]
    face = "; ".join(face_parts)

    return {
        "name": eff.name.strip(),
        "age": eff.age.strip(),
        "height": f"{eff.height_cm} cm" if eff.height_cm else "",
        "identity": identity,
        "face": face,
        "marks": eff.distinctive_marks.strip(),
        "build": ", ".join(p for p in (f"{eff.height_cm} cm tall" if eff.height_cm else "", eff.build.strip()) if p),
        "hair": hair_phrase,
        "outfit": outfit_phrase,
        "pose": pose_info["prompt_phrase"],
        "camera_angle": view_spec.nano_angle_brief,
        "coverage": cov_info["prompt_phrase"],
        "lighting": eff.lighting.strip(),
        "background": eff.background.strip(),
        "style": eff.art_style.strip(),
    }


def _join_nonempty(*clauses: str, sep: str = " ") -> str:
    return sep.join(c.strip() for c in clauses if c and c.strip())


def interpolate_template(template: str, variables: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return variables.get(key, match.group(0))

    return TOKEN_RE.sub(_repl, template).strip()


def _format_ref_bindings_h3(bindings: list[ReferenceBinding], view_id: str, dna: CharacterDNA) -> str:
    """MiniMax H3 role-explicit <Picture N> / <Subject 1> prompt header."""
    lines: list[str] = []
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    subject_introduced = False

    for idx, ref in enumerate(bindings, 1):
        pic = f"<Picture {idx}>"
        if ref.role == "pose_guide":
            lines.append(f"The standing grey 3D mannequin in {pic} defines the {view_spec.h3_angle_brief}.")
        elif ref.role == "face":
            age_note = f", age ({dna.age})" if dna.age.strip() else ""
            if not subject_introduced:
                lines.append(
                    f"The person in {pic} is <Subject 1>, supplying exact facial identity, skull proportions"
                    f"{age_note}, complexion, and natural features. Keep the lighting, head tilt, and background of {pic} out of the result."
                )
                subject_introduced = True
            else:
                lines.append(
                    f"The person in {pic} confirms <Subject 1>'s exact facial bone structure, nose bridge, lips, eyes, and marks."
                )
        elif ref.role.startswith("anchor_"):
            angle_name = ref.role.replace("anchor_", "").replace("_", " ")
            if not subject_introduced:
                lines.append(
                    f"The person in {pic} is <Subject 1>, seen from the {angle_name} view, supplying exact full-body build, "
                    f"proportions, complexion, and studio lighting."
                )
                subject_introduced = True
            else:
                lines.append(f"{pic} ({angle_name}) shows the exact same <Subject 1> in one fixed stance.")
        elif ref.role == "body":
            lines.append(f"{pic} supplies the target body build and natural proportions for <Subject 1>.")
        elif ref.role == "outfit":
            lines.append(f"{pic} supplies the clothing design, fabric texture, and silhouette to dress <Subject 1> in.")
        elif ref.role == "hair":
            lines.append(f"{pic} supplies the target hairstyle, volume, and hair colour for <Subject 1>.")
        elif ref.role == "style":
            lines.append(f"{pic} guides the photographic texture and realism level.")

    return " ".join(lines)


def _format_ref_bindings_nano(bindings: list[ReferenceBinding]) -> str:
    """Nano Banana Image 1..N conditioning instructions."""
    if not bindings:
        return ""
    lines: list[str] = []
    for idx, ref in enumerate(bindings, 1):
        img = f"Image {idx}"
        if ref.role == "pose_guide":
            lines.append(
                f"Align exact body rotation, head direction (zero extra neck turn), limb/hand positions, and vertical scale "
                f"to the pose guide in {img}. Do NOT draw any grey mannequin, stick lines, or arrows in the output."
            )
        elif ref.role == "face":
            lines.append(f"Preserve the exact facial identity, eyes, nose, lips, and natural marks from {img}.")
        elif ref.role.startswith("anchor_"):
            angle_name = ref.role.replace("anchor_", "").replace("_", " ")
            lines.append(
                f"Match the EXACT SAME person from {img} ({angle_name} view) — identical face, build, proportions, skin tone, and markings."
            )
        elif ref.role == "body":
            lines.append(f"Match the overall body proportions and silhouette from {img}.")
        elif ref.role == "outfit":
            lines.append(f"Dress the character in the garment style and details shown in {img}.")
        elif ref.role == "hair":
            lines.append(f"Match the hairstyle and hair colour shown in {img}.")
        elif ref.role == "style":
            lines.append(f"Match the photographic finish and realism shown in {img}.")
    return " ".join(lines)


def compile_prompt(
    project: CharacterProject,
    *,
    stage: str = "explore",
    framing: str = "full_body",
    view_id: str = "front",
    provider_id: str | None = None,
    look_id: str | None = None,
    pose_preset: str | None = None,
    coverage_mode: str | None = None,
    custom_positive: str | None = None,
    custom_negative: str | None = None,
    retry_note: str = "",
    reference_bindings: list[ReferenceBinding] | None = None,
    supports_native_negative: bool = False,
) -> CompiledPrompt:
    """Compile a prompt-first instruction tailored for the stage, view, and target provider.

    Works seamlessly from a completely blank slate (just a user-written prompt) AND weaves in
    any optional persistent Character Variables or active Look overrides automatically.
    """
    provider = provider_id or project.active_provider
    pose = pose_preset or ("portrait_bust" if framing == "portrait" else project.active_pose)
    cov = coverage_mode or (project.active_coverage if stage == "turnaround" else "clothed_turnaround")
    # Only apply a Look automatically during Wardrobe or Clothed Turnaround (never hijacking blank-slate Concept!)
    use_look = None
    if stage == "wardrobe" or (stage == "turnaround" and cov == "clothed_turnaround"):
        use_look = next((lk for lk in project.looks if lk.id == (look_id or project.active_look_id)), None)
    eff_dna = effective_dna_with_look(project.dna, use_look)
    variables = build_variable_map(
        project.dna,
        pose_preset=pose,
        view_id=view_id,
        coverage_mode=cov,
        look=use_look,
    )
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    bindings = list(reference_bindings or [])
    warnings: list[str] = []

    is_h3 = provider == "minimax_h3"
    provider_style = "minimax_h3" if is_h3 else ("nano_banana" if provider == "nano_banana" else "generic")
    negative = (custom_negative if custom_negative is not None else (project.negative_prompt or eff_dna.default_negative)).strip()

    view_override = project.view_prompt_overrides.get(view_id, "").strip() if stage == "turnaround" else ""
    raw_user_prompt = (custom_positive if custom_positive is not None else project.positive_template).strip()
    user_prompt = interpolate_template(raw_user_prompt, variables) if raw_user_prompt else ""

    # Assemble any non-empty optional persistent Character Variables (omitting blank fields cleanly!)
    var_clauses = _join_nonempty(
        f"Identity: {variables['identity']}." if variables["identity"] else "",
        f"Face: {variables['face']}." if variables["face"] else "",
        f"Distinctive marks: {variables['marks']}." if variables["marks"] else "",
    )
    studio_clauses = _join_nonempty(
        f"{variables['style']}." if variables["style"] else "",
        f"{variables['lighting']}." if variables["lighting"] else "",
        f"{variables['background']}." if variables["background"] else "",
    )

    if stage == "turnaround":
        is_hairless_sculpt = cov != "clothed_turnaround"
        if view_override:
            body_text = interpolate_template(view_override, variables)
        else:
            # Carry the user's landed Concept prompt forward into all 10 angles!
            character_brief = _join_nonempty(
                f"Character brief (preserve this person's face, age, complexion, and build): {user_prompt}" if user_prompt else "",
                var_clauses,
            )
            appearance_clause = (
                f"Sculpt prep appearance (override any hair or clothing from the brief): {variables['coverage']}."
                if is_hairless_sculpt
                else _join_nonempty(
                    f"Hair: {variables['hair']}." if variables["hair"] else "",
                    f"Wardrobe: {variables['outfit']}." if variables["outfit"] else "",
                )
            )

            if is_h3:
                header = _format_ref_bindings_h3(bindings, view_id, eff_dna)
                subject_ref = "<Subject 1>" if any(b.role != "pose_guide" for b in bindings) else "one fictional adult"
                bracket_note = ""
                if len(view_spec.brackets) == 2 and any(b.role.startswith("anchor_") for b in bindings):
                    bracket_note = (
                        f" Take the camera exactly halfway between the two anchor angles ({view_spec.brackets[0]} and {view_spec.brackets[1]})."
                    )
                body_text = _join_nonempty(
                    header,
                    f"The target image is a single unretouched, photorealistic, full-length orthographic studio photograph of {subject_ref} "
                    f"matching the {view_spec.h3_angle_brief}.{bracket_note}",
                    character_brief,
                    appearance_clause,
                    f"Use a level long-lens orthographic camera at mid-height, {variables['lighting']}, on {variables['background']}, "
                    f"crisp focus head to toe, no cast shadows, no text or graphics.",
                )
            else:
                ref_header = _format_ref_bindings_nano(bindings)
                body_text = _join_nonempty(
                    "Photorealistic technical 3D modelling orthographic turntable photograph of ONE fictional adult.",
                    character_brief,
                    appearance_clause,
                    f"\n\nCamera angle: {view_spec.nano_angle_brief}",
                    f"\n\nPose: {variables['pose']}.",
                    f"\n{ref_header}" if ref_header else "",
                    f"\n\nCamera & studio: orthographic parallel-projection camera, {studio_clauses} "
                    "Single full-length figure only, crisp focus head to toe, no shadows on background, no text, no labels, no guides.",
                )
    elif stage == "wardrobe":
        # Anchor identity to Hero + Concept brief, swapping ONLY hair & outfit from the active Look!
        look_clause = _join_nonempty(
            f"Hair: {variables['hair']}." if variables["hair"] else "",
            f"Wardrobe: {variables['outfit']}." if variables["outfit"] else "",
        )
        frame_clause = (
            "Front-facing head and shoulders portrait, 105mm portrait lens, looking straight at camera, entire hairstyle in frame."
            if framing == "portrait"
            else f"Full-length head-to-toe studio photograph. Pose: {variables['pose']}."
        )
        core = _join_nonempty(
            "One fictional adult. Keep the exact same person's facial identity, age, proportions, skin tone, and marks locked; change ONLY the hair and wardrobe.",
            f"Base person: {user_prompt}" if user_prompt else "",
            var_clauses,
            look_clause,
            frame_clause,
            studio_clauses,
        )
        ref_prefix = _format_ref_bindings_h3(bindings, view_id, eff_dna) if is_h3 else _format_ref_bindings_nano(bindings)
        body_text = f"{ref_prefix}\n\n{core}".strip() if ref_prefix else core
    else:
        # Stages: explore | confirm — Prompt-first! Your prompt leads, optional Variables & studio framing support it.
        frame_clause = (
            "Front-facing head and tops of shoulders casting portrait, 105mm portrait lens, looking straight at camera, head level and centered, calm neutral expression."
            if framing == "portrait"
            else f"Full-length head-to-toe character concept studio photograph, single figure with clean margin around head and feet. Pose: {variables['pose']}."
        )
        optional_traits = _join_nonempty(
            var_clauses,
            f"Hair: {variables['hair']}." if variables["hair"] and not user_prompt else "",
            f"Wardrobe: {variables['outfit']}." if variables["outfit"] and not user_prompt else "",
        )
        lead_prompt = user_prompt if user_prompt else "One fictional adult character."
        if lead_prompt and lead_prompt[-1] not in ".!?":
            lead_prompt += "."
        core = _join_nonempty(
            lead_prompt,
            optional_traits,
            frame_clause,
            studio_clauses,
        )
        ref_prefix = _format_ref_bindings_h3(bindings, view_id, eff_dna) if is_h3 else _format_ref_bindings_nano(bindings)
        body_text = f"{ref_prefix}\n\n{core}".strip() if ref_prefix else core

    if retry_note.strip():
        body_text = f"{body_text}\n\nAdjustment: {retry_note.strip()}"

    if negative and not supports_native_negative:
        body_text = f"{body_text}\n\nStrictly avoid: {negative}."
        warnings.append(
            f"Provider '{provider}' does not have a separate negative prompt field — exclusions were woven cleanly into the prompt."
        )

    return CompiledPrompt(
        positive=body_text,
        negative=negative if supports_native_negative else "",
        provider_style=provider_style,
        variables=variables,
        reference_bindings=[{"role": b.role, "label": b.label, "path": b.path} for b in bindings],
        warnings=warnings,
    )
