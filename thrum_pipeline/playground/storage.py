"""Atomic filesystem storage for Character Playground projects, references, guides, and 3D sculpt handoff."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..contract import ROOT, assert_not_holdout
from ..receipts import atomic_write_bytes, atomic_write_json, sha256_bytes
from .models import (
    STARTER_PRESETS,
    VIEWS_10,
    CharacterDNA,
    CharacterProject,
    GenerationRecord,
    LookPreset,
    ReferenceAsset,
    utc_now_iso,
)

PLAYGROUND_ROOT = ROOT / "workspace" / "playground"
PROVIDERS_CONFIG_PATH = PLAYGROUND_ROOT / "_providers.json"
SCULPT_READY_ROOT = ROOT / "workspace" / "sculpt-ready"

# Proven 10-view MakeHuman pose guides already built in workspace
GUIDE_SOURCES: dict[str, tuple[Path, str]] = {
    "stick": (ROOT / "workspace" / "mara-makehuman-10view" / "guides", "stick_{view}.png"),
    "mono": (ROOT / "workspace" / "mara-h3-spike" / "guides", "mono_{view}.png"),
    "clay": (ROOT / "workspace" / "mara-makehuman-10view" / "guides", "guide_{view}.png"),
    "mask": (ROOT / "workspace" / "mara-makehuman-10view" / "guides", "guide_{view}_mask.png"),
}

ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,48}$")


def slugify_id(raw: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    if not s or not s[0].isalpha():
        s = "char-" + (s or secrets.token_hex(3))
    return s[:48]


def validate_character_id(char_id: str) -> str:
    if not ID_RE.fullmatch(char_id):
        raise ValueError(
            "Character ID must start with a lowercase letter and contain only lowercase letters, numbers, '-' or '_'."
        )
    assert_not_holdout(char_id, allow_frozen_holdout=False)
    return char_id


def project_dir(char_id: str) -> Path:
    validate_character_id(char_id)
    return PLAYGROUND_ROOT / char_id


def project_json_path(char_id: str) -> Path:
    return project_dir(char_id) / "project.json"


def resolve_guide_path(view_id: str, guide_style: str = "auto", provider_id: str = "nano_banana") -> Path | None:
    """Resolve the best available 10-view MakeHuman pose guide image for a view & provider."""
    if guide_style == "none":
        return None
    if guide_style == "auto":
        order = ("mono", "clay", "stick") if provider_id == "minimax_h3" else ("stick", "clay", "mono")
    else:
        order = (guide_style, "clay", "mono", "stick")
    for style in order:
        spec = GUIDE_SOURCES.get(style)
        if not spec:
            continue
        folder, pattern = spec
        cand = folder / pattern.format(view=view_id)
        if cand.is_file():
            return cand
    return None


def resolve_guide_mask_path(view_id: str) -> Path | None:
    folder, pattern = GUIDE_SOURCES["mask"]
    cand = folder / pattern.format(view=view_id)
    return cand if cand.is_file() else None


def list_available_guides() -> dict[str, dict[str, bool]]:
    result: dict[str, dict[str, bool]] = {}
    for v in VIEWS_10:
        result[v.id] = {}
        for style, (folder, pattern) in GUIDE_SOURCES.items():
            result[v.id][style] = (folder / pattern.format(view=v.id)).is_file()
    return result


class PlaygroundStore:
    def __init__(self, root: Path = PLAYGROUND_ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, char_id: str) -> Path:
        validate_character_id(char_id)
        return self.root / char_id

    def list_projects(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return items
        for sub in sorted(self.root.iterdir()):
            pj = sub / "project.json"
            if not sub.is_dir() or sub.name.startswith("_") or not pj.is_file():
                continue
            try:
                proj = CharacterProject.from_dict(json.loads(pj.read_text(encoding="utf-8")))
            except Exception:
                continue
            thumb = None
            hero_id = proj.hero_front_id or proj.hero_portrait_id
            if hero_id:
                rec = next((g for g in proj.generations if g.id == hero_id), None)
                if rec:
                    thumb = rec.image_relpath
            if thumb is None and proj.generations:
                thumb = proj.generations[-1].image_relpath
            items.append(
                {
                    "id": proj.id,
                    "title": proj.title,
                    "name": proj.dna.name,
                    "generation_count": len(proj.generations),
                    "turnaround_count": len(proj.turnaround_slots),
                    "look_count": len(proj.looks),
                    "has_hero": bool(proj.hero_front_id),
                    "thumb_relpath": thumb,
                    "updated_at": proj.updated_at,
                }
            )
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def load(self, char_id: str) -> CharacterProject:
        pj = self._dir(char_id) / "project.json"
        if not pj.is_file():
            raise FileNotFoundError(f"Character project '{char_id}' not found")
        return CharacterProject.from_dict(json.loads(pj.read_text(encoding="utf-8")))

    def save(self, project: CharacterProject) -> CharacterProject:
        validate_character_id(project.id)
        project.updated_at = utc_now_iso()
        d = self._dir(project.id)
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_json(d / "project.json", project.to_dict())
        return project

    def create(
        self,
        title: str,
        *,
        char_id: str | None = None,
        preset_id: str = "mara_inspired",
        dna_override: dict[str, Any] | None = None,
    ) -> CharacterProject:
        cid = validate_character_id(char_id or slugify_id(title))
        d = self._dir(cid)
        if (d / "project.json").exists():
            # Append a short unique suffix if slug collides
            cid = validate_character_id(f"{cid[:40]}-{secrets.token_hex(2)}")
            d = self._dir(cid)

        preset = STARTER_PRESETS.get(preset_id, STARTER_PRESETS["blank_slate"])
        dna_dict = dict(preset["dna"])
        if dna_override:
            dna_dict.update(dna_override)
        if title.strip():
            dna_dict["name"] = title.strip()
        dna = CharacterDNA.from_dict(dna_dict)

        looks: list[LookPreset] = []
        for idx, lk in enumerate(preset.get("looks", [])):
            looks.append(
                LookPreset(
                    id=f"look-{idx+1}-{secrets.token_hex(2)}",
                    name=lk["name"],
                    hair_style=lk["hair_style"],
                    hair_color=lk["hair_color"],
                    facial_hair=lk.get("facial_hair", "none"),
                    outfit=lk["outfit"],
                    footwear=lk.get("footwear", "boots"),
                    accessories=lk.get("accessories", "none"),
                )
            )
        if not looks:
            looks.append(
                LookPreset(
                    id=f"look-1-{secrets.token_hex(2)}",
                    name="Primary Look",
                    hair_style=dna.hair_style,
                    hair_color=dna.hair_color,
                    facial_hair=dna.facial_hair,
                    outfit=dna.outfit,
                    footwear=dna.footwear,
                    accessories=dna.accessories,
                )
            )

        proj = CharacterProject(
            id=cid,
            title=title.strip() or dna.name,
            dna=dna,
            negative_prompt=dna.default_negative,
            looks=looks,
            active_look_id=looks[0].id if looks else None,
        )
        return self.save(proj)

    def delete(self, char_id: str) -> None:
        d = self._dir(char_id)
        if d.is_dir():
            shutil.rmtree(d)

    def add_reference(
        self,
        char_id: str,
        raw_bytes: bytes,
        original_filename: str,
        *,
        role: str = "face",
        label: str = "",
    ) -> ReferenceAsset:
        proj = self.load(char_id)
        ref_id = f"ref-{secrets.token_hex(4)}"
        refs_dir = self._dir(char_id) / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Normalize orientation and store lossless PNG so every provider reads clean RGB
        import io

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGB")
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        fname = f"{ref_id}.png"
        atomic_write_bytes(refs_dir / fname, png_bytes)
        asset = ReferenceAsset(
            id=ref_id,
            filename=fname,
            role=role,
            label=label.strip() or Path(original_filename).stem,
            enabled=True,
            weight=1.0,
            sha256=sha256_bytes(png_bytes),
            width=w,
            height=h,
        )
        proj.references.append(asset)
        self.save(proj)
        return asset

    def get_reference_path(self, char_id: str, ref: ReferenceAsset) -> Path:
        return self._dir(char_id) / "refs" / ref.filename

    def save_generation_image(
        self,
        char_id: str,
        gen_id: str,
        stage: str,
        view: str,
        png_bytes: bytes,
        receipt: dict[str, Any],
    ) -> tuple[str, str, int, int]:
        """Atomically persist generation PNG + JSON provenance receipt."""
        import io

        d = self._dir(char_id)
        sub = d / "generations" / stage
        sub.mkdir(parents=True, exist_ok=True)
        fname = f"{view}_{gen_id}.png"
        dest = sub / fname
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            w, h = im.size
            if im.format != "PNG":
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                png_bytes = buf.getvalue()
        digest = sha256_bytes(png_bytes)
        atomic_write_bytes(dest, png_bytes)
        atomic_write_json(dest.with_suffix(".json"), {**receipt, "sha256": digest, "size": [w, h]})
        rel = dest.relative_to(d).as_posix()
        return rel, digest, w, h

    def resolve_asset_path(self, char_id: str, relpath: str) -> Path:
        base = self._dir(char_id).resolve()
        target = (base / relpath).resolve()
        if not target.is_relative_to(base):
            raise ValueError("Path escapes character project directory")
        return target

    def export_sculpt_package(self, char_id: str) -> dict[str, Any]:
        """Package approved 10-view turnaround, guides, maps, looks, and recipe for Thrum 3D sculpting."""
        proj = self.load(char_id)
        src_dir = self._dir(char_id)
        out_dir = SCULPT_READY_ROOT / char_id
        (out_dir / "views").mkdir(parents=True, exist_ok=True)
        (out_dir / "guides").mkdir(parents=True, exist_ok=True)
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)
        (out_dir / "looks").mkdir(parents=True, exist_ok=True)
        (out_dir / "refs").mkdir(parents=True, exist_ok=True)

        gen_by_id = {g.id: g for g in proj.generations}
        copied_views: dict[str, dict[str, Any]] = {}

        for v in VIEWS_10:
            gid = proj.turnaround_slots.get(v.id)
            if gid and gid in gen_by_id:
                rec = gen_by_id[gid]
                src_img = src_dir / rec.image_relpath
                if src_img.is_file():
                    dst_img = out_dir / "views" / f"{v.id}.png"
                    shutil.copy2(src_img, dst_img)
                    src_rec = src_img.with_suffix(".json")
                    if src_rec.is_file():
                        shutil.copy2(src_rec, dst_img.with_suffix(".json"))
                    copied_views[v.id] = {
                        "generation_id": rec.id,
                        "provider": rec.provider,
                        "seed": rec.seed,
                        "size": [rec.width, rec.height],
                        "sha256": rec.sha256,
                    }
            # Copy matching pose guide & mask if available
            for style_key, dst_prefix in (("mono", "mono_"), ("stick", "stick_"), ("clay", "guide_"), ("mask", "guide_")):
                folder, pat = GUIDE_SOURCES[style_key]
                cand = folder / pat.format(view=v.id)
                if cand.is_file():
                    shutil.copy2(cand, out_dir / "guides" / cand.name)
            # Copy generated normal/depth maps if present
            vmaps = proj.turnaround_maps.get(v.id, {})
            for kind, rel in vmaps.items():
                mp = src_dir / rel
                if mp.is_file():
                    shutil.copy2(mp, out_dir / "maps" / f"{v.id}_{kind}.png")

        # Copy hero concept & references
        if proj.hero_front_id and proj.hero_front_id in gen_by_id:
            rec = gen_by_id[proj.hero_front_id]
            p = src_dir / rec.image_relpath
            if p.is_file():
                shutil.copy2(p, out_dir / "hero_front.png")
        if proj.hero_portrait_id and proj.hero_portrait_id in gen_by_id:
            rec = gen_by_id[proj.hero_portrait_id]
            p = src_dir / rec.image_relpath
            if p.is_file():
                shutil.copy2(p, out_dir / "hero_portrait.png")
        for ref in proj.references:
            rp = self.get_reference_path(char_id, ref)
            if rp.is_file():
                shutil.copy2(rp, out_dir / "refs" / f"{ref.role}_{ref.filename}")

        # Build canonical cameras.json matching Thrum's 10-view orthographic rig
        cameras_meta = {}
        for v in VIEWS_10:
            cameras_meta[v.id] = {
                "label": v.label,
                "camera": {
                    "camera_mode": "ortho",
                    "mode": "ortho",
                    "azimuth_deg": v.azimuth_deg,
                    "elevation_deg": v.elevation_deg,
                    "distance_m": 4.0,
                    "ortho_scale_m": round((proj.dna.height_cm / 100.0) / 0.84 * (2.0 / 3.0), 5),
                    "focal_mm": 85.0,
                    "target_gltf_m": [0.0, 0.0, 0.0],
                    "target_blender_m": [0.0, 0.0, 0.0],
                    "width": 2240,
                    "height": 3328,
                },
            }
        atomic_write_json(out_dir / "cameras.json", cameras_meta)

        # Build Thrum recipe.json compatible with thrum.py
        age_num = int(re.search(r"\d+", proj.dna.age).group(0)) if re.search(r"\d+", proj.dna.age) else 30
        recipe = {
            "name": proj.dna.name,
            "frame": proj.dna.frame if proj.dna.frame in ("female", "male") else "female",
            "ageYears": age_num,
            "age": round(min(1.0, max(0.0, (age_num - 18) / 62.0)), 3),
            "height": round(proj.dna.height_cm / 100.0, 3),
            "athletic": 0.45,
            "macro": {"african": 0.33, "asian": 0.33, "caucasian": 0.34},
            "pupilSpanMm": 62.5,
            "style": "playground",
            "faceOnly": False,
            "dna": proj.dna.to_dict(),
            "looks": [lk.to_dict() for lk in proj.looks],
        }
        atomic_write_json(out_dir / "recipe.json", recipe)

        try:
            export_dir_str = out_dir.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            export_dir_str = str(out_dir)

        manifest = {
            "character_id": proj.id,
            "title": proj.title,
            "exported_at": utc_now_iso(),
            "export_dir": export_dir_str,
            "views_completed": len(copied_views),
            "views_total": len(VIEWS_10),
            "views": copied_views,
            "maps": proj.turnaround_maps,
            "active_pose": proj.active_pose,
            "active_coverage": proj.active_coverage,
            "hero_front_id": proj.hero_front_id,
            "hero_portrait_id": proj.hero_portrait_id,
        }
        atomic_write_json(out_dir / "sculpt_package.json", manifest)
        return manifest


def load_custom_provider_configs() -> dict[str, Any]:
    if not PROVIDERS_CONFIG_PATH.is_file():
        return {}
    try:
        return json.loads(PROVIDERS_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_custom_provider_configs(cfg: dict[str, Any]) -> None:
    PLAYGROUND_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(PROVIDERS_CONFIG_PATH, cfg)
