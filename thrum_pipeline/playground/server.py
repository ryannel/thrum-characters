"""FastAPI backend for the Thrum Character Creation Playground."""

from __future__ import annotations

import atexit
import random
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from ..contract import ROOT
from .models import (
    COVERAGE_MODES,
    ORBIT_RING_ORDER,
    POSE_PRESETS,
    REFERENCE_ROLES,
    STARTER_PRESETS,
    VIEW_BY_ID,
    VIEWS_10,
    CharacterDNA,
    CharacterProject,
    GenerationRecord,
    LookPreset,
    utc_now_iso,
)
from .prompt_engine import AVAILABLE_TOKENS, ReferenceBinding, compile_prompt
from .providers import (
    PROVIDERS,
    GenerationJobInput,
    generate_perception_map_for_view,
    list_providers_info,
    update_provider_config,
)
from .runpod_client import (
    BOOTSTRAP_STATE,
    TUNNEL_MANAGER,
    check_comfy_h3_health,
    create_h3_pod,
    fetch_pod_logs,
    get_runpod_overview,
    list_h3_gpu_catalog,
    list_runpod_pods,
    pod_lifecycle_action,
    start_h3_bootstrap,
)
from .storage import (
    PlaygroundStore,
    list_available_guides,
    load_custom_provider_configs,
    resolve_guide_mask_path,
    resolve_guide_path,
)

WEB_DIR = ROOT / "web"

# ---------- Pydantic Request Schemas ----------


class CreateProjectRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)
    char_id: str | None = None
    preset_id: str = "blank_slate"
    dna_override: dict[str, Any] | None = None


class UpdateProjectRequest(BaseModel):
    title: str | None = None
    dna: dict[str, Any] | None = None
    positive_template: str | None = None
    negative_prompt: str | None = None
    auto_compose: bool | None = None
    active_provider: str | None = None
    active_pose: str | None = None
    active_coverage: str | None = None
    guide_style: str | None = None
    seed: int | None = None
    seed_locked: bool | None = None
    active_look_id: str | None = None
    hero_front_id: str | None = None
    hero_portrait_id: str | None = None
    view_prompt_overrides: dict[str, str] | None = None


class ReferencePatchRequest(BaseModel):
    role: str | None = None
    label: str | None = None
    enabled: bool | None = None
    weight: float | None = None


class LookInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    hair_style: str = ""
    hair_color: str = ""
    facial_hair: str = "none"
    outfit: str = ""
    footwear: str = ""
    accessories: str = "none"
    notes: str = ""


class CompilePromptRequest(BaseModel):
    stage: str = "explore"
    framing: str = "full_body"
    view_id: str = "front"
    provider_id: str | None = None
    look_id: str | None = None
    pose_preset: str | None = None
    coverage_mode: str | None = None
    custom_positive: str | None = None
    custom_negative: str | None = None
    retry_note: str = ""
    use_pose_guide: bool = False


class GenerateRequest(BaseModel):
    stage: str = "explore"  # explore | confirm | wardrobe | turnaround
    framing: str = "full_body"  # portrait | full_body
    views: list[str] = Field(default_factory=lambda: ["front"])
    count: int = Field(default=1, ge=1, le=4)
    quality_tier: str = "draft"  # draft | confirm | master
    provider_id: str | None = None
    seed: int | None = None
    seed_locked: bool | None = None
    seed_mode: str = "increment"  # increment | random | same
    look_id: str | None = None
    pose_preset: str | None = None
    coverage_mode: str | None = None
    guide_style: str | None = None
    use_pose_guide: bool = False
    custom_positive: str | None = None
    custom_negative: str | None = None
    retry_note: str = ""
    parent_id: str | None = None
    extra_params: dict[str, Any] = Field(default_factory=dict)


class GenerationPatchRequest(BaseModel):
    starred: bool | None = None
    pin_hero_front: bool | None = None
    pin_hero_portrait: bool | None = None
    pin_turnaround_view: str | None = None
    assign_look_id: str | None = None


class ProviderConfigPatch(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)


class PerceptionMapsRequest(BaseModel):
    views: list[str] = Field(default_factory=list)
    provider_id: str | None = None


class RunPodActionRequest(BaseModel):
    action: str = "stop"  # start | stop | restart | terminate
    lease_minutes: int | None = 60


class RunPodCreateRequest(BaseModel):
    gpu_id: str = "NVIDIA A40"
    datacenter_id: str | None = "CA-MTL-1"
    lease_minutes: int = Field(default=60, ge=15, le=360)
    disk_gb: int = Field(default=180, ge=120, le=300)
    cloud: str = "SECURE"
    name: str | None = None
    auto_bootstrap: bool = True


# ---------- Lightweight Guide-Alignment QC ----------


def evaluate_view_qc(photo_path: Path, view_id: str) -> dict[str, Any] | None:
    mask_path = resolve_guide_mask_path(view_id)
    if not mask_path or not mask_path.is_file() or not photo_path.is_file():
        return None
    try:
        p_rgb = np.asarray(Image.open(photo_path).convert("RGB"))
        g_m = np.asarray(Image.open(mask_path).convert("L")) > 127
        gh, gw = g_m.shape
        # Simple fast foreground segmentation against white/light studio background
        p_small = cv2.resize(p_rgb, (gw, gh), interpolation=cv2.INTER_AREA)
        dist_white = np.linalg.norm(255.0 - p_small.astype(np.float32), axis=2)
        fg = dist_white > 14.0
        ncc, lbl, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        if ncc <= 1:
            return {"passed": False, "aligned_iou": 0.0, "scale_ratio": 0.0, "note": "No foreground detected"}
        m_g = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
        ys_p, xs_p = np.nonzero(m_g)
        ys_g, xs_g = np.nonzero(g_m)
        if len(ys_p) < 50 or len(ys_g) < 50:
            return None
        bh_p = max(1, int(ys_p.max()) - int(ys_p.min()))
        bh_g = max(1, int(ys_g.max()) - int(ys_g.min()))
        scale_ratio = bh_p / bh_g
        cx_p, cy_p = float(xs_p.mean()), 0.5 * (ys_p.min() + ys_p.max())
        cx_g, cy_g = float(xs_g.mean()), 0.5 * (ys_g.min() + ys_g.max())
        mat = np.array(
            [[1.0 / scale_ratio, 0.0, cx_g - cx_p / scale_ratio], [0.0, 1.0 / scale_ratio, cy_g - cy_p / scale_ratio]],
            dtype=np.float32,
        )
        m_aligned = cv2.warpAffine(m_g.astype(np.uint8) * 255, mat, (gw, gh), flags=cv2.INTER_NEAREST) > 127
        aligned_iou = float((m_aligned & g_m).sum()) / max(1, int((m_aligned | g_m).sum()))
        raw_iou = float((m_g & g_m).sum()) / max(1, int((m_g | g_m).sum()))
        passed = aligned_iou >= 0.70 and 0.80 <= scale_ratio <= 1.25
        return {
            "passed": passed,
            "aligned_iou": round(aligned_iou, 3),
            "raw_iou": round(raw_iou, 3),
            "scale_ratio": round(scale_ratio, 3),
        }
    except Exception:
        return None


# ---------- Reference Binding Resolution (Auto-Wired 10-Point Bracketing!) ----------


def resolve_reference_bindings(
    store: PlaygroundStore,
    proj: CharacterProject,
    *,
    stage: str,
    view_id: str,
    provider_id: str,
    pose_preset: str,
    guide_style: str,
    use_pose_guide: bool,
    parent_id: str | None = None,
) -> tuple[list[ReferenceBinding], list[Path], str | None]:
    """Assemble ordered reference images + semantic roles for the provider.

    For 10-point turnaround:
      1. Pose guide (MakeHuman 3D mono mannequin for H3, stick+arrow diagram for Nano Banana)
      2. Bracketed turnaround anchor(s) (Wave 1 `front` for cardinals; 2-view bracket for obliques!)
      3. Locked Hero Front / Face reference for identity preservation
    """
    bindings: list[ReferenceBinding] = []
    paths: list[Path] = []
    used_paths: set[str] = set()
    guide_used_name: str | None = None

    def _add(role: str, label: str, p: Path | None) -> None:
        if p is None or not p.is_file():
            return
        sp = str(p.resolve())
        if sp in used_paths:
            return
        used_paths.add(sp)
        bindings.append(ReferenceBinding(role=role, label=label, path=sp))
        paths.append(p)

    gen_by_id = {g.id: g for g in proj.generations}

    def _gen_path(gid: str | None) -> Path | None:
        if not gid or gid not in gen_by_id:
            return None
        p = store.resolve_asset_path(proj.id, gen_by_id[gid].image_relpath)
        return p if p.is_file() else None

    if stage == "turnaround":
        view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
        # 1. Pose Guide first (matches H3 <Picture 1> convention!)
        if use_pose_guide and pose_preset == "makehuman_forward_w":
            gp = resolve_guide_path(view_id, guide_style=guide_style, provider_id=provider_id)
            if gp:
                guide_used_name = gp.name
                _add("pose_guide", f"Pose Guide ({view_spec.short_label})", gp)

        # 2. Bracketed Turnaround Anchors (Wave 1 -> Wave 2)
        for bracket_view in view_spec.brackets:
            bgid = proj.turnaround_slots.get(bracket_view)
            bp = _gen_path(bgid)
            if bp:
                _add(f"anchor_{bracket_view}", f"Turnaround Anchor ({bracket_view})", bp)

        # If front view or no turnaround anchors yet, bind Hero Front
        if view_id == "front" or not any(b.role.startswith("anchor_") for b in bindings):
            hp = _gen_path(proj.hero_front_id)
            if hp:
                _add("anchor_front", "Locked Hero Front", hp)

        # 3. Face / Identity Reference (if angle sees the face)
        if view_spec.needs_face_ref:
            face_ref = next((r for r in proj.references if r.enabled and r.role == "face"), None)
            if face_ref:
                _add("face", face_ref.label or "Face Reference", store.get_reference_path(proj.id, face_ref))
            elif proj.hero_portrait_id:
                _add("face", "Hero Portrait", _gen_path(proj.hero_portrait_id))

        # 4. If clothed turnaround, also include enabled outfit/hair references
        if proj.active_coverage == "clothed_turnaround":
            for ref in proj.references:
                if ref.enabled and ref.role in ("outfit", "hair"):
                    _add(ref.role, ref.label, store.get_reference_path(proj.id, ref))

    else:
        # Stages: explore | confirm | wardrobe
        if use_pose_guide and pose_preset == "makehuman_forward_w" and stage in ("explore", "confirm") and view_id in VIEW_BY_ID:
            gp = resolve_guide_path(view_id, guide_style=guide_style, provider_id=provider_id)
            if gp:
                guide_used_name = gp.name
                _add("pose_guide", "Front Pose Guide", gp)

        # Parent generation anchor for Confirm / Wardrobe iterations
        if parent_id:
            _add("anchor_front", "Selected Roll", _gen_path(parent_id))
        elif stage == "wardrobe":
            if proj.hero_front_id:
                _add("anchor_front", "Locked Hero Front", _gen_path(proj.hero_front_id))
            elif proj.hero_portrait_id:
                _add("face", "Locked Hero Portrait", _gen_path(proj.hero_portrait_id))

        # User-uploaded enabled references (ordered face -> body -> outfit -> hair -> pose -> style)
        role_priority = {r: i for i, r in enumerate(REFERENCE_ROLES)}
        for ref in sorted((r for r in proj.references if r.enabled), key=lambda x: role_priority.get(x.role, 99)):
            _add(ref.role, ref.label, store.get_reference_path(proj.id, ref))

    return bindings, paths, guide_used_name


# ---------- App Factory ----------


def create_app(store: PlaygroundStore | None = None) -> FastAPI:
    pg_store = store or PlaygroundStore()
    app = FastAPI(title="Thrum Character Creation Playground", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="thrum-pg")

    # Ensure at least one starter character exists only if user explicitly creates one — keep empty clean or let UI guide
    def _update_job(job_id: str, **patch: Any) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update(patch)

    # ---------- Static Frontend Routes ----------

    @app.get("/")
    def index_page():
        return FileResponse(WEB_DIR / "playground.html")

    @app.get("/playground.html")
    def playground_page():
        return FileResponse(WEB_DIR / "playground.html")

    @app.get("/playground.css")
    def playground_css():
        return FileResponse(WEB_DIR / "playground.css", media_type="text/css")

    @app.get("/playground.js")
    def playground_js():
        return FileResponse(WEB_DIR / "playground.js", media_type="application/javascript")

    @app.get("/mark.svg")
    def mark_svg():
        return FileResponse(WEB_DIR / "public" / "mark.svg", media_type="image/svg+xml")

    # ---------- Bootstrap & Metadata ----------

    @app.get("/api/bootstrap")
    def bootstrap():
        return {
            "providers": list_providers_info(),
            "views_10": [asdict(v) for v in VIEWS_10],
            "orbit_ring": list(ORBIT_RING_ORDER),
            "pose_presets": list(POSE_PRESETS.values()),
            "coverage_modes": list(COVERAGE_MODES.values()),
            "reference_roles": list(REFERENCE_ROLES),
            "prompt_tokens": AVAILABLE_TOKENS,
            "starter_presets": {k: {"id": k, "label": v["label"]} for k, v in STARTER_PRESETS.items()},
            "available_guides": list_available_guides(),
            "projects": pg_store.list_projects(),
        }

    # ---------- Projects CRUD ----------

    @app.get("/api/projects")
    def list_projects():
        return {"projects": pg_store.list_projects()}

    @app.post("/api/projects")
    def create_project(body: CreateProjectRequest):
        try:
            proj = pg_store.create(
                body.title,
                char_id=body.char_id,
                preset_id=body.preset_id,
                dna_override=body.dna_override,
            )
            return proj.to_dict()
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/projects/{char_id}")
    def get_project(char_id: str):
        try:
            return pg_store.load(char_id).to_dict()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.put("/api/projects/{char_id}")
    def update_project(char_id: str, body: UpdateProjectRequest):
        try:
            proj = pg_store.load(char_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")

        if body.title is not None:
            proj.title = body.title.strip() or proj.title
        if body.dna is not None:
            merged = proj.dna.to_dict()
            merged.update(body.dna)
            proj.dna = CharacterDNA.from_dict(merged)
        if body.positive_template is not None:
            proj.positive_template = body.positive_template
        if body.negative_prompt is not None:
            proj.negative_prompt = body.negative_prompt
        if body.auto_compose is not None:
            proj.auto_compose = body.auto_compose
        if body.active_provider is not None and body.active_provider in PROVIDERS:
            proj.active_provider = body.active_provider
        if body.active_pose is not None and body.active_pose in POSE_PRESETS:
            proj.active_pose = body.active_pose
        if body.active_coverage is not None and body.active_coverage in COVERAGE_MODES:
            proj.active_coverage = body.active_coverage
        if body.guide_style is not None:
            proj.guide_style = body.guide_style
        if body.seed is not None:
            proj.seed = int(body.seed)
        if body.seed_locked is not None:
            proj.seed_locked = body.seed_locked
        if body.active_look_id is not None:
            proj.active_look_id = body.active_look_id or None
        if body.hero_front_id is not None:
            proj.hero_front_id = body.hero_front_id or None
        if body.hero_portrait_id is not None:
            proj.hero_portrait_id = body.hero_portrait_id or None
        if body.view_prompt_overrides is not None:
            proj.view_prompt_overrides = {k: v for k, v in body.view_prompt_overrides.items() if k in VIEW_BY_ID}

        pg_store.save(proj)
        return proj.to_dict()

    @app.delete("/api/projects/{char_id}")
    def delete_project(char_id: str):
        try:
            pg_store.delete(char_id)
            return {"deleted": char_id}
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------- References ----------

    @app.post("/api/projects/{char_id}/references")
    async def upload_reference(
        char_id: str,
        file: UploadFile = File(...),
        role: str = Form("face"),
        label: str = Form(""),
    ):
        if role not in REFERENCE_ROLES:
            raise HTTPException(status_code=400, detail=f"Invalid role '{role}'. Expected one of {REFERENCE_ROLES}")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file")
        try:
            asset = pg_store.add_reference(char_id, raw, file.filename or "reference.png", role=role, label=label)
            return asset.to_dict()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")

    @app.patch("/api/projects/{char_id}/references/{ref_id}")
    def patch_reference(char_id: str, ref_id: str, body: ReferencePatchRequest):
        proj = pg_store.load(char_id)
        ref = next((r for r in proj.references if r.id == ref_id), None)
        if not ref:
            raise HTTPException(status_code=404, detail="Reference not found")
        if body.role is not None and body.role in REFERENCE_ROLES:
            ref.role = body.role
        if body.label is not None:
            ref.label = body.label.strip()
        if body.enabled is not None:
            ref.enabled = body.enabled
        if body.weight is not None:
            ref.weight = max(0.0, min(2.0, float(body.weight)))
        pg_store.save(proj)
        return ref.to_dict()

    @app.delete("/api/projects/{char_id}/references/{ref_id}")
    def delete_reference(char_id: str, ref_id: str):
        proj = pg_store.load(char_id)
        ref = next((r for r in proj.references if r.id == ref_id), None)
        if not ref:
            raise HTTPException(status_code=404, detail="Reference not found")
        p = pg_store.get_reference_path(char_id, ref)
        if p.is_file():
            p.unlink()
        proj.references = [r for r in proj.references if r.id != ref_id]
        pg_store.save(proj)
        return {"deleted": ref_id}

    # ---------- Wardrobe & Hair Looks ----------

    @app.post("/api/projects/{char_id}/looks")
    def create_look(char_id: str, body: LookInput):
        proj = pg_store.load(char_id)
        look = LookPreset(
            id=f"look-{secrets.token_hex(4)}",
            name=body.name.strip(),
            hair_style=body.hair_style.strip(),
            hair_color=body.hair_color.strip(),
            facial_hair=body.facial_hair.strip() or "none",
            outfit=body.outfit.strip(),
            footwear=body.footwear.strip(),
            accessories=body.accessories.strip() or "none",
            notes=body.notes.strip(),
        )
        proj.looks.append(look)
        proj.active_look_id = look.id
        pg_store.save(proj)
        return look.to_dict()

    @app.put("/api/projects/{char_id}/looks/{look_id}")
    def update_look(char_id: str, look_id: str, body: LookInput):
        proj = pg_store.load(char_id)
        look = next((lk for lk in proj.looks if lk.id == look_id), None)
        if not look:
            raise HTTPException(status_code=404, detail="Look not found")
        look.name = body.name.strip()
        look.hair_style = body.hair_style.strip()
        look.hair_color = body.hair_color.strip()
        look.facial_hair = body.facial_hair.strip() or "none"
        look.outfit = body.outfit.strip()
        look.footwear = body.footwear.strip()
        look.accessories = body.accessories.strip() or "none"
        look.notes = body.notes.strip()
        pg_store.save(proj)
        return look.to_dict()

    @app.delete("/api/projects/{char_id}/looks/{look_id}")
    def delete_look(char_id: str, look_id: str):
        proj = pg_store.load(char_id)
        proj.looks = [lk for lk in proj.looks if lk.id != look_id]
        if proj.active_look_id == look_id:
            proj.active_look_id = proj.looks[0].id if proj.looks else None
        pg_store.save(proj)
        return {"deleted": look_id}

    # ---------- Prompt Preview Compiler ----------

    @app.post("/api/projects/{char_id}/compile-prompt")
    def compile_prompt_preview(char_id: str, body: CompilePromptRequest):
        proj = pg_store.load(char_id)
        pid = body.provider_id or proj.active_provider
        prov = PROVIDERS.get(pid)
        if not prov:
            raise HTTPException(status_code=400, detail=f"Unknown provider '{pid}'")
        caps = prov.capabilities()
        bindings, _, guide_used = resolve_reference_bindings(
            pg_store,
            proj,
            stage=body.stage,
            view_id=body.view_id,
            provider_id=pid,
            pose_preset=body.pose_preset or ("portrait_bust" if body.framing == "portrait" else proj.active_pose),
            guide_style=proj.guide_style,
            use_pose_guide=(body.stage == "turnaround" or body.use_pose_guide) and body.framing != "portrait",
        )
        compiled = compile_prompt(
            proj,
            stage=body.stage,
            framing=body.framing,
            view_id=body.view_id,
            provider_id=pid,
            look_id=body.look_id,
            pose_preset=body.pose_preset,
            coverage_mode=body.coverage_mode,
            custom_positive=body.custom_positive,
            custom_negative=body.custom_negative,
            retry_note=body.retry_note,
            reference_bindings=bindings,
            supports_native_negative=caps.supports_negative_prompt,
        )
        return {
            "positive": compiled.positive,
            "negative": compiled.negative,
            "provider_style": compiled.provider_style,
            "variables": compiled.variables,
            "reference_bindings": compiled.reference_bindings,
            "guide_used": guide_used,
            "warnings": compiled.warnings,
        }

    # ---------- Generation & 10-Point Rotation Job Runner ----------

    @app.post("/api/projects/{char_id}/generate")
    def start_generation(char_id: str, body: GenerateRequest):
        proj = pg_store.load(char_id)
        pid = body.provider_id or proj.active_provider
        if pid not in PROVIDERS:
            raise HTTPException(status_code=400, detail=f"Unknown provider '{pid}'")

        # Order turnaround views automatically so Wave 1 (front -> back, west, east) always precedes Wave 2!
        requested_views = list(body.views or ["front"])
        if body.stage == "turnaround":
            valid_views = [v for v in requested_views if v in VIEW_BY_ID]
            if not valid_views:
                raise HTTPException(status_code=400, detail="No valid turnaround view IDs provided")
            # Sort: front first, then other wave 1, then wave 2
            def _order_key(vid: str) -> tuple[int, int]:
                if vid == "front":
                    return (0, 0)
                spec = VIEW_BY_ID[vid]
                return (spec.wave, list(VIEW_BY_ID.keys()).index(vid))

            valid_views.sort(key=_order_key)
            tasks = [(vid, 0) for vid in valid_views]
        else:
            vid = requested_views[0]
            tasks = [(vid, i) for i in range(body.count)]

        job_id = f"job-{secrets.token_hex(5)}"
        base_seed = body.seed if body.seed is not None else proj.seed
        seed_locked = body.seed_locked if body.seed_locked is not None else proj.seed_locked

        job_state: dict[str, Any] = {
            "id": job_id,
            "character_id": char_id,
            "stage": body.stage,
            "provider": pid,
            "status": "queued",
            "total": len(tasks),
            "completed": 0,
            "current_view": tasks[0][0] if tasks else "",
            "generated_ids": [],
            "errors": [],
            "created_at": utc_now_iso(),
        }
        with jobs_lock:
            jobs[job_id] = job_state

        def _worker() -> None:
            _update_job(job_id, status="running")
            provider = PROVIDERS[pid]
            caps = provider.capabilities()
            saved_cfgs = load_custom_provider_configs()
            prov_cfg = saved_cfgs.get(pid, {})

            generated_ids: list[str] = []
            errors: list[str] = []

            for idx, (view_id, roll_idx) in enumerate(tasks):
                _update_job(job_id, current_view=view_id, completed=idx)
                try:
                    # Reload latest project so Wave 2 immediately sees Wave 1 anchors!
                    cur_proj = pg_store.load(char_id)
                    if seed_locked:
                        if body.stage == "turnaround" or body.seed_mode == "same":
                            run_seed = int(base_seed)
                        else:
                            run_seed = int(base_seed) + roll_idx
                    else:
                        run_seed = random.randint(100000, 999999999)

                    pose_preset = body.pose_preset or ("portrait_bust" if body.framing == "portrait" else cur_proj.active_pose)
                    coverage_mode = body.coverage_mode or (
                        cur_proj.active_coverage if body.stage == "turnaround" else "clothed_turnaround"
                    )
                    guide_style = body.guide_style or cur_proj.guide_style

                    bindings, ref_paths, guide_used = resolve_reference_bindings(
                        pg_store,
                        cur_proj,
                        stage=body.stage,
                        view_id=view_id,
                        provider_id=pid,
                        pose_preset=pose_preset,
                        guide_style=guide_style,
                        use_pose_guide=(body.stage == "turnaround" or body.use_pose_guide) and body.framing != "portrait",
                        parent_id=body.parent_id,
                    )

                    compiled = compile_prompt(
                        cur_proj,
                        stage=body.stage,
                        framing=body.framing,
                        view_id=view_id,
                        provider_id=pid,
                        look_id=body.look_id,
                        pose_preset=pose_preset,
                        coverage_mode=coverage_mode,
                        custom_positive=body.custom_positive,
                        custom_negative=body.custom_negative,
                        retry_note=body.retry_note,
                        reference_bindings=bindings,
                        supports_native_negative=caps.supports_negative_prompt,
                    )

                    out = provider.generate(
                        GenerationJobInput(
                            prompt=compiled.positive,
                            negative_prompt=compiled.negative,
                            framing=body.framing,
                            quality_tier=body.quality_tier,
                            seed=run_seed,
                            view_id=view_id,
                            stage=body.stage,
                            coverage_mode=coverage_mode,
                            reference_paths=ref_paths,
                            reference_roles=[b.role for b in bindings],
                            dna_summary=cur_proj.dna.to_dict(),
                            extra_params=body.extra_params,
                        ),
                        prov_cfg,
                    )

                    gen_id = f"gen-{secrets.token_hex(4)}"
                    relpath, digest, rw, rh = pg_store.save_generation_image(
                        char_id,
                        gen_id,
                        body.stage,
                        view_id,
                        out.png_bytes,
                        receipt={
                            "id": gen_id,
                            "character_id": char_id,
                            "stage": body.stage,
                            "framing": body.framing,
                            "view": view_id,
                            "provider": pid,
                            "model": out.model,
                            "seed": out.seed,
                            "quality_tier": body.quality_tier,
                            "compiled_prompt": compiled.positive,
                            "negative_prompt": compiled.negative,
                            "reference_bindings": compiled.reference_bindings,
                            "provider_meta": out.provider_meta,
                        },
                    )

                    qc_info = None
                    if body.stage == "turnaround" and view_id in VIEW_BY_ID:
                        qc_info = evaluate_view_qc(pg_store.resolve_asset_path(char_id, relpath), view_id)

                    rec = GenerationRecord(
                        id=gen_id,
                        character_id=char_id,
                        stage=body.stage,
                        framing=body.framing,
                        view=view_id,
                        provider=pid,
                        model=out.model,
                        seed=out.seed,
                        seed_locked=seed_locked,
                        width=rw,
                        height=rh,
                        quality_tier=body.quality_tier,
                        prompt=body.custom_positive or cur_proj.positive_template,
                        negative_prompt=compiled.negative,
                        compiled_prompt=compiled.positive,
                        pose_preset=pose_preset,
                        coverage_mode=coverage_mode,
                        look_id=body.look_id or cur_proj.active_look_id,
                        reference_ids=[r.id for r in cur_proj.references if r.enabled],
                        guide_used=guide_used,
                        image_relpath=relpath,
                        sha256=digest,
                        duration_s=out.duration_s,
                        pinned_turnaround=(body.stage == "turnaround"),
                        qc=qc_info,
                        parent_id=body.parent_id,
                        provider_meta=out.provider_meta,
                    )
                    cur_proj.generations.append(rec)
                    # Auto-slot turnaround views & look previews
                    if body.stage == "turnaround" and view_id in VIEW_BY_ID:
                        cur_proj.turnaround_slots[view_id] = gen_id
                    if body.stage == "wardrobe" and rec.look_id:
                        lk = next((x for x in cur_proj.looks if x.id == rec.look_id), None)
                        if lk:
                            lk.preview_generation_id = gen_id
                    pg_store.save(cur_proj)
                    generated_ids.append(gen_id)
                except Exception as exc:
                    errors.append(f"{view_id}: {exc}")

            _update_job(
                job_id,
                status="done" if not errors or generated_ids else "error",
                completed=len(tasks),
                current_view="",
                generated_ids=generated_ids,
                errors=errors,
            )

        executor.submit(_worker)
        return {"job": job_state}

    @app.get("/api/jobs")
    def list_jobs():
        with jobs_lock:
            return {"jobs": list(jobs.values())[-25:]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with jobs_lock:
            st = jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail="Job not found")
            return {"job": dict(st)}

    # ---------- Generation Curation (Star, Pin Hero, Pin Turnaround, Delete) ----------

    @app.patch("/api/projects/{char_id}/generations/{gen_id}")
    def patch_generation(char_id: str, gen_id: str, body: GenerationPatchRequest):
        proj = pg_store.load(char_id)
        rec = next((g for g in proj.generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")

        if body.starred is not None:
            rec.starred = body.starred
        if body.pin_hero_front:
            for g in proj.generations:
                g.pinned_hero = False
            rec.pinned_hero = True
            proj.hero_front_id = gen_id
            proj.seed = rec.seed
            proj.seed_locked = True
        if body.pin_hero_portrait:
            proj.hero_portrait_id = gen_id
        if body.pin_turnaround_view and body.pin_turnaround_view in VIEW_BY_ID:
            proj.turnaround_slots[body.pin_turnaround_view] = gen_id
            rec.pinned_turnaround = True
        if body.assign_look_id:
            lk = next((x for x in proj.looks if x.id == body.assign_look_id), None)
            if lk:
                lk.preview_generation_id = gen_id

        pg_store.save(proj)
        return proj.to_dict()

    @app.delete("/api/projects/{char_id}/generations/{gen_id}")
    def delete_generation(char_id: str, gen_id: str):
        proj = pg_store.load(char_id)
        rec = next((g for g in proj.generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")
        p = pg_store.resolve_asset_path(char_id, rec.image_relpath)
        for cand in (p, p.with_suffix(".json")):
            if cand.is_file():
                cand.unlink()
        proj.generations = [g for g in proj.generations if g.id != gen_id]
        if proj.hero_front_id == gen_id:
            proj.hero_front_id = None
        if proj.hero_portrait_id == gen_id:
            proj.hero_portrait_id = None
        proj.turnaround_slots = {k: v for k, v in proj.turnaround_slots.items() if v != gen_id}
        pg_store.save(proj)
        return proj.to_dict()

    # ---------- Perception Maps (Normal + Depth) ----------

    @app.post("/api/projects/{char_id}/maps")
    def generate_maps(char_id: str, body: PerceptionMapsRequest):
        proj = pg_store.load(char_id)
        target_views = [v for v in (body.views or list(proj.turnaround_slots.keys())) if v in proj.turnaround_slots]
        if not target_views:
            raise HTTPException(status_code=400, detail="Generate turnaround views first before predicting normal/depth maps.")

        pid = body.provider_id or proj.active_provider
        job_id = f"maps-{secrets.token_hex(4)}"
        job_state = {
            "id": job_id,
            "character_id": char_id,
            "stage": "maps",
            "provider": pid,
            "status": "queued",
            "total": len(target_views) * 2,
            "completed": 0,
            "current_view": target_views[0],
            "generated_ids": [],
            "errors": [],
            "created_at": utc_now_iso(),
        }
        with jobs_lock:
            jobs[job_id] = job_state

        def _worker() -> None:
            _update_job(job_id, status="running")
            done = 0
            errors: list[str] = []
            for vid in target_views:
                cur_proj = pg_store.load(char_id)
                gid = cur_proj.turnaround_slots.get(vid)
                rec = next((g for g in cur_proj.generations if g.id == gid), None)
                if not rec:
                    continue
                src_img = pg_store.resolve_asset_path(char_id, rec.image_relpath)
                maps_dir = pg_store.resolve_asset_path(char_id, "maps")
                maps_dir.mkdir(parents=True, exist_ok=True)
                for kind in ("normal", "depth"):
                    _update_job(job_id, current_view=f"{vid} ({kind})", completed=done)
                    try:
                        dest = maps_dir / f"{vid}_{kind}.png"
                        generate_perception_map_for_view(
                            dest, src_img, subject_id=char_id, map_kind=kind, provider_id=pid
                        )
                        cur_proj.turnaround_maps.setdefault(vid, {})[kind] = f"maps/{vid}_{kind}.png"
                        pg_store.save(cur_proj)
                    except Exception as exc:
                        errors.append(f"{vid}_{kind}: {exc}")
                    done += 1
            _update_job(job_id, status="done" if not errors else "error", completed=done, current_view="", errors=errors)

        executor.submit(_worker)
        return {"job": job_state}

    # ---------- 3D Sculpt Handoff ----------

    @app.post("/api/projects/{char_id}/export-sculpt")
    def export_sculpt(char_id: str):
        try:
            manifest = pg_store.export_sculpt_package(char_id)
            return manifest
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Project not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------- Providers & RunPod ----------

    @app.get("/api/providers")
    def get_providers():
        return {"providers": list_providers_info()}

    @app.put("/api/providers/{provider_id}")
    def put_provider(provider_id: str, body: ProviderConfigPatch):
        try:
            return update_provider_config(provider_id, body.config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/providers/minimax_h3/test")
    def test_h3(body: ProviderConfigPatch):
        ep = str(body.config.get("endpoint_url") or "")
        return check_comfy_h3_health(ep)

    @app.get("/api/runpod/overview")
    def runpod_overview():
        return get_runpod_overview()

    @app.get("/api/runpod/catalog")
    def runpod_catalog():
        try:
            return list_h3_gpu_catalog()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/runpod/pods")
    def get_runpod_pods():
        return list_runpod_pods()

    @app.post("/api/runpod/pods")
    def launch_runpod_pod(body: RunPodCreateRequest):
        try:
            pod = create_h3_pod(
                gpu_id=body.gpu_id,
                datacenter_id=body.datacenter_id,
                lease_minutes=body.lease_minutes,
                disk_gb=body.disk_gb,
                cloud=body.cloud,
                name=body.name,
            )
            boot = None
            if body.auto_bootstrap and pod.get("id"):
                def _wire_h3(ep_url: str) -> None:
                    update_provider_config("minimax_h3", {"endpoint_url": ep_url})
                boot = start_h3_bootstrap(pod["id"], on_ready_callback=_wire_h3)
            return {"pod": pod, "bootstrap": boot}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/runpod/pods/{pod_id}/action")
    def runpod_pod_action(pod_id: str, body: RunPodActionRequest):
        try:
            return pod_lifecycle_action(pod_id, body.action, lease_minutes=body.lease_minutes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/runpod/pods/{pod_id}/bootstrap")
    def runpod_pod_bootstrap(pod_id: str):
        try:
            def _wire_h3(ep_url: str) -> None:
                update_provider_config("minimax_h3", {"endpoint_url": ep_url})
            return {"bootstrap": start_h3_bootstrap(pod_id, on_ready_callback=_wire_h3)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/runpod/pods/{pod_id}/tunnel")
    def runpod_pod_tunnel(pod_id: str):
        try:
            tinfo = TUNNEL_MANAGER.connect(pod_id)
            if tinfo.get("endpoint_url"):
                update_provider_config("minimax_h3", {"endpoint_url": tinfo["endpoint_url"]})
            health = check_comfy_h3_health(tinfo.get("endpoint_url") or "")
            return {"tunnel": tinfo, "health": health}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/runpod/tunnel")
    def runpod_disconnect_tunnel():
        return {"tunnel": TUNNEL_MANAGER.disconnect()}

    @app.get("/api/runpod/pods/{pod_id}/logs")
    def runpod_pod_logs(pod_id: str):
        try:
            return fetch_pod_logs(pod_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/runpod/bootstrap")
    def runpod_bootstrap_status():
        return {"bootstrap": BOOTSTRAP_STATE.snapshot(), "tunnel": TUNNEL_MANAGER.status()}

    atexit.register(TUNNEL_MANAGER.disconnect)

    # ---------- Safe Asset & Pose Guide Serving ----------

    @app.get("/api/files/{char_id}/{relpath:path}")
    def serve_project_file(char_id: str, relpath: str):
        try:
            p = pg_store.resolve_asset_path(char_id, relpath)
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not p.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(p)

    @app.get("/api/guides/{style}/{view_id}")
    def serve_guide(style: str, view_id: str):
        if view_id not in VIEW_BY_ID:
            raise HTTPException(status_code=404, detail="Unknown view")
        p = resolve_guide_path(view_id, guide_style=style, provider_id="nano_banana")
        if not p or not p.is_file():
            raise HTTPException(status_code=404, detail="Guide image not available")
        return FileResponse(p)

    return app


app = create_app()
