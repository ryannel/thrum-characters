"""Clean, cached Gemini Nano Banana 3 (`gemini-nano-banana-3`) capture & perception client.

Zero legacy imports. Enforces:
- Holdout guardrails (`assert_not_holdout`)
- Offline replay guard (`require_online` when cache misses; 100% offline replay on cache hit)
- Atomic PNG + JSON provenance receipt writes (`sha256`, `model`, `prompt`, `inputs`, `usage`)
- Explicit `PolicyRejectionError` on safety/policy refusal (never silently falls back)
- Bounded exponential backoff on transient 429/5xx network errors.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from ..contract import ROOT, assert_not_holdout
from ..receipts import atomic_write_bytes, atomic_write_json, require_online, sha256_bytes, sha256_file
from .providers import PolicyRejectionError, TransientProviderError

NANO_BANANA_MODEL = "gemini-nano-banana-3"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
INTERACTIONS_API_REVISION = "2026-05-20"

NORMAL_MAP_PROMPT = (
    "Output a camera-space 3D surface normal map aligned pixel for pixel to the image. "
    "Axes X right, Y up, Z towards camera. Encode RGB as 127.5 times (1-nx,1+ny,1+nz), "
    "so flat front is (128,128,255), left-facing surfaces red (255,128,128), right-facing "
    "teal (0,128,128), upward surfaces green (128,255,128), downward purple (128,0,128). "
    "Preserve fine anatomical 3D body contours, clavicles, ribcage, bust contour, abdomen, "
    "iliac crest, musculature, hands, face and creases. Treat painted blue pigment as flush "
    "zero-thickness skin paint with continuous underlying 3D body surface curvature. "
    "Remove lighting, color and surface pigment. Pixel-perfect alignment."
)

DEPTH_MAP_PROMPT = (
    "Predict monocular metric depth as a smooth rainbow RGB map following these distance stops "
    "in metres: 0 black, .38 dark red, .8 red, 1.28 orange, 1.83 yellow, 2.47 yellow green, "
    "3.23 green, 4.14 aquamarine, 5.28 cyan, 6.73 sky blue, 8.71 blue, 11.6 violet, "
    "16.5 magenta, 27.4 pink, 50 pale pink, infinity white. Distances only. Treat painted blue "
    "pigment as zero-thickness paint flush with the continuous 3D skin surface. Remove texture "
    "shading, paint color and shadows. Pixel-perfect alignment."
)


def _load_gemini_api_key() -> str:
    val = os.getenv("GEMINI_API_KEY", "").strip()
    if val:
        return val
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("GEMINI_API_KEY="):
                return s.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env")


def _post_with_retry(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout: tuple[int, int]) -> dict[str, Any]:
    last_err = ""
    for attempt in range(4):
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.ok:
            return r.json()
        txt = r.text[:800]
        if r.status_code in (400, 403) and any(k in txt.lower() for k in ("safety", "policy", "blocked", "prohibited")):
            raise PolicyRejectionError(f"Nano Banana policy refusal ({r.status_code}): {txt}")
        if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            raise RuntimeError(f"Nano Banana API error ({r.status_code}): {txt}")
        last_err = f"{r.status_code}: {txt}"
        delay = min(60, 6 * (2**attempt))
        print(f"Transient Nano Banana error ({r.status_code}), retrying in {delay}s...", flush=True)
        time.sleep(delay)
    raise TransientProviderError(last_err)


def generate_nano_banana_image(
    dest_path: Path,
    prompt: str,
    *,
    subject_id: str,
    ref_images: list[Path] | tuple[Path, ...] = (),
    aspect_ratio: str = "2:3",
    image_size: str = "2K",
    model: str = NANO_BANANA_MODEL,
    allow_frozen_holdout: bool = False,
) -> Path:
    """Generate (or replay from cache) a Nano Banana 3 image with atomic receipt."""
    assert_not_holdout(subject_id, allow_frozen_holdout=allow_frozen_holdout)
    dest = Path(dest_path)
    rec_path = dest.with_suffix(".json")
    if dest.is_file() and rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("sha256") == sha256_file(dest):
            print(f"[cache hit] {dest}", flush=True)
            return dest

    require_online(f"nano_banana:generate:{subject_id}:{dest.name}")
    key = _load_gemini_api_key()

    parts: list[dict[str, Any]] = []
    inputs_sha: dict[str, str] = {}
    for ref in ref_images:
        rp = Path(ref)
        with Image.open(rp) as im:
            mime = Image.MIME.get(im.format or "PNG", "image/png")
        raw_ref = rp.read_bytes()
        inputs_sha[rp.name] = sha256_bytes(raw_ref)
        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(raw_ref).decode("ascii")}})
    parts.append({"text": prompt})

    config = {
        "responseModalities": ["IMAGE"],
        "imageConfig": {"aspectRatio": aspect_ratio, "imageSize": image_size},
    }
    payload = {"contents": [{"parts": parts}], "generationConfig": config}
    print(f"[nano-banana generate] {dest.name} ({aspect_ratio}, {image_size})...", flush=True)
    data = _post_with_retry(
        f"{GEMINI_API_BASE}/models/{model}:generateContent",
        headers={"x-goog-api-key": key},
        payload=payload,
        timeout=(30, 480),
    )

    cands = data.get("candidates", [])
    if not cands:
        raise PolicyRejectionError(f"Nano Banana returned no candidates (promptFeedback={data.get('promptFeedback')})")
    finish = str(cands[0].get("finishReason", ""))
    c_parts = cands[0].get("content", {}).get("parts", [])
    img_parts = [p["inlineData"] for p in c_parts if "inlineData" in p and not p.get("thought")]
    if not img_parts:
        text_msg = " ".join(str(p.get("text", "")) for p in c_parts if "text" in p)
        raise PolicyRejectionError(f"Nano Banana produced no image (finishReason={finish}): {text_msg[:300]}")

    raw_bytes = base64.b64decode(img_parts[-1]["data"])
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        size = list(im.size)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        png_bytes = buf.getvalue()

    digest = sha256_bytes(png_bytes)
    atomic_write_bytes(dest, png_bytes)
    atomic_write_json(
        rec_path,
        {
            "subject_id": subject_id,
            "model": data.get("modelVersion", model),
            "prompt": prompt,
            "config": config,
            "inputs": inputs_sha,
            "size": size,
            "sha256": digest,
            "usage": data.get("usageMetadata"),
        },
    )
    print(f"[saved] {dest} ({size[0]}x{size[1]})", flush=True)
    return dest


def generate_nano_banana_perception_map(
    dest_path: Path,
    ref_image: Path,
    *,
    subject_id: str,
    map_kind: str,  # "normal" | "depth"
    prompt: str | None = None,
    image_size: str = "2K",
    thinking_level: str = "high",
    model: str = NANO_BANANA_MODEL,
    allow_frozen_holdout: bool = False,
) -> Path:
    """Generate (or replay from cache) a pixel-locked camera-space normal or metric depth PNG."""
    assert_not_holdout(subject_id, allow_frozen_holdout=allow_frozen_holdout)
    dest = Path(dest_path)
    rec_path = dest.with_suffix(".json")
    if dest.is_file() and rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("sha256") == sha256_file(dest):
            print(f"[cache hit] {dest}", flush=True)
            return dest

    require_online(f"nano_banana:perception:{subject_id}:{dest.name}")
    key = _load_gemini_api_key()
    rp = Path(ref_image)
    raw_ref = rp.read_bytes()
    with Image.open(io.BytesIO(raw_ref)) as im:
        mime = Image.MIME.get(im.format or "PNG", "image/png")

    use_prompt = prompt or (NORMAL_MAP_PROMPT if map_kind == "normal" else DEPTH_MAP_PROMPT)
    resp_fmt = {"type": "image", "mime_type": "image/png", "image_size": image_size}
    payload = {
        "model": model,
        "store": False,
        "input": [
            {"type": "image", "mime_type": mime, "data": base64.b64encode(raw_ref).decode("ascii")},
            {"type": "text", "text": use_prompt},
        ],
        "generation_config": {"thinking_level": thinking_level},
        "response_format": resp_fmt,
    }
    print(f"[nano-banana {map_kind}] {dest.name} ({image_size}, thinking={thinking_level})...", flush=True)
    data = _post_with_retry(
        f"{GEMINI_API_BASE}/interactions",
        headers={"x-goog-api-key": key, "Api-Revision": INTERACTIONS_API_REVISION},
        payload=payload,
        timeout=(45, 480),
    )

    imgs = [
        p
        for s in data.get("steps", [])
        if s.get("type") == "model_output"
        for p in s.get("content", [])
        if p.get("type") == "image"
    ]
    if not imgs:
        raise PolicyRejectionError(f"Nano Banana perception produced no image (status={data.get('status')})")

    raw_bytes = base64.b64decode(imgs[0]["data"])
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        size = list(im.size)
        if im.format != "PNG":
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            raw_bytes = buf.getvalue()

    digest = sha256_bytes(raw_bytes)
    atomic_write_bytes(dest, raw_bytes)
    atomic_write_json(
        rec_path,
        {
            "subject_id": subject_id,
            "map_kind": map_kind,
            "model": model,
            "prompt": use_prompt,
            "config": resp_fmt,
            "inputs": {rp.name: sha256_bytes(raw_ref)},
            "size": size,
            "sha256": digest,
            "usage": data.get("usage"),
        },
    )
    print(f"[saved] {dest} ({size[0]}x{size[1]})", flush=True)
    return dest
