"""Pluggable image-generation providers for the Thrum Character Creation Playground.

Supports:
  - `nano_banana`: Google Gemini Nano Banana 3 (`gemini-nano-banana-3`) + Normal/Depth perception maps
  - `minimax_h3`: MiniMax H3 Image via ComfyUI API (RunPod proxy or SSH tunnel) with zero manual node graphs
  - `openai_imagegen`: OpenAI ImageGen (`gpt-image-1`)
  - `custom_http`: User-configured HTTP/JSON endpoint (RunPod serverless, fal, Replicate, Flux, Qwen-Image, etc.)
  - `mock_studio`: Zero-cost offline studio renderer (works with THRUM_OFFLINE=1 and real MakeHuman 10-view guides)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from ..capture.nano_banana import (
    GEMINI_API_BASE,
    NANO_BANANA_MODEL,
    generate_nano_banana_perception_map,
)
from .models import VIEW_BY_ID
from .runpod_client import check_comfy_h3_health, h3_model_lock_summary, load_env_secret
from .storage import load_custom_provider_configs, resolve_guide_path, save_custom_provider_configs


@dataclass(frozen=True)
class ProviderCapabilities:
    id: str
    name: str
    vendor: str
    tagline: str
    supports_seed: bool
    supports_negative_prompt: bool
    supports_references: bool
    max_references: int
    supports_perception_maps: bool
    supports_batch: bool
    production_eligible: bool
    license_note: str
    quality_presets: dict[str, dict[str, Any]]
    extra_settings_schema: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GenerationJobInput:
    prompt: str
    negative_prompt: str
    framing: str  # portrait | full_body
    quality_tier: str  # draft | confirm | master
    seed: int
    view_id: str = "front"
    stage: str = "explore"
    coverage_mode: str = "clothed_turnaround"
    reference_paths: list[Path] = field(default_factory=list)
    reference_roles: list[str] = field(default_factory=list)
    dna_summary: dict[str, Any] = field(default_factory=dict)
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationJobOutput:
    png_bytes: bytes
    width: int
    height: int
    model: str
    seed: int
    duration_s: float
    provider_meta: dict[str, Any] = field(default_factory=dict)


class ImageProvider(ABC):
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        ...

    @abstractmethod
    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        ...

    @abstractmethod
    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        ...


class NanoBananaProvider(ImageProvider):
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="nano_banana",
            name="Nano Banana 3",
            vendor="Google Gemini API",
            tagline="Fast 1K–4K character design, multi-ref conditioning & pixel-locked Normal/Depth maps.",
            supports_seed=True,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=6,
            supports_perception_maps=True,
            supports_batch=True,
            production_eligible=True,
            license_note="Gemini Developer API (verify attribution & SynthID handling before public release).",
            quality_presets={
                "draft": {"label": "Draft (1K Fast)", "image_size": "1K", "portrait": "1:1", "full_body": "2:3"},
                "confirm": {"label": "Confirm (2K Crisp)", "image_size": "2K", "portrait": "1:1", "full_body": "2:3"},
                "master": {"label": "Master (4K Turnaround)", "image_size": "4K", "portrait": "1:1", "full_body": "2:3"},
            },
            extra_settings_schema=[
                {"key": "model", "label": "Model ID", "type": "text", "default": NANO_BANANA_MODEL},
                {"key": "aspect_ratio_override", "label": "Aspect Override", "type": "select", "options": ["auto", "1:1", "3:4", "2:3", "4:5"], "default": "auto"},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        has_key = bool(load_env_secret("GEMINI_API_KEY"))
        return {
            "configured": has_key,
            "ready": has_key and not offline,
            "offline": offline,
            "detail": "THRUM_OFFLINE=1 (switch to Studio Simulator or unset offline)" if offline else (
                "GEMINI_API_KEY detected in .env" if has_key else "Set GEMINI_API_KEY in .env"
            ),
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("Nano Banana is disabled while THRUM_OFFLINE=1. Use Studio Simulator for offline testing.")
        key = load_env_secret("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        model = str(req.extra_params.get("model") or config.get("model") or NANO_BANANA_MODEL)
        aspect_override = str(req.extra_params.get("aspect_ratio_override") or config.get("aspect_ratio_override") or "auto")
        aspect = preset["portrait"] if req.framing == "portrait" else preset["full_body"]
        if aspect_override != "auto":
            aspect = aspect_override

        parts: list[dict[str, Any]] = []
        for rp in req.reference_paths[: caps.max_references]:
            if not rp.is_file():
                continue
            raw_ref = rp.read_bytes()
            with Image.open(io.BytesIO(raw_ref)) as im:
                mime = Image.MIME.get(im.format or "PNG", "image/png")
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(raw_ref).decode("ascii")}})
        parts.append({"text": req.prompt})

        gen_cfg: dict[str, Any] = {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect, "imageSize": preset["image_size"]},
        }
        # Pass deterministic seed if supported by API (gracefully retry without if rejected)
        if req.seed is not None:
            gen_cfg["seed"] = int(req.seed) & 0x7FFFFFFF

        t0 = time.monotonic()
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}

        def _call(cfg: dict[str, Any]) -> requests.Response:
            return requests.post(
                url,
                headers=headers,
                json={"contents": [{"parts": parts}], "generationConfig": cfg},
                timeout=(30, 420),
            )

        r = _call(gen_cfg)
        if r.status_code == 400 and "seed" in r.text.lower() and "seed" in gen_cfg:
            gen_cfg.pop("seed", None)
            r = _call(gen_cfg)
        if not r.ok:
            raise RuntimeError(f"Nano Banana HTTP {r.status_code}: {r.text[:400].replace(key, '[redacted]')}")

        data = r.json()
        cands = data.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Nano Banana returned no candidates: {data.get('promptFeedback')}")
        c_parts = cands[0].get("content", {}).get("parts", [])
        img_parts = [p["inlineData"] for p in c_parts if "inlineData" in p and not p.get("thought")]
        if not img_parts:
            text_msg = " ".join(str(p.get("text", "")) for p in c_parts if "text" in p)
            raise RuntimeError(f"Nano Banana produced no image: {text_msg[:300]}")

        raw_bytes = base64.b64decode(img_parts[-1]["data"])
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=w,
            height=h,
            model=data.get("modelVersion", model),
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"aspect_ratio": aspect, "image_size": preset["image_size"], "usage": data.get("usageMetadata")},
        )


class MiniMaxH3RunPodProvider(ImageProvider):
    """Zero-node-graph MiniMax H3 Image adapter speaking directly to ComfyUI API on RunPod or localhost."""

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="minimax_h3",
            name="MiniMax H3 Image (RunPod)",
            vendor="MiniMax / RunPod ComfyUI",
            tagline="Ultra-sharp 7.5–22 MP native multi-image editing with exact seed locking & LCM 6-step speed.",
            supports_seed=True,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=4,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=False,
            license_note="Private R&D / cleared territory grant only (per interchange.json).",
            quality_presets={
                "draft": {"label": "Draft (768×1152 · 6 steps)", "portrait": [1024, 1024], "full_body": [768, 1152], "steps": 6},
                "confirm": {"label": "Confirm (1536×2304 · 6 steps)", "portrait": [1536, 1536], "full_body": [1536, 2304], "steps": 6},
                "master": {"label": "Master (2240×3328 7.5MP · 6 steps)", "portrait": [2048, 2048], "full_body": [2240, 3328], "steps": 6},
            },
            extra_settings_schema=[
                {"key": "endpoint_url", "label": "ComfyUI / RunPod URL", "type": "text", "default": "http://127.0.0.1:8188"},
                {"key": "steps", "label": "Steps", "type": "number", "default": 6, "min": 4, "max": 28},
                {"key": "sampler", "label": "Sampler", "type": "select", "options": ["lcm", "euler"], "default": "lcm"},
                {"key": "s_noise", "label": "LCM s_noise", "type": "number", "default": 1.1, "step": 0.05},
            ],
        )

    def _endpoint(self, config: dict[str, Any]) -> str:
        return str(config.get("endpoint_url") or os.getenv("MINIMAX_H3_URL") or "http://127.0.0.1:8188").strip().rstrip("/")

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        ep = self._endpoint(config)
        lock = h3_model_lock_summary()
        health = {"reachable": False, "has_h3_node": False} if offline else check_comfy_h3_health(ep)
        return {
            "configured": bool(ep),
            "ready": bool(health.get("reachable") and health.get("has_h3_node") and not offline),
            "offline": offline,
            "endpoint_url": ep,
            "health": health,
            "lock": lock,
            "detail": (
                f"Connected to H3 ComfyUI at {ep}"
                if health.get("has_h3_node")
                else f"Endpoint {ep} not reachable yet (start/tunnel a RunPod H3 pod in Providers drawer)"
            ),
        }

    def _build_api_graph(
        self,
        *,
        prompt_text: str,
        uploaded_names: list[str],
        width: int,
        height: int,
        seed: int,
        steps: int,
        sampler_kind: str,
        s_noise: float,
    ) -> dict[str, Any]:
        """Compile the exact ComfyUI API JSON graph proven in workspace/mara-h3-spike/mara_h3_worker.py."""
        lock = h3_model_lock_summary()
        files = lock.get("files", {})
        unet_name = files.get("diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors")
        clip_name = files.get("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        vae_name = files.get("vae", "minimax_h3_image_vae_fp16.safetensors")

        graph: dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        }

        cond_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt_text,
            "width": width,
            "height": height,
        }
        next_id = 10
        for idx, name in enumerate(uploaded_names[:4], 1):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
            cond_inputs[f"images.image_{idx}"] = [nid, 0]

        graph["20"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs}
        graph["21"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
        graph["22"] = {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["20", 0]}}
        if sampler_kind == "euler":
            graph["23"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        else:
            graph["23"] = {
                "class_type": "SamplerLCM",
                "inputs": {"s_noise": float(s_noise), "s_noise_end": 0.9, "noise_clip_std": 0.0},
            }
        graph["24"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0},
        }
        graph["25"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["21", 0],
                "guider": ["22", 0],
                "sampler": ["23", 0],
                "sigmas": ["24", 0],
                "latent_image": ["20", 1],
            },
        }
        graph["26"] = {"class_type": "VAEDecode", "inputs": {"samples": ["25", 0], "vae": ["3", 0]}}
        graph["27"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["26", 0], "filename_prefix": f"thrum_pg_{int(time.time())}"},
        }
        return graph

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("MiniMax H3 is disabled while THRUM_OFFLINE=1.")
        ep = self._endpoint(config)
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        w, h = preset["portrait"] if req.framing == "portrait" else preset["full_body"]
        # Ensure multiples of 64
        w = max(512, (int(w) // 64) * 64)
        h = max(512, (int(h) // 64) * 64)
        steps = int(req.extra_params.get("steps") or config.get("steps") or preset.get("steps", 6))
        sampler_kind = str(req.extra_params.get("sampler") or config.get("sampler") or "lcm")
        s_noise = float(req.extra_params.get("s_noise") or config.get("s_noise") or 1.1)

        t0 = time.monotonic()
        # 1. Upload all reference / guide images cleanly to ComfyUI's /upload/image
        uploaded_names: list[str] = []
        for idx, rp in enumerate(req.reference_paths[: caps.max_references]):
            if not rp.is_file():
                continue
            raw = rp.read_bytes()
            # Keep conditioning inputs in a clean 1024-1536 range for H3 VAE stability
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                if max(im.size) > 1536:
                    im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                upload_bytes = buf.getvalue()
            fname = f"pg_{hashlib.sha256(upload_bytes).hexdigest()[:12]}_{idx}.png"
            ur = requests.post(
                f"{ep}/upload/image",
                files={"image": (fname, upload_bytes, "image/png")},
                data={"overwrite": "true"},
                timeout=(15, 60),
            )
            ur.raise_for_status()
            uploaded_names.append(ur.json().get("name", fname))

        # 2. Submit compiled API graph
        graph = self._build_api_graph(
            prompt_text=req.prompt,
            uploaded_names=uploaded_names,
            width=w,
            height=h,
            seed=req.seed,
            steps=steps,
            sampler_kind=sampler_kind,
            s_noise=s_noise,
        )
        pr = requests.post(f"{ep}/prompt", json={"prompt": graph}, timeout=(15, 60))
        if pr.status_code == 400:
            raise RuntimeError(f"MiniMax H3 graph rejected: {pr.text[:360]}")
        pr.raise_for_status()
        pid = pr.json()["prompt_id"]

        # 3. Poll /history until finished
        deadline = time.monotonic() + 480
        hist = None
        while time.monotonic() < deadline:
            hr = requests.get(f"{ep}/history/{pid}", timeout=(10, 30))
            if hr.ok:
                hist = hr.json().get(pid)
                if hist:
                    break
            time.sleep(1.5)
        if not hist:
            raise RuntimeError(f"MiniMax H3 timed out waiting for prompt_id={pid}")
        if hist.get("status", {}).get("status_str") != "success":
            raise RuntimeError(f"MiniMax H3 job failed: {hist.get('status')}")

        images = [im for out in hist.get("outputs", {}).values() for im in out.get("images", [])]
        if not images:
            raise RuntimeError("MiniMax H3 finished without producing an image")
        im_info = images[0]
        vr = requests.get(
            f"{ep}/view",
            params={
                "filename": im_info["filename"],
                "subfolder": im_info.get("subfolder", ""),
                "type": im_info.get("type", "output"),
            },
            timeout=(15, 120),
        )
        vr.raise_for_status()
        png_bytes = vr.content
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            rw, rh = im.size

        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=rw,
            height=rh,
            model="minimax-h3-image-int8",
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"endpoint": ep, "prompt_id": pid, "steps": steps, "sampler": sampler_kind},
        )


class OpenAIImageProvider(ImageProvider):
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="openai_imagegen",
            name="OpenAI ImageGen",
            vendor="OpenAI",
            tagline="Strong prompt adherence and fictional character concept exploration (gpt-image-1).",
            supports_seed=False,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=4,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=True,
            license_note="OpenAI Customer Assigned Output (commercial fictional character use permitted).",
            quality_presets={
                "draft": {"label": "Draft (Low Quality · Fast)", "quality": "low", "portrait": "1024x1024", "full_body": "1024x1536"},
                "confirm": {"label": "Confirm (Medium Quality)", "quality": "medium", "portrait": "1024x1024", "full_body": "1024x1536"},
                "master": {"label": "Master (High Quality)", "quality": "high", "portrait": "1024x1024", "full_body": "1024x1536"},
            },
            extra_settings_schema=[
                {"key": "model", "label": "Model", "type": "text", "default": "gpt-image-1"},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        has_key = bool(load_env_secret("OPENAI_API_KEY"))
        return {
            "configured": has_key,
            "ready": has_key and not offline,
            "offline": offline,
            "detail": "OPENAI_API_KEY ready" if has_key else "Add OPENAI_API_KEY to .env to enable",
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("OpenAI ImageGen is disabled while THRUM_OFFLINE=1.")
        key = load_env_secret("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not found in environment or .env")

        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        size = preset["portrait"] if req.framing == "portrait" else preset["full_body"]
        model = str(req.extra_params.get("model") or config.get("model") or "gpt-image-1")
        headers = {"Authorization": f"Bearer {key}"}

        t0 = time.monotonic()
        refs = [rp for rp in req.reference_paths[: caps.max_references] if rp.is_file()]
        if refs:
            files = [("image[]", (rp.name, rp.read_bytes(), "image/png")) for rp in refs]
            r = requests.post(
                "https://api.openai.com/v1/images/edits",
                headers=headers,
                data={"model": model, "prompt": req.prompt, "size": size, "quality": preset["quality"]},
                files=files,
                timeout=(30, 300),
            )
        else:
            r = requests.post(
                "https://api.openai.com/v1/images/generations",
                headers=headers,
                json={"model": model, "prompt": req.prompt, "size": size, "quality": preset["quality"]},
                timeout=(30, 300),
            )
        if not r.ok:
            raise RuntimeError(f"OpenAI ImageGen HTTP {r.status_code}: {r.text[:360].replace(key, '[redacted]')}")
        item = r.json()["data"][0]
        raw = base64.b64decode(item["b64_json"]) if "b64_json" in item else requests.get(item["url"], timeout=60).content
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=w,
            height=h,
            model=model,
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"quality": preset["quality"], "size": size},
        )


class CustomHTTPProvider(ImageProvider):
    """Generic pluggable HTTP provider for Flux, Qwen-Image, fal, Replicate, RunPod Serverless, or local diffusers."""

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="custom_http",
            name="Custom HTTP / Serverless",
            vendor="User Endpoint",
            tagline="Plug in any external or local image API (Flux, Qwen-Image, RunPod Serverless, fal, SDXL) with full positive & negative prompts.",
            supports_seed=True,
            supports_negative_prompt=True,
            supports_references=True,
            max_references=4,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=True,
            license_note="Depends on your configured model/endpoint.",
            quality_presets={
                "draft": {"label": "Draft (768×1152)", "portrait": [768, 768], "full_body": [768, 1152], "steps": 16},
                "confirm": {"label": "Confirm (1024×1536)", "portrait": [1024, 1024], "full_body": [1024, 1536], "steps": 28},
                "master": {"label": "Master (1536×2304)", "portrait": [1536, 1536], "full_body": [1536, 2304], "steps": 36},
            },
            extra_settings_schema=[
                {"key": "endpoint_url", "label": "POST Endpoint URL", "type": "text", "default": ""},
                {"key": "auth_env_var", "label": "Bearer Key Env Var (optional)", "type": "text", "default": "CUSTOM_IMAGE_API_KEY"},
                {"key": "model", "label": "Model Name", "type": "text", "default": "qwen-image"},
                {"key": "cfg_scale", "label": "CFG Scale", "type": "number", "default": 4.5, "step": 0.5},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        ep = str(config.get("endpoint_url") or "").strip()
        return {
            "configured": bool(ep),
            "ready": bool(ep) and not offline,
            "offline": offline,
            "endpoint_url": ep,
            "detail": f"Ready → {ep}" if ep else "Configure an endpoint URL in Providers settings",
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("Custom HTTP provider is disabled while THRUM_OFFLINE=1.")
        ep = str(config.get("endpoint_url") or "").strip()
        if not ep:
            raise RuntimeError("Set Custom HTTP endpoint_url in Providers settings first.")
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        w, h = preset["portrait"] if req.framing == "portrait" else preset["full_body"]
        headers = {"Content-Type": "application/json"}
        env_var = str(config.get("auth_env_var") or "").strip()
        if env_var:
            tok = load_env_secret(env_var)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"

        refs_b64 = [
            base64.b64encode(rp.read_bytes()).decode("ascii")
            for rp in req.reference_paths[: caps.max_references]
            if rp.is_file()
        ]
        payload = {
            "model": str(req.extra_params.get("model") or config.get("model") or "custom"),
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "seed": req.seed,
            "width": w,
            "height": h,
            "steps": int(req.extra_params.get("steps") or preset["steps"]),
            "cfg_scale": float(req.extra_params.get("cfg_scale") or config.get("cfg_scale") or 4.5),
            "reference_images_b64": refs_b64,
        }
        t0 = time.monotonic()
        r = requests.post(ep, headers=headers, json=payload, timeout=(20, 300))
        r.raise_for_status()
        data = r.json()
        raw: bytes | None = None
        if isinstance(data, dict):
            if "image_b64" in data:
                raw = base64.b64decode(data["image_b64"])
            elif "b64_json" in data:
                raw = base64.b64decode(data["b64_json"])
            elif "images" in data and data["images"]:
                raw = base64.b64decode(data["images"][0])
            elif "data" in data and data["data"]:
                item = data["data"][0]
                raw = base64.b64decode(item["b64_json"]) if "b64_json" in item else requests.get(item["url"], timeout=60).content
            elif "url" in data:
                raw = requests.get(data["url"], timeout=60).content
        if not raw:
            raise RuntimeError("Custom HTTP provider response did not include image_b64, images[], data[], or url.")
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rw, rh = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=rw,
            height=rh,
            model=payload["model"],
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"endpoint": ep},
        )


class MockStudioProvider(ImageProvider):
    """Offline deterministic studio preview renderer using real MakeHuman 10-view clay silhouettes.

    Lets creators rapidly prototype prompts, seeds, lookbooks, 10-point rotations, and 3D handoff
    completely offline with zero API spend.
    """

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="mock_studio",
            name="Studio Simulator (Offline / Free)",
            vendor="Thrum Local Preview",
            tagline="Instant deterministic previews using real MakeHuman 10-view silhouettes — zero API spend, supports negative prompts & seed lock.",
            supports_seed=True,
            supports_negative_prompt=True,
            supports_references=True,
            max_references=6,
            supports_perception_maps=True,
            supports_batch=True,
            production_eligible=True,
            license_note="Local offline preview only (CC0 / MIT).",
            quality_presets={
                "draft": {"label": "Draft (512×768 · Instant)", "portrait": [512, 512], "full_body": [512, 768]},
                "confirm": {"label": "Confirm (1024×1536)", "portrait": [1024, 1024], "full_body": [1024, 1536]},
                "master": {"label": "Master (1536×2304)", "portrait": [1536, 1536], "full_body": [1536, 2304]},
            },
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "configured": True,
            "ready": True,
            "offline": True,
            "detail": "Always ready offline · zero API spend",
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        t0 = time.monotonic()
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["draft"])
        w, h = preset["portrait"] if req.framing == "portrait" else preset["full_body"]

        # Deterministic seed + prompt hash for repeatable styling
        sig = hashlib.sha256(f"{req.seed}|{req.prompt}|{req.view_id}|{req.coverage_mode}".encode()).digest()
        rng = random.Random(int.from_bytes(sig[:8], "big"))

        # Load real 10-view MakeHuman clay mannequin when present so turnaround angles are genuinely 3D-accurate!
        guide_style = "clay" if req.coverage_mode == "feathered_blue_pigment" else "mono"
        guide_path = resolve_guide_path(req.view_id, guide_style=guide_style, provider_id="minimax_h3")

        if guide_path and guide_path.is_file():
            with Image.open(guide_path) as gim:
                base = gim.convert("RGB")
            if req.framing == "portrait":
                # Crop around head & shoulders cleanly
                gw, gh = base.size
                crop_box = (int(gw * 0.24), int(gh * 0.03), int(gw * 0.76), int(gh * 0.42))
                base = ImageOps.fit(base.crop(crop_box), (w, h), method=Image.Resampling.LANCZOS)
            else:
                base = ImageOps.fit(base, (w, h), method=Image.Resampling.LANCZOS)

            arr = np.asarray(base, dtype=np.float32)
            # Detect foreground vs white background
            fg = (arr.mean(axis=2) < 246)
            # Subtle warm/cool skin & wardrobe tinting driven by seed + prompt keywords
            prompt_l = req.prompt.lower()
            if "brown" in prompt_l or "mahogany" in prompt_l:
                skin_tint = np.array([1.06, 0.84, 0.68], dtype=np.float32)
            elif "olive" in prompt_l or "golden" in prompt_l:
                skin_tint = np.array([1.05, 0.96, 0.82], dtype=np.float32)
            elif "fair" in prompt_l or "silver" in prompt_l:
                skin_tint = np.array([1.05, 0.97, 0.93], dtype=np.float32)
            else:
                skin_tint = np.array([1.0 + rng.uniform(-0.06, 0.08), 0.92 + rng.uniform(-0.06, 0.06), 0.84 + rng.uniform(-0.08, 0.08)], dtype=np.float32)

            # Keep blue cobalt pixels intact if feathered_blue_pigment
            is_blue = (arr[:, :, 2] > arr[:, :, 0] + 35) & fg
            skin_mask = fg & ~is_blue
            # Subtle per-seed tonal shift
            jitter = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05)], dtype=np.float32)
            arr[skin_mask] = np.clip(arr[skin_mask] * skin_tint * jitter, 0, 255)

            # For clothed/wardrobe mode, tint torso & legs as simulated outfit fabric color
            if req.coverage_mode == "clothed_turnaround" and req.stage in ("explore", "confirm", "wardrobe", "turnaround"):
                if "vermilion" in prompt_l or "red" in prompt_l:
                    cloth_col = np.array([0.92, 0.34, 0.28], dtype=np.float32)
                elif "ochre" in prompt_l or "yellow" in prompt_l:
                    cloth_col = np.array([0.95, 0.76, 0.30], dtype=np.float32)
                elif "teal" in prompt_l or "petrol" in prompt_l:
                    cloth_col = np.array([0.24, 0.56, 0.62], dtype=np.float32)
                elif "linen" in prompt_l or "sand" in prompt_l:
                    cloth_col = np.array([0.86, 0.81, 0.72], dtype=np.float32)
                else:
                    cloth_col = np.array([rng.uniform(0.28, 0.72), rng.uniform(0.32, 0.68), rng.uniform(0.36, 0.74)], dtype=np.float32)
                ys = np.arange(h)[:, None] / float(h)
                torso_band = (ys > (0.68 if req.framing == "portrait" else 0.21)) & (ys < 0.88) & fg
                arr[torso_band] = np.clip(arr[torso_band] * cloth_col, 0, 255)

            # Soft clean studio backdrop (pure white for turnaround, soft slate for portrait explore)
            bg_col = np.array([255, 255, 255], dtype=np.float32) if req.stage == "turnaround" else np.array([240, 243, 246], dtype=np.float32)
            arr[~fg] = bg_col
            canvas = Image.fromarray(arr.astype(np.uint8))
        else:
            canvas = Image.new("RGB", (w, h), (238, 242, 246))

        # Crisp studio metadata footer bar (non-intrusive, makes seed/view/tier instantly legible in simulation)
        draw = ImageDraw.Draw(canvas)
        view_label = VIEW_BY_ID[req.view_id].short_label if req.view_id in VIEW_BY_ID else req.view_id
        badge_h = max(24, int(h * 0.036))
        draw.rectangle([0, h - badge_h, w, h], fill=(17, 23, 28))
        cov_tag = "HAIRLESS" if req.coverage_mode != "clothed_turnaround" else "LOOK"
        txt = f"SIM · {view_label} · {cov_tag} · SEED {req.seed} · {w}x{h}"
        draw.text((10, h - badge_h + max(4, (badge_h - 12) // 2)), txt, fill=(78, 205, 196))

        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return GenerationJobOutput(
            png_bytes=buf.getvalue(),
            width=w,
            height=h,
            model="thrum-studio-simulator-v1",
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 3),
            provider_meta={"simulated": True, "guide_used": guide_path.name if guide_path else None},
        )


PROVIDERS: dict[str, ImageProvider] = {
    "nano_banana": NanoBananaProvider(),
    "minimax_h3": MiniMaxH3RunPodProvider(),
    "openai_imagegen": OpenAIImageProvider(),
    "custom_http": CustomHTTPProvider(),
    "mock_studio": MockStudioProvider(),
}


def list_providers_info() -> list[dict[str, Any]]:
    saved = load_custom_provider_configs()
    out: list[dict[str, Any]] = []
    for pid, inst in PROVIDERS.items():
        caps = inst.capabilities()
        cfg = saved.get(pid, {})
        st = inst.status(cfg)
        out.append(
            {
                "id": caps.id,
                "name": caps.name,
                "vendor": caps.vendor,
                "tagline": caps.tagline,
                "supports_seed": caps.supports_seed,
                "supports_negative_prompt": caps.supports_negative_prompt,
                "supports_references": caps.supports_references,
                "max_references": caps.max_references,
                "supports_perception_maps": caps.supports_perception_maps,
                "supports_batch": caps.supports_batch,
                "production_eligible": caps.production_eligible,
                "license_note": caps.license_note,
                "quality_presets": caps.quality_presets,
                "extra_settings_schema": caps.extra_settings_schema,
                "config": cfg,
                "status": st,
            }
        )
    return out


def update_provider_config(provider_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    if provider_id not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider_id}'")
    saved = load_custom_provider_configs()
    cur = dict(saved.get(provider_id, {}))
    cur.update(patch)
    saved[provider_id] = cur
    save_custom_provider_configs(saved)
    return {"provider_id": provider_id, "config": cur, "status": PROVIDERS[provider_id].status(cur)}


def generate_perception_map_for_view(
    dest_path: Path,
    source_image: Path,
    *,
    subject_id: str,
    map_kind: str,
    provider_id: str = "nano_banana",
) -> Path:
    """Generate a Normal or Depth map for a turnaround view (live Nano Banana or offline simulator)."""
    if provider_id == "mock_studio" or os.getenv("THRUM_OFFLINE") == "1":
        # Create a clean synthetic normal/depth preview derived from image gradients & luminance
        with Image.open(source_image) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        gray = rgb.mean(axis=2)
        fg = gray < 248
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.04
        gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.04
        if map_kind == "normal":
            nz = np.sqrt(np.clip(1.0 - gx * gx - gy * gy, 0.05, 1.0))
            out = np.zeros_like(rgb)
            out[:, :, 0] = np.clip(127.5 * (1.0 - gx), 0, 255)
            out[:, :, 1] = np.clip(127.5 * (1.0 + gy), 0, 255)
            out[:, :, 2] = np.clip(127.5 * (1.0 + nz), 0, 255)
            out[~fg] = [128, 128, 255]
        else:
            # Smooth pseudo-depth gradient
            out = np.zeros_like(rgb)
            norm_g = np.clip((255.0 - gray) / 255.0, 0.0, 1.0)
            out[:, :, 0] = np.clip(255.0 * np.sin(norm_g * 3.14), 0, 255)
            out[:, :, 1] = np.clip(255.0 * np.sin(norm_g * 3.14 + 2.09), 0, 255)
            out[:, :, 2] = np.clip(255.0 * np.sin(norm_g * 3.14 + 4.18), 0, 255)
            out[~fg] = [255, 255, 255]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.astype(np.uint8)).save(dest_path, format="PNG")
        return dest_path

    return generate_nano_banana_perception_map(
        dest_path,
        source_image,
        subject_id=subject_id,
        map_kind=map_kind,
        image_size="2K",
    )
