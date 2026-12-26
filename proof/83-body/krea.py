"""Construct independent ComfyUI graphs offline. No submission on replay."""

import json
from h3 import HERE, digest as digest

HOME = HERE.parents[1] / ".cache/krea83"
INPUT = HOME / "inputs"


def graph(
    name,
    angle=0,
    mode="plain",
    height=1536,
    ref="target",
    boost=1.0,
    prompt=None,
    steps=10,
    strength=1.0,
    seed=12345,
    cfg=1.0,
    width=None,
    start=None,
    denoise=1.0,
    wan=False,
    base="krea2_turbo_fp8_scaled",
):
    if not prompt or mode not in ("plain", "depth", "ground", "edit"):
        raise ValueError(name)
    g = {}

    def node(key, kind, **inputs):
        g[key] = dict(class_type=kind, inputs=inputs)
        return [key, 0]

    width = width or 16 * round(height * 7 / 192)
    model = node(
        "base", "UNETLoader", unet_name=base + ".safetensors", weight_dtype="default"
    )
    clip = node(
        "clip",
        "CLIPLoader",
        clip_name="qwen3vl_4b_fp8_scaled.safetensors",
        type="krea2",
        device="default",
    )
    vae = node(
        "vae",
        "VAELoader",
        vae_name="wan_2.1_vae.safetensors" if wan else "qwen_image_vae.safetensors",
    )
    if start:
        init = node("init", "LoadImage", image=start + ".png")
        enlarged = node(
            "scale",
            "ImageScale",
            image=init,
            width=width,
            height=height,
            upscale_method="lanczos",
            crop="disabled",
        )
        latent = node("latent", "VAEEncode", pixels=enlarged, vae=vae)
    else:
        latent = node(
            "latent", "EmptyLatentImage", width=width, height=height, batch_size=1
        )
    text = prompt
    if mode in ("depth", "ground"):
        guide = node("guide", "LoadImage", image=f"depth{angle}.png")
        control = node(
            "control",
            "Krea2ControlImageEncode",
            control_image=guide,
            vae=vae,
            resize="match_latent_size",
            latent=latent,
            upscale_method="lanczos",
            crop="disabled",
            channel_mode="grayscale",
            normalize="per_image_minmax",
            invert=False,
            batch_mode="independent_images",
        )
        model = node(
            "depth",
            "Krea2ControlLoRALoader",
            model=model,
            lora_name="depth-control-lora.safetensors",
            strength=strength,
        )
        model = node("apply", "Krea2ControlApply", model=model, control_latent=control)
        if mode == "ground":
            img = node("ref", "LoadImage", image=ref + ".png")
            pos = node(
                "positive",
                "Krea2EditGroundedEncode",
                clip=clip,
                image=img,
                grounding_px=768,
                prompt=text,
            )
        else:
            pos = node("positive", "CLIPTextEncode", clip=clip, text=text)
    elif mode == "edit":
        model = node(
            "edit",
            "LoraLoaderModelOnly",
            model=model,
            lora_name="krea2_identity_edit_v1_2.safetensors",
            strength_model=strength,
        )
        image = node("ref", "LoadImage", image=ref + ".png")
        src = node("src", "VAEEncode", pixels=image, vae=vae)
        model = node(
            "patch",
            "Krea2EditModelPatch",
            model=model,
            source_latent=src,
            source_image=image,
            vae=vae,
            target_latent=latent,
            ref_boost=boost,
            fit_mode="fit",
        )
        pos = node(
            "positive",
            "Krea2EditGroundedEncode",
            clip=clip,
            image=image,
            grounding_px=768,
            prompt=text,
        )
    else:
        pos = node("positive", "CLIPTextEncode", clip=clip, text=text)
    if cfg > 1:
        neg = node(
            "negative",
            "CLIPTextEncode",
            clip=clip,
            text="hair, dark hair, hairline, buzzcut, short hair, eyebrows, eyelashes, wig, shadow, harsh directional lighting, hard shadows, dark shadows, dramatic chiaroscuro, shading, strong contrast, floor shadows",
        )
    else:
        neg = node("negative", "ConditioningZeroOut", conditioning=pos)
    sampled = node(
        "sampler",
        "KSampler",
        model=model,
        positive=pos,
        negative=neg,
        latent_image=latent,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name="euler",
        scheduler="simple",
        denoise=denoise,
    )
    decoded = node("decode", "VAEDecode", samples=sampled, vae=vae)
    node("save", "SaveImage", images=decoded, filename_prefix=name)
    path = HOME / (name + ".json")
    data = json.dumps(g, indent=2) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(name)
    path.write_text(data)
