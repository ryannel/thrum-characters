"""Private vanilla Turbo passes. Crop, sampling and composition are ComfyUI nodes.

The isolated face trials rescale the canvas only for inspection. In a tiled
trial, original image coordinates drive every patch independently. No patch
is ever conditioned on a neighbouring patch which was already synthesized.
"""

from krea_real_h3 import transfer
from krea_real_detail import FACE, source
from krea_real_pod import ROOT
from krea_fit import node, read

SKIN = "Unretouched, fine natural skin texture, small freckles on fair skin. A natural candid photograph with soft and even light, true camera colour. A plain grey studio."
SHIRT = "Opaque matte dark teal crewneck T-shirt in softly fitted cotton jersey, natural fine weave, soft folds, subtle seams. Dark teal fitted bike shorts of the same colour. "
PROMPT = FACE.replace("Small pearl stud earrings. ", "")


def canvas(n, write, scale):
    full = source(n)
    g = {k: full[k] for k in ("base", "clip", "vae", "decode", "save")}
    w, h = read(ROOT / (n + ".receipt"))["size"]
    g["origin"] = node("LoadImage", image=transfer(n, write))
    g["encodevae"] = node("VAELoader", vae_name="qwen_image_vae.safetensors")
    g["frame"] = node(
        "ImageScale",
        image=["origin", 0],
        width=w * scale,
        height=h * scale,
        crop="disabled",
        upscale_method="lanczos",
    )
    return g


def panel(
    g,
    box,
    text,
    denoise,
    *,
    prefix="",
    worksize=None,
    seed=707,
    steps=6,
    feathers=(72, 72, 72, 72),
    dest="frame",
    mask_noise=False,
):
    x, y, w, h = box
    work = worksize or (w, h)
    if not (
        min(x, y) >= 0 and w > 0 and h > 0 and work[0] % 16 == 0 and work[1] % 16 == 0
    ):
        raise ValueError("Check crop")
    if w + x > g["frame"]["inputs"]["width"] or h + y > g["frame"]["inputs"]["height"]:
        raise ValueError("Check canvas")

    def put(k, cls, **kwargs):
        g[prefix + k] = node(cls, **kwargs)
        return [prefix + k, 0]

    def scale(ref, size, k):
        return put(
            k,
            "ImageScale",
            image=ref,
            upscale_method="lanczos",
            crop="disabled",
            width=size[0],
            height=size[1],
        )

    patch = put("patch", "ImageCrop", image=["frame", 0], width=w, height=h, x=x, y=y)
    if (w, h) != work:
        patch = scale(patch, work, "to_work")
    latent = put("raw", "VAEEncode", pixels=patch, vae=["encodevae", 0])

    def mask(s, key):
        flat = put("full" + key, "SolidMask", value=1.0, width=s[0], height=s[1])
        left, top, right, bottom = [round(v * s[0] / w) for v in feathers]
        return put(
            "mask" + key,
            "FeatherMask",
            mask=flat,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
        )

    if mask_noise:
        latent = put(
            "local", "SetLatentNoiseMask", samples=latent, mask=mask(work, "working")
        )
    cond = put("positive", "CLIPTextEncode", clip=["clip", 0], text=text)
    neg = put("negative", "ConditioningZeroOut", conditioning=cond)
    detail = put(
        "sampler",
        "KSampler",
        model=["base", 0],
        positive=cond,
        negative=neg,
        latent_image=latent,
        seed=seed,
        steps=steps,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        denoise=denoise,
    )
    result = put("decode", "VAEDecode", samples=detail, vae=["vae", 0])
    if (w, h) != work:
        result = scale(result, (w, h), "to_canvas")
    merged = put(
        "merge",
        "ImageCompositeMasked",
        destination=[dest, 0],
        source=result,
        x=x,
        y=y,
        resize_source=False,
        mask=mask((w, h), ""),
    )
    g["save"]["inputs"]["images"] = merged
    return prefix + "merge"


def facepass(n, write, denoise, angle=False):
    g = canvas(n, write, 2)
    prompt = (
        "Her face in right-facing three quarter view, gaze out of frame towards the right. "
        if angle
        else "Frontal portrait, her gaze level, looking into the lens. "
    ) + PROMPT
    panel(
        g,
        ((504 if angle else 448) * 2, 0, 896, 896),
        prompt,
        denoise,
        worksize=(1344, 1344),
        steps=12,
        feathers=(104, 24, 104, 96),
        mask_noise=True,
    )
    return g


def groups(tag, write):
    if tag == "detailer":
        return {
            "da": facepass("nj", write, 0.45),
            "db": facepass("ni", write, 0.45, True),
            "dc": facepass("nj", write, 0.27),
        }
    raise ValueError(tag)
