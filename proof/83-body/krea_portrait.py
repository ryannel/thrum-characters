"""Private Comfy graphs for a portrait-first Krea study. Never submits work."""

import json
import cv2
import numpy as np
from PIL import Image
from krea import HOME, INPUT, digest
from h3 import PORTRAIT
from krea_ciara import a8_text
from krea_review import detect
from capture_light import landmarks

H = HOME / "history"
BF = "qwen3vl_4b_bf16.safetensors"
QW = "qwen_image_vae.safetensors"
WAN = "wan_2.1_vae.safetensors"
TEXT = (
    "Eye-level clinical 100mm photograph of the same 22-year-old woman with alopecia universalis in a blue crew-neck T-shirt. "
    "Completely smooth bare scalp from forehead to crown, bare brow ridges and completely bare eyelid margins. Her ears are bare. "
    "She looks directly into the lens, head upright, lips softly together. Green irises, soft rounded cheeks and chin, straight nose, full lips with a sharp cupid's bow. "
    "Pale Irish skin, delicate individual freckles on her cheeks and nose fading gradually into finer scattered freckles up over the forehead and scalp. "
    "Even calibrated diffuse illumination in a spherical light stage, large white fill cards below her chin and to both sides, flat frontal flash, light grey background. Unretouched photograph."
)


def write(name, g):
    path = HOME / (name + ".json")
    g["save"]["inputs"]["filename_prefix"] = name
    data = json.dumps(g, indent=2) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(f"{name} already exists with different instructions")
    path.write_text(data)


def node(kind, **args):
    return {"class_type": kind, "inputs": args}


def read(name):
    return json.loads((HOME / (name + ".json")).read_bytes())


def histories():
    for k, sha in [
        (
            "hs-front-07.json",
            "fa79bf5368094f623229e561112592b3fe3c90f0ee99dd22f5201dfd31a08ef4",
        ),
        (
            "bodysweep.py",
            "e83e2c6ad51c4065ae97feb1ff09e628e74ddc47849a2aa75b0b340be8407b5b",
        ),
        (
            "turbo.json",
            "23b0edca71a17f7d8d54e6e68cf2b2cbb383c4769939cbe69d80d68b74cccd19",
        ),
    ]:
        if digest(H / k) != sha:
            raise ValueError(
                f"Restore {k} from e5139f2f2700fda4bb81247ac8a9fd10e8514dd4"
            )
    w = json.loads((H / "turbo.json").read_bytes())
    plan = json.loads((H / "hs-front-07.json").read_bytes())
    f = plan["framings"][1]
    for v in plan["variants"]:
        if v["unet"] != w["4"]["inputs"]["unet_name"]:
            continue
        assert v["strength"] == 0 and w["5"]["inputs"]["clip_name"] == BF
        g = read("auburn")
        for key, n in [("clip", "5"), ("vae", "6"), ("base", "4")]:
            g[key] = w[n]
        g["latent"]["inputs"].update(width=f["w"], height=f["h"])
        g["positive"]["inputs"]["text"] = " ".join((f["lead"], v["text"], f["tail"]))
        g["sampler"]["inputs"].update(
            seed=v["seeds"][0], steps=w["11"]["inputs"]["steps"]
        )
        write("lab" + v["id"].split("_")[0], g)
    for name, steps in [("labsoft", 12), ("labshort", 8)]:
        g = read("auburn")
        g["clip"] = w["5"]
        g["sampler"]["inputs"]["steps"] = steps
        write(name, g)


def compare_a8():
    """Matched text and image-conditioned controls on vanilla Turbo, no adapters."""
    if digest(INPUT / "target.png") != PORTRAIT:
        raise ValueError("Check the supplied PNG")
    names = []
    for name, value in [("a8text", None), ("a8soft", 0.25), ("a8firm", 0.46)]:
        g = read("labsoft")
        if g["positive"]["inputs"]["text"] != a8_text():
            raise ValueError("Check historical prompt")
        g["latent"]["inputs"].update(width=1536, height=1920)
        if value is not None:
            g["init"] = node("LoadImage", image="target.png")
            g["scale"] = node(
                "ImageScale",
                image=["init", 0],
                width=1536,
                height=1920,
                upscale_method="lanczos",
                crop="disabled",
            )
            g["qwen"] = node("VAELoader", vae_name=QW)
            g["latent"] = node("VAEEncode", pixels=["scale", 0], vae=["qwen", 0])
            g["sampler"]["inputs"]["denoise"] = value
        names.append(name)
        write(name, g)
    return names


def portrait_finish():
    """Keep A8's proportions with a softer prompt and less resampling."""
    for name, value in [("a8gentle", 0.155), ("a8clear", 0.23)]:
        g = read("a8soft")
        # A8 was written for generation from noise. Grain and freckle
        # directions get counted again if present in the starting exposure.
        g["positive"]["inputs"]["text"] = (
            "A clean digital camera photograph of the same woman aged twenty-two. "
            "Green eyes, natural long auburn hair, clear youthful skin, soft closed mouth smile, "
            "pearl earrings. Natural light on a smooth off-white wall, 85mm portrait."
        )
        g["sampler"]["inputs"].update(denoise=value, steps=6)
        write(name, g)


def condition():
    """Register the supplied exposure in camera space. Only the eye line sets roll."""
    src = INPUT / "target.png"
    if digest(src) != PORTRAIT:
        raise ValueError(src)
    rgb = np.array(Image.open(src).convert("RGB"))
    p = np.asarray(landmarks(rgb))
    a, b = p[[468, 473]]
    v = b - a
    M = cv2.getRotationMatrix2D(
        tuple((a + b) * 0.5), float(np.degrees(np.arctan2(v[1], v[0]))), 1
    )
    M[:, 2] += np.array([512, 604]) - (a + b) * 0.5
    registered = cv2.warpAffine(
        rgb, M, (1024, 1280), flags=cv2.INTER_LANCZOS4, borderValue=(207, 207, 207)
    )
    Image.fromarray(registered).save(INPUT / "studylevel.png")
    p = p @ M[:, :2].T + M[:, 2]
    # Keep eye, nose, cheeks and lips. The scalp, both ears and the backdrop are free.
    mask = np.zeros((1280, 1024), np.uint8)
    path = [
        127,
        234,
        93,
        132,
        58,
        172,
        136,
        150,
        149,
        176,
        148,
        152,
        377,
        400,
        378,
        379,
        365,
        397,
        288,
        361,
        323,
        454,
        356,
        389,
        251,
        284,
        332,
        297,
        338,
        10,
        109,
        67,
        103,
        54,
        21,
        162,
    ]
    cv2.fillPoly(mask, [np.int32(p[path])], 255)
    keep = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    noise = 1 - np.clip((keep - 10) / 40, 0, 1)
    Image.fromarray(np.uint8(noise * 255)).save(INPUT / "studyopen.png")
    (HOME / "card.json").write_text(
        json.dumps(
            dict(transform=M.tolist(), points=p.tolist(), face=detect(registered))
        )
    )


def edit(
    name,
    text=TEXT,
    ref="studylevel",
    boost=2,
    w=1024,
    h=1280,
    mask=None,
    seed=707,
    strength=1.0,
    start=None,
    denoise=1.0,
    beside=False,
    plain=False,
    steps=8,
    wan=True,
):
    g = read("auburn" if plain else "barehead")
    g["clip"]["inputs"]["clip_name"] = BF
    g["vae"]["inputs"]["vae_name"] = QW
    if wan:
        g["wan"] = node("VAELoader", vae_name=WAN)
        g["decode"]["inputs"]["vae"] = ["wan", 0]
    g["latent"]["inputs"].update(width=w, height=h)
    if plain:
        g["positive"]["inputs"]["text"] = text
    else:
        g["positive"]["inputs"]["prompt"] = text
        g["ref"]["inputs"]["image"] = ref + ".png"
        g["patch"]["inputs"].update(
            ref_boost=boost,
            ref_position="beside (right of target)" if beside else "aligned (trained)",
        )
        g["edit"]["inputs"]["strength_model"] = strength
    if mask or start:
        g["initial"] = node("LoadImage", image=(start or ref) + ".png")
        g["scaled"] = node(
            "ImageScale",
            image=["initial", 0],
            width=w,
            height=h,
            upscale_method="lanczos",
            crop="disabled",
        )
        g["encoded"] = node("VAEEncode", pixels=["scaled", 0], vae=["vae", 0])
        if mask:
            g["mask"] = node("LoadImageMask", image=mask + ".png", channel="red")
            g["latent"] = node(
                "SetLatentNoiseMask", samples=["encoded", 0], mask=["mask", 0]
            )
        else:
            g["latent"] = g.pop("encoded")
    g["sampler"]["inputs"].update(seed=seed, steps=steps, denoise=denoise)
    write(name, g)


def initial():
    histories()
    condition()
    command = "Remove her auburn hair, eyebrows, eyelashes and earrings. Complete alopecia. Keep her exact face, light freckles and soft smile. Upright head, entire bald scalp visible, both ears visible. Flat diffuse passport lighting on a light grey background. She wears a blue crew neck shirt."
    edit("labclean", command)
    edit("labkeep", command, boost=4)
    edit("labframe", command, mask="studyopen")
    edit("labfill", mask="studyopen", plain=True)
    edit("labpin", mask="studyopen", boost=1.2)
    edit("labstage", boost=2, beside=True)
    edit("labbig", command, w=1280, h=1600, boost=2)
    edit("lablarge", w=1280, h=1600, mask="studyopen", plain=True)


if __name__ == "__main__":
    initial()
