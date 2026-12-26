"""Generate text-only Krea 2 trials with two trajectories from the same noise.

No image, VAE encode, reference embedding, control adapter or decoded pixel
is used in these graphs. All masks are native procedural ComfyUI nodes.
The coordinates freeze the measured 606 compositions of two text prompts.
"""

from krea_casting import build
from krea_switch import TEXTS, FLASH_BARE, FLASH_COLOUR, advance, trial, node
from krea_portrait import TEXT

CLOSE = (
    "A close unposed colour photograph of a beautiful Northern Irish woman of twenty-two. "
    "Long dark auburn hair in loose tousled waves over one shoulder, tiny pearl stud earrings. "
    "Fine freckles on her forehead, across the bridge of her narrow straight nose and over her cheekbones, fair warm skin with a subtle pink flush. "
    "A soft oval face, full cheeks, a gently tapered jaw and a rounded chin. Fit and curvy. "
    "Bright leaf-green almond eyes, deep brown feathered eyebrows with a strong natural arch, long dark eyelashes. "
    "Full rose-pink lips in a soft uneven closed-mouth smile, a dimple on one cheek. A sharp cupid's bow. "
    "Her head is almost upright, tilted a few degrees, looking straight at the camera with a warm, kind expression. "
    "Bare face, visible fine pores, natural skin texture. Pale cream wall. Bright diffused daylight from the front right. "
    "Eye level, 85mm, Kodak Portra 400."
)
SKIN = (
    FLASH_COLOUR.replace(
        "Hundreds of freckles on pale warm skin.",
        "Hundreds of very fine freckles on her forehead and nose, fair warm ivory skin.",
    )
    .replace(
        "Fresh flushed cheeks and a small straight nose",
        "A hint of blush and a fine straight nose with a rounded tip",
    )
    .replace("defined jawline", "a gently narrowing jaw below high cheekbones")
    .replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "Long loose natural copper auburn waves fall over her right shoulder. A few flyaway strands.",
    )
    .replace(
        "Her face is nearly square to the camera.",
        "Her face fills the frame and tips slightly to her left.",
    )
    .replace(
        "yellow-green eyes with a dark green limbal ring",
        "bright pale green eyes with a deep green rim",
    )
)
NEUTRAL = (
    SKIN.replace("and tips slightly to her left", "and is nearly square to the camera")
    .replace(
        "shadowless on-axis ring flash with strong white fill from both sides",
        "large light tent, soft frontal flash, diffuse white fill on both sides",
    )
    .replace("a gently narrowing jaw below high cheekbones", "a delicate small chin")
)
FINE = (
    FLASH_COLOUR.replace(
        "Hundreds of freckles on pale warm skin. Fresh flushed cheeks",
        "Fine scattered freckles, pale creamy skin. Softly pink cheeks",
    )
    .replace("a small straight nose", "a straight delicate nose")
    .replace("yellow-green eyes with a dark green limbal ring", "clear leaf green eyes")
    .replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "Natural auburn hair worn long, wavy and loose over one shoulder. A few flyaway strands.",
    )
    .replace(
        "nearly square to the camera", "at a slight tilt to the right of the frame"
    )
)
BARE = (
    "Close portrait photograph of a beautiful 22-year-old Northern Irish woman with a fit curvy build in a blue crew-neck T-shirt. "
    "The skin of her entirely bald head is smooth, from her forehead to the crown. Total alopecia universalis. "
    "Completely hairless with smooth skin over the brow bones and bare pink eyelid edges. Light green eyes and a small straight nose. "
    "Full cheeks, warm ivory skin with delicate freckles over her forehead, cheeks, nose and crown. "
    "Full rose-pink lips together in a faint crooked smile, one cheek dimpling. "
    "Her head is upright, her eyes meet the camera. Completely unretouched photograph. "
    "Flat frontal flash and strong diffuse fill on all sides, a white bounce beneath her chin. Pale grey wall. 85mm."
)
PROMPTS = {
    "close": CLOSE,
    "skin": SKIN,
    "neutral": NEUTRAL,
    "fine": FINE,
    "colour": FLASH_COLOUR,
}
BALD = {"flat": FLASH_BARE, "kind": BARE, "clinic": TEXT}
AVOID = "Thick dark eyebrows, black eyelashes, long dark hair, eyeliner, mascara. Facial stubble. Strong shadows, dark under the jaw."


def condition(g, key, text):
    g[key] = node("CLIPTextEncode", clip=["clip", 0], text=text)
    g[key + "zero"] = node("ConditioningZeroOut", conditioning=[key, 0])


def resume(pos, path, t, u, cfg=1.0, negative=None):
    k = advance(pos, negative or pos + "zero", 606, t, u, cfg)
    k["inputs"]["latent_image"] = [path, 0]
    return k


def square(g, key, w, h, f, amount=1.0):
    if not 0 < amount <= 1 or not 1 <= f <= min(w, h) // 2:
        raise ValueError("Check feather")
    g[key + "mask"] = node("SolidMask", value=amount, width=w, height=h)
    g[key + "fade"] = node(
        "FeatherMask", mask=[key + "mask", 0], left=f, right=f, top=f, bottom=f
    )


def insert(g, key, current, donor, source, position, size, feather, amount=1.0):
    """Take a soft rectangular region with aligned patch origins in latent space."""
    if any(v < 0 or v % 8 for v in [*source, *size, *position]) or min(size) < 64:
        raise ValueError("Use whole latent texels")
    for x, y in (source, position):
        if x + size[0] > 768 or y + size[1] > 960:
            raise ValueError("Out of view")
    rx, ry = source
    tx, ty = position
    w, h = size
    square(g, key, w, h, feather, amount)
    # Wan21 has a singleton time dimension. Slice the last two axes by
    # name so this also works with a B,C,T,H,W sample.
    g[key + "columns"] = node(
        "LatentCut", samples=[donor, 0], dim="x", index=rx // 8, amount=w // 8
    )
    g[key + "crop"] = node(
        "LatentCut", samples=[key + "columns", 0], dim="y", index=ry // 8, amount=h // 8
    )
    g[key] = node(
        "LatentCompositeMasked",
        destination=[current, 0],
        source=[key + "crop", 0],
        mask=[key + "fade", 0],
        x=tx,
        y=ty,
        resize_source=False,
    )
    return key


def blend(stop, *, final="kind", origin="colour", mode="full", cfg=1.0):
    if (
        stop not in range(3, 8)
        or not 1 <= cfg <= 1.8
        or mode not in ("full", "jaw", "brows", "small", "same", "middle")
    ):
        raise ValueError("Check experiment")
    if origin not in ("colour", "o", "shape"):
        raise ValueError("Unregistered prompt")
    g = build(BALD[final], 606)
    condition(g, "dome", TEXTS["dummy"])
    condition(g, "skin", FLASH_BARE)
    condition(g, "face", TEXTS[origin])
    g["shell"] = resume("dome", "latent", 0, 3)
    current = "shell"
    if stop > 3:
        g["early"] = resume("skin", "shell", 3, stop)
        current = "early"
    g["inside"] = resume("face", "latent", 0, stop)
    if mode == "same":
        current = insert(
            g, "mix", current, "inside", (192, 184), (192, 184), (384, 504), 80
        )
    elif mode == "small":
        current = insert(
            g, "mix", current, "inside", (208, 320), (200, 256), (352, 376), 56
        )
    else:
        offset = 48 if origin == "o" else 64
        current = insert(
            g,
            "mix",
            current,
            "inside",
            (192, 184 + offset),
            (184, 184),
            (392, 480),
            80,
            0.82 if mode == "middle" else 1.0,
        )
        if mode in ("brows", "jaw"):
            current = insert(
                g, "forehead", current, "inside", (192, 216), (184, 248), (392, 88), 32
            )
        if mode == "jaw":
            current = insert(
                g, "crease", current, "inside", (256, 480), (248, 416), (264, 264), 64
            )
    if cfg > 1:
        g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=AVOID)
    g["sampler"] = resume("positive", current, stop, 8, cfg, negative="negative")
    return g


def silhouettes():
    graphs = {}
    for i in (4, 5, 6, 7):
        g = trial("bare", first="dummy", step=i)
        graphs["outline" + str(i)] = g
    for i in (3, 4, 5):
        g = trial("bare", first="dummy", step=i)
        g["positive"]["inputs"]["text"] = BARE
        graphs["baldkind" + str(i)] = g
        g = trial("bare", first="dummy", step=i, avoid=AVOID, cfg=1.6)
        g["positive"]["inputs"]["text"] = TEXT
        graphs["baldclinic" + str(i)] = g
    return graphs


def start():
    return {
        "beauty": {
            "look" + k + str(s): build(t, s)
            for k, t in PROMPTS.items()
            for s in (606, 707, 834)
        },
        "outline": silhouettes(),
        "latent": {
            "mix" + str(i) + k: blend(i, mode=k)
            for i in (3, 4, 5, 6, 7)
            for k in ("full", "brows")
        },
        "control": {
            "check" + k + str(i): blend(i, mode=k, final="flat")
            for i in (4, 6)
            for k in ("same", "middle", "small")
        },
        "condition": {
            "clinic" + str(i): blend(i, final="clinic", mode="brows", cfg=1.5)
            for i in (4, 5, 6, 7)
        },
    }
