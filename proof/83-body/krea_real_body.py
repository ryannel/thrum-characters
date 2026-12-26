"""Natural stance and local proportion prompts for adult clothed fit checks."""

from krea_fit import ROOT, a1, digest, node, read

BRIEF = "972e74a8e378aea3988403f3f92ebcc9d03d8b19b66f36e0c6da48f737e752a2"
A1 = (
    "She has a gently rounded face with full rosy cheeks, small straight nose, soft chin, bright emerald-green eyes, high arched dark brows and very full pink Cupid's bow lips resting in a slight closed smile. "
    "Fair freckled Irish skin with hundreds of tiny cinnamon freckles across cheeks, nose, chest, arms and legs. "
    "Tumbling copper-red hair twisted up in a loose high bun, flyaway wisps, small pearls."
)
WARDROBE = (
    "She wears a fitted muted teal cotton tank crop top with wide straps and a round neck, and matching fitted bike shorts ending halfway down her thighs. "
    "Soft opaque matte jersey gently follows her shape, a few fine wrinkles at the waist. Bare feet."
)
QUARTER = (
    "Full length three-quarter photograph, head to toe. She stands naturally facing diagonally to the right, at 45 degrees. "
    "Her gaze is fixed on a distant point off the right edge of the picture, chin level. "
    "Loose shoulders, arms hanging comfortably down. Feet apart on the floor, toes angled to the right. "
)
PROFILE = "Full-length photograph in exact side profile facing right, head to toe, one eye and one ear visible, feet flat on the floor. Her shoulders are relaxed, her arm hanging naturally at her side. "
ENV = (
    "Full head and both feet visible. The level camera is at her hips, 70mm lens, against a warm off-white wall, daylight filling the room through tall windows. "
    "Natural RAW DSLR photograph, authentic skin texture, sharp and unretouched."
)
NEG = "Flat chest, small bust, compressed chest, padded push-up bra, straight waist, narrow hips, flat bottom, skinny legs, hollow cheeks, flexing, raised square shoulders, mannequin, doll, fake skin, glamour retouching, illustration, 3D rendering, looking at viewer, eye contact, cut off feet."
FORM = "A tall and fit, beautiful freckled 22-year-old Northern Irish woman with a very large natural bust, narrow waist and full, rounded hips. She has strong long legs with substantial athletic thighs, and a full round bottom."
BUST = [
    "a very large naturally full bust",
    "an exceptionally large, prominent natural bust, markedly fuller than her narrow ribcage",
    "a very full 32H bust and narrow ribs",
    "a broad, deep and very full bust projecting well forward of her ribcage",
]


def earlier(name):
    if digest(ROOT / "receipts.json") != BRIEF:
        raise ValueError("Check prior fit register")
    row = read(ROOT / "receipts.json")[name]
    p = ROOT / (name + ".json")
    if row["graph"] != digest(p):
        raise ValueError("Check original fit prompt")
    g = read(p)
    if any(n["class_type"] == "LoadImage" for n in g.values()):
        raise ValueError("Use the text-only studies")
    return g


def direct(text, seed=707, cfg=1.4, width=768, height=1344, negative=NEG):
    src = a1()
    g = {
        k: src[k]
        for k in (
            "base",
            "clip",
            "vae",
            "negative",
            "positive",
            "latent",
            "decode",
            "save",
        )
    }
    g["positive"]["inputs"]["text"] = text
    g["negative"]["inputs"]["text"] = negative
    g["latent"]["inputs"].update(width=width, height=height)
    g["sampler"] = node(
        "KSampler",
        model=["base", 0],
        positive=["positive", 0],
        negative=["negative", 0],
        latent_image=["latent", 0],
        seed=seed,
        steps=8,
        denoise=1.0,
        cfg=cfg,
        sampler_name="euler",
        scheduler="simple",
    )
    return g


def fuller(name, i, region=False, neg=False):
    g = earlier(name)
    phrase = BUST[i]
    if region:
        original = g["positive"]["inputs"]["text"]
        g["inset"]["inputs"]["text"] = original.replace("a full bust", phrase).replace(
            "Her bust is large and naturally full.",
            "The tank is tailored for a very full bust with pronounced forward projection. Soft unpadded fabric with room to drape naturally underneath.",
        )
        g["masked"]["inputs"]["strength"] = 4.0
        if name == "a45":
            g["zone1"]["inputs"].update(x=276, y=292, destination=["canvas", 0])
            g["zone1solid"]["inputs"].update(width=288, height=266)
            for k in ("zone0fall", "zone0solid", "zone0"):
                g.pop(k)
    else:
        g["positive"]["inputs"]["text"] = g["positive"]["inputs"]["text"].replace(
            "a full bust", phrase
        )
    if neg:
        g["negative"]["inputs"]["text"] += (
            ", small bust, flat chest, athletic compression top, flattening sports bra"
        )
    return g


def short(i, stance=QUARTER, seed=707, cfg=1.4):
    return direct(
        " ".join(
            [
                FORM.replace(BUST[0].replace("naturally full", "natural"), BUST[i]),
                stance,
                WARDROBE,
                A1,
                ENV,
            ]
        ),
        seed=seed,
        cfg=cfg,
    )


def trials(tag):
    if tag == "bust":
        return {
            "ua": fuller("u3", 1),
            "ub": fuller("u3", 2, neg=True),
            "uc": fuller("a45", 2, True, True),
            "ud": short(0),
            "ue": short(2),
            "uf": short(1),
        }
    if tag == "profiles":
        return {
            "ug": short(2, PROFILE),
            "uh": short(1, PROFILE),
            "ui": short(0, PROFILE),
        }
    raise ValueError(tag)
