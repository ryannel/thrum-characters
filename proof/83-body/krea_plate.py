"""Plan whole photographs and local same-camera refinement for Krea. Offline."""

from krea_portrait import BF, QW, read, write, node

BUILD = (
    "She wears a fitted matte cobalt blue opaque one-piece racing swimsuit. "
    "Full bust, softly athletic build, substantial hips and thighs, relaxed open palms, five spaced fingers on each hand, flat bare feet. "
    "Pale Irish skin lightly flecked with small scattered freckles. "
)
LIGHT = (
    "Seamless solid light grey studio background. Directly lit by a huge softbox around the camera, with equal bounced white fill on both sides, beneath the chin and above the head. "
    "Low contrast, natural even skin colour from crown to toes. Sharp true-to-life skin texture. Unretouched digital photograph, shot with a 100mm lens at f/11."
)
BRIEF = (
    "Front view full-length studio photograph of a 22-year-old woman with total alopecia. She is completely bald and hairless, with bare ears, green eyes, soft full cheeks, a straight nose and full lips. She looks straight ahead at eye level. "
    "She stands upright with her arms diagonally out, elbows slightly bent, hands forward, legs apart. "
    + BUILD
    + LIGHT
)


def body(
    name, text=BRIEF, w=1408, seed=707, strength=1.0, view="front", steps=8, encoder=BF
):
    g = read("orla" + view)
    g["clip"]["inputs"]["clip_name"] = encoder
    g["qwen"] = node("VAELoader", vae_name=QW)
    g["control"]["inputs"]["vae"] = ["qwen", 0]
    g["latent"]["inputs"].update(width=w, height=w * 3 // 2)
    g["depth"]["inputs"]["strength"] = strength
    g["positive"]["inputs"]["text"] = text
    g["sampler"]["inputs"].update(steps=steps, seed=seed)
    write(name, g)


def plan():
    body("rigfull")
    body("rigsoft", w=1152)
    body("rigpale", w=1408, seed=88)
    body(
        "rigflat",
        "Flat evenly illuminated clinical photogrammetry capture on a plain light grey studio background. Entire body head to toe of a bald woman of twenty-two facing forward. Arms spread and hands open, fingers splayed. "
        + BUILD
        + "Cross-polarised albedo capture in an all-white LED sphere, homogeneous diffuse lighting from all directions. All skin evenly exposed. Her scalp is completely smooth and bare.",
    )


if __name__ == "__main__":
    plan()


def tile(name, source, box, zoom, denoise=0.24, prompt=None, steps=6, seed=707):
    """Refine in a native window using exactly the base photograph and one seed."""
    from krea import HOME, INPUT, digest
    from PIL import Image

    image = HOME / (source + ".png")
    if digest(image) != (HOME / (source + ".sha")).read_text():
        raise ValueError(source)
    dest = INPUT / ("study" + source + ".png")
    if not dest.exists():
        dest.write_bytes(image.read_bytes())
    if digest(dest) != digest(image):
        raise ValueError(dest)
    x, y, a, b = box
    w, h = Image.open(dest).size
    if not (
        0 <= x < a <= w
        and 0 <= y < b <= h
        and (a - x) * zoom % 16 == 0
        and (b - y) * zoom % 16 == 0
    ):
        raise ValueError(box)
    g = read("refined")
    g["clip"]["inputs"]["clip_name"] = BF
    g["qwen"] = node("VAELoader", vae_name=QW)
    g["init"]["inputs"]["image"] = dest.name
    g["local"] = node(
        "ImageCrop", image=["init", 0], x=x, y=y, width=a - x, height=b - y
    )
    g["scale"]["inputs"].update(
        image=["local", 0], width=(a - x) * zoom, height=(b - y) * zoom
    )
    g["latent"]["inputs"]["vae"] = ["qwen", 0]
    g["sampler"]["inputs"].update(steps=steps, denoise=denoise, seed=seed)
    g["positive"]["inputs"]["text"] = prompt or (
        "High resolution close detail of an adult athlete with pale natural skin, wearing a matte blue opaque one-piece competition swimsuit. Neutral seamless light grey studio background. Even diffuse light, natural colour, sharply focused fine pores. Unretouched digital camera photograph."
    )
    write(name, g)


HAND = "Close detailed photograph of a single fully extended adult woman's hand and wrist seen from above, five gently splayed fingers, natural short nails, fair skin, small knuckle creases, veins beneath the skin. Neutral light grey studio background. Even diffuse light, natural colour, sharply focused fine pores. Unretouched digital camera photograph."
FOOT = "Close detailed photograph of the lower shin, ankle and bare foot of an adult woman facing directly towards the lens, five toes, natural toenails, pale skin. Light grey studio floor and backdrop. Diffuse frontal fill, natural colour, sharp detail, unretouched photograph."


def pilot():
    for k, b, prompt in [
        ("hand", (0, 576, 384, 960), HAND),
        ("foot", (256, 1728, 640, 2112), FOOT),
    ]:
        for i, d in enumerate([0.19, 0.32]):
            tile("zoom" + k + str(i), "rigfull", b, 4, d, prompt, 5)


def grid():
    # Keep one whole hand and foot per window. Overlap the body in both axes.
    for row in range(1, 7):
        cols = {
            1: (1, 2, 3),
            2: (0, 1, 2, 3, 4),
            3: (1, 2, 3),
            4: (1, 2, 3),
            5: (1, 2, 3),
            6: (1, 3),
        }[row]
        for col in cols:
            x, y = 256 * col, 288 * row
            label = f"window{row}{col}"
            if row == 2 and col == 0:
                label = "zoomhand0"
            if row == 6 and col == 1:
                label = "zoomfoot0"
            yield (
                label,
                (x, y, x + 384, y + 384),
                HAND if col in (0, 4) else FOOT if row == 6 else None,
            )


def plan_windows():
    generated = []
    for label, box, prompt in grid():
        if label.startswith("zoom"):
            continue
        tile(label, "rigfull", box, 4, 0.32 if prompt else 0.27, prompt, 5)
        generated.append(label)
    print(" ".join(generated))
