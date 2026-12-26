"""Short portrait wording changes and spatial follow-ups, no input images."""

from krea_casting import U, build
from krea_latent import (
    FLASH_COLOUR,
    FINE,
    TEXTS,
    trial,
    blend,
    resume,
    condition,
    insert,
    TEXT,
    AVOID,
    BARE,
    node,
)
from krea_latent_run import freeze

DIMPLE = (
    FLASH_COLOUR.replace(
        "Hundreds of freckles on pale warm skin.",
        "A light dusting of many tiny freckles scattered across her forehead, the bridge of her nose and the tops of her cheeks. Pale warm Irish skin.",
    )
    .replace("Fresh flushed cheeks", "Fresh pink cheeks")
    .replace(
        "yellow-green eyes with a dark green limbal ring",
        "brilliant leaf green eyes with a dark rim",
    )
    .replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "Her natural copper auburn hair is long and messy, loose waves past her shoulders.",
    )
    .replace(
        "Her face is nearly square to the camera.",
        "Her head tips gently to the left of the photograph.",
    )
    .replace(
        "shadowless on-axis ring flash with strong white fill from both sides",
        "soft bright frontal light from a tall window",
    )
)
ARCH = (
    FLASH_COLOUR.replace("defined jawline", "a small rounded chin")
    .replace("yellow-green eyes with a dark green limbal ring", "light leaf green eyes")
    .replace(
        "dark brown arched eyebrows",
        "dark, full eyebrows, with one brow arched a little higher",
    )
    .replace(
        "Her face is nearly square to the camera.",
        "Her head tips gently towards her left shoulder.",
    )
    .replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "Her natural auburn red hair is tousled, wavy and long.",
    )
)
LANGUAGE = {
    "dimple": DIMPLE,
    "arch": ARCH,
    "lean": FINE.replace(
        "at a slight tilt to the right of the frame",
        "tipped very slightly to the left of the photo",
    ).replace("Fine scattered freckles", "Hundreds of fine freckles"),
    "col": FLASH_COLOUR.replace(
        "Her face is nearly square to the camera.", "Her head tilts just a few degrees."
    ).replace("dark brown arched eyebrows", "naturally dark brows with a strong arch"),
}


def beginnings():
    group = {
        "turn" + k + str(s): build(t, s)
        for k, t in LANGUAGE.items()
        for s in (606, 707)
    }
    for tmp, word in (("face", FLASH_COLOUR), ("dim", DIMPLE)):
        for t in (1, 2, 3):
            g = trial("colour", 707, first="u", step=t)
            if g["initial"]["inputs"]["text"] != U:
                raise ValueError("Check original U")
            g["positive"]["inputs"]["text"] = word
            group["lead" + tmp + str(t)] = g
    for t in (1, 2):
        g = trial("colour", 606, first="colour", step=t)
        g["positive"]["inputs"]["text"] = TEXTS["i"].replace(
            "towards the right of the photograph", "towards the left of the photograph"
        )
        group["leadleft" + str(t)] = g
    return group


EYES = "Dark eyelash hairs, long curling mascara-coated eyelashes, false lashes, many thin black hairs at the edges of the eyes. Thick eyebrows. Eyeshadow, eyeliner, makeup. Pearl earrings. Wisps of hair on the neck."
LIGHT = BARE.replace(
    "a white bounce beneath her chin", "even shadowless illumination beneath her chin"
).replace(
    "delicate freckles over her forehead, cheeks, nose and crown",
    "hundreds of fine warm freckles over her entire head, cheeks and nose",
)


def lids(stop, donor, *, cfg=1.0, amount=1.0, brow=False):
    if stop not in (5, 6, 7) or donor not in (3, 4):
        raise ValueError("Check latent pair")
    g = blend(5, mode="brows")
    current = "forehead"
    if stop > 5:
        condition(g, "smile", BARE)
        current = "held"
        g[current] = resume("smile", "forehead", 5, stop)
    if donor == 3:
        shape = "shell"
    else:
        shape = "later"
        g[shape] = resume("dome", "latent", 0, 4)
    condition(g, "barelid", TEXT)
    g["avoid"] = node("CLIPTextEncode", clip=["clip", 0], text=AVOID)
    g["clean"] = resume("barelid", shape, donor, stop, 1.6, "avoid")
    # 3 and 4 have pupil centres within a few pixels of the portrait.
    # Do not bring in the original brow or jaw of the second prompt.
    for label, x in (("irisleft", 192), ("irisright", 392)):
        current = insert(
            g, label, current, "clean", (x, 312), (x, 312), (176, 88), 24, amount
        )
    if brow:
        current = insert(
            g, "margin", current, "held", (200, 152), (200, 240), (360, 80), 24
        )
    g["positive"]["inputs"]["text"] = LIGHT
    if cfg > 1:
        g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=EYES)
    g["sampler"] = resume("positive", current, stop, 8, cfg, negative="negative")
    return g


def follow():
    cases = {}
    for stop in (5, 6, 7):
        for donor in (3, 4):
            for cfg in (1.0, 1.45):
                n = "lid" + str(stop) + str(donor) + ("a" if cfg == 1 else "b")
                cases[n] = lids(stop, donor, cfg=cfg)
    for i, cfg in enumerate((1.3, 1.6, 1.9, 2.1)):
        g = blend(5, mode="brows")
        g["positive"]["inputs"]["text"] = LIGHT
        g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=EYES)
        g["sampler"]["inputs"]["cfg"] = cfg
        cases["line" + str(i)] = g
    return {"eyes": cases, "direction": beginnings()}


def archive_wording(source):
    """Keep the text-generated lead. Reintroduce the A8 description at known boundaries."""
    from krea_switch import advance

    tight = (
        DIMPLE.replace(
            "a small straight nose", "a slender straight nose with a delicate tip"
        )
        .replace(
            "Her head tips gently to the left of the photograph.",
            "She faces the lens squarely with a very slight tilt.",
        )
        .replace("defined jawline", "a small soft chin")
        .replace(
            "soft bright frontal light from a tall window",
            "soft light from a big window on the right",
        )
    )
    words = (
        source.replace(
            "a woman of twenty-two",
            "a beautiful Northern Irish redhead of twenty-two with a fit curvy build",
        )
        .replace("a straight nose", "a narrow straight nose")
        .replace(
            "She is smiling warmly with her lips closed",
            "Her full pink lips are closed in a warm uneven smile, a slight dimple on one cheek",
        )
    )
    graphs = {}
    for seed, initial, middle in (
        (707, "u", DIMPLE),
        (606, "colour", beginnings()["leadleft1"]["positive"]["inputs"]["text"]),
    ):
        for label, text in (("original", source), ("copper", words), ("narrow", tight)):
            for step in (1, 3):
                g = trial("colour", seed, first=initial, step=step)
                g["positive"]["inputs"]["text"] = text
                graphs["focus" + label + str(seed) + "s" + str(step)] = g
        for step in (3, 5):
            g = trial("colour", seed, first=initial, step=1)
            condition(g, "expression", middle)
            g["positive"]["inputs"]["text"] = source
            g["middle"] = advance("expression", "expressionzero", seed, 1, step, 1)
            g["sampler"] = advance("positive", "negative", seed, step, 8, 1)
            g["sampler"]["inputs"]["latent_image"] = ["middle", 0]
            graphs["focusblend" + str(seed) + "s" + str(step)] = g
    return {"archive": graphs}


if __name__ == "__main__":
    freeze("detail", follow())
