"""Named, bounded follow-up prompts at the original 707 composition."""

from copy import deepcopy

from krea_tint import (
    original,
    variant,
    stage,
    planned,
    ROOT,
    HAIR,
    EYE,
    LIP,
    LIMIT,
    read,
)

# The first lip description decreased the visible height. Specify the
# shape and location now, keeping the smile. One emerald mention at most.
MOUTH = (
    "very full soft pink lips, a thick upper lip with a defined Cupid's bow and a rounded lower lip",
    "plush full rose-pink lips, the upper lip almost as full as the lower one",
    "a compact mouth with full, softly rounded lips and a well-defined upper lip",
    "full, soft, fleshy pink lips, raised at the centre of the upper lip",
)
IRIS = (
    ("soft leaf-green", "pale moss-green"),
    ("clear emerald-green", "natural light green"),
    ("clear green", "soft emerald green"),
    ("bright yellow-green", "light leaf-green"),
)
RED = ("warm red copper", "rich natural red", "vivid copper-red", "ginger-red")


def wording(h, i, lips, start=1):
    g = variant(original(), grade=0, start=start)
    final = g["positive"]["inputs"]
    eye, look = IRIS[i]
    final["text"] = (
        final["text"]
        .replace(HAIR[0], RED[h])
        .replace("crisp " + EYE[0] + " irises", "crisp " + eye + " irises")
        .replace(EYE[0] + " eyes", look + " eyes")
        .replace(LIP[0] + " with a pronounced Cupid's bow", MOUTH[lips])
    )
    if start < 5:
        mid = g["change"]["inputs"]
        mid["text"] = (
            mid["text"]
            .replace(HAIR[0].capitalize(), RED[h].capitalize())
            .replace(EYE[0] + " eyes", eye + " eyes")
            .replace(LIP[0] + " with a sharp cupid's bow", MOUTH[lips])
        )
    return g


def detail():
    cases = {}
    for i, (tag, h) in enumerate(zip(("moss", "fern", "clover", "lime"), (2, 1, 0, 3))):
        for j in (0, 1, 2):
            cases[tag + str(j)] = wording(h, i, j, 1)
    return cases


def sunset(eyes, lip, start=5, hair="vivid copper-red", guidance=1.45):
    """Keep 5B's first five steps intact by default, including Ciara A8."""
    g = wording(2, 0, 2, start)
    em, gr = eyes
    finish = g["positive"]["inputs"]
    finish["text"] = (
        finish["text"]
        .replace(RED[2], hair)
        .replace("soft leaf-green irises", em + " irises")
        .replace("pale moss-green eyes", gr + " eyes")
        .replace(MOUTH[2], lip)
    )
    g["sampler"]["inputs"]["cfg"] = guidance
    return g


SHADES = (
    ("bright emerald-green", "light leaf green"),
    ("green", "bright emerald green"),
    ("emerald green", "pale green"),
    ("light emerald-green", "clear green"),
)
CENTRE = (
    "a compact mouth with especially full rose lips, the upper lip softly rounded and high in the centre",
    "a small mouth with full pink lips that pout slightly at the centre, a high Cupid's bow",
    "naturally full pink lips with an especially prominent upper lip and a glossy lower lip",
    "a soft pink pout, small mouth, plump rose lips with a distinctive Cupid's bow",
)


def focus():
    cases = {}
    for i, eyes in enumerate(SHADES):
        cases["leaf" + str(i)] = sunset(eyes, MOUTH[2])
    for i, eyes in enumerate(SHADES):
        g = sunset(eyes, MOUTH[2], start=1, hair="deep natural copper-red")
        g["negative"]["inputs"]["text"] += " Brown or hazel eyes, thin lips."
        cases["russet" + str(i)] = g
    for i, lips in enumerate(CENTRE):
        g = sunset(SHADES[0], lips, hair="rich copper-red")
        g["negative"]["inputs"]["text"] += " Thin pale lips, a wide mouth."
        cases["petal" + str(i)] = g
    return cases


def regional(g, stop=7, strength=1.0, fuller=False):
    """Split the text after three steps. Return to one sampler before decode."""
    from krea_latent import insert

    if stop not in (6, 7) or g["continued"] != original()["continued"]:
        raise ValueError("Needs the original A8 prompt through step 5")
    # The 3A portrait used the same paragraphs as 5B in reverse order.
    g["bowtext"] = original()["positive"]
    text = g["bowtext"]["inputs"]["text"]
    split = text.index("A close unretouched photograph")
    text = text[split:] + " " + text[:split].strip()
    if fuller:
        text = text.replace(
            "full rose-pink lips", "full, softly pouting rose-pink lips"
        )
    g["bowtext"]["inputs"]["text"] = text
    g["bowzero"] = dict(
        class_type="ConditioningZeroOut", inputs=dict(conditioning=["bowtext", 0])
    )
    g["three"] = deepcopy(g["continued"])
    g["three"]["inputs"]["end_at_step"] = 3
    g["continued"]["inputs"].update(start_at_step=3, latent_image=["three", 0])
    g["bow"] = deepcopy(g["continued"])
    g["bow"]["inputs"].update(
        positive=["bowtext", 0], negative=["bowzero", 0], end_at_step=stop
    )
    g["face"] = deepcopy(g["sampler"])
    g["face"]["inputs"].update(end_at_step=stop, return_with_leftover_noise="enable")
    # In 3A the midpoints of the upper and lower lip fall ~8 and ~10 px
    # below 5B. Move the noisy region by one cell, keeping the corners soft.
    join = insert(
        g, "mouth", "face", "bow", (272, 464), (272, 456), (216, 144), 38, strength
    )
    g["sampler"]["inputs"].update(start_at_step=stop, latent_image=[join, 0])
    return g


def confirm():
    cases = {}
    leaf = sunset(SHADES[1], MOUTH[2])
    jade = sunset(SHADES[1], MOUTH[2])
    jade["negative"]["inputs"]["text"] += " Brown eyes."
    ochre = sunset(SHADES[0], MOUTH[2], start=1)
    ochre["negative"]["inputs"]["text"] += " Brown or hazel eyes, thin lips."
    cases["jade"] = jade
    cases["ochre"] = ochre
    cases["rose"] = regional(deepcopy(leaf))
    cases["rowan"] = regional(deepcopy(jade))
    cases["dawn"] = regional(deepcopy(jade), stop=6)
    cases["hazelwood"] = regional(deepcopy(leaf), strength=0.8)
    cases["briar"] = regional(deepcopy(jade), fuller=True)
    cases["sorrel"] = regional(focus()["petal1"], fuller=True)
    return cases


def volume(g, amount, stop=6, narrow=False, centre=528):
    """Control the lip shape on noisy features. Never read or edit pixels."""
    from krea_latent import square

    if (
        amount not in (1, 2, 3)
        or stop not in (5, 6, 7)
        or centre not in (520, 528, 536)
    ):
        raise ValueError("Check mouth control")
    current = "continued"
    if stop > 5:
        current = "face"
        g[current] = deepcopy(g["sampler"])
        g[current]["inputs"].update(
            end_at_step=stop, return_with_leftover_noise="enable"
        )
    # A 224 x 128 field centred on the smile (376, 528). Feather the
    # edges near the dimples and under the nose, preserving the centre.
    g["fieldx"] = dict(
        class_type="LatentCut",
        inputs=dict(samples=[current, 0], dim="x", index=33, amount=28),
    )
    g["field"] = dict(
        class_type="LatentCut",
        inputs=dict(samples=["fieldx", 0], dim="y", index=centre // 8 - 8, amount=16),
    )
    w, h = (208 if narrow else 224), 128 + 16 * amount
    g["form"] = dict(
        class_type="LatentUpscale",
        inputs=dict(
            samples=["field", 0],
            width=w,
            height=h,
            upscale_method="bicubic",
            crop="disabled",
        ),
    )
    square(g, "lips", w, h, 48)
    g["lips"] = dict(
        class_type="LatentCompositeMasked",
        inputs=dict(
            destination=[current, 0],
            source=["form", 0],
            mask=["lipsfade", 0],
            x=376 - w // 2,
            y=centre - h // 2,
            resize_source=False,
        ),
    )
    g["sampler"]["inputs"].update(start_at_step=stop, latent_image=["lips", 0])
    return g


def fern_copper():
    # Keep the complete fern0 schedule apart from the two hair words in
    # the last text. Vivid copper-red is the wording shared by leaf0/1.
    g = wording(1, 1, 0, 1)
    end = g["positive"]["inputs"]
    end["text"] = end["text"].replace(RED[1], RED[2])
    return g


def copperbow():
    cases = {}
    for key, source in (
        ("iris", fern_copper()),
        ("a8", wording(2, 1, 0, 5)),
        ("tulip", wording(2, 1, 0, 1)),
    ):
        cases[key + "0"] = source
        for i in (1, 2, 3):
            cases[key + str(i)] = volume(
                deepcopy(source), i, stop=7 if key == "tulip" else 6, narrow=key == "a8"
            )
    return cases


def precise(g, height, after, strength=1.0, cfg=1.45, width=208, centre=528):
    """Local shape in the native 5D latent, either side of the final step."""
    from krea_latent import insert

    volume(g, 1, stop=7, centre=centre)
    for k in ("lips", "lipsfade", "lipsmask"):
        del g[k]
    current = "sampler" if after else "face"
    g["fieldx"]["inputs"]["samples"] = [current, 0]
    g["form"]["inputs"].update(width=width, height=height)
    dest = "finish" if after else "shape"
    y = centre - 480
    insert(
        g,
        dest,
        current,
        "form",
        ((width - 192) // 2, height // 2 - y),
        (280, 480),
        (192, 96),
        24,
        strength,
    )
    g["sampler"]["inputs"].update(cfg=cfg, latent_image=["face" if after else dest, 0])
    if after:
        g["decode"]["inputs"]["samples"] = [dest, 0]
    return g


def finalbow():
    def base():
        return wording(2, 1, 0, 1)

    return dict(
        poppy=precise(base(), 176, False),
        orchid=precise(base(), 192, False, centre=536),
        peony=precise(fern_copper(), 208, False, centre=536),
        lily=precise(wording(2, 1, 0, 5), 192, False),
        ruby=precise(base(), 144, True, cfg=1.45),
        carmine=precise(base(), 160, True, cfg=1.44),
        blush=precise(fern_copper(), 160, True, cfg=1.45, width=224, centre=536),
        coral=precise(wording(2, 1, 0, 5), 176, True, strength=0.85, cfg=1.45),
    )


def chosen(tag):
    if tag == "detail":
        return detail()
    if tag == "focus":
        return focus()
    if tag == "confirm":
        return confirm()
    if tag == "copperbow":
        return copperbow()
    if tag == "finalbow":
        return finalbow()
    raise ValueError(tag)


if __name__ == "__main__":
    import sys

    group = sys.argv[1]
    batch = chosen(group)
    old = planned()
    if len(set(batch) | set(old)) > LIMIT or any(
        (ROOT / (n + ".sent")).exists() for n in batch
    ):
        raise ValueError("Check count")
    pilot = read(ROOT / "pilots.json")
    if any(not (ROOT / (n + ".history")).is_file() for n in pilot):
        raise ValueError("Wait for the initial comparison")
    print(" ".join(stage(group, batch, True)))
