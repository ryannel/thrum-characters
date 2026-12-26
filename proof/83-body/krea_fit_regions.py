"""Use Comfy's built-in masked text conditioning. No input photo or latent warp."""

from krea_fit import node
from krea_fit_ciara import balance, build_first, stand_turn


def local_text(graph, second, boxes, weight=5.0):
    """Keep global conditioning, adding a separate text prediction only in each mask."""
    if "guide" in graph or not boxes or not 0 < weight <= 10:
        raise ValueError("Check local text")
    if any(graph[k] != second[k] for k in ("negative", "latent", "base", "sampler")):
        raise ValueError("Incompatible descriptions")
    size = graph["latent"]["inputs"]
    w, h = size["width"], size["height"]
    graph["inset"] = second["positive"]
    graph["canvas"] = node("SolidMask", width=w, height=h, value=0.0)
    last = "canvas"
    for i, (x, y, dx, dy, fade) in enumerate(boxes):
        if min(x, y) < 0 or x + dx > w or y + dy > h or not 0 < 2 * fade <= min(dx, dy):
            raise ValueError("Check local area")
        key = f"zone{i}"
        graph[key + "solid"] = node("SolidMask", width=dx, height=dy, value=1.0)
        graph[key + "fall"] = node(
            "FeatherMask",
            mask=[key + "solid", 0],
            left=fade,
            right=fade,
            top=fade,
            bottom=fade,
        )
        graph[key] = node(
            "MaskComposite",
            destination=[last, 0],
            source=[key + "fall", 0],
            x=x,
            y=y,
            operation="add",
        )
        last = key
    graph["masked"] = node(
        "ConditioningSetMask",
        conditioning=["inset", 0],
        mask=[last, 0],
        strength=weight,
        set_cond_area="default",
    )
    graph["whole"] = node(
        "ConditioningCombine",
        conditioning_1=["positive", 0],
        conditioning_2=["masked", 0],
    )
    graph["sampler"]["inputs"]["positive"] = ["whole", 0]
    return graph


# The side view has only a rear-facing seat contour. Keep its abdomen clear.
SEAT = (
    (56, 320, 248, 176, 48),
    (344, 312, 168, 184, 48),
    (680, 312, 240, 184, 48),
    (1024, 312, 272, 184, 48),
)
BUST = ((104, 168, 208, 152, 40), (448, 168, 192, 152, 40), (816, 184, 136, 136, 40))


def focus(zone, build):
    primary = stand_turn(balance(2), first=False)
    extra = stand_turn(build_first("teal", build), first=False)
    attrs = {"seat": SEAT, "bust": BUST, "both": SEAT + BUST}
    return local_text(primary, extra, attrs[zone])


# Restrict the added description mainly to the outer contours in seed 707.
HIP = (
    (72, 336, 200, 136, 32),
    (368, 328, 112, 152, 32),
    (696, 328, 208, 152, 40),
    (1048, 328, 232, 152, 40),
)
CHEST = ((136, 184, 152, 112, 24), (496, 184, 112, 112, 24), (848, 192, 80, 104, 24))


def isolate(case):
    """Compare smaller text masks and earlier vs later regional guidance."""
    from krea_fit_stage import split
    from krea_fit_ciara import feature_first

    if case not in range(4):
        raise ValueError("Check local test")
    primary = stand_turn(balance(2), first=False)
    if case == 3:
        words = feature_first("paired")
    else:
        words = build_first("teal", int(case > 0))
    extra = stand_turn(words, first=False)
    g = local_text(primary, extra, HIP + CHEST)
    if case == 2:
        g = split(g, 1)
        g["early"]["inputs"]["positive"] = ["positive", 0]
    return g


def crosscheck(other=False, *, seed=707, regions=True):
    """Keep the U3 layout and clothing. Use a new adult for a transfer check."""
    g = focus("both", 0) if regions else stand_turn(balance(2), first=False)
    if seed not in (707, 708):
        raise ValueError("Check repeat seed")
    g["sampler"]["inputs"]["seed"] = seed
    if other:
        for key in ("positive", "inset") if regions else ("positive",):
            ph = g[key]["inputs"]
            text = ph["text"].replace("twenty-two", "thirty-six")
            front, _, back = text.partition("She has a soft round face")
            if not back or "Her expression is calm" not in back:
                raise ValueError("Check character block")
            text = (
                front
                + "She has an oval face, high cheekbones, a broad nose, deep brown eyes and "
                "a wide mouth. Short tightly curled black hair cropped above her ears. "
                "Warm dark brown skin, bare-faced with no makeup. Her expression is calm"
                + back.split("Her expression is calm", 1)[1]
            )
            text = text.replace(
                "Pale Irish skin that never tans, with a dense dusting of freckles across "
                "her shoulders, upper arms and upper chest.",
                "Deep brown skin with a few dark moles on her upper arms.",
            ).replace("Her face stays soft and round with full cheeks. ", "")
            if any(w in text for w in ("Irish", "copper", "freckles", "twenty-two")):
                raise ValueError("Check identity")
            ph["text"] = text
    return g


def independent(kind):
    """Split U3's joint instruction into two distinct descriptions with the same masks."""
    g = focus("both", 0)
    if kind == "control":
        words = stand_turn(build_first("teal", 0), first=False)["positive"]
    elif kind == "direct":
        from copy import deepcopy

        words = deepcopy(g["inset"])
        insertion = "hourglass figure standing on"
        phrase = words["inputs"]["text"]
        if phrase.count(insertion) != 1:
            raise ValueError("Check feature insertion")
        words["inputs"]["text"] = phrase.replace(
            insertion, "hourglass figure and a big round butt standing on"
        )
    elif kind in ("hips", "chest", "athlete"):
        level = 2 if kind == "athlete" else 1
        words = stand_turn(build_first("teal", level), first=False)["positive"]
    else:
        raise ValueError("Check independent text")
    # Zones 0..3 still feed the hip mask. Restart at the blank canvas for 4..6.
    g["zone4"]["inputs"]["destination"] = ["canvas", 0]
    g["lower"], g["inset"] = (
        (g["inset"], words) if kind == "chest" else (words, g["inset"])
    )
    g["pelvis"] = node(
        "ConditioningSetMask",
        conditioning=["lower", 0],
        mask=["zone3", 0],
        strength=5.0,
        set_cond_area="default",
    )
    g["paired"] = node(
        "ConditioningCombine", conditioning_1=["whole", 0], conditioning_2=["pelvis", 0]
    )
    g["sampler"]["inputs"]["positive"] = ["paired", 0]
    return g


def single(a1_words):
    """Translate U3's two regions to the 45 degree Ciara single at seed 707."""
    from krea_fit import a1

    main = balance(2)
    extra = build_first("teal", 0)
    g = local_text(main, extra, ((162, 584, 238, 264, 60), (300, 348, 240, 194, 44)))
    if a1_words:
        # Use the approved portrait's own features while keeping the bun and garment.
        original = a1()["change"]["inputs"]["text"]
        start = original.index("She has a soft round face")
        stop = original.index("Vivid copper-red hair", start)
        expression = original[
            original.index("An exaggerated pink rosebud pout") : original.index(
                "Her face is naturally asymmetric"
            )
        ]
        for key in ("positive", "inset"):
            p = g[key]["inputs"]
            s = p["text"]
            p["text"] = (
                s[: s.index("She has a soft round face")]
                + original[start:stop]
                + s[s.index("Vivid copper-red hair") : s.index("A prominent dusting")]
                + expression
                + s[s.index("She wears a soft muted teal") :]
            )
    return g
