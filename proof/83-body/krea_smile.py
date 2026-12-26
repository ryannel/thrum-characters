"""First-step wording check for 5B, with the selected copper and emerald finish."""

from copy import deepcopy
import sys
from krea_tint import ROOT as TINT, HERE, stage, read, digest
from krea_tint_run import cost, execute, account as earlier

ROOT = TINT.parent / "smile"
GROUPS = ("opening", "second", "third", "bold", "volume")
LIMIT = 49 + 20 + 12
PREVIOUS = "416352494e0aa15b7ad5c06bd78444ab8fbe59cb20f5b24e3bad942b4163a7c4"
SHAPE = "full pink lips with a pronounced Cupid's bow"
SMILE = "Her lips meet in a warm, slightly uneven smile with one cheek dimpling."
SOFT = "Her lips meet in a soft, slightly uneven smile."


def account(closed=False):
    return cost(ROOT, TINT, earlier(closed=True)["estimatedUSD"], 4.58, closed)


def source():
    pin = HERE / "krea-tint.json"
    previous = TINT / "receipts.json"
    p = TINT / "tulip0.json"
    if (
        digest(pin) != PREVIOUS
        or digest(previous) != read(pin)["receipts"]
        or digest(p) != read(previous)["tulip0"]["graph"]
        or digest(p.with_suffix(".png")) != read(pin)["photographs"]["tulip0"]
    ):
        raise ValueError("Check the original copper and emerald records")
    g = read(p)
    last = g["positive"]["inputs"]["text"]
    if (
        last.count("emerald") != 1
        or "clear emerald-green irises" not in last
        or "natural light green eyes" not in last
        or "tousled vivid copper-red hair" not in last
    ):
        raise ValueError("Missing selected colour cues")
    return g


def lead(g, shape=SHAPE, smile=SMILE):
    result = deepcopy(g)
    body = result["initial"]["inputs"]
    t = body["text"]
    if t.count(SHAPE) != 1 or t.count(SMILE) != 1:
        raise ValueError("Check 5B text")
    body["text"] = t.replace(SHAPE, shape).replace(SMILE, smile)
    return result


def opening():
    g = source()
    choices = {"control": g}
    # These first eight each modify only one phrase in the first step.
    for name in (
        "plump",
        "thick",
        "pouty",
        "lush",
        "pillowy",
        "voluptuous",
        "very full",
        "fuller",
    ):
        choices[name.replace(" ", "")] = lead(g, SHAPE.replace("full", name, 1))
    for name, smile in [
        ("soft", SOFT),
        (
            "quiet",
            "Her lips meet in a soft, slightly uneven smile with one cheek dimpling.",
        ),
        (
            "faint",
            "Her lips meet in a faint, slightly uneven smile with one cheek dimpling.",
        ),
        (
            "rest",
            "Her full lips are relaxed, gently touching at rest, one corner very slightly lifted.",
        ),
        (
            "corners",
            "Only the corners of her mouth turn up a little, her full lips touching softly.",
        ),
        ("cherub", "Her plump lips meet in a tiny smile with one cheek dimpling."),
        ("bow", "Her lips are pressed together in a faint, lopsided pout."),
        ("warm", "Her lips meet in a warm, slightly uneven smile."),
    ]:
        choices[name] = lead(g, smile=smile)
    for name, shape in [
        (
            "heart",
            "full heart-shaped pink lips, her upper lip as plump as her lower lip",
        ),
        ("velvet", "voluptuous soft lips with a pronounced Cupid's bow"),
        ("double", "very full upper and lower lips with a high Cupid's bow"),
        ("pink", "plump pink lips with a pronounced Cupid's bow"),
        ("rose", "very full pink lips with a pronounced Cupid's bow"),
        ("round", "a small mouth with naturally thick rounded rose-pink lips"),
        ("petite", "very full pink lips, a prominent Cupid's bow and a short philtrum"),
        ("curve", "a small, full rosebud mouth with a pillowy upper lip"),
    ]:
        choices[name] = lead(g, shape, SOFT)
    if (
        len(choices) != 25
        or len(set(v["initial"]["inputs"]["text"] for v in choices.values())) != 25
    ):
        raise ValueError("Check opening batch")
    return choices


MID_LIPS = "very full soft pink lips, a thick upper lip with a defined Cupid's bow and a rounded lower lip"
WIDE = "very thin pale pink lips, a thin upper lip with a flat Cupid's bow and a thin lower lip"


def counter(g, *, early=1.0, middle=1.0, final=0.0, expression=False):
    """Use a near-identical negative describing thin lips to target guidance."""
    for node, source_name, cfg in (
        ("early", "initial", early),
        ("continued", "change", middle),
        ("sampler", "positive", final),
    ):
        if cfg <= 1:
            continue
        negative = "narrow" + source_name
        g[negative] = deepcopy(g[source_name])
        info = g[negative]["inputs"]
        before = info["text"]
        if node == "early":
            before_lips = SHAPE
            after_lips = "very thin pink lips with a flat Cupid's bow"
        else:
            before_lips = MID_LIPS
            after_lips = WIDE
        if before.count(before_lips) != 1:
            raise ValueError(before_lips)
        text = before.replace(before_lips, after_lips)
        if expression:
            text = (
                text.replace(SMILE, "Her lips are stretched into a wide, tight smile.")
                .replace(
                    "smiling warmly with her lips closed",
                    "smiling broadly with her lips drawn tight",
                )
                .replace("a gentle closed smile", "a very wide and tight smile")
            )
        info["text"] = text
        g[node]["inputs"].update(negative=[negative, 0], cfg=cfg)
    return g


def second():
    # Same 5B-derived positive texts throughout. Change only the text the
    # sampler is guided away from and the strength of the difference.
    out = {}
    for i, weight in enumerate((1.8, 2.8, 4.0, 5.5), 1):
        out["middle" + str(i)] = counter(source(), middle=weight)
    for i, weight in enumerate((1.6, 2.4, 3.2, 4.3), 1):
        out["start" + str(i)] = counter(
            source(), early=weight, middle=weight, expression=True
        )
    for i, weight in enumerate((1.6, 2.4, 3.4, 4.5), 1):
        out["late" + str(i)] = counter(source(), final=weight, expression=True)
    for i, weight in enumerate((1.6, 2.4, 3.4, 4.5), 1):
        out["all" + str(i)] = counter(
            source(), early=1.6, middle=2.4, final=weight, expression=True
        )
    return out


def third():
    """Keep the selected finish. Test the complete softer descriptions."""
    from krea_casting import LOOKS

    start = source()["initial"]["inputs"]["text"]
    a8 = source()["change"]["inputs"]["text"]
    t, h = LOOKS["t"], LOOKS["h"]
    direct = "Direct eye contact at eye level. Her head tilts just a few degrees."
    tlevel = t.replace(
        "She tilts her head just a few degrees and looks straight at the camera.",
        direct,
    )
    if t == tlevel:
        raise ValueError("Check original T")
    fuller = tlevel.replace(
        SHAPE,
        "a small mouth with plump heart-shaped rosy lips and a clearly defined Cupid's bow",
    )
    close = tlevel.replace(
        "a 22-year-old", "a beautiful freckle-faced 22-year-old"
    ).replace("dark arched eyebrows", "naturally dark brows with a strong arch")
    out = {}
    for k, first, mid in (
        ("heather", start, h),
        ("teal", start, t),
        ("primrose", start, fuller),
        ("dimple", start, close),
        ("honey", h, h),
        ("tea", t, t),
        ("willow", tlevel, tlevel),
        ("petal", fuller, a8),
    ):
        g = source()
        g["initial"]["inputs"]["text"] = first
        g["change"]["inputs"]["text"] = mid
        out[k] = g
    return out


PROMINENT = (
    "She has a strikingly full, generous mouth. The prominent upper lip has two high rounded peaks and a deep Cupid's bow. Her thick lower lip has a plump, rounded centre.",
    "Very large pouty lips, very plump upper lip, soft full lower lip. Her thick rose-pink lips are slightly pursed, like a kiss.",
    "Her lips are visibly enlarged with lip filler. The wide pink upper lip is as thick as the very full lower lip. Her mouth is small, with a pronounced pout.",
    "Her most striking feature is her exceptionally thick, pillow-soft lips. Deep rose colour, a short philtrum, tall curved upper lip and a protruding lower lip.",
    "An exaggerated pink rosebud pout. Extremely full, voluptuous lips with two pronounced lobes in the upper lip and an equally full rounded lower lip.",
)


def bold():
    cases = {}
    for mode in ("last", "both", "first", "soft"):
        for i, words in enumerate(PROMINENT, 1):
            g = source()
            # Keep the location of both eye and hair cues consistent while
            # moving mouth shape ahead of every other detail in the final text.
            end = g["positive"]["inputs"]
            end["text"] = (
                words
                + " "
                + end["text"]
                .replace(
                    "a gentle closed smile. Her left cheek dimples.",
                    "a hint of a smile at the corners of her closed mouth. Her left cheek dimples.",
                )
                .replace(MID_LIPS, "very large full pink lips")
            )
            if mode != "soft":
                g["negative"]["inputs"]["text"] += (
                    " Thin lips stretched tight, wide grin, narrow upper lip, thin flat mouth."
                )
            if mode in ("both", "first"):
                mid = g["change"]["inputs"]
                mid["text"] = (
                    mid["text"]
                    .replace(
                        "She is smiling warmly with her lips closed, her eyes soft and kind.",
                        words
                        + " Her lips rest gently together. A tiny smile at one corner, her eyes soft and kind.",
                    )
                    .replace(
                        "the smile pulls slightly more to one side",
                        "the corners of her lips are slightly uneven",
                    )
                )
            if mode in ("first", "soft"):
                g = lead(
                    g,
                    "exceptionally full pink lips with a deep Cupid's bow",
                    words + " Her lips meet gently with a hint of a smile.",
                )
            if mode == "soft":
                g["sampler"]["inputs"]["cfg"] = 1.2
            elif mode == "last":
                g["sampler"]["inputs"]["cfg"] = 1.82
            cases[mode + "bold" + str(i)] = g
    return cases


def relaxed():
    cases = {}
    lips = (
        "Big glossy lips puckered towards the camera in a pronounced pout, her mouth pushed forward for a kiss.",
        "A model with dramatically overfilled lips, enormous inflated pink lips, a prominent heart-shaped upper lip. A very obvious lip filler result.",
        "A very full round rosebud mouth with thick protruding lips. A very tall upper lip, a very plump lower lip. Lips gently parted.",
        "Exceptionally large, prominent natural lips with a deep Cupid's bow. Her thick upper lip has a sharply defined raised contour and rests on her equally thick bottom lip.",
    )
    for mode in ("fixed", "lead", "entire"):
        for i, desc in enumerate(lips, 1):
            g = source()
            body = desc + " She has a relaxed neutral expression. "
            first = g["initial"]["inputs"]
            mid = g["change"]["inputs"]
            final = g["positive"]["inputs"]
            if mode != "fixed":
                first["text"] = body + first["text"].replace(SMILE, "")
            mid["text"] = body + mid["text"].replace(
                "She is smiling warmly with her lips closed, her eyes soft and kind.",
                "Her eyes are soft and kind.",
            ).replace(
                "and the smile pulls slightly more to one side", "and one cheek dimples"
            )
            final["text"] = body + final["text"].replace(
                "and a gentle closed smile. Her left cheek dimples.", "."
            ).replace("eyes .", "eyes.")
            if mode == "entire":
                mid["text"] = final["text"]
                first["text"] = final["text"]
            g["sampler"]["inputs"]["cfg"] = 1.55 if mode != "entire" else 1.28
            cases[mode + "lip" + str(i)] = g
    return cases


def cases(tag):
    if tag == "opening":
        return opening()
    if tag == "second":
        return second()
    if tag == "third":
        return third()
    if tag == "bold":
        return bold()
    if tag == "volume":
        return relaxed()
    raise ValueError(tag)


def planned(write=None):
    rows = {}
    original = source()
    if write and write not in GROUPS:
        raise ValueError(write)
    for tag in GROUPS:
        if tag != "opening" and tag != write and not (ROOT / (tag + ".json")).is_file():
            continue
        tests = cases(tag)
        if set(rows) & set(tests) or len(tests) + len(rows) > LIMIT:
            raise ValueError("Check batch")
        for name, g in tests.items():
            if tag == write and (ROOT / (name + ".sent")).exists():
                raise ValueError("Never requeue a sample")
            if tag not in ("bold", "volume") and g["positive"] != original["positive"]:
                raise ValueError("The chosen final text changed")
            final = g["positive"]["inputs"]["text"]
            if final.count("emerald") != 1 or any(
                term not in final
                for term in (
                    "clear emerald-green irises",
                    "natural light green eyes",
                    "tousled vivid copper-red hair",
                )
            ):
                raise ValueError("Check colours")
            if any(
                n["class_type"]
                in ("LatentUpscale", "LatentCut", "LatentCompositeMasked")
                for n in g.values()
            ):
                raise ValueError("No resizing or regional transfers")
        rows.update(stage(tag, tests, write == tag, root=ROOT))
    return rows


if __name__ == "__main__":
    action, *names = sys.argv[1:]
    if action == "plan":
        (tag,) = names
        data = planned(tag)
        print(" ".join(n for n, item in data.items() if item["group"] == tag))
    else:
        execute(
            action,
            tuple(names),
            root=ROOT,
            limit=LIMIT,
            groups=GROUPS,
            budget=account,
            check=planned,
            entry=__file__,
        )
