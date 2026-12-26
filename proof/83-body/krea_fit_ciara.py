"""Use the actual archived Ciara clothed recipes. Only read fixed, verified JSON."""

import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / ".cache/krea83/history/dataset-check"
# ryannel/media-lab at e7d006f8693d1c4ff3f399f59c155e5f07781137
# characters/ciara/recipes/clothed-02.p10.json and clothed-02.p13.json
RECIPES = {
    "C11_onepiece": (
        "878ee3e579277b2105b8e5df4e619755894e984d",
        "f3996c1d8ff7a46c97dafd37910ad62fe5f3a1856689a6feaf319f46f36cc405",
    ),
    "C16_gym": (
        "4dafd8a7168f151599d9565bba08fffcf7747a23",
        "82ddcb0615a060814e063b759280329f043392e7271b9b29ebe3af923ba7dfed",
    ),
}
SHORTS = (
    "She wears a soft muted teal cropped tank with a scoop neck and matching fitted "
    "mid-thigh bike shorts. Opaque matte cotton jersey with soft edges, barefoot."
)


def original(key):
    oid, sha = RECIPES[key]
    raw = (SOURCE / oid).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Check Ciara recipe")
    d = json.loads(raw)
    (f,) = [f for f in d["framings"] if f["id"] == key]
    (v,) = [v for v in d["variants"] if v["id"] == "c"]
    if (v["strength"], f["seed"], v["cfg"], f["w"], f["h"]) != (
        0,
        707,
        1.5,
        1024,
        1792,
    ):
        raise ValueError("Check Ciara settings")
    return f, v


def original_text(key):
    f, v = original(key)
    return (
        f"Archived Ciara text · {key} · {RECIPES[key][0]}\n"
        f"{f['w']} × {f['h']} · seed {f['seed']} · CFG {v['cfg']} · character LoRA {v['strength']}\n"
        "Lead, variant text and tail joined with one space. This is the lab text before any changes for A1.\n\n"
        + " ".join((f["lead"], v["text"], f["tail"]))
        + "\n\nNegative\n\n"
        + v["negative"]
        + "\n"
    ).encode()


def source_trial(style, *, width=768):
    from krea_fit import make, node

    f, v = original("C11_onepiece")
    sport, head = original("C16_gym")
    if style not in ("navy", "gym", "teal", "soft"):
        raise ValueError("Check clothing")
    lead = f["lead"].replace(
        "a bright beach with pale sand and sea", "a plain off-white wall"
    )
    face = (
        head["text"]
        .replace("Dark brown hair", "Vivid copper-red hair")
        .replace("large green eyes", "large clear emerald-green eyes")
        .replace("full lips", "very full soft pink lips")
    )
    tail = sport["tail"]
    if style == "navy":
        tail = (
            f["tail"].split("Flat overcast daylight")[0]
            + "Soft even studio light from a large softbox in front of her, almost shadowless. With a plain off-white wall behind her."
        )
    if style in ("teal", "soft"):
        tail = SHORTS + " Pale Irish skin" + tail.split(" Pale Irish skin", 1)[1]
    if style == "soft":
        # Clothed adaptation of BODY from v4_cells.py. Leave out covered anatomy.
        tail = (
            tail.split("Tall and long-legged")[0]
            + (
                "An athletic build that is still curvy, she lifts weights. Toned shoulders and "
                "arms with light definition, not cut, and a small nipped-in waist. She is fit "
                "and athletic, not ripped, with a thin layer of softness over the muscle. "
                "Large, full, heavy natural breasts, a generous size for her frame. "
                "Tall, with long lean legs, full wide strong hips and a full round bottom. "
                "She wears tiny silver stud earrings. Her face is naturally asymmetric"
            )
            + tail.split("Her face is naturally asymmetric", 1)[1]
        )
    if style == "gym":
        lead = lead.replace("Her bare feet", "Her feet").replace(
            "toes visible", "shoes visible"
        )
    g = make(weight=0, width=width, seed=f["seed"], prompt=" ".join((lead, face, tail)))
    g["latent"]["inputs"]["height"] = width * 7 // 4
    g["sampler"]["inputs"]["cfg"] = v["cfg"]
    g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=v["negative"])
    return g


def build_first(style, level, seed=707):
    """Keep Ciara's lens, pose, face and clothing. Change the build in words only."""
    g = source_trial(style)
    ph = g["positive"]["inputs"]
    lead = [
        "a fit and curvy woman of twenty-two with a naturally full hourglass figure",
        "a voluptuous, full-busted curvy woman of twenty-two with an hourglass figure",
        "a curvy, full-figured woman of twenty-two who lifts weights, with a large bust and wide hips",
        "a beautiful, curvy size 14 woman of twenty-two with a large bust and a small waist",
    ][level]
    words = ph["text"].replace("a tall, long-legged woman of twenty-two", lead)
    before, _, build = words.partition("Tall and long-legged,")
    if not build:
        raise ValueError("Check body description")
    tail = build.split("Her face is naturally asymmetric", 1)[1]
    ph["text"] = (
        before
        + "A small nipped-in waist, broad rounded hips, strong athletic thighs and calves, "
        "a very full round bottom. Long, strong legs. Her abdomen is relaxed and rounds gently "
        "below her navel. Her bust is large and naturally full. Toned shoulders and arms, "
        "a thin layer of softness over the muscle. Her face stays soft and round with full cheeks. "
        "Her face is naturally asymmetric" + tail
    )
    g["sampler"]["inputs"]["seed"] = seed
    return g


def balance(index):
    """Keep the M1 paragraph fixed and test the effect of only the opening words."""
    g = build_first("teal", 0)
    ph = g["positive"]["inputs"]
    lead = [
        "a tall, long-legged woman of twenty-two",
        "a tall, long-legged woman of twenty-two with a naturally full hourglass figure",
        "a tall, fit and curvy woman of twenty-two with a small waist and a full bust",
        "a slim-waisted athletic woman of twenty-two with a full bust, wide hips and long legs",
    ][index]
    original = (
        "a fit and curvy woman of twenty-two with a naturally full hourglass figure"
    )
    if ph["text"].count(original) != 1:
        raise ValueError("Check opening phrase")
    ph["text"] = ph["text"].replace(original, lead)
    return g


PARTS = {
    "seat": "a big round butt",
    "bust": "a large full natural bust",
    "thighs": "strong, thick muscular thighs",
    "waist": "a small, sharply defined waist",
}


def part_trial(*keys):
    """One insertion before the camera description. Nothing else is reworded."""
    g = balance(0)
    ph = g["positive"]["inputs"]
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= PARTS.keys():
        raise ValueError("Check body cue")
    cue = ", ".join(PARTS[k] for k in keys)
    where = " standing on a wooden floor"
    if ph["text"].count(where) != 1:
        raise ValueError("Check placement")
    ph["text"] = ph["text"].replace(where, " with " + cue + where)
    return g


def feature_first(feature):
    """Keep the original photo direction and replace the tall subject label."""
    g = balance(0)
    ph = g["positive"]["inputs"]
    lead = {
        "control": "a woman of twenty-two",
        "seat": "a woman with a big round butt, aged twenty-two",
        "bust": "a busty woman of twenty-two with large full natural breasts",
        "paired": "a busty woman with a big round butt, aged twenty-two",
    }[feature]
    ph["text"] = ph["text"].replace("a tall, long-legged woman of twenty-two", lead)
    return g


def parts_only(seat=False, bust=False, *, sheet=False):
    """Neutral opening, no build paragraph. Add only the requested feature sentences."""
    g = feature_first("control")
    ph = g["positive"]["inputs"]
    before, _, after = ph["text"].partition("A small nipped-in waist")
    if "Her face is naturally asymmetric" not in after:
        raise ValueError("Check body paragraph")
    text = (
        before
        + "Her face is naturally asymmetric"
        + after.split("Her face is naturally asymmetric", 1)[1]
    )
    if sheet:
        ph["text"] = text
        g = stand_turn(g, first=False)
        ph = g["positive"]["inputs"]
        text = ph["text"]
    clauses = ""
    if seat:
        clauses += " She has a large, very round butt that projects well behind her."
    if bust:
        clauses += " She has very full natural breasts, large for her frame."
    stop = "twenty-two standing"
    if text.count(stop) != 1:
        raise ValueError("Check opening")
    ph["text"] = text.replace(stop, "twenty-two." + clauses + " She is standing")
    return g


def plain_turn(seat, bust):
    """Keep the original portrait negative words. Remove all body terms from them."""
    g = parts_only(seat, bust, sheet=True)
    ph = g["negative"]["inputs"]
    ph["text"] = "gaunt face, hollow cheeks, thin face, sharp jaw"
    return g


def taper(variant):
    """Keep the two E3 cues, camera and negative. Change one other region."""
    g = plain_turn(True, True)
    ph = g["positive"]["inputs"]
    clauses = (
        "She has a small sharply defined waist. ",
        "She has long strong legs with shapely thighs and calves. ",
        "Her shoulders and upper arms are slender and lightly toned. ",
    )
    addition = "".join(clauses) if variant == 3 else clauses[variant]
    ph["text"] = ph["text"].replace("She is standing", addition + "She is standing")
    return g


def stand_turn(g, *, first):
    """Keep the original single's body, garment, camera and negative text."""
    ph = g["positive"]["inputs"]
    lead, rest = ph["text"].split(" standing on a wooden floor", 1)
    if "Her whole body is rotated" not in rest:
        raise ValueError("Check Ciara lead")
    subject = lead.removeprefix("Full-length photograph of a ")
    shots = (
        "Four equally spaced, head to toe photographs of the same woman side by side "
        "in a single horizontal row. Left to right, three-quarter front facing right, "
        "right-facing profile, rear three-quarter and straight back. "
    )
    who = f"A {subject} standing on a wooden floor against a plain off-white wall. "
    opening = (who + shots) if first else (shots + who)
    ph["text"] = (
        opening
        + "Same scale and outfit throughout. Camera at hip height and perfectly level. "
        "Her arms hang at her sides and both feet rest flat on the floor. "
        "Space above her head and floorboards in front of her feet. "
        "Shot on a Canon EOS R5" + rest.split("Shot on a Canon EOS R5", 1)[1]
    )
    g["latent"]["inputs"].update(width=1344, height=768)
    return g


def text_switch(first, last, at):
    """Continue the whole sample using a second description without changing the layout."""
    from krea_fit_stage import split

    if (
        first["negative"] != last["negative"]
        or first["sampler"] != last["sampler"]
        or first["latent"] != last["latent"]
        or "guide" in first
        or "guide" in last
    ):
        raise ValueError("Check text-only transition")
    g = split(first, at)
    g["initial"] = g["positive"]
    g["positive"] = last["positive"]
    g["early"]["inputs"]["positive"] = ["initial", 0]
    return g


def small_layout(style, guide, seed=707):
    """Same prompt with and without the reference grid at its own resolution."""
    from krea_fit import relaxed, resting_guide

    raw = relaxed(True, True, seed)
    if style != "control":
        single = source_trial(style)
        positive = single["positive"]["inputs"]["text"]
        row = raw["positive"]["inputs"]["text"].split("A beautiful")[0]
        positive = (
            row + "A tall, long-legged woman of twenty-two standing at ease with both "
            "feet planted flat on a wooden floor, arms relaxed beside her thighs. "
            "Camera at hip level. All four figures from head to toe with clear floor "
            "below the feet. Shot on a Canon EOS R5"
            + positive.split("Shot on a Canon EOS R5", 1)[1]
        )
        raw["positive"]["inputs"]["text"] = positive
        raw["negative"] = single["negative"]
        raw["sampler"]["inputs"]["cfg"] = single["sampler"]["inputs"]["cfg"]
    if guide:
        g = resting_guide(True, True, seed)
        g["guide"]["inputs"]["image"] = "studyfitopenrestsmall1344.png"
        g["positive"]["inputs"]["prompt"] = raw["positive"]["inputs"]["text"]
        if style != "control":
            neg = raw["negative"]["inputs"]["text"]
            g["negative"] = dict(
                class_type=g["positive"]["class_type"],
                inputs=dict(g["positive"]["inputs"], prompt=neg),
            )
        g["sampler"]["inputs"]["cfg"] = raw["sampler"]["inputs"]["cfg"]
    else:
        g = raw
    g["latent"]["inputs"].update(width=1344, height=768)
    return g
