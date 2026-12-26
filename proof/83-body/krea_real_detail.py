"""High-resolution clothed full-length trials on vanilla Turbo, with optional detail passes."""

from krea_fit import read, digest
from krea_real_pod import ROOT
from krea_real_frame import photo
from krea_real_body import A1, WARDROBE

FULL = (
    "A full-length unretouched photograph of a beautiful, fit, curvy Northern Irish woman of twenty-two standing barefoot in a studio. "
    "She has a very full natural bust on a narrow ribcage, a small waist, round hips and strong long legs. "
)
BACKDROP = (
    "Standing naturally, relaxed shoulders, arms down with space beside each hip, feet flat on the floor. "
    "All of her head and both feet are in the frame. The camera is perfectly level at her hip height. "
    "Plain warm grey wall merging into a soft grey floor. Bright diffuse light from all directions. "
    "70mm lens, natural colour, real skin texture, sharp focus on eyes, hair and fabric."
)
WAYS = {
    "rightquarter": "Front three-quarter view. She faces diagonally right. Her nose points right and her gaze rests on the wall outside the right edge of frame at eye height. Her navel and the front of her top are visible. ",
    "right": "Exact right-facing side profile, one ear and one eye visible. ",
    "front": "Seen directly from the front. Her eyes meet the camera. ",
}
FACE = (
    "A candid photograph of a beautiful freckled twenty-two year old Northern Irish woman. Copper-red hair, wavy and a bit messy, pulled up into a bun with a few flyaway strands. "
    "She has a soft round face with full rosy cheeks, a soft chin, a small straight nose, large clear emerald-green eyes with fine natural lashes, dark brows with a strong arch and very full soft pink lips with a sharp Cupid's bow. "
    "A dusting of tiny light brown freckles across her nose and cheeks. Pale Irish complexion with visible pores and soft natural skin. A gentle closed smile. Small pearl stud earrings. Unretouched photograph, soft diffuse daylight."
)


def source(n):
    p = ROOT / (n + ".json")
    if digest(p) != read(p.with_suffix(".receipt"))["graph"]:
        raise ValueError("Check body recipe " + n)
    g = read(p)
    if g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors":
        raise ValueError("Use the vanilla checkpoint")
    return g


def words(view):
    return " ".join((FULL, WAYS[view], WARDROBE, A1, BACKDROP))


def clothed(write, view="rightquarter", width=1344, stop=8, who="m", original=False):
    g = photo(who, view, write, width=width, stop=stop)
    if not original:
        g["positive"]["inputs"]["text"] = words(view)
    return g


def soft(who, view, write, width=768, stop=8, head=0, mode="fit", seed=707):
    g = photo(who, view, write, width=width, stop=stop, head=head, seed=seed, words=2)
    wear = (
        "She is fully dressed. She wears a fitted dark teal short-sleeve crewneck cotton t-shirt covering her entire torso down to the waist, and matching fitted bike shorts to mid-thigh. "
        "The shirt is a single layer of soft opaque matte jersey, made for a full bust, unpadded and gently fitted, with a few fine wrinkles at the waist. Barefoot."
    )
    if mode == "fit":
        p = g["positive"]["inputs"]["text"]
        p = p[: p.index("She wears")] + wear + " " + p[p.index("Feet apart") :]
        p = p.replace("floating in empty space.", "both feet on a soft grey floor.")
    else:
        p = " ".join([FULL, WAYS[view], wear, A1, BACKDROP])
        if mode == "warm":
            p = p.replace(
                "Bright diffuse light from all directions.",
                "Beautiful natural window light bathing her face, from a large diffuse source in front of her.",
            )
    g["positive"]["inputs"]["text"] = p
    return g


def trials(tag, write):
    if tag == "jersey":
        return {
            "ja": soft("d", "rightquarter", write),
            "jb": soft("d", "rightquarter", write, stop=5, mode="warm"),
            "jc": soft("d", "rightquarter", write, mode="natural"),
            "jd": soft("d", "rightquarter", write, head=11),
            "je": soft("d", "quarter", write),
            "jf": soft("d", "right", write, mode="natural"),
        }
    if tag == "natives":
        return {
            "nh": clothed(write, "front", who="d"),
            "ni": soft("d", "rightquarter", write, width=1344, mode="warm", stop=6),
            "nj": soft("d", "front", write, width=1344, mode="warm"),
        }
    if tag == "bodyhigh":
        return {
            "na": clothed(write, original=True),
            "nb": clothed(write, "front"),
            "nc": clothed(write, stop=5),
        }
    if tag == "bodysmall":
        return {
            "wd": clothed(write, width=768, stop=5),
            "we": clothed(write, width=768),
            "wf": clothed(write, "front", width=768),
        }
    raise ValueError(tag)
