"""Text-only comparisons. Ordinary positive and negative prompts, no pose model."""

from original import plan, node, krea
from figure import CAMERA, prompt

NEG = "slender straight silhouette, narrow hips, flat seat, small bust, compression bra, bulky clothing, exposed chest, exposed pelvis, transparent swimsuit, sheer fabric, cropped feet, cropped head, beauty retouching, pinched cheeks, airbrushed skin, 3D render"
LEAD = "A full-length unretouched photograph of a beautiful thirty-six-year-old brunette woman wearing an opaque cobalt-blue two-piece swimsuit, unpadded full-cup top and matching full-coverage briefs."
POSE = "Her feet are planted apart and flat on a wood floor. Her whole body from the top of her hair to her bare feet is in frame, with wall above her head and floor in front of her toes."
FORM = "A striking hourglass figure. Her bust is exceptionally large, full and heavy for her narrow ribcage, projecting a long way forward. Small defined waist, broad hips, pronounced round full buttocks and powerful thighs. A little softness across her lower stomach."
END = "Dark brown hair in a bun, light olive skin and freckles. Soft window light against a plain grey wall. Natural skin texture and slight asymmetry. Level camera at hip height."


def body(view, side="right"):
    cue = CAMERA[view].replace("right", side)
    face = (
        "She has high cheekbones, wide-set hazel-green eyes and full lips at rest."
        if not view.startswith("back")
        else ""
    )
    return " ".join(x for x in (LEAD, cue, POSE, FORM, face, END) if x)


def direct(
    key,
    view="front",
    side="right",
    seed=707,
    cfg=1.5,
    mode="shape",
    size=(1024, 1792),
    steps=8,
    neg=NEG,
):
    text = body(view, side) if mode == "shape" else prompt(int(mode), view, side)
    g = krea(text, size, seed, steps)
    if cfg != 1.0:
        g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=neg)
        g["sampler"]["inputs"]["cfg"] = cfg
    return plan(key, "krea", g, text, size)


if __name__ == "__main__":
    print(
        direct("contrast", "side", mode="0"),
        direct("style"),
        direct("styleturn", "turn"),
    )
