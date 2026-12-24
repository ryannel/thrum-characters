"""Shorter plain-language full-length camera trials with physical scale cues."""

from original import plan, krea, VIEWS, FACE, HAIR

FIGURES = (
    "a voluptuous, very busty woman with an hourglass figure",
    "a naturally curvy plus size woman with a very large bust and a small waist",
    "a statuesque woman with a pronounced hourglass figure, a heavy bust and wide hips",
    "a full-busted curvy woman with a strong swimmer's body and broad rounded hips",
)
SHAPES = (
    "A remarkably full heavy bust with natural weight and projection, a well-defined waist, wide hips, a very round full bottom and strong thighs.",
    "She has a naturally very large bust, a soft lower belly, wide hips, a large round seat and sturdy thighs.",
    "Her naturally very large bust sits low, with a pronounced forward curve. Tapered waist, generous hips, prominent round buttocks and shapely legs.",
    "Her bust is exceptionally full. She has a small waist, wide pelvis, a large round bottom and soft powerful thighs.",
)


def describe(idx, view, side="right", face=0):
    direction = VIEWS[view].replace("right", side)
    frame = (
        "Full-length photograph of "
        + FIGURES[idx]
        + ", aged thirty-six, standing on pale wood floorboards against a plain warm grey wall. The camera is well back at hip height, level."
    )
    setting = "Her bare feet stand a little apart, soles flat, toes visible. The photograph includes her whole body, floorboards in front of her toes and a strip of wall above her head. Arms relaxed by her sides."
    outfit = "She wears a simple cobalt blue two-piece swimsuit, an opaque unpadded swim top with full coverage and matching full-coverage bikini briefs."
    faceblock = FACE[face] if not view.startswith("back") else ""
    return " ".join(
        x
        for x in (
            frame,
            direction,
            setting,
            outfit,
            SHAPES[idx],
            faceblock,
            HAIR,
            "Warm light olive skin, freckles, natural skin texture and tiny imperfections.",
            "Soft window light. 35mm lens, Kodak Portra 400 colours, unretouched photograph.",
        )
        if x
    )


def frame(
    name, idx=0, view="front", side="right", face=0, seed=707, full=False, desc=None
):
    size = (1536, 2688) if full else (1024, 1792)
    t = desc or describe(idx, view, side, face)
    return plan(name, "krea", krea(t, size, seed, 12 if full else 8), t, size)


if __name__ == "__main__":
    print(" ".join(frame("walk" + str(i), idx=i) for i in range(len(FIGURES))))
