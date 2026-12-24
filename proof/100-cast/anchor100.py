"""Short alternative. A front-oblique can reveal incorrect depth early."""

from original import krea, plan

ANGLE = {
    "turn": "Three-quarter view facing right, gazing at something far away to her right.",
    "side": "Strict side profile facing right, one visible eye, looking far into the distance to the right.",
    "front": "Front view, facing the camera directly.",
    "backturn": "Rear three-quarter view facing right, back to camera and face turned away.",
    "back": "Back view facing directly away from the camera, face hidden.",
}


def text(view, side="right"):
    cue = ANGLE[view].replace("right", side)
    frame = "Full-length photograph of a voluptuous brunette woman, aged 36, standing on a wooden floor in an opaque cobalt-blue two-piece swimsuit. Full coverage swim top and briefs."
    detail = "A naturally exaggerated hourglass figure with very large heavy breasts, a small waist, wide hips, a very full round bottom and thick thighs."
    pose = "Her whole body and bare feet are in frame. Dark brown hair in a bun. Warm light olive skin, natural freckles. Unretouched photograph in soft daylight against a plain wall."
    return " ".join((frame, cue, detail, pose))


def frame(key, seed=707, view="turn", side="right", size=(1024, 1792), steps=8):
    t = text(view, side)
    return plan(key, "krea", krea(t, size, seed, steps), t, size)


if __name__ == "__main__":
    print(" ".join(frame("seed" + str(n), seed=n) for n in (707, 1328, 491, 8917)))
