"""Direct angle-first alternatives. No guide or control image."""

from longshot import frame

SHAPE = (
    "a beautiful woman with a dramatic hourglass figure, a naturally very large bust, small waist and broad hips. Her bottom is very full and round and her thighs are strong",
    "a beautiful curvy woman with a heavy G-cup bust, narrow ribcage, defined waist and a large rounded bottom",
    "a beautiful plus-size model with a pronounced hourglass shape. Her bust is very large, her waist narrow and her hips broad with a prominent full rounded seat",
    "a beautiful athletic woman with an exceptionally full natural bust, sculpted slim waist, big round glutes, wide hips and strong thighs",
)
CAMERA = dict(
    side="Strict full-length side profile photograph from head to toe, facing right, only one eye visible. She looks at something far to the right.",
    turn="Full-length photograph in three-quarter view facing right. Both feet, hips, shoulders and nose face diagonally right, gazing at a distant point to the right.",
    back="Full-length photograph from the back, facing directly away from the camera, face hidden.",
    backturn="Full-length rear three-quarter photograph from the back, facing diagonally away to the right, face hidden.",
    front="Full-length photograph, standing square to the camera in front view, eyes to the lens.",
)


def prompt(i, view, side="right"):
    cue = CAMERA[view].replace("right", side)
    main = (
        "She is "
        + SHAPE[i]
        + ". She is thirty-six. Her opaque cobalt blue two-piece swimsuit has an unpadded full-cup top and plain full-coverage bikini bottoms."
    )
    face = (
        "She has high cheekbones, hazel-green eyes and full lips."
        if not view.startswith("back")
        else ""
    )
    return " ".join(
        x
        for x in (
            cue,
            main,
            "She stands relaxed against a plain grey wall with her bare feet apart on wood floorboards. Her whole body fits in the frame with floor visible in front of her toes.",
            face,
            "Dark chestnut hair tied back in a bun. Warm light olive skin, natural pores and freckles. Soft window light, unretouched, level camera at hip height.",
        )
        if x
    )


def direct(
    key, i, view, side="right", seed=707, full=False, size=None, steps=12, override=None
):
    text = override or prompt(i, view, side)
    if size:
        from original import plan, krea

        return plan(key, "krea", krea(text, size, seed, steps), text, size)
    return frame(key, desc=text, seed=seed, full=full)


if __name__ == "__main__":
    print(" ".join(direct("outline" + str(i), i, "side") for i in range(len(SHAPE))))
