"""Direct Krea portrait with one fixed physical description across bearings."""

from original import plan, krea, VIEWS

DIRECTION = dict(
    VIEWS,
    front="A perfectly straight-on portrait, looking into the camera. Her head is upright and square to the camera, both ears equally visible.",
    side="Her head is turned completely to the right in strict side profile. Only her right eye is visible. She looks at a distant point to the right at eye level.",
)
CHARACTER = "Her broad oval face has high sculpted cheekbones, wide-set hazel-green eyes under arched dark brows, a straight nose with a rounded tip, and a full rose coloured mouth resting gently closed. A quiet, warm expression. She has light olive skin, chestnut brown hair swept back into a low bun and bare ears."
SKIN = "No makeup. Real, slightly uneven skin, visible pores of different sizes across her cheeks and nose, a few scattered golden-brown freckles, fine fan-shaped lines beside the eyes, tiny folds under the lower lids and two faint forehead lines. Slight asymmetry in the corners of her mouth."


def text(view, side="right"):
    return " ".join(
        (
            "A close portrait photograph of a strikingly beautiful woman aged thirty-six.",
            DIRECTION[view].replace("right", side),
            "The frame extends from the top of her hair to her shoulders with the straps of a cobalt blue swimsuit visible. Level 85 mm portrait lens.",
            CHARACTER,
            SKIN,
            "Soft light from a broad north-facing window in front of her, plain warm grey wall. Unretouched photograph, sharp focus on eyes and skin, natural colour.",
        )
    )


def frame(k, view="front", side="right", seed=707, full=True):
    size = (2048, 2560) if full else (1024, 1280)
    prompt = text(view, side)
    return plan(k, "krea", krea(prompt, size, seed, 12 if full else 8), prompt, size)


if __name__ == "__main__":
    print(frame("hero"))
