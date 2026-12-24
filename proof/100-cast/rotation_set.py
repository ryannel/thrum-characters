"""Plan multi-angle adult portrait edits. Never submits work or replaces a receipt."""

import argparse
from acting import PERFORMANCE
from edit import edit
from cache100 import verify, folder, read
from turn100 import say

HEIGHT = (2048, 2560)
REST = {k: "c" + k for k in ("left45", "right45", "left", "right", "high", "low")}
HELD = dict(smile="left45", sad="left45", aa="right", oo="right", blink="left45")
PRIOR = {"smile", "sad", "aa", "oo"}
EXTRA = {
    "press": "Her lips press firmly together, forming a closed horizontal line. The corners stay at rest at their usual width. The lips flatten under pressure. Eyes open in a calm neutral expression.",
    "bite": "For a dental record she pulls her lips back evenly so both rows of her own teeth are visible including the gum line. Her molars touch, her lower incisors just behind her upper ones. Her eyes and cheeks remain relaxed.",
    "ee": "As she sustains the vowel ee in green the lips spread and part slightly, upper incisors visible, the teeth very slightly separated, relaxed open eyes.",
    "fv": "She makes a clear F sound. The bottom edges of the upper incisors touch the moist inner surface of her tucked lower lip. Her upper lip is lifted a little. Neutral relaxed eyes.",
    "labial": "She holds her lower lip very lightly between her front teeth. Only the two upper front teeth and a little of the neighboring upper teeth show, pressing into the middle of her lower lip. The lower teeth and tongue are completely hidden. Lips and cheeks stay relaxed and symmetric, eyes calm.",
    "el": "She says the L in light, lips slightly apart, jaw lowered a little, the tip of her tongue visible just behind the upper incisors. Her eyes are open and her face relaxed.",
    "squint": "The sun is in her eyes. She squints firmly on both sides, lifting both cheeks, with a fan of fine lines from the outer corner of each eye. Eyes narrowly open. The mouth stays as in the original portrait.",
    "surprise": "She raises both brows in surprise, with a few natural horizontal folds across her forehead. Her eyes open wide, her lips just apart.",
}
STATES = {**{k: v for k, v in PERFORMANCE.items() if k != "seal"}, **EXTRA}
LOCK = "Keep the camera, perspective, framing, light, background, shoulder line, neck, skull, and ears of <Picture 1> fixed. Preserve her smooth hairless scalp, bare brow ridges, bare eyelid margins, fine lines, natural pores, freckles and blue swimsuit. Unretouched photograph."


def anchor(action):
    if action not in STATES:
        raise ValueError(action)
    return ("face" if action in EXTRA else "act") + action


def name(action, angle):
    if angle == "front":
        return anchor(action)
    if angle not in REST or action not in STATES:
        raise ValueError((action, angle))
    if action in PRIOR and angle == HELD[action]:
        return "test" + action
    return "arc" + action + "_" + angle


def layout(action):
    if action in PRIOR:
        # Keep the original secondary bearing out of all training.
        held = HELD[action]
        return (
            "front",
            "right45",
            "left",
            "low",
            *(("high",) if action in ("smile", "aa") else ()),
            "right" if held == "left45" else "left45",
            held,
        )
    return ("front", "right45", "left", "low", HELD.get(action, "left45"))


def portrait(action):
    if action not in EXTRA:
        raise ValueError("Existing frontal photos are immutable")
    prompt = say(
        "Edit only the expression of the 36-year-old woman in <Picture 1> in place.",
        STATES[action],
        LOCK,
    )
    return edit(anchor(action), prompt, ["clear"], HEIGHT, 13819)


def view(action, angle):
    first = REST[angle]
    frontal = anchor(action)
    if action in PRIOR and angle == HELD[action]:
        raise ValueError("Keep the original evaluation frame")
    prompt = say(
        "Edit the portrait in <Picture 1> in place. The same 36-year-old woman in <Picture 2> shows the expression to copy.",
        "Change only her facial expression. Match the degree of contraction and precise action in <Picture 2> as seen from the camera angle of <Picture 1>.",
        STATES[action],
        "Keep the exact shape and spacing of her own teeth, lip contours and skin folds where visible in <Picture 2>.",
        LOCK,
    )
    return edit(name(action, angle), prompt, [first, frontal], HEIGHT, 12345)


def prepare(action, angle):
    k = name(action, angle)
    if (folder(k) / "receipt.json").exists():
        verify(k)
        return
    if (folder(k) / "sent.json").exists():
        raise ValueError(f"{k}: recover a previous submission")
    if angle == "front":
        portrait(action)
    else:
        view(action, angle)
    print(k, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=list(STATES))
    cli.add_argument("--angles", nargs="+", choices=["front", *REST])
    args = cli.parse_args()
    for k in args.actions:
        for a in args.angles or layout(k):
            if a not in layout(k):
                raise ValueError("Unknown combination")
            prepare(k, a)
