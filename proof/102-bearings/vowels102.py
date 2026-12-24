"""An offline, paired test of cross-expression consistency. No network calls."""

from dataclasses import dataclass
import argparse
from cache100 import verify, read, folder, pin
from edit import edit, h3

ANGLES = ("right45", "low")
GOALS = ("aa", "ee")
SUBJECTS = ("nessa", "fixturea", "fixtureb")
LOCK = (
    " Use the second photograph only for the action of the lips, tongue, cheeks and lower jaw."
    " Keep the camera and upper jaw absolutely still. Preserve each visible upper tooth from "
    "<Picture 1> in its exact position, shape, spacing and angle. The lips can slide over "
    "and hide those teeth. Only the lower teeth travel down with the jaw."
)
POSE = dict(
    aa="A sustained open ah sound. The jaw is lowered with the tongue low behind the lower teeth and the cheeks relaxed.",
    ee="She sustains the ee sound of green with spread lips, her upper front teeth visible and jaws slightly separated.",
)


@dataclass(frozen=True)
class Trial:
    label: str
    sources: tuple
    text: str
    size: tuple
    seed: int

    def stage(self):
        return edit(self.label, self.text, self.sources, self.size, self.seed)


def baseline(actor, action, view):
    if actor == "nessa":
        if view not in ANGLES or action not in GOALS:
            raise ValueError("Check exposure")
        return "arc" + action + "_" + view, "arcsmile_" + view
    if actor not in SUBJECTS or view != "turn" or action != "aa":
        raise ValueError("Development only")
    return actor + "_aa_turn", actor + "_smile_turn"


def pair(actor, action, view):
    original, smile = baseline(actor, action, view)
    receipt = verify(original)
    graph = read(pin(original))
    p = graph["condition"]["inputs"]["prompt"]
    seed = graph["noise"]["inputs"]["noise_seed"]
    a, b = (
        graph["src" + str(i)]["inputs"]["image"].removesuffix(".png") for i in [1, 2]
    )
    if not (
        graph == h3(p, (a, b), receipt["size"], seed)
        and seed == 12345
        and a != smile
        and verify(smile)["size"] == receipt["size"]
    ):
        raise ValueError("Original protocol changed")
    yield Trial("seen_" + original, (smile, b), p, tuple(receipt["size"]), seed)
    # One additional difference from the preceding protocol. Disambiguate which
    # photograph owns the arch. The baseline wording favoured the front view.
    stem = p.replace(
        "Keep the exact shape and spacing of her own teeth, lip contours and skin folds where visible in <Picture 2>. ",
        "",
    )
    yield Trial(
        "still_" + original, (smile, b), stem + LOCK, tuple(receipt["size"]), seed
    )

    # Follow-up after a matched vowel retained the source's laugh. Keep
    # camera, action and dental evidence in three separate observations.
    help_text = (
        " <Picture 3> is a second exposure at the same camera as <Picture 1>. Use <Picture 3> only to locate the upper teeth within the head. "
        "Preserve the exact individual tooth shapes and the height of the biting edges in that camera. The lower jaw can move. "
        "Keep the cheeks, corners of the eyes and mouth corners relaxed as the subject speaks, with the upper face at ease."
    )
    yield Trial(
        "info_" + original,
        (a, b, smile),
        stem + help_text,
        tuple(receipt["size"]),
        seed,
    )


def split(action):
    if action not in GOALS:
        raise ValueError("Check vowel")
    sources = (
        "arcsmile_right45",
        "arcsmile_low",
        dict(aa="actaa", ee="faceee")[action],
    )
    for name in sources:
        verify(name)
    text = (
        "A single photographic contact sheet of the same 36-year-old woman, exactly two equally sized upright photographs side by side, touching at the centre, without captions or borders. "
        "Left panel is the exact camera, framing and head pose from <Picture 1>. Right panel is the exact upward camera angle and framing from <Picture 2>. Keep the entire scalp, both shoulders and blue swimsuit in frame as in the originals. "
        "Edit both portraits in place. In both she is now speaking, with the exact facial expression of <Picture 3>. "
        + POSE[action]
        + " In each camera the visible upper teeth stay in precisely the same location and shape as in that panel's original smile. Her lower teeth move with her jaw. "
        "Preserve the two views of the same head, hairless scalp, eyelashes and brows absent, bare eyelid margins, fine wrinkles, pores and freckles. Preserve the lighting and plain backdrop. Unretouched photographs."
    )
    return Trial("pair_" + action + "_turnlow", sources, text, (3072, 1920), 12345)


def manifest():
    rows = [tuple(pair("nessa", action, view)) for action in GOALS for view in ANGLES]
    rows.extend(tuple(pair(actor, "aa", "turn")) for actor in SUBJECTS[1:])
    return [
        *(p[0] for p in rows),
        *(p[1] for p in rows),
        *map(split, GOALS),
        *(p[2] for p in rows),
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", action="store_true", help="Pin plans only")
    a = cli.parse_args()
    for trial in manifest():
        if a.stage:
            trial.stage()
        print(trial.label, trial.size, trial.seed, trial.sources)
