"""Direct full-length prompts for strong silhouette and profile projection."""

from original import plan, krea
from figure import CAMERA

DESIGN = (
    "A beautiful, very busty woman with a pronounced hourglass figure, a short waist, very wide hips and a large round bottom.",
    "A beautiful curvy model wearing a UK size 34HH swim top and size 16 swim briefs. Exceptionally full natural bust, narrow waist, soft tummy, wide hips and very rounded full bottom.",
    "A striking full-figured woman with a naturally wasp-waisted hourglass figure, a big bust and large hips. She has strong rounded glutes and full thighs.",
)


def text(i, angle):
    return " ".join(
        (
            CAMERA[angle],
            DESIGN[i],
            "She is 36 and has light olive skin, hazel eyes and dark brown hair pulled back. She wears a fitted cobalt blue two piece swimsuit, opaque full-coverage bikini top and opaque matching full briefs. Both bare feet on visible oak floorboards. Soft natural daylight against a plain grey wall. Unretouched photograph.",
        )
    )


def frame(k, i, angle, seed=1328, size=(1024, 1792), steps=8):
    t = text(i, angle)
    return plan(k, "krea", krea(t, size, seed, steps), t, size)


if __name__ == "__main__":
    print(" ".join(frame("volume" + str(i), i, "side") for i in range(len(DESIGN))))
