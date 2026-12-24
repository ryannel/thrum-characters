"""Direct prompt variants with the proportions in the opening sentence."""

from original import VIEWS
from longshot import frame

LEAD = (
    "a beautiful very busty woman with classic hourglass proportions, a naturally very large bust, a slender waist, and wide round hips",
    "a beautiful curvy woman with a very full and heavy bust, a narrow waist, a large round bottom and shapely strong legs",
    "a very curvaceous woman with an exceptionally full natural bust on a slim torso, a small waist, prominent rounded seat and thick thighs",
)


def words(i, view, side="right"):
    attr = (
        ""
        if view.startswith("back")
        else "She has wide high cheekbones, deep hazel green eyes, dark expressive eyebrows, a full mouth at rest and faint lines around her eyes."
    )
    lead = (
        "Full-length photograph of "
        + LEAD[i]
        + ". She is thirty-six, wearing an opaque cobalt blue two-piece swimsuit with a soft unpadded full-cup bikini top and full-coverage bikini briefs."
    )
    camera = "She stands straight on a wooden floor in front of a plain wall. Her bare feet are a little apart. The photo includes her entire body from head to toes and a strip of floor in front of her feet. Arms at ease."
    t = [
        lead,
        VIEWS[view].replace("right", side),
        camera,
        attr,
        "Her dark brown hair is tied in a low bun. Warm light olive skin, natural texture and scattered freckles. Soft window light, unretouched fitting photograph taken at hip height with a 40 mm lens.",
    ]
    return " ".join(x for x in t if x)


def test(key, i, view, side="right", seed=707, full=False):
    return frame(key, desc=words(i, view, side), seed=seed, full=full)


if __name__ == "__main__":
    print(" ".join(test("curve" + str(i), i, "turn") for i in range(len(LEAD))))
