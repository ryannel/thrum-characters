"""Direct prompt-only Krea trials after revised fit-and-curves brief."""

from original import krea, plan, VIEWS

DESCRIPTION = (
    "A beautiful fit, lean and curvy woman with very large breasts and a full round butt. Her figure is strikingly curvy, with a large, very full bust on a slender rib cage, a small athletic waist and a large, round, very prominent bottom.",
    "A beautiful 36-year-old brunette, fit, lean and curvy with very large breasts and a full round ass. Very large natural breasts, very large round glutes, a tiny waist, athletic thighs, lean defined arms and long legs.",
    "A very full-busted athletic brunette with an extreme hourglass figure. She is fit, lean and curvy, with very large breasts and a large, round, prominent bottom. She has a small trim waist, an exceptionally large bust and very full round hips.",
    "A beautiful woman with a competitive sprinter's strong, lean legs and very large powerful round glutes. She is fit, lean and curvy with a very large natural bust, narrow waist and an exceptionally full round bottom.",
)


def text(i, v):
    return " ".join(
        (
            "Full length reference photograph.",
            DESCRIPTION[i],
            VIEWS[v],
            "She wears an opaque cobalt blue two-piece swimsuit, full cup swim top with thin straps and matching opaque high leg swim briefs. Her bare feet are on oak floorboards. Age 36. Dark chestnut hair tied back, light olive skin. Real skin texture, unretouched photograph against a plain grey wall in soft daylight.",
        )
    )


def frame(k, v="turn", i=0, seed=707, size=(1344, 2112), steps=8):
    t = text(i, v)
    return plan(k, "krea", krea(t, size, seed, steps), t, size)


if __name__ == "__main__":
    print(" ".join(frame("fit" + str(i), i=i) for i in range(len(DESCRIPTION))))
