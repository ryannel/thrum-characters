"""Direct Krea photographs. One creator prompt per shot, no conditioning image."""

from original import VIEWS, plan, krea

PROMPT = "Full length reference photograph. A beautiful 36-year-old brunette, fit, lean with an hour glass figure and a cinched waist. Surprisingly large breasts, Shockingly large breasts, with very full large breasts and a full round ass. Perky ass. Very large round glutes, a tiny waist, athletic thighs, lean defined arms and long legs. Three-quarter view facing right, her gaze settled on a distant point off to the right. She wears an opaque cobalt blue two-piece swimsuit, full cup swim top with thin straps and matching opaque high leg swim briefs. Her bare feet are on oak floorboards. Age 36. Dark chestnut hair tied back, light olive skin. Real skin texture, unretouched photograph against a plain grey wall in soft daylight."


def text(view):
    if VIEWS["turn"] not in PROMPT:
        raise ValueError("Check camera instruction")
    return PROMPT.replace(VIEWS["turn"], VIEWS[view])


def frame(key, view="turn", *, seed=707, size=(1344, 2112), steps=8):
    t = text(view)
    return plan(key, "krea", krea(t, size, seed, steps), t, size)


if __name__ == "__main__":
    print(
        " ".join(
            frame("one" + v, v) for v in ("turn", "side", "front", "back", "backturn")
        )
    )
