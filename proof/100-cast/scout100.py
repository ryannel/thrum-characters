"""Direct variants on the two creator-selected fitting studies."""

from original import plan, krea
from fit100 import frame, text, DESCRIPTION

SHAPE = (
    "A beautiful 36 year old brunette with a fit, lean, very curvy build. Her breasts are unusually large, full and heavy for her small rib cage. Her waist is narrow and athletic. Large very full round glutes, a notably large round bottom, lean defined arms, strong thighs and long legs.",
    "A beautiful fit, lean and curvy woman with very large, naturally heavy breasts and an especially big round butt. Her figure is strikingly curvy, with an exceptionally full projecting bust, a very small athletic waist, a very full and round bottom and strong glutes.",
)


def variant(key, v, i=0, size=(1344, 2112), steps=8, seed=707):
    t = text(i, v).replace(DESCRIPTION[i], SHAPE[i])
    return plan(key, "krea", krea(t, size, seed, steps), t, size)


def bracket():
    return (
        [frame("lean" + v, v, 1) for v in ("side", "front", "back")]
        + [
            variant("rise" + v, v)
            for v in ("turn", "side", "front", "back", "backturn")
        ]
        + [variant("weightturn", "turn", 1), variant("weightside", "side", 1)]
    )


if __name__ == "__main__":
    print(" ".join(bracket()))
