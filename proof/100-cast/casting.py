"""Direct Krea editorial fitting studies. Keep the same clothes and subject words."""

from original import krea, plan, VIEWS


def text(view, i):
    who = (
        "An adult woman with a dramatic hourglass build, an exceptionally large and heavy bust and a notably large round bottom, small waist and broad hips.",
        "A beautiful plus-size hourglass swimsuit model with a very large bust, a very narrow waist, wide hips and prominent rounded buttocks.",
        "An attractive voluptuous full-busted brunette with pronounced curves, a slim waist, big round hips and strong shapely legs.",
    )[i]
    return " ".join(
        (
            "Full length photograph.",
            who,
            VIEWS[view],
            "Aged 36, dark chestnut hair pulled back. She wears a royal blue opaque full cup bikini, unpadded and supportive, with matching full coverage bottoms. Her bare feet stand on wooden floorboards. Soft natural daylight, plain studio wall, real skin texture. Unretouched.",
        )
    )


def frame(k, v="turn", i=0, seed=707, size=(1344, 2112), steps=8):
    t = text(v, i)
    return plan(k, "krea", krea(t, size, seed, steps), t, size)


if __name__ == "__main__":
    print(" ".join(frame("editory" + str(i), i=i) for i in range(3)))
