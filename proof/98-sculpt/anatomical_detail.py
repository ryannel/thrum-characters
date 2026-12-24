"""Neutral secondary forms at a common height. No matching of private identities."""

import numpy as np
from compare import samples
from base import triangles
from multires import limit
from studio import save, render, board
from target import HOME


def figures(label):
    yield from samples()
    z = np.load(HOME / label / "level2.npz")
    yield "E", limit(z["v"], z["q"]) * 1000, triangles(z["q"])


def look(label):
    stack = []
    labels = []
    for name, p, f in figures(label):
        v = (p - [0, p[:, 1].min(), 0]) * (1710 / np.ptp(p[:, 1]))
        pictures = []
        for centre, span, yaw, pitch, lamp in [
            ([0, 481, 0], 365, -18, 6, -65),
            ([0, 493, 0], 365, 167, 4, 43),
            ([0, 185, 10], 302, -47, -3, 58),
            ([0, 1331, 0], 450, 162, 9, 65),
            ([0, 1458, 20], 331, 27, -4, 69),
        ]:
            pictures.append(
                render(
                    v,
                    f,
                    centre,
                    span=span,
                    size=(458, 481),
                    yaw=yaw,
                    pitch=pitch,
                    light=lamp,
                )
            )
        labels.append(name)
        stack.append(pictures)
    save(
        board(
            list(zip(*stack)),
            labels,
            title="Local anatomy    /    1.71 m scale    •    templates and E in their respective rest poses",
        ),
        HOME / "review" / "anatomical-priors.jpg",
        2700,
    )


if __name__ == "__main__":
    look("plated")
