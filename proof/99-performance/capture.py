"""Build the native front camera for E and align only the rigid skull."""

from study99 import HOME, INITIAL, BASIC, BANK, write, digest, photo, measurement
import cv2
from functools import lru_cache
import numpy as np
from harness.stage import Lens, apply, rigid
from harness.orbit import rotate
from PIL import Image


@lru_cache(maxsize=1)
def instrument():
    from likeness import reload

    data = np.load(HOME / INITIAL / "level0.npz")
    z = reload(data["v"], HOME / "lenses")["front"]
    fixed = np.load(HOME / "vent9" / "level0.npz")["v"]
    shape = np.array(photo("rest").size)
    p = z.raw(fixed)
    top = fixed[:, 1].argmax()
    subject = 0.5 * (p[747, :2] + p[top, :2])
    extent = p[fixed[:, 1] > fixed[747, 1], 0]
    subject[0] = (extent.max() + extent.min()) * 0.5
    scale = (p[747, 1] - p[top, 1]) * 1.15 / shape[1]
    obs = z.sensor.view
    c, shift = z.camera
    R = rotate(c[None])[0]
    origin = (np.array([0, obs.height / 2, 0]) - shift) * 1e3
    focal = c[2] / (obs.pitch * scale) * 0.001
    center = (obs.pixels(c[None, :2])[0] - subject) / scale + shape * 0.5 - 0.5
    lens = Lens(shape, R, origin, focal, center, c[6] * 0.001)
    assert (
        np.max(
            abs(
                lens.project(fixed * 1000)[:, :2]
                - ((p[:, :2] - subject) / scale + shape * 0.5 - 0.5)
            )
        )
        < 1e-5
    )
    return lens


@lru_cache(maxsize=16)
def source(key):
    f = measurement(key, "features")
    size = tuple(instrument().size)
    rgb = np.array(photo(key).resize(size, Image.Resampling.LANCZOS))
    m = f["marks"][:, :2] * size - 0.5
    return rgb, m, {str(k): float(x) for k, x in zip(f["names"], f["scores"])}


class Shot:
    def __init__(self, key):
        self.key = key
        self.lens = instrument()
        img, self.origin, base = source("rest")
        tgt, m, self.scores = source(key)
        self.warp, self.stats = rigid(img, tgt, self.origin, m)
        self.raw = tgt
        self.landmarks = apply(self.warp, m)
        self.aligned = cv2.warpAffine(
            tgt,
            self.warp,
            tuple(self.lens.size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        self.delta = self.landmarks - self.origin
        self.residual = {k: max(0, s - base[k]) for k, s in self.scores.items()}
        self.mm = (
            1 - self.lens.project(np.array([[0, 1580, 140]]))[0, 2] * self.lens.inverse
        ) / self.lens.focal

    def field(self, kind, pixels):
        from review99 import sample
        from harness.stage import invert

        coords = (apply(invert(self.warp), pixels) + 0.5) / self.lens.size
        data = sample(self.key, kind, coords.reshape(-1, 1, 2)).reshape(
            2, *pixels.shape[:-1], 3
        )
        if kind == "normal":
            R = self.warp[:, :2] * [[1, -1], [-1, 1]]
            data[..., :2] = data[..., :2] @ (R / np.linalg.norm(R[0])).T
        return data


if __name__ == "__main__":
    from studio import save, board

    rows = []
    report = {}
    for key in BASIC:
        g = Shot(key)
        print(key, round(g.mm, 4), g.stats)
        ids = [
            468,
            473,
            133,
            159,
            145,
            4,
            98,
            61,
            291,
            13,
            14,
            0,
            17,
            152,
            107,
            336,
            70,
        ]
        print(dict(zip(ids, (g.delta[ids] * g.mm * [1, -1]).round(1).tolist())))
        report[key] = g.stats
        ref = photo("rest")
        rows.append(
            [
                Image.fromarray(g.aligned),
                Image.blend(ref, Image.fromarray(g.aligned), 0.5),
            ]
        )
    save(board(rows, ["Registered", "Over resting frame"]), BANK / "stage.jpg", 1060)
    write(BANK / "stage.json", dict(source=digest(HOME / "lock.json"), frames=report))
