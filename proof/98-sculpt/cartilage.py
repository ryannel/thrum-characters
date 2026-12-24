"""Evaluate the silhouette and *shadowed shape* of the paired nasal returns."""

import argparse
import time
import numpy as np
import cv2
from PIL import Image
from target import HOME, digest, read, write
from likeness import reload
from nares import measurements
from harness.vestibule import Channels
from harness.horizon import sky
from harness.elastic import all_halves, limit_operator
from harness.contact import crossings
from harness.surface import ratio
from base import normals, triangles
from multires import refinement
from raster import raster, interp
from studio import save, board
import nostril_fit as nf

VIEWS = ("front", "left45", "right45", "left", "right")
PARAMS = ("depth", "shift", "bow", "flare", "roll", "chin", "open_y", "spread")
SAMPLES = {
    "seed": (0, 0, 0, 0, 0, 0, 0, 0),
    "cap": (4.5, 0, 0, 0, 0, 0, 0, 0.4),
    "flare": (4.0, 0.75, 0.62, 0.12, 0.1, 0.0, 0.0, 0.5),
    "open": (4.3, 0.75, 0.32, 0.23, 0.0, 0.0, 0.7, 0.6),
    "round": (4.2, 0.89, 0.76, 0.14, 0.015, 0.1, 0.44, 0.74),
}


class Study:
    def __init__(self, src, level=2):
        self.src = src
        z = np.load(src / "level0.npz")
        v, q = z["v"], z["q"]
        self.data, self.targets = measurements(
            v, reload(v, HOME / "lenses"), read(HOME / "lock.json"), VIEWS
        )
        self.model = Channels(v * 1.0e3, q, self.data)
        ids, sub = self.model.idx, self.model.q
        self.raw = v[ids] * 1000.0
        self.raw_t = all_halves(sub)
        st = None
        for step in range(1, level + 1):
            z = np.load(src / f"level{step}.npz")
            ids, sub, op = refinement(q, z["q"], ids, sub)
            st = op if st is None else op @ st
            q = z["q"]
        L = limit_operator(sub, len(ids))
        self.fine = L @ (z["v"][ids] * 1000.0)
        self.st = L @ st
        self.sub = sub
        self.f = triangles(sub)
        self.both = all_halves(sub)
        self.centre = np.mean(
            [d["center"] * 100.0 for d in self.data if d["key"] == "front"], 0
        )
        self.local = self.fine - self.centre

    def assess(self, x, ns=32, check=True):
        delta = self.model.calculate(**dict(zip(PARAMS, x)))
        u = self.raw + delta
        p = self.local + self.st @ delta
        minima = np.array(
            [
                ratio(self.raw, u, self.raw_t).min(),
                ratio(self.local, p, self.both).min(),
            ]
        )
        invalid = bool(min(minima) < 0.302)
        test = {}
        if check:
            test = dict(
                cage=len(crossings(u * 0.001, self.model.f)),
                smooth=len(crossings(p * 0.001, self.f)),
            )
            invalid |= any(test.values())
        stats = dict(
            parameters=list(map(float, x)),
            areas=minima.tolist(),
            invalid=invalid,
            contacts=test,
        )
        if invalid:
            return 5.0 + float(0.3 - min(minima)) ** 2, stats, [], delta
        n = normals(p, self.sub)
        irradiance = sky(p, self.f, n, directions=ns)
        rays = []
        rows = []
        for item, reference in zip(self.data, self.targets):
            R = item["r"]
            dof = item["center"] * 100 - self.centre
            v = (p - dof) @ R.T * [nf.RATE, -nf.RATE, 1.0] + [*nf.CENTRE, 0.0]
            hit, bar, z = raster(v, self.f, nf.WIDTH, nf.HEIGHT)
            gray = interp(irradiance[:, None], self.f, hit, bar)[:, :, 0]
            gray = np.where(hit >= 0, gray, 1.0)
            light = cv2.GaussianBlur(gray, (0, 0), 0.21 * nf.RATE)
            pic = np.clip(189 * (0.018 + light) ** 0.55, 0, 250).astype("u1")
            rgb = np.repeat(pic[:, :, None], 3, 2)
            result = nf.aperture(rgb)
            mask = np.zeros_like(reference[1]) if result is None else result[0]
            target = reference[1]
            error = float(
                1.0
                - np.sum(2 * target * mask)
                / np.maximum(0.01, np.sum(target**2 + mask**2))
            )
            desc = nf.describe(mask, item["sign"])
            measures = np.clip(
                (desc - item["target"]) / [2.0, 1.4, 2.0, 1.3, 0.55, 0.3, 7.0], -2, 2
            )
            score = 0.8 * error + 0.2 * float(np.sqrt(np.mean(measures**2))) * 0.5
            rays.append(
                dict(
                    view=item["key"],
                    side=item["sign"],
                    target=item["target"].tolist(),
                    values=desc.tolist(),
                    loss=score,
                    error=error,
                    trust=item["trust"],
                )
            )
            rows.append(Image.fromarray(rgb))
        w = np.array(
            [a["trust"] * (2.5 if a["view"] == "front" else 1.0) for a in rays]
        )
        value = float(np.average([a["loss"] for a in rays], weights=w))
        return value, dict(stats, rays=rays, objective=value), rows, delta


def run(label, source="united", samples=40, search=0):
    start = time.monotonic()
    out, src = HOME / label, HOME / source
    out.mkdir(exist_ok=False)
    study = Study(src)
    info = dict(
        source=source,
        level=0,
        fingerprint=read(HOME / "lock.json")["fingerprint"],
        parent=digest(src / "level0.npz"),
        samples=samples,
        search=search,
        variants={},
        offsets={str(k): x.tolist() for k, x in study.model.shifts.items()},
    )
    gallery = [[Image.fromarray(row[0]) for row in study.targets]]
    tags = ["Reference"]

    def record(key, x):
        score, metadata, pics, d = study.assess(x, samples)
        print(
            key,
            round(score, 4),
            np.round(metadata["areas"], 3),
            metadata["contacts"],
            flush=True,
        )
        if pics:
            file = out / (key + ".npz")
            np.savez(file, idx=study.model.idx, q=study.model.q, delta=d * 0.001)
            metadata["sha256"] = digest(file)
            gallery.append(pics)
            tags.append(key)
        info["variants"][key] = metadata
        return score

    select = min(SAMPLES, key=lambda name: record(name, SAMPLES[name]))
    if search:
        from scipy.optimize import minimize

        bounds = [
            (2.4, 6.1),
            (0.1, 1.26),
            (-0.1, 1.18),
            (0, 0.32),
            (-0.2, 0.22),
            (-0.75, 1.0),
            (-0.1, 1.2),
            (0.05, 1.15),
        ]
        trace = []

        def value(x):
            loss, meta, images, delta = study.assess(x, 18, False)
            trace.append([float(loss), *x.tolist()])
            return loss

        x = np.clip(SAMPLES[select], *np.array(bounds).T)
        scale = np.array([0.5, 0.15, 0.19, 0.075, 0.05, 0.22, 0.21, 0.17])
        simplex = np.vstack(
            [
                x,
                x
                + np.diag(np.where(x + scale < np.array(bounds)[:, 1], scale, -scale)),
            ]
        )
        result = minimize(
            value,
            x,
            bounds=bounds,
            method="Nelder-Mead",
            options=dict(
                initial_simplex=simplex, maxfev=search, xatol=0.0005, adaptive=True
            ),
        )
        info["trace"] = trace
        record("estimate", result.x)
    save(
        board(list(zip(*gallery)), tags, "Paired rim    /    irradiance test"),
        out / "review.jpg",
        180 * len(tags),
    )
    info["seconds"] = time.monotonic() - start
    write(out / "trial.json", info)
    print("seconds", info["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="united")
    cli.add_argument("--samples", type=int, default=40)
    cli.add_argument("--search", type=int, default=0)
    run(**vars(cli.parse_args()))
