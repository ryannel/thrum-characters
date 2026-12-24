"""Score candidate relief against fixed, calibrated views in the recipient frame."""

import argparse
import time
import numpy as np
from target import SUBJECT, HOME, FIT, digest, read, write
from bind import load
from multires import limit
from relief import instrument
from shading import maps
from studio import save, board
from base import triangles, normals
from harness.surface import dot


def capture(label, source="fairshape", level=2, lower=1.6, upper=16.0):
    start = time.monotonic()
    path = HOME / source / f"level{level}.npz"
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    bank = read(HOME / "lock.json")
    stats = dict(
        parent=digest(path),
        fingerprint=bank["fingerprint"],
        source=source,
        level=level,
        lower=lower,
        upper=upper,
        views={},
    )
    z = np.load(path)
    q = z["q"]
    v = limit(z["v"], q)
    n = normals(v, q)
    fit, x = load()
    obs = instrument(fit, x)
    images = []
    for s in obs:
        row, description, preview = maps(s, bank, v, n, q, lower, upper)
        target, w, gap, trust, _ = s.scatter(v, n, triangles(q))
        file = out / (s.view.name + ".npz")
        np.savez(
            file,
            **row,
            target=target.astype("f"),
            angle=w.astype("f"),
            gap=gap.astype("f"),
            depth=trust.astype("f"),
        )
        stats["views"][s.view.name] = dict(description, sha256=digest(file))
        images.append(preview)
        print(s.view.name, round(time.monotonic() - start, 1), flush=True)
    save(
        board(
            [images[:3], images[3:]],
            title=f"{SUBJECT.title}       •       Residual intensity after broad lighting",
        ),
        out / "exposure.jpg",
    )
    stats["seconds"] = time.monotonic() - start
    write(out / "exposure.json", stats)
    print("seconds", stats["seconds"], flush=True)


def reload(label, source_hash, idx):
    out = HOME / label
    meta = read(out / "exposure.json")
    if (
        meta["fingerprint"] != read(HOME / "lock.json")["fingerprint"]
        or meta["parent"] != source_hash
        or set(meta["views"]) != set(FIT)
    ):
        raise ValueError("Check exposure receipt")
    d = {}
    for k in FIT:
        file = out / (k + ".npz")
        if digest(file) != meta["views"][k]["sha256"]:
            raise ValueError("Modified observations")
        with np.load(file) as s:
            d[k] = {key: s[key][idx].astype(float) for key in s.files}
    return d


def assess(n, trial, d, windows, obs, cavity=36.0):
    """Fixed-site tests of intrinsic normals, range residuals and photo derivatives."""
    out = {}
    for name, p in obs.items():
        w = p["confidence"] * np.clip(p["facing"], 0, 1) ** 2
        intensity = dot(trial - n, p["derivative"]) + cavity * d

        def error(delta):
            return np.degrees(np.arccos(np.clip(dot(delta, p["target"]), -1.0, 1.0)))

        before = error(n)
        after = error(trial)

        def totals(r, wt):
            return windows.T @ (r * wt)

        def series(y, x, w):
            return np.stack(
                (
                    totals(abs(y), w),
                    totals(abs(y - x), w),
                    totals(y * x, w),
                    totals(y * y, w),
                    totals(x * x, w),
                    windows.T @ w,
                ),
                axis=1,
            )

        out[name] = dict(
            light=series(p["residual"], intensity, w),
            depth=series(p["gap"] * 1000, d * 1000, p["depth"]),
            normal=series(before, before - after, p["angle"]),
        )

    def stats(x):
        base, end, product, obs2, pred2, mass = x.T
        return (
            np.stack(
                [
                    base / np.maximum(mass, 0.0001),
                    end / np.maximum(mass, 0.0001),
                    product / np.sqrt(np.maximum(obs2 * pred2, 1.0e-16)),
                    product / np.maximum(pred2, 1.0e-14),
                    mass,
                ],
                axis=1,
            )
            .round(7)
            .tolist()
        )

    return {
        k: stats(sum(x[k] for x in out.values())) for k in ("light", "depth", "normal")
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="fairshape")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--lower", type=float, default=1.6)
    cli.add_argument("--upper", type=float, default=16.0)
    capture(**vars(cli.parse_args()))
