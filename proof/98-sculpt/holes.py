"""What can still move on the six-camera assembly? Compare against deletion tests."""

import argparse
import time
import numpy as np
from base import triangles
from harness.infill import measure, queries, extend
from harness.contact import crossings
from harness.surface import ratio
from multires import limit
from target import HOME, digest, read, write
from volume import support, align
from prior import generated
from bind import load
from relief import instrument, metrics
from withhold import summary


def full(label, source, size=1024):
    started = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    file = HOME / source / "level0.npz"
    z = np.load(file)
    broad = HOME / "surface" / "level0.npz"
    free = np.load(broad)["free"]
    v, q = z["v"], z["q"]
    assert np.array_equal(q, np.load(broad)["q"])
    fit, x = load()
    obs = instrument(fit, x)
    raw, f = generated("body", size)
    gen, sn, info = align(raw, f, v, q)
    m = measure(v, q, free, obs)
    warp = queries(v, q, gen, sn, m)
    gap, w, _ = support(v + warp, q, gen, sn, free)
    y, d = extend(v, q, m, gap, w)
    amount = np.linalg.norm(y - v, axis=1) * 1.0e3
    if not np.allclose(amount, abs(d) * 1e3):
        raise ValueError("Unexpected change")
    results = dict(
        source=source,
        parent=digest(file),
        mobility=digest(broad),
        size=size,
        transform=info,
        subject=read(HOME / "lock.json")["fingerprint"],
        solid=digest(HOME / "solid" / ("body" + str(size)) / "oriented.npz"),
        missing_area=float(
            (m.missing * m.movable * (1 - m.protected)) @ m.area / m.area.sum()
        ),
        affected_area=float(m.area[amount > 0.3].sum() / m.area.sum()),
        mm=np.percentile(amount, [50, 90, 99, 99.9, 100]).round(6).tolist(),
        silhouette_max=float(amount[m.protected == 1].max(initial=0)),
        observed_max=float(amount[m.missing == 0].max(initial=0)),
        minimum_area=float(ratio(v, y, triangles(q)).min()),
        baseline=summary(metrics(v, q, obs)),
        proposal=summary(metrics(y, q, obs)),
        contacts=[
            [
                len(crossings(mesh, triangles(q))),
                len(crossings(limit(mesh, q), triangles(q))),
            ]
            for mesh in [v, y]
        ],
    )
    print(
        {k: d for k, d in results.items() if isinstance(d, (float, list))}, flush=True
    )
    np.savez(
        out / "suggestion.npz",
        q=q,
        v=y,
        delta=y - v,
        miss=m.missing,
        mobile=m.movable,
        contour=m.protected,
        gap=gap,
        conf=w,
    )
    results["seconds"] = time.monotonic() - started
    results["sha256"] = digest(out / "suggestion.npz")
    write(out / "decision.json", results)
    print("seconds", results["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="plated")
    cli.add_argument("--size", type=int, choices=(512, 1024), default=1024)
    full(**vars(cli.parse_args()))
