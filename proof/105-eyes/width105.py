"""Sample the unoccluded optical model without fitting any portrait pixels."""

import argparse
from time import monotonic
import numpy as np
from harness.entrance import Chamber, norm
from inspection.entrance_pupil import width
from cache100 import ROOT, valid, write

OUT = ROOT / ".cache/review105"


def sample(angle, dia=2.91, step=0.035, distance=None):
    if not (0.0 <= angle <= 95.0 and 0.018 <= step <= 0.14 and 1.5 <= dia <= 6.0):
        raise ValueError("Check exposure")
    m = Chamber()
    x = np.radians(angle)
    motion = np.array([np.sin(x), 0, np.cos(x)])
    u = np.array([np.cos(x), 0, -np.sin(x)])
    v = np.array([0, 1, 0])
    q = np.arange(-7.0, 7.01, step)
    a, b = np.meshgrid(q, q)
    xy = np.c_[a.ravel(), b.ravel()]
    origin = xy @ np.vstack([u, v])
    if distance is None:
        direction = np.broadcast_to(-motion, origin.shape)
        start = origin + motion * 25.0
    else:
        if not 100.0 <= distance <= 4000.0:
            raise ValueError("Check observer distance")
        direction = origin / distance - motion
        start = origin - 25.0 * direction
    z = m.trace(start, direction)
    good = (
        z.passed
        & (norm(z.iris) < m.stop_radius(dia * 0.5))
        & (norm(z.point[:, :2]) < 6.135)
    )
    values = xy[good]
    ellipse = width(good.reshape(a.shape), step)
    if not ellipse:
        raise ValueError("Unobservable stop")
    dx = float(values.mean(0)[0])
    d = np.sin(x) - (dx * np.cos(x) / distance if distance else 0.0)
    return dict(
        angle=angle,
        distance=distance,
        diameter=dia,
        step=step,
        samples=len(values),
        center=dx,
        area=float(len(values) * step**2),
        ellipse=ellipse,
        cos=float(np.cos(x)),
        broader=float(np.cos(x / 1.12)),
        axial_depth=float(dx / d) if angle > 1.0 else None,
    )


def run(tag):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rows = []
    for dia in (2.91, 4.24, 5.3):
        for d in (None, 700.0, 1500.0):
            for ang in (
                0.0,
                15.0,
                30.0,
                45.0,
                60.0,
                70.0,
                75.0,
                80.0,
                85.0,
                89.0,
                95.0,
            ):
                obs = sample(ang, dia, distance=d)
                rows.append(obs)
                if d is None and dia == 2.91:
                    print(
                        ang,
                        round(obs["ellipse"]["ratio"], 3),
                        round(obs["area"], 3),
                        obs["axial_depth"],
                        flush=True,
                    )
    write(out / "widths.json", dict(rows=rows, seconds=round(monotonic() - start, 2)))
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
