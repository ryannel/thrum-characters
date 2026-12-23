"""Budget crosswinds against the collar throughout the shot in head space."""

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter1d, gaussian_filter1d
from rig import CACHE, SPEECH, pose, digest
from raster import raster

RATE = 30
SIZE = 1280
SCALE = 2


def garment(name, center):
    path = SPEECH / name / "roundtrip.glb"
    key = digest(path)
    out = CACHE / name / f"garment-{RATE}-{SIZE}-{key[:10]}.npz"
    if out.exists():
        a = np.load(out)
        if (
            str(a["source"]) != key
            or not np.array_equal(a["center"], center)
            or int(a["scale"]) != SCALE
            or a["high"].shape != (SIZE, SIZE)
        ):
            raise ValueError("Changed suit")
        return a["high"]
    ((_, tri),), frames = pose(path, np.arange(7 * RATE + 1) / RATE, ("Suit",))
    high = np.full((SIZE, SIZE), -10000, "f")
    for (points,) in frames:
        p = points - center
        idx = tri[(p[tri, 1].max(1) > -280)]
        _, _, z = raster(np.c_[p[:, [0, 2]] * SCALE + SIZE * 0.5, p[:, 1]], idx, SIZE)
        np.maximum(high, z, out=high)
    with out.with_suffix(".part").open("wb") as stream:
        np.savez(stream, source=key, high=high, center=center, scale=SCALE)
    out.with_suffix(".part").replace(out)
    return high


def limit(name, center, a):
    # The tips have zero remaining neck weight by this point. Use a
    # conservative square enclosing both signed bases. Account for the
    # vertical portion of the swing and for the width of the actual ribbon.
    high = garment(name, center)
    p = a["pos"] - center
    delta = np.abs(a["SwayA"]) + np.abs(a["LagA"])
    radius = delta[..., [0, 2]].max(axis=(2, 3))
    bottom = (p[..., 1] - delta[..., 1]).min(2)
    allowance = np.ones_like(bottom)
    active = (bottom < high.max() + 1.6) & (radius > 0.0001)
    if active.any():
        i, j = np.where(active)
        x, z = np.moveaxis(
            np.rint(p[i, j][:, :, [0, 2]] * SCALE + SIZE * 0.5).astype(int), 2, 0
        )
        if min(x.min(), z.min()) < 0 or max(x.max(), z.max()) >= SIZE:
            raise ValueError("Groom leaves the fitted garment grid")
        # Seek the first forbidden travel in millimetres. Include an
        # anti-alias margin across the two sides at the sampled stations.
        local = radius[i, j]
        clearance = np.full(len(local), np.inf)
        for mm in range(int(np.ceil(local.max())) + 1):
            bound = maximum_filter(high, 2 * int((mm + 2.5) * SCALE) + 1)
            collision = bottom[i, j] < bound[z, x].max(1) + 1.55
            clearance[collision] = np.minimum(clearance[collision], max(0, mm - 1))
        allowance[i, j] = np.minimum(1, clearance / local)
    # Reserve the adjacent span. The smoothed control can only reduce the
    # motion, never exceed the computed local allowance.
    guard = minimum_filter1d(allowance, 3, axis=1)
    guard = np.minimum(allowance, gaussian_filter1d(guard, 0.95, axis=1))
    for k in ("SwayA", "SwayB", "LagA", "LagB"):
        a[k] *= guard[:, :, None, None]
    return dict(
        sampleHz=RATE,
        clamped=int((guard[:, -1] < 0.99).sum()),
        pinned=int((guard[:, -1] < 0.01).sum()),
        meanTipMm=[
            round(float(t), 3)
            for t in (radius[:, -1].mean(), (guard * radius)[:, -1].mean())
        ],
    )


if __name__ == "__main__":
    from fit import arguments

    for name, _, out in arguments():
        a = dict(np.load(out / "cards.npz"))
        center = np.load(out / "guides.npz")["center"]
        print(name, limit(name, center, a), flush=True)
