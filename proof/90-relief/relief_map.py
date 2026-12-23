"""Reproject frontal observations into the tangent frame read back from Blender."""

from observe import ROOT, CACHE, STEP, OFFSET
from score import surface
import sys, time, json, subprocess
from pathlib import Path
import numpy as np
from base import unit, ramp
from raster import read, save, interp, raster, sample


def frame(n, source, out):
    subprocess.run(
        [
            "node",
            str(Path(__file__).with_name("frame.mjs")),
            str(source / "roundtrip.glb"),
            str(out),
        ],
        check=True,
    )
    data = np.fromfile(out / "frame.bin", "<f4").reshape(-1, 12)
    tri = np.fromfile(out / "tri.bin", "<u4").reshape(-1, 3)
    v, nrm, tan, uv = np.split(data, [3, 6, 10], axis=1)
    # Recover the exact 87 origin by comparing full cage world and camera positions.
    world = np.load(ROOT / ".cache/light87" / n / "body.npz")["v"]
    ref, _, _, scale = surface(n)
    origin = world[world[:, 1].argmin()] - ref[world[:, 1].argmin()] * scale
    xyz = (v - origin) / scale
    if not 75 < xyz[:, 1].max() < 160:
        raise ValueError("Unexpected bind axes")
    return xyz, nrm, tan, uv, tri


def bake(n, *, sculpt=None):
    """Recompute the discrepancy against a sculpted mesh when one is supplied."""
    start = time.monotonic()
    out = CACHE / n if sculpt is None else sculpt
    source = ROOT / ".cache/light87" / n
    size = 3072
    xyz, nrm, tan, uv, tri = frame(n, source if sculpt is None else out / "combined", out)
    tri = tri[(uv[tri, 0].max(1) < 0.659) & (xyz[tri, 2].max(1) > -76)]
    base = read(source / "slope.png").astype("f") / 127.5 - 1
    # Gate projections with the actual depth buffer to avoid painting the ear
    # or the eye socket with high-gradient features from another surface.
    _, _, z = raster(
        xyz * [1 / STEP, -1 / STEP, 1] + [*list(OFFSET / STEP), 0], tri, 850, 1130
    )
    hit, b, _ = raster(np.c_[uv * size - 0.5, np.zeros(len(uv))], tri, size)
    m = hit >= 0
    data = np.load(CACHE / n / "trial.npz")
    if sculpt is None:
        discrepancy = data["direction"] - data["control"]
    else:
        observed = np.load(CACHE / n / "relief.npz")["normal"]
        confidence = data["weight"]
    rows, cols = np.nonzero(m)
    stats = []
    for i in range(0, len(rows), 150000):
        y, x = rows[i : i + 150000], cols[i : i + 150000]

        def at(a):
            return interp(a, tri, hit[y, x], b[y, x])

        q = at(xyz)
        screen = q[:, :2] * [1 / STEP, -1 / STEP] + OFFSET / STEP
        on_surface = ramp(2.6, 0.32, abs(sample(z, screen) - q[:, 2])) * ramp(
            -60, -29, q[:, 2]
        )
        normal = unit(at(nrm))
        tangent = at(tan)
        t = unit(
            tangent[:, :3] - normal * (tangent[:, :3] * normal).sum(1, keepdims=True)
        )
        bit = np.cross(normal, t) * np.sign(tangent[:, 3:])
        if sculpt is None:
            diff = sample(discrepancy, screen) * on_surface[:, None]
        else:
            delta = unit(sample(observed, screen)) - normal
            gain = 0.72 * sample(confidence, screen) * on_surface
            diff = delta * gain[:, None]
        desired = unit(normal + diff)
        right = (desired * t).sum(1)
        up = (desired * bit).sum(1)
        forward = (desired * normal).sum(1)
        tangent_normal = unit(np.stack((right, up, np.maximum(0.54, forward)), 1))
        untouched = base[y, x]
        result = unit(tangent_normal + (untouched - [0, 0, 1]) * 0.58)
        base[y, x] = np.where((on_surface > 0)[:, None], result, untouched)
        active = np.linalg.norm(diff, axis=1) > 0.01
        if active.any():
            stats.append(np.degrees(np.arccos(np.clip(forward[active], -1, 1))))
    filename = "relief.png" if sculpt is None else "residual.png"
    save(out / filename, (base + 1) * 127.5 + 0.5)
    shifts = np.concatenate(stats)
    meta = dict(
        pixels=len(shifts),
        angles=np.percentile(shifts, [50, 95, 100]).round(3).tolist(),
        seconds=round(time.monotonic() - start, 2),
    )
    (out / "bake.json").write_text(json.dumps(meta))
    print(n, meta, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        bake(n)
