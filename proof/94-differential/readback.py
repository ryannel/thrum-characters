"""Evaluate the geometry, the naive composite and the re-based residual after export."""

from fields import CACHE, ROOT, grid, relief
from relief_map import frame
from audit import embedded
from base import unit
from raster import interp, raster, sample
import numpy as np
import json, sys, time


def read(n, src, tmp, mask):
    tmp.mkdir(exist_ok=True)
    xyz, nrm, tan, uv, tri = frame(n, src, tmp)
    hit, b, _ = raster(np.c_[grid(xyz), xyz[:, 2]], tri, 850, 1130)
    if np.any(hit[mask] < 0):
        raise ValueError("Evaluation region not covered")

    def at(a):
        return interp(a, tri, hit[mask], b[mask])

    normal = unit(at(nrm))
    tangent = at(tan)
    t = unit(tangent[:, :3] - normal * (tangent[:, :3] * normal).sum(1, keepdims=True))
    bit = np.cross(normal, t) * np.sign(tangent[:, 3:])
    img = embedded(src / "roundtrip.glb")
    ns = sample(img, at(uv) * img.shape[0] - 0.5)
    shade = unit(ns[:, 0:1] * t + ns[:, 1:2] * bit + ns[:, 2:] * normal)
    return normal, shade


def run(n):
    start = time.monotonic()
    out = CACHE / n
    data = np.load(relief.CACHE / n / "trial.npz")
    m = data["weight"] > 0.68
    control, previous = read(n, ROOT / ".cache/groom93" / n, out / "control", m)
    before, double = read(n, out / "combined", out / "stacked", m)
    sculpt, rebase = read(n, out, out / "reloaded", m)
    np.testing.assert_array_equal(before, sculpt)
    np.testing.assert_array_equal(
        np.load(out / "front-only.npz")["front"], np.load(out / "cage.npz")["front"]
    )
    if (out / "tri.bin").read_bytes() != (out / "reloaded/tri.bin").read_bytes():
        raise ValueError("Triangle order changed")
    # Blender rounds components to 1e-4. Keep the 90 tolerance for a
    # tangent crossing that rounding boundary, and exact UV and chirality.
    a, b = [
        np.fromfile(p / "frame.bin", "<f4").reshape(-1, 12)
        for p in (out, out / "reloaded")
    ]
    np.testing.assert_array_equal(a[:, np.r_[0:6, 9:12]], b[:, np.r_[0:6, 9:12]])
    np.testing.assert_allclose(a[:, 6:9], b[:, 6:9], rtol=0, atol=0.0002)
    scores = {"maxTangentChange": float(abs(a - b).max())}
    for side in ("left45", "right45"):
        target, valid = relief.witness(n, side, data["control"])
        sel = valid[m]
        scores[side] = {"count": int(sel.sum())}
        for key, a in dict(
            control=control,
            sculpt=sculpt,
            previous=previous,
            double=double,
            rebase=rebase,
        ).items():
            angle = np.rad2deg(
                np.arccos(np.clip((a[sel] * target[m][sel]).sum(1), -1, 1))
            )
            scores[side][key] = np.round(
                [angle.mean(), np.percentile(angle, 95)], 3
            ).tolist()
    scores["seconds"] = round(time.monotonic() - start, 2)
    (out / "readback.json").write_text(json.dumps(scores, indent=2))
    print(n, scores, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
