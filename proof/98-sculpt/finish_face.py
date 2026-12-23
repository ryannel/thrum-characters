"""Preserve local contact under subdivision on a full body hierarchy."""

from aperture_probe import load
from harness.closure_band import finish
from harness.articulate import statistics
from harness.surface import ratio
from base import triangles, catmull
from target import HOME, write, digest
from oral import inside
import numpy as np
import argparse, shutil, time


def store(src, out, v, shapes, report, levels=2):
    out.mkdir(exist_ok=True, parents=True)
    for name in ["blink.npz", "joints.npz"]:
        shutil.copyfile(src / name, out / name)
    np.savez_compressed(out / "face.npz", **shapes)
    q = np.load(src / "level0.npz")["q"]
    for i in range(levels + 1):
        layer = f"level{i}.npz"
        data = np.load(src / layer)
        if i:
            op, q = catmull(len(v), q)
            diff = data["delta"]
            coarse = op @ v
            # Protect the recessed nostril return. Surface observations on the cheek
            # must not turn into inward relief on the thin interior wall.
            from scipy.spatial import cKDTree
            from conform import mirror
            from base import ramp

            mid = (v[317] + v[294]) * 0.5
            lobe = np.array([v[7086], v[mirror()[7086]]])
            entry = 0.38 * mid + 0.62 * lobe
            dist = cKDTree(entry).query(coarse)[0]
            diff = diff * ramp(0.005, 0.010, dist[:, None])
            v = coarse + diff
        else:
            q = data["q"]
            diff = v - data["v"] + data["delta"]
        if not np.array_equal(q, data["q"]):
            raise ValueError("Check hierarchy")
        np.savez(out / layer, q=q, v=v, delta=diff)
    report["source"] = {
        name: digest(src / name) for name in ["level0.npz", "face.npz", "blink.npz"]
    }
    write(out / "seal.json", report)


def globe_guard(v, q, eyes, shapes, margin=0.00016):
    from aperture_probe import Site
    from harness.socket import triangle_nearest
    from base import unit
    from scipy.spatial import cKDTree

    log = {}
    for side, (c, r) in eyes.items():
        local = Site(v, q, c, 40, 29, 25, (c, r))
        t = local.tri
        ix = local.ids
        pos = v[ix]
        support = local.op
        for key, d in shapes.items():
            if key.startswith("eyeBlink") or np.max(abs(d[ix])) < 0.00005:
                continue
            base = d[ix].copy()
            worst = 0.0
            for k in range(4):
                p = support @ (pos + d[ix])
                closest, bary = triangle_nearest((p[t] - c) / r)
                gap = margin - (np.linalg.norm(closest, axis=1) - 1) * r.min()
                if gap.max() < 0.000015:
                    break
                worst = max(worst, gap.max())
                a = gap > 0.00001
                distance, which = cKDTree(closest[a] * r + c).query(pos + d[ix])
                amount = np.exp(-0.5 * (distance / 0.0042) ** 2)
                step = (
                    unit(closest[a] / r)[which]
                    * (gap[a][which] * amount * 1.08)[:, None]
                )
                d[ix] += step
            if worst:
                log[side + " " + key] = round(
                    float(np.linalg.norm(d[ix] - base, axis=1).max() * 1e3), 4
                )
    return log


def run(source, label, dental=None):
    begin = time.monotonic()
    v, q, shapes, charts, eyes = load(source)
    raw = v.copy()
    rec = dict(changes=finish(v, q, shapes, charts, eyes))
    rec["sockets"] = globe_guard(v, q, eyes, shapes)
    print("sockets", rec["sockets"])
    print("reserve", rec["changes"], flush=True)
    rec["blink"] = statistics(v, q, shapes, eyes, charts)
    rec["minimum"] = float(ratio(raw, v, triangles(q)).min())
    print("area", rec["minimum"])
    dest = HOME / label
    rec["seconds"] = round(time.monotonic() - begin, 3)
    store(HOME / source, dest, v, shapes, rec)
    if dental:
        inside(dest, HOME / dental)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--dental")
    run(**vars(cli.parse_args()))
