"""Known material point audit of the actual normal and point-map instruments."""

from time import monotonic
import argparse
import numpy as np
from correspond import BASE, ORDER, checksum, write, valid, read
from inspection.detail import metric, rms
from inspection.projection import unit
from raster import sample
from outline_run import calibration
from depth_check import stats
from depth_inputs import repeated
from meter102 import synthetic
from synthetic102 import key, SETS


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def bank(tag, mode, k, meta, tracks, camera):
    role = "grin" if mode in ("opposite", "close") else mode
    ref = role + "_" + k + ".npz"
    item = tracks["rows"][ref]
    if item["identity"] != meta["subject"]:
        raise ValueError("Check rig and camera")
    file = BASE / valid(tag) / ref
    if checksum(file) != item["sha"]:
        raise ValueError("Stale visibility")
    with np.load(file) as data:
        raw = dict(data)
    scale = meta["size"][0] / 768.0
    origin = np.asarray(meta["box"][:2]) + 0.5 * (scale - 1.0)
    affine = np.column_stack([np.eye(2) * scale, origin])
    normal, z, stamps = repeated(meta, camera, affine, (960, 768))
    xy = (raw["p"][:, :2] - origin) / scale
    a = unit(np.stack([sample(v, xy) for v in normal]))
    b = np.stack([sample(v, xy) for v in z])
    inside = (xy >= 2.0).all(1) & (xy < [765.0, 957.0]).all(1)
    possible = inside & raw["visible"] & (raw["ids"] > 0)
    ok = possible & np.isfinite(a).all((0, 2)) & np.isfinite(b).all(0)
    anchors = ok & raw["anchor"]
    truth = raw["p"][:, 2]
    shift = np.full(2, np.nan)
    if anchors.sum() >= 100:
        shift = np.median(b[:, anchors] - truth[anchors], axis=1)
    return dict(
        raw,
        possible=possible,
        ok=ok,
        measured=a,
        raw_depth=b,
        depth=b - shift[:, None],
        offset=[float(x) if np.isfinite(x) else None for x in shift],
        anchors=int(anchors.sum()),
        pins=stamps,
    )


def zones(raw, names):
    ids = raw["ids"]
    pairs = {}
    for i, k in enumerate(names, 1):
        pairs.setdefault(k.split(".")[0], []).append(i)
    for k, i in pairs.items():
        yield k, np.isin(ids, i)


def fidelity(raw, names):
    n = raw["measured"]
    avg = unit(n.sum(0))
    miss = angle(avg, raw["n"])
    repeat = angle(n[0], n[1])
    direct = angle(n[0], raw["n"])
    shifted = raw["depth"].mean(0) - raw["p"][:, 2]
    rows = {}
    for key, sel in zones(raw, names):
        ix = sel & raw["ok"]
        count = int((sel & raw["possible"]).sum())
        rows[key] = dict(
            possible=count,
            supported=int(ix.sum()),
            angle=stats(miss[ix]),
            direct=stats(direct[ix]),
            repeat=stats(repeat[ix]),
            depth=stats(abs(shifted[ix])),
            risk=int((ix & (miss > 15.0) & (repeat < 5.0)).sum()),
        )
    return dict(
        pins=raw["pins"], offset=raw["offset"], anchors=raw["anchors"], scores=rows
    )


def common(views):
    """Same surface, visibility and alignment support for every compared view."""
    first = next(iter(views.values()))
    if any(not np.array_equal(first["ids"], v["ids"]) for v in views.values()):
        raise ValueError("Check fixed topology")
    ok = np.logical_and.reduce([v["ok"] for v in views.values()])
    selected = ok & np.logical_and.reduce([v["anchor"] for v in views.values()])
    count = int(selected.sum())
    result = {}
    for k, v in views.items():
        depth = v["raw_depth"]
        z = v["p"][:, 2]
        offset = np.full(2, np.nan)
        if count >= 100:
            offset = np.median(depth[:, selected] - z[selected], axis=1)
        result[k] = dict(
            v,
            ok=ok,
            depth=depth - offset[:, None],
            anchors=count,
            offset=[float(d) if np.isfinite(d) else None for d in offset],
        )
    return result


def motion(first, last, names):
    if not np.array_equal(first["ids"], last["ids"]):
        raise ValueError("Not the same surface")
    ok = first["ok"] & last["ok"]
    obs_n = np.rad2deg(last["measured"] - first["measured"])
    dn = np.rad2deg(last["n"] - first["n"])
    obs_z = last["depth"] - first["depth"]
    dz = last["p"][:, 2] - first["p"][:, 2]
    rows = {}
    for k, sel in zones(first, names):
        idx = sel & ok
        res = dict(
            eligible=int((sel & first["possible"] & last["possible"]).sum()),
            count=int(idx.sum()),
        )
        for channel, a, b, floor in [
            ("direction", dn, obs_n, 1.5),
            ("range", dz, obs_z, 0.25),
        ]:
            if idx.sum() >= 20 and np.isfinite(b[:, idx]).all():
                x, y = b[:, idx]
                # metric's first argument is the source. Here the exact known
                # change supplies that role and the estimator is tested against it.
                r = metric(a[idx], 0.5 * (x + y), 0.5 * (x - y), floor)
                res[channel] = dict(
                    truth=r["observed"],
                    sensor=r["mesh"],
                    **{
                        z: r[z]
                        for z in ("error", "gain", "cosine", "noise", "amplitude")
                    }
                )
        rows[k] = res
    return rows


def run(tag, source="tracks1"):
    start = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    shots = synthetic()
    tracks = read(BASE / valid(source) / "tracks.json")
    cameras = calibration("origin2")[1]["individual"]
    results = {}
    for k in ORDER:
        views = {
            m: bank(source, m, k, shots[key(m, k)], tracks, cameras[k]) for m in SETS
        }
        names = tracks["areas"]
        rows = {m: fidelity(v, names) for m, v in views.items()}
        changes = {}
        for m in ("grin", "open", "opposite", "close"):
            src = "still" if m in ("grin", "open") else "grin"
            v = common({src: views[src], m: views[m]})
            changes[m] = motion(v[src], v[m], names)
        relative = common({m: views[m] for m in ("grin", "opposite", "close")})
        results[k] = dict(
            absolute=rows,
            changes=changes,
            matched={m: fidelity(v, names) for m, v in relative.items()},
        )
        for group in ("forehead", "lid", "malar", "lip", "upper", "tongue"):
            r = rows["grin"]["scores"][group]
            d = changes["grin"][group].get("direction", {})
            print(
                k,
                group,
                r["supported"],
                np.round(
                    [
                        a if a is not None else -1
                        for a in [r[b]["median"] for b in ("angle", "repeat", "depth")]
                        + [d.get("truth"), d.get("sensor"), d.get("cosine")]
                    ],
                    2,
                ),
                flush=True,
            )
    secs = round(monotonic() - start, 3)
    write(
        out / "audit.json",
        dict(
            source=checksum(BASE / source / "tracks.json"), seconds=secs, views=results
        ),
    )
    print(tag, secs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="tracks1")
    run(**vars(cli.parse_args()))
