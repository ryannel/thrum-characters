"""Calibrate one static dental arch from mutually consistent exposed views."""

from dataclasses import asdict, replace
import argparse
from time import monotonic
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from cache100 import proof, valid
from target import HOME, read, write
from face_angles import observed, recorded
from harness.arch_form import ArchFit, crown_span, profile_depth
from harness.incisors import observe
from occlusion100 import cached, retarget, conflicts


def central(d):
    p = d["p"][0]
    tri = d["t"][d["r"] == 4]
    tri = tri[np.isin(tri[:, 0], d["high"])]
    ix, f = np.unique(tri, return_inverse=True)
    f = f.reshape(-1, 3)
    i, j = f.ravel(), np.roll(f, 1, 1).ravel()
    n, index = connected_components(
        coo_matrix((np.ones(len(i)), (i, j)), shape=(len(ix), len(ix))), directed=False
    )
    if n != 14:
        raise ValueError("Check upper arch topology")
    centers = np.array([p[ix[index == k]].mean(0) for k in range(n)])
    near = np.argsort(abs(centers[:, 0] - d["lip"][0]))[:2]
    return ix[np.isin(index, near)], ix


def measurements(d, label, sets):
    spec, raw, cams = recorded(label)
    front = cams["front"]
    p = d["p"][0].astype(float)
    central_ids, high = central(d)
    top = p[high]
    middle = p[central_ids]
    seam = d["lip"]
    mark = front.project(seam)[:2]
    evidence = {}
    widths = []
    moves = []
    heights = []
    for action, angles in sets.items():
        rows = observed(label, action, angles)
        obs = rows.get("front")
        if not obs:
            continue
        origin = np.array(obs["neutral"])[[13, 14]].mean(0)
        rgb = np.array(proof(obs["key"]))
        warp = np.array(obs["warp"])
        pitch = obs["pitch"]
        shift = np.array(obs["delta"])
        measured = observe(rgb, warp, np.array(obs["neutral"]), shift, pitch)
        result = {"front": measured, "sha": obs["sha"]}
        evidence[action] = result
        if not "upper" in measured:
            continue
        level = measured["upper"]["mm"]
        span = crown_span(rgb, warp, origin, pitch, level, shift[[13, 14], 0].mean())
        if span:
            widths.append(span["width"] / pitch)
            result["crown"] = span
            heights.append(level / pitch)
        for k in ("left", "right"):
            if k not in rows:
                continue
            row = rows[k]
            reading = profile_depth(
                np.array(proof(row["key"])),
                np.array(row["warp"]),
                cams[k],
                row["pitch"],
                seam,
                raw["limit"][294],
                top,
                k == "left",
            )
            result[k] = dict(sha=row["sha"], reading=reading)
            if reading is not None:
                moves.append(reading["advance"])
    if len(widths) < 1 or len(moves) < 2 or np.ptp(moves) > 5.0 or np.ptp(widths) > 10:
        raise ValueError(f"Insufficient coherent visible crowns {widths} {moves}")
    return (
        evidence,
        (np.median(widths), np.median(heights), np.median(moves)),
        middle,
        top,
        seam,
        front,
        mark,
    )


def calibrate(d, label, sets, tilt=0.68, depth=0.17):
    tick = monotonic()
    evidence, (w, h, advance), middle, top, seam, lens, origin = measurements(
        d, label, sets
    )
    bite = read(HOME / str(d["source"]) / "master.json")["bite"]
    pivot = (
        seam[0],
        np.percentile(middle[:, 1], 3.0),
        np.percentile(middle[:, 2], 96.0),
    )
    fit = ArchFit(
        origin=tuple(map(float, pivot)),
        advance=float(advance),
        spread=1.0,
        length=1.0,
        angle=-float(tilt * bite["tip"]),
        depth_scale=depth,
    )

    def front(fit):
        a = lens.project(middle + fit.change(middle))[:, :2] - origin
        width = 0.5 * np.ptp(a[:, 0])
        b = lens.project(top + fit.change(top))[:, :2] - origin
        height = np.percentile(b[abs(b[:, 0]) * float(1 / lens.focal) < 5.0, 1], 99.2)
        return float(width), float(height)

    def forward(fit):
        return np.percentile((top + fit.change(top))[:, 2], 99.5) - np.percentile(
            top[:, 2], 99.5
        )

    before = front(replace(fit, advance=0.0, angle=0.0, depth_scale=0.0))
    for _ in range(3):
        spread = brentq(lambda t: front(replace(fit, spread=t))[0] - w, 0.8, 1.25)
        fit = replace(fit, spread=spread, length=1.0 + 0.83 * (spread - 1.0))
        dy = brentq(lambda t: front(replace(fit, vertical=t))[1] - h, -5.0, 5.0)
        fit = replace(fit, vertical=dy)
        fit = replace(fit, advance=float(fit.advance + advance - forward(fit)))
    return fit, dict(
        inputs=evidence,
        fit=asdict(fit),
        master=str(d["source"]),
        sha=str(d["sha"]),
        targets=[float(w), float(h), float(advance)],
        before_px=before,
        after_px=front(fit),
        advance=float(forward(fit)),
        seconds=round(monotonic() - tick, 2),
    )


def rigid(d, fit):
    p = d["p"][0]
    idx = np.r_[d["high"], d["low"]]
    shift = np.zeros_like(p, dtype=float)
    shift[idx] = fit.change(p[idx])
    return retarget(d, shift)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", default="sockets1")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--label", required=True)
    cli.add_argument("--profiles", nargs="+", default=["smile"])
    cli.add_argument("--tilt", type=float, default=0.68)
    cli.add_argument("--depth", type=float, default=0.17)
    a = cli.parse_args()
    d = cached(a.sources, 0)
    sets = {"bite": ["front"], "smile": ["front"]}
    for k in a.profiles:
        sets[k] = ["front", "left", "right"] if k == "smile" else ["front", "left"]
    fit, report = calibrate(d, a.records, sets, a.tilt, a.depth)
    print(fit, report["before_px"], report["after_px"], flush=True)
    result = rigid(d, fit)
    report["raw_contacts"] = conflicts(
        d, result, selected=[k for k in d["names"] if not k.startswith("Detail ")]
    )
    write(HOME / valid(a.label) / "arch.json", report)
    print(
        len(report["raw_contacts"]),
        list(report["raw_contacts"].items())[:3],
        report["seconds"],
    )
