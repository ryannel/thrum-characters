"""An upper dental check on lenses estimated from the neutral, with a known control."""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from neutral104 import (
    read,
    OUT,
    IMAGES,
    valid,
    checksum,
    write,
    Lens,
    calibration,
)
from registered import performance
from arch_control import take, shift
from seam_control import control
from source_geometry import points
from inspection.crown_address import crown_ids
from inspection.arch_bundle import projected, archfit, summary
from inspection.ray_consistency import Bundle, Track


def cameras(meta):
    return {
        k: Lens(
            **{
                attr: np.asarray(p) if attr in ["R", "origin", "size", "center"] else p
                for attr, p in c.items()
            }
        )
        for k, c in meta["cameras"].items()
    }


def independently(cams, observed):
    ids = set(t for m in observed.values() for t in m)
    out = {}
    for site in ids:
        tracks = {
            k: Track(cams[k], v[site], 1.0) for k, v in observed.items() if site in v
        }
        if len(tracks) >= 2:
            out[site] = Bundle(tracks, np.zeros(3), radius=150.0).fit()
    return out


def evaluate(cams, marks):
    # Training as well as predictions are conditional on fixed cameras.
    results = {}
    for desc, func in (("flexible", independently), ("curve", archfit)):
        try:
            track = func(cams, marks)
        except ValueError as exc:
            results[desc] = dict(rejected=str(exc))
            continue
        direct = projected(cams, track, marks)
        missing = {}
        for k, r in marks.items():
            others = {v: g for v, g in marks.items() if v != k}
            try:
                candidate = func(cams, others)
            except ValueError:
                missing[k] = {}
                continue
            missing[k] = projected(cams, candidate, {k: r})["errors"][k]
        held = summary(v for d in missing.values() for v in d.values())
        results[desc] = dict(
            direct,
            xyz={j: p.tolist() for j, p in track.items()},
            omitted=missing,
            held=held,
        )
    return results


def test(tag, data, cams, pivot):
    local = {k: replace(c, origin=c.origin - pivot) for k, c in cams.items()}
    row = {}
    for side in ("base", "left", "right"):
        try:
            measurements = data if side == "base" else shift(data, side)
        except ValueError:
            continue
        row[side] = evaluate(local, measurements)

    def loss(a):
        return a.get("total", {}).get("rms")

    res = row["base"]["flexible"]
    arch = [loss(item["curve"]) or -1.0 for item in row.values()]
    print(
        tag,
        "free",
        round(loss(res), 2),
        "curve",
        np.round(arch, 2),
        "held",
        res["held"]["n"],
        round(res["held"].get("rms", -1.0), 2),
        flush=True,
    )
    return row


def known(target):
    pose = next(performance("contour3", ["smile"], 2))[1]
    sel = pose.part == 5
    t = pose.tri[sel]
    label = crown_ids(pose)[sel]
    v = pose.action
    if np.max(abs(v[t] - pose.neutral[t])) > 0.003:
        raise ValueError("Check upper arch")
    sites = control(v, t, label)
    pivot = np.mean(list(sites.values()), 0)
    info, cal = calibration("origin2")
    truth = cal["individual"]
    exact, edges = {}, {}
    for k, c in truth.items():
        contacts, _, _ = take(c, v, t, label, pivot, 3)
        exact[k] = {j: c.project(sites[j])[:2] for j in target[k]}
        edges[k] = {j: contacts[j] for j in target[k] if j in contacts}
        print(k, "Missing", sorted(set(target[k]) - edges[k].keys()))
    return edges, exact, pivot, pose.sha


def run(tag, source="sourcegeo1", lenses=False):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    path = IMAGES / valid(source) / "network.json"
    net = read(path)
    if read(IMAGES / valid(net["capture"]) / "capture.json")["split"] != "fit" or net[
        "registration"
    ] != checksum(IMAGES / valid(net["skull"]) / "pairs.json"):
        raise ValueError("Check input split or registered images")
    data = points(net["photos"], "head", "smile")
    impressions, ideal, pivot, sha = known(data)
    _, cal = calibration("origin2")
    configurations = {
        "instrument": [
            "knownx2",
            "hingea1",
            "mixeda2",
            "mixeda4",
            "orbita1",
            "orbita2",
            "orbita3",
            "orbita4",
        ],
        "photo": [
            "devcam1",
            "devraw1",
            "devraw3",
            "glass1",
            "glass2",
            "glass3",
            "glass4",
            "glass5",
        ],
    }
    if lenses:
        configurations = {}
        for kind, prefix in (("instrument", "derive"), ("photo", "inspect")):
            configurations[kind] = []
            for n in (1, 2):
                pack = read(OUT / f"{prefix}{n}" / "table.json")
                for name, cfg in pack["cases"].items():
                    if checksum(OUT / valid(name) / "neutral.json") != cfg["proof"]:
                        raise ValueError("Check lens replay")
                    configurations[kind].append(name)
    sources = {}
    rows = {}
    for kind, tables in (
        ("instrument", dict(contacts=impressions, material=ideal)),
        ("photo", dict(smile=data)),
    ):
        starts = {key: cal[key] for key in ["recorded", "individual"]}
        for name in configurations[kind]:
            doc = OUT / name / "neutral.json"
            meta = read(doc)
            if meta["inputs"]["mode"] != kind or meta["inputs"]["settings"] != checksum(
                IMAGES / "origin2" / "placement.json"
            ):
                raise ValueError("Different capture")
            if kind == "instrument" and meta["inputs"]["sha"] != sha:
                raise ValueError("Different control")
            if kind == "photo":
                for k, s in meta["inputs"]["sources"].items():
                    if (
                        s["source"]
                        != read(IMAGES / valid(net["skull"]) / "pairs.json")["pairs"][
                            k
                        ]["tests"]["neutral"]["live_sha"]
                    ):
                        raise ValueError("Mismatched neutral photo")
            sources[name] = checksum(doc)
            starts[name] = cameras(meta)
        for label, obs in tables.items():
            print(label, flush=True)
            rows[label] = {
                name: test(name, obs, cams, pivot) for name, cams in starts.items()
            }
    write(
        out / "arch.json",
        dict(
            files=sources,
            target=checksum(path),
            control=sha,
            pivot=pivot.tolist(),
            reports=rows,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--lenses", action="store_true")
    run(**vars(cli.parse_args()))
