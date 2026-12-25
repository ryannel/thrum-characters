"""Challenge the proposed near-side numbers, without reassigning a tooth."""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from correspond import REF, BASE, ORDER, checksum, write, valid, read
from inspection.ray_support import trace
from inspection.arch_bundle import archfit
from depth_inputs import read_split, mesh_split, estimated
from outline_run import calibration
from shared_camera import head, evidence
from archive101 import CACHE
from crown_contours import read_fit

SIDES = {"left": 1, "right": -1, "right45": -1}
TURNS = (-2, -1, 0, 1, 2)
ANGLES = (8, 12, 20)


def challenge(k, bank, cams, pivot):
    side = SIDES[k]
    labels = bank[k].ids * side
    core = (labels >= 1) & (labels <= 4)
    attempts = {}
    base = None
    for offset in TURNS:
        moved = labels.astype(int) + offset
        target = np.where(core, (moved - (moved <= 0)) * side, 0)
        record = replace(bank[k], ids=target)
        tr = trace(k, {**bank, k: record}, cams, pivot, step=0.25, stride=5)
        if base is None:
            base = tr.local
        if not len(base) or not np.array_equal(base, tr.local):
            raise ValueError("Check common samples")
        part = labels[tuple(tr.local.T[::-1])]
        votes = {}
        for degree in ANGLES:
            hit = tr.choose(degree).valid
            counts = [int(np.sum((part == j) & hit)) for j in range(1, 5)]
            votes[str(degree)] = dict(total=sum(counts), slots=counts)
        attempts[str(offset)] = votes
    result = dict(samples=len(base), scores=attempts)
    winner = []
    for degree in ANGLES:
        counts = [v[str(degree)]["total"] for v in attempts.values()]
        winner.append([i for i, n in zip(TURNS, counts) if n == max(counts)])
    result.update(best=winner, stable=all(a == [0] for a in winner))
    return result


def unshifted(book, arc, target):
    h = head(book, arc["focal"], arc["profile"])
    for mode in ("fit", "held", "head_only", "bite_only"):
        entry = read_fit(arc, target, mode)
        if mode == "held" and target in entry["teeth"]["errors"]:
            raise ValueError("Target should have been withheld")
        c = h.scene.lenses(np.asarray(entry["values"]))
        yield mode, c
    if target in arc["transfer"]:
        for name in ("with_bite", "combined"):
            choice = arc["transfer"][target][name]
            if name == "combined":
                cams = h.scene.lenses(np.asarray(choice["fit"]["values"]))
            else:
                x = np.array(arc["held"][target]["fit"]["values"]).copy()
                x[h.keys.index(target)] = choice["values"]
                cams = h.scene.lenses(x)
            yield "other_" + name, cams


def save(host, mode, k, bank, cams, pivot):
    t = challenge(k, bank, cams, pivot)
    host.setdefault(mode, {})[k] = t
    print(
        k, mode, [x["12"]["total"] for x in t["scores"].values()], t["best"], flush=True
    )


def run(tag, shared="commonfix1", gate=False):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    raw = CACHE / valid(shared) / "shared.json"
    arc = read(raw)
    book = evidence(**arc["inputs"])
    if book["receipts"] != arc["receipts"]:
        raise ValueError("Check camera fit")
    hold, obs, _, hashes = read_split()
    settings, cs = calibration("origin2")
    if checksum(raw) != settings["shared"]:
        raise ValueError("Check calibration")
    truth = cs["individual"]
    bench, pivot, _, sha = mesh_split(hold, truth)
    controls = {}
    photos = {}
    for mode in ("exact", "grin", "opposite", "close"):
        bank = bench if mode == "exact" else estimated(bench, truth, sha, mode)[0]
        for name in (cs if mode == "grin" else ["individual"]):
            for k in SIDES:
                save(controls, mode + "_" + name, k, bank, cs[name], pivot)
    for k in SIDES:
        for name, cam in [*cs.items(), *unshifted(book, arc, k)]:
            if name in cs:
                center = archfit(cam, obs)["M"]
            else:
                fit = arc["held"][k]["fit"] if name != "fit" else arc["fit"]
                if name == "head_only":
                    center = archfit(cam, {i: v for i, v in obs.items() if i != k})["M"]
                elif name == "bite_only":
                    center = np.asarray(arc["variants"][name]["tracks"]["M"])
                elif name == "other_combined":
                    center = np.asarray(
                        arc["transfer"][k]["combined"]["fit"]["tracks"]["M"]
                    )
                else:
                    center = np.asarray(fit["tracks"]["M"])
            save(photos, name, k, hold, cam, center)
    reasons = []
    for group, d in [("control", controls), ("photo", photos)]:
        for mode, views in d.items():
            for k, row in views.items():
                if not row["stable"]:
                    reasons.append([group, mode, k])
    sec = round(monotonic() - begin, 3)
    write(
        out / "audit.json",
        dict(
            images=hashes,
            reference=checksum(REF),
            asset=sha,
            calibration=settings["calibration"],
            shared=checksum(raw),
            controls=controls,
            photos=photos,
            holds=reasons,
            seconds=sec,
        ),
    )
    print(tag, len(reasons), sec, flush=True)
    if gate and reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--shared", default="commonfix1")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
