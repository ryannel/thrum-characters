"""What does camera calibration on the neutral head predict at the mouth?"""

from time import monotonic
import argparse
import numpy as np
from correspond import ROOT, BASE, ORDER, REF, checksum, valid, read, write
from ray_tracks import area, anchors, reference
from paths102 import Photos
from inspection.dense_match import sample
from inspection.ray_motion import support
from inspection.bearing_fit import calibrate, measure
from inspection.arch_bundle import archfit, projected
from source_geometry import points
from known import extended
from outline_run import calibration
from truth102 import Rig
from arch_control import take

MODES = ("individual", "combined", "recorded")
NAMES = (*ORDER, "left45")
NET = ROOT / ".cache/review101/sourcegeo1/network.json"


def inputs(actor, reg, repeat=None, tol=6.0):
    bank = {}
    removed = {}
    counts = {}
    for a, b in actor.pairs:
        m = actor.track(a, b)
        p, q = m.p, m.q
        accept = (sample(reg[a], p) > 0.95) & (sample(reg[b], q) > 0.95) & m.keep()
        if repeat is not None:
            f = repeat.track(a, b)
            if (
                actor.sample[:2] != repeat.sample[:2]
                or actor.sample[2]
                or not repeat.sample[2]
            ):
                raise ValueError("Check repetition")
            accept &= f.keep() & (np.linalg.norm(m.q - f.q, axis=1) < tol)
        ids = m.sparse(accept, 34)
        cells = np.floor(p[ids] / 160.0).astype(int)
        test = (cells[:, 0] + 3 * cells[:, 1]) % 4 == 0
        bank[a, b] = (p[ids[~test]], q[ids[~test]])
        removed[a, b] = (p[ids[test]], q[ids[test]])
        counts[a + "_" + b] = [int(sum(~test)), int(sum(test))]
    return bank, removed, counts


def coverage(bank, sites):
    return {
        a + "_" + b: [support(p, sites[a]), support(q, sites[b])]
        for (a, b), (p, q) in bank.items()
    }


def predicted(cams, bank, held, dental, exact):
    result = {}
    for k, data in (("train", bank), ("held", held), ("material", exact)):
        rows = {}
        for (a, b), (p, q) in data.items():
            if len(p):
                rows[a + "_" + b] = measure(cams[a], cams[b], p, q)
        if rows:

            def dist(x):
                return np.quantile(abs(x), [0.5, 0.9]).tolist()

            result[k] = dict(
                pooled=dist(np.vstack(list(rows.values()))),
                pairs={a: dist(r) for a, r in rows.items()},
            )
    c = {k: cams[k] for k in ORDER}
    for key, obs in dental.items():
        result[key] = projected(c, archfit(c, obs), obs)["total"]
    return result


def known_evidence():
    # The moving target and neutral share camera placement and upper teeth.
    r = Rig("clay2")
    t = r.t[r.part == 5]
    high = r.slot[r.part == 5]
    xyz = np.array([r.v[t[high == i].ravel()].mean(0) for i in (-1, 1)]).mean(0)
    d = {
        k: take(cam, r.v, t, high, xyz, 2)[0] for k, cam in r.cams.items() if k in ORDER
    }
    material = r.v[np.unique(t)][::29]
    proj = {k: r.cams[k].project(material)[:, :2] for k in ORDER}
    samples = {
        (a, b): (proj[a], proj[b]) for i, a in enumerate(ORDER) for b in ORDER[:i]
    }
    return dict(seams=d), samples


def encode(cams):
    return {
        k: {name: np.asarray(u).tolist() for name, u in vars(v).items()}
        for k, v in cams.items()
    }


def decode(cams):
    from harness.stage import Lens

    return {
        k: Lens(
            **{
                attr: np.asarray(v) if attr in ("size", "origin", "center", "R") else v
                for attr, v in q.items()
            }
        )
        for k, q in cams.items()
    }


def run(label):
    start = monotonic()
    out = BASE / valid(label)
    out.mkdir()
    info, cals = calibration("origin2")
    head = {}
    lower = {}
    sites = {}
    for k in NAMES:
        mask, t = anchors(reference(k) if k != "left45" else "cleft45")
        head[k] = mask.astype("B")
        lower[k] = area(k, omit_mouth=True)
        sites[k] = t
    net = read(NET)
    if net["skull"] != "skullcheck3":
        raise ValueError("Check source registration")
    record = {}
    for source in ("calm2", "neutral"):
        if source == "neutral":
            dental = {a: points(net["photos"], "head", a) for a in ("smile", "bite")}
            exact = {}
        else:
            dental, exact = known_evidence()
        actor = Photos("field1", source, True)
        mirror = Photos("flip1", source, True)
        data = {}
        for region, mask in [("upper", head), ("head", lower)]:
            for repeated in (False, True):
                key = region + ("_twice" if repeated else "")
                bank, held, counts = inputs(actor, mask, mirror if repeated else None)
                row = dict(counts=counts, coverage=coverage(bank, sites), trials={})
                for mode in MODES:
                    c = extended(cals[mode])
                    before = predicted(c, bank, held, dental, exact)
                    try:
                        solved, params = calibrate(c, bank)
                    except ValueError as ex:
                        row["trials"][mode] = dict(before=before, failed=str(ex))
                        print(source, key, mode, ex)
                        continue
                    after = predicted(solved, bank, held, dental, exact)
                    row["trials"][mode] = dict(
                        before=before,
                        after=after,
                        cameras=encode(solved),
                        change=params,
                    )
                    for k, u in decode(encode(solved)).items():
                        np.testing.assert_allclose(u.R, solved[k].R, rtol=0.0, atol=0.0)
                    print(
                        source,
                        key,
                        mode,
                        np.round(
                            [before["held"]["pooled"][0], after["held"]["pooled"][0]], 2
                        ),
                        np.round(
                            (
                                after["material"]["pooled"]
                                if exact
                                else [after["smile"]["rms"], after["bite"]["rms"]]
                            ),
                            2,
                        ),
                    )
                data[key] = row
        record[source] = dict(
            tests=data, base=actor.fingerprints, mirror=mirror.fingerprints
        )
    write(
        out / "prediction.json",
        dict(
            inputs=dict(
                registration=checksum(REF),
                network=checksum(NET),
                calibration=checksum(ROOT / ".cache/review101/origin2/placement.json"),
            ),
            seconds=round(monotonic() - start, 2),
            cases=record,
        ),
    )
    print(label, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    run(**vars(cli.parse_args()))
