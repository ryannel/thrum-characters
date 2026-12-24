"""Reproduce the two-pass aperture experiment on a cached rig.

The fixed development jaw setting is an ablation, not a recovered measurement.
Use the same settings across actors and prove transfer separately.
"""

import argparse
from time import monotonic
import numpy as np
from scipy import sparse
from conform import islands
from interior import components
from installed import prepare
from travel import (
    Outline,
    Face,
    BOOTH,
    Guard,
    valid,
    read,
    checksum,
    CACHE,
    projectlip,
    measured,
    sources,
    infer,
    GROUPS,
)
from oral_contact import gather
from harness.aperture import Cone, aperture_planes
from harness.sliding_contact import separate


ACTIONS = ("smile", "aa")
SAMPLES = [("smile", "aa", a) for a in (0.28, 0.55, 0.78)] + [
    ("aa", "bite", 0.55),
    ("rest", "smile", 0.51),
    ("sad", "smile", 0.5),
    ("rest", "aa", 0.53),
]
REFINE = [("smile", "aa", a) for a in (0.25, 0.5, 0.75)] + SAMPLES[3:]


def observe(source, records):
    directory = CACHE / valid(source)
    entries = read(directory / "probes.json")
    if (
        checksum(CACHE / valid(entries["model"]) / "receipt.json")
        != entries["calibration"]
    ):
        raise ValueError("Check calibration")
    proof = {}
    outlines = []
    cones = []
    for k in ACTIONS:
        cues = []
        walls = []
        log = proof[k] = {}
        for shot in sources([k], records):
            prob, sup, sha = measured(directory, entries, shot)
            hole = infer(prob, GROUPS["opening"], sup.shape, sup)
            size = hole.likely.sum() * shot.plane.step**2
            row = log[shot.bearing] = dict(
                image=shot.source,
                reading=sha,
                area=float(size),
                agreement=float(hole.split_dice),
                cone=False,
                outline=False,
            )
            if hole.split_dice > 0.74 and size > 18.0:
                walls.append(Cone(shot, hole))
                row["cone"] = True
            if hole.split_dice > 0.77 and size > 20.0:
                cue = Outline(shot, hole)
                if cue.primary or cue.profile or cue.side != 0:
                    cues.append(cue)
                    row["outline"] = True
        cones.append(walls)
        outlines.append(cues)
    stats = dict(
        source=source,
        records=records,
        evidence=proof,
        calibration=entries["calibration"],
    )
    return stats, outlines, cones


def cut_endpoints(g, d):
    f = g.f
    for i, (p, di) in enumerate(zip(g.p, d, strict=True)):
        q = p.copy()
        q[: len(di)] += di
        hits, pairs = components(q, f.t, f.r)
        if not hits:
            continue
        contacts = pairs[(f.r[pairs] == 0).any(1)]
        if not len(contacts):
            raise ValueError("Hard tissue interference")
        g.bounds.append(
            separate(p, f.t, contacts, g.mobile).combination(np.eye(len(d))[i])
        )


def follow(g, cones, goal, initial, *, refine=False, final=False):
    q, _, isl = islands()
    lining = np.unique(q[isl == 1])
    blend = 0.25 if final else 0.45 if refine else 0.55
    gain = 0.70 if final else 0.72 if refine else 0.78
    now = initial.copy()
    for _ in range(3 if final else 4):
        rows, b = zip(
            *(
                aperture_planes(
                    g.f,
                    i,
                    g,
                    now,
                    c,
                    np.asarray(BOOTH),
                    lining,
                    gain=gain,
                    refine=refine,
                )
                for i, c in enumerate(cones)
            )
        )
        more = sparse.block_diag(rows, format="csr"), np.concatenate(b)
        data = blend * goal + (1.0 - blend) * now
        now = g.solve(
            data,
            460,
            now,
            extra=more,
            limit=0.43 if refine else 0.716,
            penalty=(35.0, 24.0),
        )
        if final:
            g.test(now, cut=True)
        else:
            cut_endpoints(g, now)
    return now


def fit(
    master, label, *, source="headoral2", records="angles", stage="opening", jaw=0.206
):
    tick = monotonic()
    refine = stage == "refine"
    kind = "uncover" if refine else "travel"
    prepare(master, label, kind)
    f = Face(master, records)
    receipt, outlines, cones = observe(source, records)
    receipt.update(stage=stage)
    jaw_values = {}
    if not refine:
        prior = {k: gather(f, k)[0] for k in ACTIONS}
        if not 0.0 <= jaw <= 0.55:
            raise ValueError("Check smile jaw amount")
        jaw_values["smile"] = jaw
        receipt.update(
            previous_jaw=float(f.rec["actions"]["smile"]["controls"]["jawOpen"]),
            jaw=jaw,
        )
        f.rec["actions"]["smile"]["controls"]["jawOpen"] = jaw
    g = Guard(f, list(ACTIONS))
    if not refine:
        goal = np.stack(
            [
                projectlip(
                    f,
                    np.asarray(BOOTH),
                    v,
                    c,
                    press=0.69,
                    full=2.15,
                    prior_shape=prior[k],
                )
                for k, v, c in zip(ACTIONS, g.v, outlines, strict=True)
            ]
        )
        z = g.solve(goal)
        g.prepare(z, SAMPLES)
        cut_endpoints(g, z)
        z = g.solve(goal, 540, z, limit=0.646, penalty=(20.0, 9.0))
        if stage == "opening":
            receipt["initial"] = g.history
            g = Guard(f, list(ACTIONS))
            g.prepare(z, SAMPLES)
            z = follow(g, cones, goal, z)
    else:
        goal = np.zeros_like(g.v)
        g.prepare(goal, REFINE)
        z = follow(g, cones, goal, goal, refine=True)
        receipt["initial"] = g.history
        g = Guard(f, list(ACTIONS))
        g.prepare(z, SAMPLES)
        receipt["before_cuts"] = g.test(z, cut=True)
        z = follow(g, cones, goal, z, refine=True, final=True)
    if g.test(z):
        raise ValueError("Residual cage contacts")
    g.store(z, label, receipt, tick, kind=kind, jaw=jaw_values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--source", default="headoral2")
    cli.add_argument("--records", default="angles")
    cli.add_argument(
        "--stage", choices=["initialize", "opening", "refine"], default="opening"
    )
    cli.add_argument("--jaw", type=float, default=0.206)
    fit(**vars(cli.parse_args()))
