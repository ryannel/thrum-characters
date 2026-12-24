"""Compare a dental-arc prior with triangulated lip motion. Development cameras only."""

import argparse
from time import monotonic
import numpy as np
from oral_contact import Guard
from perform_views import Face
from lip_rings import BOOTH
from archive101 import CACHE
from mouth import measured, GROUPS
from inspection.visibility import infer
from inspection.records import checksum
from cast101 import sources
from cache100 import valid, read
from base import ramp
from harness.labial_motion import Outline, projectlip
from installed import prepare


def target(k, src, records, entries):
    """Validate each cached photograph and the scores it produced."""
    shots = []
    pins = {}
    for s in sources([k], records):
        prob, sup, sha = measured(src, entries, s)
        a = infer(prob, GROUPS["opening"], sup.shape, sup)
        if a.split_dice <= 0.77 or a.likely.sum() * s.plane.step**2 <= 20.0:
            continue
        obs = Outline(s, a)
        if obs.primary or obs.profile or obs.side != 0:
            shots.append(obs)
            pins[s.bearing] = dict(image=s.source, reading=sha)
    return shots, pins


def prior(f, S, A):
    """Fixed development control. It does not read the photographs."""

    def arc(v, shift, extra, taper, drag, lower, back, cz=36.0, r0=23.0):
        off = f.seam - [0.0, 0.0, cz]
        q = v - off
        x, y, z = q.T
        radial = np.hypot(x, z)
        a = np.arctan2(abs(x), z)
        region = (
            ramp(29, 12, y)
            * ramp(-51, -17, y)
            * ramp(0, 21, radial)
            * ramp(65, 40, radial)
            * ramp(2.84, 1.55, a)
        )
        b = ramp(0.12, 1.39, a)
        theta = a + region * b * shift
        ease = ramp(15.0, 25.0, radial) * ramp(0.0, 0.66, a)
        pinch = taper * ramp(r0 + 4, r0 + 14, radial)
        d = region * (
            extra * ease - pinch - back * ramp(0.75, 0.0, a) * ramp(30.0, 36.0, radial)
        )
        r = radial + d
        dy = region * (
            drag * ramp(0.66, 1.43, a) + lower * ramp(4, -8, y) * ramp(1.48, 0.65, a)
        )
        return off + np.c_[r * np.sin(theta) * np.sign(x), y + dy, r * np.cos(theta)]

    def vowel(A):
        x, y, z = (A - f.seam).T
        s = (
            ramp(-58, -25, z)
            * ramp(19, 1, y)
            * ramp(-42, -23, y)
            * ramp(43, 19, abs(x))
        )
        dx = -3.6 * np.tanh(x / 15.0)
        dz = -1.85 - 4 * ramp(9, 24, abs(x))
        dy = 1.9 * ramp(-15, -27, y) - 1.4 * ramp(-11, 0, y)
        return A + s[:, None] * np.c_[dx, dy, dz]

    return np.stack([arc(S, 0.447, 1.5, 6.45, 1.6, 0.4, 1.4), vowel(A)]) - np.stack(
        [S, A]
    )


def fit(master, label, method="measured", records="angles", source="headoral2"):
    start = monotonic()
    prepare(master, label, "travel")
    f = Face(master, records)
    g = Guard(f, ["smile", "aa"])
    provenance = dict(method=method)
    if method == "arc":
        goal = prior(f, *g.v)
        samples = [("smile", "aa", a) for a in (0.33, 0.66)] + [("aa", "bite", 0.55)]
        iterations = 380
    else:
        directory = CACHE / valid(source)
        entries = read(directory / "probes.json")
        if (
            checksum(CACHE / valid(entries["model"]) / "receipt.json")
            != entries["calibration"]
        ):
            raise ValueError("Check readout")
        cues, pins = zip(*(target(k, directory, records, entries) for k in g.keys))
        provenance.update(
            records=records,
            evidence=dict(zip(g.keys, pins)),
            source=source,
            calibration=entries["calibration"],
        )
        goal = np.stack(
            [
                projectlip(f, np.asarray(BOOTH), v, shots, full=1.2)
                for v, shots in zip(g.v, cues)
            ]
        )
        samples = [("smile", "aa", a) for a in (0.28, 0.55, 0.78)] + [
            ("aa", "bite", 0.55),
            ("rest", "smile", 0.51),
            ("sad", "smile", 0.5),
            ("rest", "aa", 0.53),
        ]
        iterations = 440
    initial = g.solve(goal)
    provenance["independent_contacts"] = g.test(initial)
    g.prepare(initial, samples)
    provenance["samples"] = samples
    d = g.solve(goal, iterations, initial)
    if g.test(d):
        raise ValueError("Probe did not clear the transition bank")
    g.store(d, label, provenance, start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--method", choices=("arc", "measured"), default="measured")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--source", default="headoral2")
    fit(**vars(cli.parse_args()))
