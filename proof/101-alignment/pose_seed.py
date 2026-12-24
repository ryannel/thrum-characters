"""Calibrate control responses and pose evidence before solving a still.

The initial pose is computed from neutral and observations. No action
recipes or previous expression-specific sculpt keys are used to choose it.
"""

import argparse
from time import monotonic
import numpy as np
from PIL import Image
from archive101 import CACHE
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from cast101 import sources
from targets100 import source
from face_angles import observed
from perform_views import Face
from perform import change
from interior import components
from lip_rings import BOOTH
from inspection.records import checksum
from inspection.visibility import infer
from harness.performance import basis, solve
from harness.articulation_guess import responses, JawSamples, clean_seed
from mouth import measured, GROUPS
from windows import frame, sheet

ACTIONS = ("smile", "aa", "ee", "bite", "labial", "oo")


def plates(action, records="angles", sensor="headoral2"):
    root = CACHE / valid(sensor)
    entry = read(root / "probes.json")
    if (
        checksum(CACHE / valid(entry["model"]) / "receipt.json") != entry["calibration"]
        or entry["actor"] != SUBJECT.stem.lower()
    ):
        raise ValueError("Check mouth calibration")
    for s in sources([action], records):
        prob, support, sha = measured(root, entry, s)
        g = {k: infer(prob, c, support.shape, support) for k, c in GROUPS.items()}
        g["whole"] = infer(prob, (1, 2, 3, 4, 5, 6, 7), support.shape, support)
        yield s, g, sha


def prior_fields(k, records, names):
    row = observed(records, k, ["front"])["front"]
    _, _, live = source(row["key"])
    _, _, base = source(row["ref"])
    prior = np.array([max(live.get(kk, 0) - base.get(kk, 0), 0.0) for kk in names])
    return row, prior, np.array(row["delta"])


def parts(f):
    mat = np.array([1, 2, 3, 4, 5, 7, 8], dtype=np.uint8)[f.r]
    moving = (
        np.linalg.norm(change(f.keys, {"jawOpen": 1.0}) - change(f.keys, {}), axis=1)
        > 0.05
    )
    mat[(f.r == 4) & moving[f.t[:, 0]]] = 6
    return mat


class Capture:
    def __init__(
        self, master, records="angles", sensor="headoral2", profile=None, incisors=False
    ):
        self.profile = profile
        self.incisors = incisors
        self.master = valid(master)
        self.records = records
        self.sensor = sensor
        self.sha = digest(HOME / master / SUBJECT.blend)
        if read(HOME / master / "master.json")["sha256"] != self.sha:
            raise ValueError("Master changed")
        self.f = f = Face(master, records)
        self.n = len(f.rest)
        self.channels = f.d["names"].tolist()
        self.part = parts(f)
        rest, fields = responses(self.evaluate, self.channels, self.n)
        self.live = dict(f.d, v=rest, limit=f.L @ rest, fields=fields)
        self.jaw = JawSamples.measured(self.evaluate, f.t, self.part)

    def evaluate(self, state):
        return change(self.f.keys, state) + self.f.origin

    def contacts(self, p):
        return components(p, self.f.t, self.f.r)[0]

    def error(self, vertices, bank, row):
        n = self.n
        f = self.f

        def screen(v):
            return f.front.project(bank.sample(f.L @ v[:n]))[:, :2]

        return bank.error(
            (screen(vertices) - screen(self.live["v"])) * row["pitch"]
            - bank.target(np.array(row["delta"]))
        )

    def fit(self, action):
        row, prior, obs = prior_fields(action, self.records, self.channels)
        shots = list(plates(action, self.records, self.sensor))
        f = self.f
        if self.profile:
            from profile_check import adjusted, lenses

            cams = lenses(self.profile, self.records)
            shots = [(adjusted(s, cams, self.records), g, sha) for s, g, sha in shots]
        cases = {}
        poses = []
        for name, data in [("raw", f.d), ("live", self.live), ("arch", self.live)]:
            guide = {}
            if name == "arch":
                jaw = self.jaw.estimate(
                    [(s, g) for s, g, _ in shots],
                    cases["live"]["controls"].get("jawOpen", 0.0),
                )
                if self.incisors:
                    from harness.tooth_window import estimate

                    upper = self.part[np.isin(self.part, [5, 6, 8])] == 5
                    fit = estimate([(s, g) for s, g, _ in shots], self.jaw, upper, jaw)
                    fit["area"] = jaw
                    jaw = fit
                if jaw["used"] or (self.incisors and jaw["area"]["used"]):
                    guide["jawOpen"] = jaw["jaw"]
            model = basis(data, f.front)
            record = solve(data, f.front, model, obs, prior, guide=guide)
            state = record["controls"]
            p = self.evaluate(state)
            guess = self.live["v"] + np.einsum(
                "i,ijk->jk", [state.get(k, 0.0) for k in self.channels], data["fields"]
            )
            diff = p[: self.n] - guess
            record.update(
                real=self.error(p, model[0], row),
                lip_peak=float(np.max(abs(diff[np.array(BOOTH)]))),
                peak=float(np.max(abs(diff))),
                contacts=self.contacts(p),
            )
            cases[name] = record
            poses.append(p)
        safe, p, steps = clean_seed(state, self.evaluate, self.contacts)
        cases["start"] = dict(
            controls=safe, steps=steps, real=self.error(p, model[0], row)
        )
        print(
            action,
            "jaw",
            round(jaw["jaw"], 4),
            "from",
            jaw["used"],
            "views",
            "start",
            steps[-1]["scale"],
            "lip rms",
            *[cases[k]["real"]["lip"] for k in cases]
        )
        receipts = {s.bearing: dict(sensor=sha, image=s.source) for s, _, sha in shots}
        return shots, poses + [p], dict(cases=cases, measurements=receipts, jaw=jaw)


def run(
    master,
    label,
    actions=ACTIONS,
    *,
    records="angles",
    sensor="headoral2",
    profile=None,
    incisors=False
):
    start = monotonic()
    path = CACHE / valid(label)
    path.mkdir()
    capture = Capture(master, records, sensor, profile, incisors)
    book = dict(
        master=master, prior=capture.sha, actions={}, records=records, sensor=sensor
    )
    if incisors:
        book["incisors"] = True
    if profile:
        book.update(
            profile=valid(profile), calibration=checksum(CACHE / profile / "trial.json")
        )
    f = capture.f
    rows = []
    for k in actions:
        shots, poses, result = capture.fit(k)
        book["actions"][k] = result
        write(path / "initial.json", book)
        for s, _, _ in shots:
            if s.bearing not in ("front", "right45"):
                continue
            columns = [Image.fromarray(s.rgb)]
            for pose in poses:
                v = pose.copy()
                v[: capture.n] = f.L @ v[: capture.n]
                columns.append(frame(s.plane, s.camera, v, f.t, capture.part, -41))
            rows.append(
                (k + "  " + s.bearing, [c.crop((32, 59, 568, 351)) for c in columns])
            )
    for i in range(0, len(rows), 6):
        sheet(
            label + str(i),
            [
                "Photo",
                "Raw controls",
                "Driven",
                "Both edges" if incisors else "Through aperture",
                "Clear start",
            ],
            rows[i : i + 6],
            254,
        )
    book["seconds"] = round(monotonic() - start, 2)
    write(path / "initial.json", book)
    print(label, book["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=ACTIONS)
    cli.add_argument("--records", default="angles")
    cli.add_argument("--sensor", default="headoral2")
    cli.add_argument("--profile")
    cli.add_argument("--incisors", action="store_true")
    run(**vars(cli.parse_args()))
