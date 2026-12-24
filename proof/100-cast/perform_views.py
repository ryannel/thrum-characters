"""Reconcile registered performance cameras in one editable local frame."""

from time import monotonic
import argparse
import numpy as np
from cache100 import valid, proof
from target import HOME, SUBJECT, write, read, digest
from face_angles import observed, recorded
from harness.performance_views import solve_form, Measurement, alternatives, stiffen
from harness.profile_samples import read_edges, silhouette_rows
from harness.acting_sculpt import project_patch
from harness.performance import basis
from harness.incisors import observe
from harness.elastic import limit_operator, all_halves
from harness.surface import ratio
from harness.lip_support import Support
from response100 import load_recipe
from canthus100 import shape
from master import AXES, axes, write_coords
from perform import setup, change
from interior import components
from lip_rings import BOOTH
from inspect_master import open_file, bpy
from conform import islands


class Face:
    def __init__(self, master, records):
        self.src = HOME / valid(master)
        self.rec, self.args, raw, self.front = load_recipe(master)
        self.spec, _, self.cams = recorded(records)
        if self.rec["basis"] != self.spec["basis"]:
            raise ValueError("Check rig basis")
        self.records = records
        self.keys, _, self.v, self.t, self.r = setup(self.src, 0)
        self.actual = shape(self.keys[0].data) @ AXES * 1.0e3
        self.origin = np.array([0, float(raw["ground"]), 0])
        self.rest = self.actual + self.origin
        q = raw["q"]
        self.q = q
        self.L = limit_operator(q, len(self.rest))
        self.d = dict(
            raw,
            v=self.rest,
            limit=self.L @ self.rest,
            fields=np.array([self.part(k) for k in raw["names"]]),
        )
        self.bank, self.neutral, *_ = basis(self.d, self.front)
        self.seam = self.d["limit"][[474, 493]].mean(0)
        self.faces = all_halves(q)
        es = np.unique(
            np.sort(np.stack([q, np.roll(q, 1, 1)], -1).reshape(-1, 2), 1), axis=0
        )
        self.edges = es[self.rest[es, 1].min(1) > self.d["limit"][747, 1] - 84]
        q0, _, island = islands()
        if not np.array_equal(q, q0):
            raise ValueError("Unknown topology")
        mask = np.isin(
            np.arange(len(self.rest)),
            np.r_[np.unique(q[island == 1]), np.unique(np.asarray(BOOTH)[:, :5])],
        )
        self.support = Support(q, self.seam, mask)
        self.arch = self.t[np.isin(self.r, [4, 6])]
        self.calibration = self.sample_jaw()

    def part(self, k):
        return shape(self.keys[k].data) @ AXES * 1.0e3 - self.actual

    def posed(self, state):
        return self.rest + sum(
            (float(w) * self.part(k) for k, w in state.items() if w),
            start=np.zeros_like(self.rest),
        )

    def sample_jaw(self):
        """Measure the incisal window through the actual driven arc at neutral gaze."""
        ids = np.unique(self.t[self.r == 4])
        top = (
            np.linalg.norm(
                self.v[ids] - change(self.keys, {"jawOpen": 1.0})[ids], axis=1
            )
            < 0.05
        )
        if not np.any(top) or np.all(top):
            raise ValueError("Expected distinct dental rows")
        xs = np.linspace(0.0, 1.0, 13)
        edges = []
        for w in xs:
            p = change(self.keys, {"jawOpen": w})[ids] + self.origin
            xy = (
                self.front.project(p)[:, :2] - self.front.project(self.seam)[:2]
            ) * self.spec["records"]["front"]["pitch"]
            near = abs(xy[:, 0]) < 5.0
            edges.append(
                [
                    np.percentile(xy[near & top, 1], 99.5),
                    np.percentile(xy[near & ~top, 1], 0.5),
                ]
            )
        high, low = np.asarray(edges).T
        if np.ptp(high) > 0.02 or not np.all(np.diff(low) > 0.05):
            raise ValueError("Check dental arc")
        return xs, low - high, high[0]

    def measure(self, k, p, gain):
        rows = observed(self.records, k)
        views = {
            n: Measurement(self.cams[n], row["pitch"], np.array(row["delta"]))
            for n, row in rows.items()
            if "delta" in row
        }
        extra = []
        for view in rows:
            if view not in ("left", "right"):
                continue
            row = rows[view]
            cam = self.cams[view]
            pitch = row["pitch"]
            sign = -1 if view == "left" else 1
            lines = read_edges(
                np.array(proof(row["ref"])),
                np.array(proof(row["key"])),
                cam,
                pitch,
                np.array(row["warp"]),
                self.d["limit"][294],
                sign,
            )
            field = silhouette_rows(
                self.d["limit"],
                self.L @ p,
                self.edges,
                cam,
                pitch,
                sign,
                lines,
                gain=gain,
            )
            extra.append(field)
        return rows, views, extra

    def seed(self, name):
        from targets100 import source
        from harness.performance import solve
        from harness.acting_sculpt import broad, safe

        row = observed(self.records, name, ["front"])["front"]
        rgb, _, live = source(row["key"])
        _, _, base = source(row["ref"])
        target = np.asarray(row["delta"])
        prior = np.array(
            [max(live.get(k, 0.0) - base.get(k, 0.0), 0.0) for k in self.d["names"]]
        )
        xs, gaps, upper = self.calibration
        enamel = observe(
            rgb, np.array(row["warp"]), np.array(row["neutral"]), target, row["pitch"]
        )
        guide = {}
        if name == "bite":
            # A retracted dental record is incompatible with a second
            # set of antagonistic roll and rounding actuators.
            guide.update(
                jawOpen=0.0,
                maxima={
                    "mouthFunnel": 0.0,
                    "mouthRoll": 0.0,
                    "mouthPucker": 0.0,
                    "mouthShrug": 0.0,
                    "mouthDimple": 0.5,
                    "noseSneer": 0.44,
                },
            )
        elif name == "labial":
            guide["jawOpen"] = float(np.interp(2.4, gaps, xs))
        elif "lower" in enamel:
            guide["jawOpen"] = float(
                np.interp(enamel["lower"]["mm"] - enamel["upper"]["mm"], gaps, xs)
            )
        elif enamel["aperture"] > 2.0:
            guide["jawOpen"] = float(
                np.clip(enamel["aperture"] / (gaps[-1] - gaps[0]) * 0.77, 0.07, 1.0)
            )
        rec = solve(
            self.d,
            self.front,
            basis(self.d, self.front),
            target,
            prior,
            regular=3.5 if name == "bite" else 2.0,
            guide=guide,
        )
        self.rec["actions"][name] = rec
        state = rec["controls"]
        ctrl = self.posed(state)
        move, diag = broad(self.d, self.front, state, target)
        move, entry = safe(
            self.d, self.front, state, target, move, minimum=0.38, project=True
        )
        rec["frontal"] = entry
        return state.copy(), ctrl + move

    def solve(self, k, prior, radius, gain, trust):
        detail = "Detail " + k.title()
        if k in self.rec["actions"]:
            state = self.rec["actions"][k]["controls"].copy()
            if state.pop(detail, None) != 1.0:
                raise ValueError("Need a driven residual")
            p = self.posed(state) + self.part(detail)
        else:
            state, p = self.seed(k)
        rows, views, extra = self.measure(k, p, gain)
        row = rows["front"]
        enamel = observe(
            np.array(proof(row["key"])),
            np.array(row["warp"]),
            np.array(row["neutral"]),
            np.array(row["delta"]),
            row["pitch"],
        )
        if (
            k not in ("labial", "bite")
            and "upper" in enamel
            and ("lower" in enamel or "close" in enamel)
        ):
            xs, gaps, upper = self.calibration
            gap = (
                enamel["lower"]["mm"] - enamel["upper"]["mm"]
                if "lower" in enamel
                else -1.5
            )
            enamel["old_opening"] = state.get("jawOpen", 0.0)
            state["jawOpen"] = float(np.interp(gap, gaps, xs))
            enamel.update(target=gap, opening=state["jawOpen"], leading=float(upper))
        delta, report = solve_form(
            self.d, self.front, p, views, extra=extra, prior=prior, radius=radius
        )
        length = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = delta / (1 + (length / trust) ** 4) ** 0.25
        if k == "oo":
            from harness.labial_window import dark_opening, rounded
            from dataclasses import asdict

            opening = dark_opening(
                np.array(proof(row["key"])),
                np.array(row["warp"]),
                np.array(row["marks"]),
                row["pitch"],
            )
            if opening:
                report["window"] = asdict(opening)
                print("window", opening, flush=True)
                delta += rounded(p + delta, opening)
        target = change(self.keys, state) + self.origin
        ctrl = self.posed(state)
        for scale in [1.0, 0.86, 0.68, 0.5, 0.34, 0.2, 0.0]:
            move = delta * scale
            for iteration in range(3):
                add, info = self.support.correct(
                    p + move, self.arch, target, margin=0.41
                )
                move = project_patch(p, self.q, move + add, 0.31, steps=10)
                pred = p + move
                xyz = target.copy()
                xyz[: len(p)] += pred - ctrl
                hits, pairs = components(xyz, self.t, self.r)
                area = min(
                    ratio(p, pred, self.faces).min(),
                    ratio(self.L @ p, self.L @ pred, self.faces).min(),
                )
                if not hits and area > 0.27:
                    break
                if hits.get("skin+skin") and iteration < 2:
                    skin = pairs[(self.r[pairs] == 0).all(1)]
                    move = stiffen(p, move, np.unique(self.t[skin]))
            print(k, scale, round(float(area), 3), hits, flush=True)
            if not hits and area > 0.27:
                break
        else:
            raise ValueError("Could not clear " + k)
        final = alternatives(
            self.neutral,
            self.bank.sample(self.L @ pred),
            {n: (self.bank, v) for n, v in views.items()},
        )
        report.update(
            final=final,
            scale=scale,
            enamel=enamel,
            minimum=float(area),
            support=info,
            observations_by_view={n: r["sha"] for n, r in rows.items()},
        )
        print(
            k,
            "front",
            report["before"]["front"]["all"],
            final["front"]["all"],
            "jaw",
            round(state.get("jawOpen", 0.0), 3),
            flush=True,
        )
        state[detail] = 1.0
        self.rec["actions"][k].update(controls=state, registered_fit=final["front"])
        return detail, pred - ctrl, report


def install(master, label, actions, records, prior, radius, gain, trust):
    start = monotonic()
    out, src = HOME / valid(label), HOME / valid(master)
    settings = dict(
        master=master,
        actions=actions,
        records=records,
        prior=prior,
        radius=radius,
        gain=gain,
        trust=trust,
    )
    if out == src or (out / SUBJECT.blend).exists():
        raise ValueError("Choose a fresh master")
    meta = read(src / "master.json")
    if meta["sha256"] != digest(src / SUBJECT.blend):
        raise ValueError("Master changed")
    face = Face(master, records)
    results, edits = {}, {}
    for k in actions:
        name, edit, report = face.solve(k, prior, radius, gain, trust)
        edits[name] = edit
        results[k] = report
    body, rig = open_file(src)
    keys = body.data.shape_keys.key_blocks
    base = shape(keys[0].data)
    for k, value in edits.items():
        if k not in keys:
            channel = body.shape_key_add(name=k, from_mix=False)
            if channel.name != k:
                raise ValueError("Duplicate pose")
            channel.value = 0.0
        write_coords(keys[k].data, base + axes(value * 0.001))
    body.data.shape_keys.update_tag()
    body.data.update()
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    meta["performance_views"] = dict(
        parent=meta["sha256"],
        settings=settings,
        results=results,
        seconds=round(monotonic() - start, 2),
    )
    meta["sha256"] = digest(file)
    write(out / "master.json", meta)
    write(out / "recipes.json", dict(face.rec, master=label))
    print(label, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", default="palate2")
    cli.add_argument("--label", required=True)
    cli.add_argument("--records", default="angles")
    cli.add_argument("--actions", nargs="+", default=["smile", "sad", "aa", "oo"])
    cli.add_argument("--prior", type=float, default=0.18)
    cli.add_argument("--radius", type=float, default=18.0)
    cli.add_argument("--gain", type=float, default=2.0)
    cli.add_argument("--trust", type=float, default=9.0)
    install(**vars(cli.parse_args()))
