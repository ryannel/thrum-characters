"""Evaluate the pre-sculpt material check on varied and frozen bodies.

Generated stresses test the implementation and are kept separate from full
individual transfer. No capture is generated, rescaled or rewritten.
"""

import argparse
import time
import numpy as np
from section_trial import DEV, TEST, load
from cache100 import REVIEW, write, read, digest, valid
from draft_body import (
    VIEWS,
    extended,
    Camera,
    TurnFit,
    unpinch,
    catmull,
    body_quads,
    triangles,
    render,
)
from sheet import board, save
from harness.open_pose import OpenPose, OPEN
from harness.shape_guard import repair, inspect
from harness.sagittal import (
    distribution,
    section_error,
    sections,
    torso_weights,
    project_profile,
)
from harness.space import BODY
from harness.contact import crossings
from harness.elastic import all_halves, limit_operator
from harness.surface import ratio


def studies(phase):
    if phase in ("dev", "test"):
        source = read(REVIEW / ("lateral" + phase + ".json"))
        for who in DEV if phase == "dev" else TEST:
            data = source[who]
            info, images = load(who)
            if info != data["metadata"]:
                raise ValueError("Check source")
            s = extended(info["design"])
            for candidate in data["trial"]:
                if candidate["gain"] in (0, 2):
                    yield (
                        who + str(int(candidate["gain"])),
                        s,
                        np.array(candidate["shapes"]),
                        None,
                        project_profile(images["left"], s.height, right=False),
                    )
    elif phase == "current":
        for tag in ("draft", "sag1", "sag2", "sag4"):
            row = read(REVIEW / (tag + ".json"))
            config = row["subject"]
            private = REVIEW.parent / (config["id"] + ".json")
            if digest(private) != row["recipe"]:
                raise ValueError("Check camera set")
            s = extended(
                dict(
                    frame=config["frame"],
                    years=config["years"],
                    height=read(private)["height_m"],
                )
            )
            x = np.array(row["shape"]["x"])
            yield tag, s, x[: s.n], x[s.n : s.n + len(OPEN)], None
    else:
        rng = np.random.default_rng(81425 if phase == "stress" else 503871)
        for i in range(12):
            frame = ("male", "female")[i % 2]
            years = int(rng.integers(20, 83))
            s = extended(
                dict(frame=frame, years=years, height=float(rng.uniform(1.54, 1.96)))
            )
            beta = np.clip(rng.standard_normal(s.n) * s.sigma * 0.81, -0.55, 0.65)
            beta[:2] = np.clip(beta[:2], 0, 0.73)
            mean, sigma = np.array(list(OPEN.values())).T
            posture = mean + sigma * np.clip(rng.normal(size=len(OPEN)), -1.4, 1.4)
            yield frame + str(years) + "_" + str(i), s, beta, posture, None


def run(tag, group):
    start = time.monotonic()
    report = {}
    sheet = []
    labels = []
    q = body_quads()
    op, quad = catmull(BODY, q)
    for name, s, b, p, gold in studies(group):
        if p is None:
            v = s.geometry(b)[:BODY]
            ref = s.geometry(b * 0)[:BODY]
        else:

            def posed(x):
                return unpinch(OpenPose(s, x[None], p[None]))

            v = posed(b)
            ref = posed(b * 0)

        def fallback():
            if p is None:
                return s.geometry(b * 0, False)[:BODY]
            return OpenPose(s, b[None] * 0, p[None], frame=False).vertices()[0]

        fixed, stats = repair(v, q, ref, fallback)
        stats["design"] = dict(
            height=s.height,
            weights=b.tolist(),
            posture=None if p is None else p.tolist(),
        )
        stats["raw"] = inspect(v, q, ref)
        stats["evaluated_pairs"] = len(crossings(op @ fixed, triangles(quad)))
        if gold is not None:
            w = op @ torso_weights(s.skin, s.bones)
            stats["opposite"] = [
                section_error(sections(op @ y, quad, w, s.height), gold)
                for y in (v, fixed)
            ]
        report[name] = stats
        print(
            name,
            *[
                (
                    stats[k]["pairs"],
                    stats[k]["reversed"],
                    stats[k]["compressed"],
                    stats[k]["extended"],
                )
                for k in ("before", "after", "limit")
            ],
            stats["evaluated_pairs"],
            stats["change_mm"][-1],
            flush=True,
        )
        art = render(
            1000 * (op @ fixed),
            triangles(quad),
            [0, 500 * s.height, 24],
            span=s.height * 1075,
            size=(332, 498),
            yaw=-38,
            pitch=6,
            light=43,
        )
        sheet.append(art)
        labels.append(name + "   ·   " + str(stats["after"]["pairs"]) + " pairs")
    cols = 4 if len(sheet) % 4 == 0 else 5
    rows = lambda data: [data[i : i + cols] for i in range(0, len(data), cols)]
    save(
        board(
            rows(sheet),
            rows(labels),
            "After contact and strain checks    /    " + group,
            392,
        ),
        tag,
    )
    write(REVIEW / (tag + ".json"), report)
    print("seconds", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", type=valid)
    cli.add_argument("group", choices=("dev", "test", "current", "stress", "unseen"))
    a = cli.parse_args()
    run(a.label, a.group)
