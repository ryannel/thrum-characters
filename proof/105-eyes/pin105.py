"""How sensitive are the mouth predictions to optical marker assumptions?"""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from trial104 import load, run as trial, OUT as FIT, valid, write, checksum
from pupils104 import targets
from arch104 import cameras, evaluate, known, points, read, IMAGES
from predict104 import rigid
from source105 import OUT, Plane, inputs
from inspection.pupil_visibility import evidence
from inspection.entrance_pupil import measured
from inspection.records import signature
from harness.corneal_lid import carry


def coords(pl, xy):
    return (
        pl.center
        + (np.asarray(xy) - (np.array(pl.size) - 1.0) * 0.5) * (pl.step / pl.pitch)
    ).tolist()


def observed(session):
    narrow, wide = {}, {}
    desc = {}
    for act, code, pl, rgb, obs, sha in inputs(["neutral"]):
        k, side = code.split("_")
        if session.plates[k].pins["source"] != sha:
            raise ValueError("Check capture")
        outcomes = []
        for target, flag in [(narrow, False), (wide, True)]:
            p = evidence(rgb, pl.step, obs, wide=flag).record
            if p["status"] == "consistent":
                target.setdefault(k, {})[side] = coords(pl, p["registered"])
            outcomes.append(p["status"])
        desc[code] = outcomes
    return narrow, wide, desc


def model(session):
    m = session.mesh
    v, caps, _ = carry(m, m.neutral)
    image = {}
    if session.meta["mode"] != "photo":
        # Derive only the observation in this step. Do not pass the
        # known camera or the known 3D centre to the alignment solver.
        for k, r in session.plates.items():
            lens = session.starts["individual"][k]
            for side, cap in caps.items():
                if (k, side) in [("left", "R"), ("right", "L")]:
                    continue
                center = lens.project(cap.center)[:2]
                pl = Plane(center, r.plane.pitch, (200, 150), 0.094)
                f, _, _, _ = measured(lens, pl, m, v, side, cap)
                i, j = np.where(f.part == 4)
                if len(i) < 12:
                    continue
                image.setdefault(k, {})[side] = coords(pl, [j.mean(), i.mean()])
    return image, caps


def provider(groups, caps, image, desc, optical):
    def source(session, mesh, weight, omit):
        if omit or not image:
            raise ValueError("No visible pupil")
        measured = {}
        offsets = {}
        for side, (ids, material) in groups.items():
            cap = caps[side]
            # Fixed approximation to the apparent depth across angles.
            # In the distorted control, carry the local marker offset
            # rigidly onto the same altered globe as the original test.
            R, _ = rigid(session.mesh.neutral[ids], mesh.neutral[ids])
            shift = (cap.center - cap.axes[2] * 2.8 - material) @ R
            moved = (
                mesh.neutral[ids].mean(0)
                + (material - session.mesh.neutral[ids].mean(0)) @ R
            )
            measured[side] = (ids, moved + shift if optical else moved)
            offsets[side] = shift.tolist()
        return (measured, image, weight), dict(
            kind=desc,
            count=sum(len(v) for v in image.values()),
            depth_mm=2.8 if optical else None,
            weight=weight,
            target=signature(image),
            offsets=offsets,
        )

    return source


def run(tag, mode, focal=8400.0):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load(mode, 432)
    info = read(IMAGES / "sourcegeo1/network.json")
    if (
        info["registration"] != checksum(IMAGES / valid(info["skull"]) / "pairs.json")
        or read(IMAGES / valid(info["capture"]) / "capture.json")["split"] != "fit"
    ):
        raise ValueError("Check development inputs")
    obs = points(info["photos"], "head", "smile")
    controls = mode == "instrument"
    if controls:
        marks, _, _, sha = known(obs)
        if session.meta["sha"] != sha:
            raise ValueError("Wrong control")
    else:
        marks = obs
    base, _ = targets(session, session.mesh, 6.0)
    groups, raw, _ = base
    image, caps = model(session)
    if not controls:
        image = raw
    sources = [("none", None, False), ("face", image, False), ("optical", image, True)]
    screen = None
    if not controls:
        narrow, wide, screen = observed(session)
        sources += [("narrow", narrow, True), ("screen", wide, True)]
    record = {}
    for name, samples, optical in sources:
        provider_fn = (
            provider(groups, caps, samples, name, optical) if samples else None
        )
        key = tag + "_" + name
        doc = trial(
            key,
            mode,
            width=432,
            distortion=int(controls),
            replay=session,
            render=False,
            points=32,
            sigma=32.0,
            spread=3.0,
            iters=18,
            pupil=6.0 if samples else 0.0,
            marker_source=provider_fn,
            depth=0.0,
            centered=True,
            focal=focal or None,
        )
        # Bundle optimizes in a bounded cube. The head is over a metre
        # above the scene origin. Work around its neutral mouth anchor.
        local = {
            k: replace(c, origin=c.origin - session.anchor)
            for k, c in cameras(doc).items()
        }
        err = evaluate(local, marks)
        if (
            max(np.max(abs(np.asarray(v))) for v in err["flexible"]["xyz"].values())
            >= 149.99
        ):
            raise ValueError("Dental solution on search boundary")
        end = doc["observations"][-1]
        q = err["flexible"]
        if (
            q["total"]["n"] != sum(len(e) for e in marks.values())
            or q["held"]["n"] != q["total"]["n"]
        ):
            raise ValueError("Changing dental coverage")
        quality = {
            k: float(np.mean([r[k] for r in end["views"].values()]))
            for k in ("normal", "contour", "depth")
        }
        item = dict(
            trial=key,
            proof=checksum(FIT / key / "neutral.json"),
            eyes=doc["eyes"],
            result=err,
            measures=quality,
            direct=q["total"]["rms"],
            held=q["held"]["rms"],
            volume=end["volume"],
        )
        record[name] = item
        print(
            "candidate",
            name,
            np.round(
                [item["direct"], item["held"], item["volume"], *quality.values()], 3
            ),
            round(monotonic() - tick, 2),
            flush=True,
        )
    write(
        out / "prediction.json",
        dict(
            mode=mode,
            split=checksum(IMAGES / "sourcegeo1/network.json"),
            screen=screen,
            origin=session.anchor.tolist(),
            records=record,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("mode", choices=["photo", "instrument"])
    cli.add_argument("--focal", type=float, default=8400.0)
    run(**vars(cli.parse_args()))
