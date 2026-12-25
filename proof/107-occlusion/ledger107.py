"""Publish each pose, view, signal and first hit against pinned C7 evidence."""

from time import monotonic
from pathlib import Path
import argparse
import numpy as np
from data107 import valid, read, digest, OUT, Frame
from other107 import grids, projected, ACTIONS
from mouth import (
    material_rows,
    label_mesh,
    GROUPS,
    CACHE,
    LIB,
    measured,
    sheet,
    append_panel,
    ray_panel,
    sensor_panel,
)
from target import SUBJECT
from registered import performance
from depth_inputs import REF
from cast101 import sources
from inspection.records import Record, contract
from inspection.visibility import infer, measure, add
from inspection import layers, oral_checks
from inspection.projection import directions
from raster import raster


def run(tag, master, label, photo="other1", sensor="headoral2"):
    tick = monotonic()
    out = CACHE / valid(label)
    out.mkdir()
    d = read(OUT / valid(tag) / "results.json")
    file = OUT / valid(photo) / "other.json"
    if d["inputs"] != digest(file):
        raise ValueError("Check measurement cache")
    obs = read(file)
    f, db = grids(photo)
    source = CACHE / valid(sensor)
    entry = read(source / "probes.json")
    if digest(CACHE / valid(entry["model"]) / "receipt.json") != entry["calibration"]:
        raise ValueError("Check calibration")
    truth = d["results"][master]
    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("other107.py"),
            Path(__file__).with_name("data107.py"),
            *(
                LIB / (k + ".py")
                for k in ("oral_checks", "layers", "projection", "visibility")
            ),
            *(
                Path(__file__).parent.parent / "101-alignment" / (k + ".py")
                for k in ("mouth", "registered", "cast101")
            ),
            Path(__file__).parent.parent / "102-bearings" / "depth_inputs.py",
        ]
    )
    book = Record(SUBJECT.stem, master, truth["sha"], "fit", "paired_arch", rules)
    band = None
    actions = [k for k in ACTIONS if k in truth["regions"]]
    for action, pose in performance(master, actions, d["level"]):
        if pose.sha != truth["sha"]:
            raise ValueError("Changed master")
        if band is None:
            band = material_rows(pose)
        n = directions(pose.action, pose.tri)
        todo = set(truth["regions"][action])
        for shot in sources([action], read(REF)["records"]):
            k = shot.bearing
            if k not in todo:
                continue
            z = db[action][k]
            ref = obs["entries"][action + "_" + k]
            prob, support, sha = measured(source, entry, shot)
            if (
                sha != ref["reading"]
                or shot.source != ref["image"]
                or not np.array_equal(shot.rgb, z["rgb"])
            ):
                raise ValueError("Evidence changed")
            step = shot.plane.step
            if step != 0.16:
                raise ValueError("Check plane")
            c = f.lenses[d["lens"]][k]
            screen = projected(c, z, pose, n)
            ids = label_mesh(screen, pose.tri, band)
            frame = Frame(c, z["affine"], ids.shape[::-1])
            v = frame.project(pose.action)
            key = action + "_" + k
            case = book.case(
                action,
                k,
                dict(
                    entry=ref,
                    lens=d["lens"],
                    receipt=f.meta["seal"],
                    level=d["level"],
                    alignment=obs["alignment"],
                    detector=entry["calibration"],
                    residual=shot.residual,
                ),
                plate=key + ".jpg",
                detail=key + "_check.jpg",
            )
            g = {
                name: infer(prob, codes, ids.shape, support)
                for name, codes in GROUPS.items()
            }
            enamel = g["enamel"].likely
            check = oral_checks.challenge(shot.rgb, step, g["opening"].possible, enamel)
            oral_checks.log_source(book, case, check)
            sensor_panel(shot, enamel, check, None, None).save(
                out / book.cases[case]["detail"], quality=92
            )
            scores, rays = {}, {}
            pad = max(0.30, shot.residual)
            for name, codes in GROUPS.items():
                target = g[name]
                visible = np.isin(ids, codes)
                seen = truth["regions"][action][k][name]
                if int(visible.sum()) != seen["pred"] or any(
                    not np.array_equal(getattr(target, a), z[name + "_" + a])
                    for a in ["core", "likely", "possible"]
                ):
                    raise ValueError("Original report did not reproduce")
                r = measure(target, visible, step, uncertainty=pad)
                veto = check.status == "failed" and name in (
                    "upper_teeth",
                    "lower_teeth",
                    "enamel",
                )
                if veto:
                    r.update(status="weak", error=None)
                    r["details"]["source_conflict"] = True
                scores[name] = r
                add(book, case, name, r)
                kinds = {
                    "enamel": [5, 6],
                    "upper_teeth": [5],
                    "lower_teeth": [6],
                    "tongue": [7],
                }
                if name in kinds:
                    mask = np.isin(pose.part, kinds[name])
                    h = raster(v, pose.tri[mask], *frame.shape)[0]
                    item = layers.partition(
                        target, visible, h >= 0, screen.part, step, pad
                    )
                    layers.record(book, case, name, item, target, veto=veto)
                    rays[name] = item
            if "identity" in truth["regions"][action][k]:
                count = truth["regions"][action][k]["identity"]
                ok = count["labelled"] > 0 and check.status != "failed"
                book.add(
                    case,
                    "upper_teeth",
                    "number",
                    "inspect" if ok else "weak",
                    "fraction",
                    error=count["wrong"] / count["labelled"] if ok else None,
                    tolerance=0.02,
                    details=count,
                )
            append_panel(
                sheet(shot, pose, screen, ids, prob, support, scores),
                ray_panel(shot, rays),
            ).save(out / (key + ".jpg"), quality=94)
            todo.remove(k)
        if todo:
            raise ValueError("Dropped views")
        print(action, len(book.cases), round(monotonic() - tick, 2), flush=True)
    book.save(
        out,
        actor=SUBJECT.stem,
        master=master,
        study=tag,
        lens=d["lens"],
        sha=digest(OUT / tag / "results.json"),
        level=d["level"],
        seconds=round(monotonic() - tick, 2),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("label")
    run(**vars(cli.parse_args()))
