"""Cross-camera support, changing distance and normal at tracked locations."""

import argparse
from pathlib import Path
from time import monotonic
import hashlib
import cv2
import numpy as np
from cache100 import ROOT, valid, read
from target import HOME, SUBJECT
from archive101 import CACHE
from base import triangles
from face_angles import bearings, recorded
from rotation_set import name
from registered import Pose, pairs, performance, evaluate
from travel_plate import overlay
from inspection.material import (
    survey,
    performance as readout,
    lanes,
    compatibility,
    differential,
)
from inspection.records import Record, contract, signature

HERE = Path(__file__).parent
LIMITS = {
    "travel": ("mm", 0.35, 1.35),
    "lift": ("mm", 0.32, 1.15),
    "relative": ("mm", 0.35, 1.35),
    "paired": ("mm", 0.35, 1.35),
    "depth": ("mm", 0.7, 2.1),
    "turn": ("deg", 1.3, 7.0),
    **{
        key: ("pp", 2.5, 8.0)
        for key in ("lateral", "vertical", "lateral3d", "vertical3d")
    },
}
NO_SIGNAL = (
    "No visible texture",
    "Insufficient reversible tracks",
    "Missing range anchor",
    "Insufficient common field",
)


def score(book, case, names, s, f, checks):
    anchor = names.index("cranium") + 1
    da, db, info = differential(s, f, anchor)
    for key, zone, idx, source, visible, ref, live, cost in lanes(s, f, checks, anchor):
        unit, tolerance, alert = LIMITS[key]
        for j, k in enumerate(names, 1):
            base = (zone == j) & source
            keep = base & visible
            n = int(keep.sum())
            total = int(base.sum())
            coverage = n / max(1, total)
            params = dict(tolerance=tolerance, coverage=coverage)
            diag = dict(samples=n, candidates=total)
            if key == "relative":
                diag.update(info)
            if n < 6 or coverage < 0.48:
                book.add(case, k, key, "insufficient", unit, details=diag, **params)
                continue
            err = cost[keep]
            a, b = ref[keep], live[keep]
            e = float(np.median(err))
            if not np.isfinite(np.r_[a, b, err]).all():
                raise ValueError("Nonfinite observation")
            diag.update(
                observed=float(np.median(a)),
                mesh=float(np.median(b)),
                p90=float(np.quantile(err, 0.90)),
            )
            if key == "relative":
                diag.update(
                    photo_xy=np.median(da[keep], axis=0).tolist(),
                    sculpt_xy=np.median(db[keep], axis=0).tolist(),
                    raw_error=float(
                        np.median(
                            np.linalg.norm((s.marks.travel - f.motion)[keep], axis=1)
                        )
                    ),
                )
            if key in ("travel", "paired"):
                diag.update(
                    photo_xy=np.median(s.marks.travel[keep], axis=0).tolist(),
                    sculpt_xy=np.median(f.motion[keep], axis=0).tolist(),
                    cycle=float(np.median(s.marks.cycle[keep])),
                    conflicts=int((checks[keep, 0] > 0).sum()),
                    supported=int(
                        ((checks[keep, 0] == 0) & (checks[keep, 1] > 0)).sum()
                    ),
                )
            state = (
                "failed"
                if e > alert
                else "inspect" if diag["p90"] > 1.8 * alert else "close"
            )
            if (
                key == "relative"
                and state == "close"
                and (info["photo_scatter"] > 0.65 or abs(e - diag["raw_error"]) > 0.55)
            ):
                state = "inspect"
            book.add(
                case,
                k,
                key,
                state,
                unit,
                error=e,
                stations={str(i): round(float(v), 5) for i, v in zip(idx[keep], err)},
                details=diag,
                **params
            )


def poses(master, actions, level, fixture, views):
    if fixture:
        from fixtures import DEV, reopen, restore, prepared, command, pose

        path = CACHE / valid(fixture)
        cfg = read(path / "refined.json")
        if cfg["actor"] not in DEV or master not in (
            "stock",
            "broad",
            "folds",
            "refined",
        ):
            raise ValueError("Use the development fixtures")
        body, keys, rest, t, r = reopen(path, master, cfg, level)
        raw = prepared(path, cfg)
        part = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
        for k in actions:
            ctrl = command(cfg, k, master)
            p = pose(keys, ctrl)
            actor = cfg["actor"]
            cp = Pose(
                master, cfg[master], level, rest, p, t, part, ctrl, np.arange(len(p))
            )

            def observations():
                for bearing in views or cfg["records"]:
                    c = cfg["records"][bearing]
                    row = c["series"][k]
                    rejected = row["rejected"] or cfg["recipes"][k].get("rejected")
                    yield bearing, row, rejected, lambda: restore(raw, c, row)

            yield actor, k, cp, raw, cfg["basis"], observations()
    else:
        cfg, raw, cameras = recorded("angles")
        for k, cp in performance(master, actions, level):

            def observations():
                for bearing in bearings(k, views, False):
                    row = read(
                        HOME / "angles" / "training" / (name(k, bearing) + ".json")
                    )
                    yield bearing, row, row.get("rejected"), lambda: next(
                        pairs(k, angles=[bearing], width=858)
                    )

            yield SUBJECT.stem, k, cp, raw, cfg["basis"], observations()


def run(master, label, actions, level=1, fixture=None, views=None):
    cv2.setNumThreads(3)
    tick = monotonic()
    out = CACHE / valid(label)
    out.mkdir()
    book = None
    rules = contract(
        [HERE / (m + ".py") for m in ("registered", "travel_check", "fixtures")]
        + [
            ROOT / "pipeline/inspection" / (m + ".py")
            for m in (
                "markers",
                "material",
                "projection",
                "plane",
                "regions",
                "measure",
                "flow",
            )
        ]
        + [ROOT / "pipeline/harness/stage.py"]
    )
    for actor, k, pose, raw, basis, obs in poses(
        master, actions, level, fixture, views
    ):
        if not book:
            book = Record(actor, master, pose.sha, "development", "markers", rules)
        surf, photos, fits, frames, meta, labels, skips = {}, {}, {}, {}, {}, {}, {}
        v, t = raw["limit"], triangles(raw["q"])
        for bearing, row, reason, get in obs:
            meta[bearing] = row
            if reason:
                skips[bearing] = str(reason)
                continue
            try:
                pair = get()
                s = survey(pair, v, t)
                screens, measured = evaluate(pair, pose)
            except ValueError as exc:
                if str(exc) not in NO_SIGNAL:
                    raise
                skips[bearing] = str(exc)
                continue
            del measured
            surf[bearing] = s
            fits[bearing] = readout(
                pair, s, screens, pose.neutral, pose.action, pose.tri
            )
            # Keep only the two registered images and posed screen for the plates.
            pair.reference = []
            photos[bearing] = pair
            frames[bearing] = (None, screens[1])
            labels[bearing] = pair.regions.names
        checks, matches = compatibility(surf)

        def stamp(s):
            h = hashlib.sha256()
            for a in (
                s.marks.xy,
                s.marks.travel,
                s.basis.valid,
                s.basis.points,
                s.basis.axes,
                s.basis.zone,
                s.support,
                s.links,
                s.dz,
                s.dn,
                s.normal_noise,
                s.depth_noise,
                s.stretch,
                s.disagreement,
            ):
                h.update(str((a.shape, a.dtype.str)).encode("ascii"))
                h.update(np.ascontiguousarray(a).tobytes())
            return h.hexdigest()

        inputs = dict(
            readings=meta,
            level=level,
            basis=basis,
            skipped=skips,
            sites={n: stamp(s) for n, s in surf.items()},
        )
        for n in meta:
            if n in skips:
                case = book.case(k, n, inputs, rejected=skips[n])
                book.add(case, "registration", "travel", "rejected", "mm", coverage=0.0)
                continue
            s, f, c = surf[n], fits[n], checks[n]
            plate = k + "_" + n + ".jpg"
            detail = k + "_" + n + "_strain.jpg"
            case = book.case(
                k,
                n,
                inputs,
                recipe=signature(pose.recipe),
                plate=plate,
                detail=detail,
                detected=len(c),
                usable=int(s.basis.valid.sum()),
                visible=int(f.visible.sum()),
                supported=int(((c[:, 0] == 0) & (c[:, 1] > 0)).sum()),
                conflicts=int((c[:, 0] > 0).sum()),
            )
            score(book, case, labels[n], s, f, c)
            main, second = overlay(photos[n], frames[n], s, f, c, actor, master)
            main.save(out / plate, quality=94, subsampling=0)
            second.save(out / detail, quality=94, subsampling=0)
            np.savez_compressed(
                out / (k + "_" + n + ".npz"),
                zone=s.basis.zone,
                names=labels[n],
                points=s.basis.points,
                axes=s.basis.axes,
                marks=s.marks.xy,
                travel=s.marks.travel,
                sculpt=f.motion,
                usable=s.basis.valid,
                visible=f.visible,
                checks=c,
                links=s.links,
                support=s.support,
                source_depth=s.dz,
                sculpt_depth=f.dz,
                source_turn=s.dn,
                sculpt_turn=f.dn,
                photo=s.stretch,
                mesh=f.stretch,
                disagreement=s.disagreement,
            )
        for (n, m), mch in matches.items():
            np.savez_compressed(out / (k + "_" + n + "_" + m + ".npz"), **vars(mch))
        print(
            actor,
            master,
            k,
            len(surf),
            len(skips),
            round(monotonic() - tick, 2),
            flush=True,
        )
    if not book:
        raise ValueError("No actions")
    data = book.save(out, seconds=round(monotonic() - tick, 2), level=level)
    print(label, len(book.rows), data["meta"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["smile", "aa"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--fixture")
    run(**vars(cli.parse_args()))
