"""Compare exposed globe and projected pupil at fixed, registered development cameras."""

import argparse
from time import monotonic
from types import SimpleNamespace
import numpy as np
from PIL import Image
import cv2
from cast105 import (
    ACTORS,
    IMG,
    valid,
    write,
    OUT,
    checksum,
    read,
    probe,
    evidence,
    verify,
    proof,
)
from socket105 import source, opened, setpose, evaluated
from fixtures import camera
from harness.stage import apply
from harness.entrance import Cap
from eyes import RINGS, reverse
from inspection.plane import Plane
from inspection.entrance_pupil import measured, compare
from inspection.ocular import contour, tracks, height, margins, dice
from smile104 import panel
from plates import clay


def calibrated(cfg, actor, label):
    if label == "original":
        return cfg, None
    from copy import deepcopy
    from dataclasses import asdict
    from harness.stage import invert
    from harness.pivot_frame import step

    result = deepcopy(cfg)
    pin = None
    if label != "raw":
        path = OUT / valid(label) / "motion.json"
        doc = read(path)
        pin = checksum(path)
        if not doc["unwarp"] or doc["cast"][actor]["pair"] != checksum(
            IMG / (actor + "dev1") / "input.json"
        ):
            raise ValueError("Check original exposure basis")
        changes = doc["cast"][actor]["cameras"]
    for view, record in result["records"].items():
        for act, s in record["series"].items():
            if s["rejected"]:
                continue
            s["marks"] = apply(
                invert(np.asarray(s["warp"])), np.asarray(s["marks"])
            ).tolist()
            s["warp"] = np.eye(2, 3).tolist()
            if label != "raw":
                row = changes[view + "_" + act]
                if row["status"] != "estimated":
                    raise ValueError("Missing camera")
                cam = step(
                    camera(record), np.asarray(row["anchor"]), np.asarray(row["delta"])
                )
                s["camera"] = asdict(cam)
    return result, pin


def windows(row):
    rec = row["series"]
    cam = camera(row)
    for act in ("neutral", *rec):
        neutral = act == "neutral"
        r = rec["smile"] if neutral else rec[act]
        if not neutral and r["rejected"]:
            yield act, None, r["rejected"]
            continue
        key, sha, m = (
            (r["ref"], r["parent"], np.eye(2, 3))
            if neutral
            else (r["key"], r["sha"], np.array(r["warp"]))
        )
        if verify(key)["sha"] != sha:
            raise ValueError("Unpinned input")
        rgb = np.array(proof(key))
        original = np.array(r["neutral"])
        direct = original if neutral else np.array(r["marks"])
        flipped = apply(m, reverse(key))
        inputs = []
        for i, side in enumerate(("R", "L")):
            anchor = original[RINGS[i][-1]]
            pl = Plane(anchor, r["pitch"], (426, 242), 0.108)
            # Pupil support uses its original crop. Translate the result back
            # to the larger lid crop, preserving the original sample locations.
            crop = Plane(anchor, r["pitch"], (276, 184), 0.101)
            image = crop.photo(rgb, m)
            obs = probe(image, crop.step)
            test = evidence(image, crop.step, obs).record
            if obs["status"] == "supported":
                offset = (
                    np.asarray(obs["xy"]) - (np.array(crop.size) - 1) * 0.5
                ) * crop.step
                obs = dict(
                    obs, xy=((np.array(pl.size) - 1) * 0.5 + offset / pl.step).tolist()
                )
            reference = contour(pl, direct, i)
            other = contour(pl, flipped, 1 - i)
            agree = tracks(reference, other, pl.step)
            trusted = (
                reference.closed == other.closed
                and agree["corners"] <= 2.4
                and agree["aperture"] <= 1.8
                and (reference.closed or agree["agreement"] >= 0.69)
            )
            inputs.append(
                SimpleNamespace(
                    side=side,
                    pl=pl,
                    cam=camera(r) if not neutral and "camera" in r else cam,
                    rgb=pl.photo(rgb, m),
                    ref=reference,
                    second=other,
                    pupil=obs,
                    meta=dict(
                        sha=sha,
                        key=key,
                        repeat=agree,
                        repeatable=bool(trusted),
                        pupil=test["status"],
                    ),
                )
            )
        yield act, inputs, None


def readback(folder, actor, level, versions, poses):
    cases = {}
    skipped = {}
    root, cfg = source(actor)
    cfg, pin = calibrated(cfg, actor, poses)
    for view, record in cfg["records"].items():
        for k, inputs, reason in windows(record):
            if reason:
                skipped[view + "_" + k] = reason
                continue
            for z in inputs:
                cases[view + "_" + k + "_" + z.side] = dict(
                    act=k, view=view, input=z, metrics={}, cells=[]
                )
    for version in versions:
        after = version != "stock"
        live, body, rig, keys = opened(folder / valid(version), actor, after, level)
        for k in ("neutral", *cfg["recipes"]):
            control = (
                live.get("rest", {})
                if k == "neutral"
                else live["recipes"][k]["controls"]
            )
            setpose(rig, keys, control)
            v, t, r = evaluated(1)
            keep = v[t, 1].max(1) > 1290.0
            ix, inv = np.unique(t[keep], return_inverse=True)
            v = v[ix].astype(float)
            mesh = SimpleNamespace(tri=inv.reshape(-1, 3), part=r[keep] + 1)
            caps = {
                side: Cap.from_mesh(v, mesh.tri, mesh.part, side) if after else None
                for side in ("R", "L")
            }
            for key, case in cases.items():
                if case["act"] != k:
                    continue
                z = case["input"]
                pl = z.pl
                f, full, _, _ = measured(z.cam, pl, mesh, v, z.side, caps[z.side])
                mask = (f.part >= 2) & (f.part <= 4)
                stat = compare(z.pupil, f, full, pl.step)
                stats = lid(z.ref.raw, mask, pl.step)
                stat.update(stats)
                case["metrics"][version] = stat
                pic = np.asarray(
                    clay(f, pl.step, light=43 if z.side == "L" else -43)
                ).copy()
                cv2.polylines(
                    pic,
                    [np.rint(z.ref.outline).astype("i")],
                    True,
                    (254, 203, 85),
                    1,
                    cv2.LINE_AA,
                )
                case["cells"].append(
                    (
                        Image.fromarray(pic),
                        f"{stats['overlap']:.2f}     {stats['height_mm']:.2f} mm",
                    )
                )
    return (
        cases,
        skipped,
        dict(source=checksum(root / "input.json"), poses=poses, calibration=pin),
    )


def lid(ref, mask, step):
    cols = np.flatnonzero(ref.sum(0) > 0.42 * height(ref))
    base, ok = margins(ref, cols)
    found, seen = margins(mask, cols)
    visible = seen & ok
    displacement = (found[visible] - base[visible]) * step
    return dict(
        overlap=float(dice(ref, mask)),
        height_mm=float(height(mask) * step),
        target_mm=float(height(ref) * step),
        target_mm2=float(ref.sum() * step**2),
        shared=int(visible.sum()),
        columns=len(cols),
        shift=np.median(displacement, axis=0).tolist() if len(displacement) else None,
    )


def run(tag, versions=("socket6", "socket9"), level=2, poses="original"):
    if not versions or len(set(versions)) != len(versions) or "stock" in versions:
        raise ValueError("Check versions")
    t0 = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    versions = ["stock", *versions]
    reports = {}
    for actor in ACTORS:
        cases, skipped, pin = readback(OUT, actor, level, versions, poses)
        rows = {}
        for key, z in cases.items():
            w = z["input"]
            rows[key] = dict(
                view=z["view"], action=z["act"], evidence=w.meta, metrics=z["metrics"]
            )
        stats = {}
        for view in sorted(set(r["view"] for r in rows.values())):
            group = [(k, z) for k, z in cases.items() if z["view"] == view]
            table = []
            for key, z in group:
                w = z["input"]
                im = w.rgb.copy()
                cv2.polylines(
                    im,
                    [np.rint(w.ref.outline).astype("i")],
                    True,
                    (254, 203, 85),
                    1,
                    cv2.LINE_AA,
                )
                table.append(
                    [
                        (
                            Image.fromarray(im),
                            f"{z['act']}   {w.side}   {height(w.ref.raw)*w.pl.step:.2f} mm"
                            + ("" if w.meta["repeatable"] else "  ?"),
                        ),
                        *z["cells"],
                    ]
                )
            panel(("Reference", *versions), (262, 149), table).save(
                out / (actor + "_" + view + ".jpg"), quality=95, subsampling=0
            )
            for k in versions:
                good = [
                    z["metrics"][k] for _, z in group if z["input"].meta["repeatable"]
                ]
                pupil = [
                    z["metrics"][k]
                    for _, z in group
                    if z["input"].meta["pupil"] == "consistent"
                ]
                stats[view + "_" + k] = dict(
                    count=len(good),
                    overlap=np.mean([r["overlap"] for r in good]) if good else None,
                    height_error=(
                        np.mean([abs(r["height_mm"] - r["target_mm"]) for r in good])
                        if good
                        else None
                    ),
                    pupil=[r.get("error") for r in pupil],
                )
                st = stats[view + "_" + k]
                print(
                    actor,
                    view,
                    k,
                    len(good),
                    round(st["overlap"] or 0, 3),
                    round(st["height_error"] or 0, 3),
                    st["pupil"],
                    flush=True,
                )
        reports[actor] = dict(
            camera=pin,
            versions={k: checksum(OUT / k / (actor + ".json")) for k in versions[1:]},
            rows=rows,
            stats=stats,
            skipped=skipped,
        )
    write(
        out / "aperture.json",
        dict(cast=reports, seconds=round(monotonic() - t0, 2), level=level),
    )
    print(tag, round(monotonic() - t0, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("versions", nargs="+")
    cli.add_argument("--poses", default="original")
    cli.add_argument("--level", type=int, default=2)
    run(**vars(cli.parse_args()))
