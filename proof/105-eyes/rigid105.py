"""Check if an independently tracked camera predicts the held eye error."""

import argparse
from time import monotonic
import numpy as np
from PIL import ImageDraw
import cv2
from fields105 import CAST, OUT, inputs, measure, valid, write, CAMS
from fixtures import camera, prepared
from fixed_skull import points, person, proof
from base import triangles
from raster import raster
from harness.stage import apply, invert
from inspection.head_motion import split, recover, vertical
from inspection.dense_match import sample
from eyes import reverse
from smile104 import panel

LAND = [33, 133, 159, 145, 468, 6, 168, 4, 362, 263, 386, 374, 473]
MIR = [263, 362, 386, 374, 473, 6, 168, 4, 133, 33, 159, 145, 468]


def readings(row, name):
    r = row["series"]["smile" if name == "neutral" else name]
    if name == "neutral":
        return np.array(r["neutral"])[LAND], reverse(r["ref"])[MIR]
    return np.array(r["marks"])[LAND], apply(
        np.array(r["warp"]), reverse(r["key"])[MIR]
    )


def displacements(records, action, cams):
    values = [readings(records[k], action) for k in ("front", "turn")]
    return (
        np.array([vertical(*cams, p, q) for p, q in zip(*values, strict=True)])
        / camera(records["turn"]).focal
    )


def lifted(cam, p, depth):
    x, y = np.rint(p).astype(int).T
    if np.any((x < 0) | (x >= depth.shape[1]) | (y < 0) | (y >= depth.shape[0])):
        raise ValueError("Check match sampling")
    z = depth[y, x]
    return cam.back(np.c_[p, z]), z > -5000


def selection(x, ref, scale, mode):
    a, b, c = ((x - ref) / scale).T
    crown = (b > 45) & (b < 87)
    side = (abs(a) > 61) & (b > -25) & (b < 56) & (c < -21)
    nose = (abs(a) < 7) & (b > -15) & (b < 9) & (c > 0)
    if mode == "wide":
        return crown | side | nose
    if mode == "bone":
        return crown | side
    if mode == "inner":
        return ((b > 36) & (b < 72)) | nose
    raise ValueError("Check control group")


def track(folder, key, row, cam, depth, ref, width, mode, fold):
    tag = row["ref"]
    a, b = measure(folder, key, [tag, row["key"]])
    base = person(tag, tuple(map(int, cam.size)))
    inside = cv2.erode(base.astype("B"), np.ones((23, 23), "B"))
    m = np.asarray(row["warp"])
    p = a.p
    xyz, active = lifted(cam, p, depth)
    good = active & selection(xyz, ref, width, mode) & (sample(inside, p) > 0.99)
    repeat = a.keep() & b.keep() & (np.linalg.norm(a.q - b.q, axis=1) < 4.0)
    ids = a.sparse(good & repeat, 26.0)
    xyz = xyz[ids]
    q = apply(m, (a.q[ids] + b.q[ids]) * 0.5)
    test = split(p[ids], 86.0, fold)
    image = proof(tag).convert("RGB")
    draw = ImageDraw.Draw(image)
    for (x, y), hold in zip(p[ids], test, strict=True):
        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5),
            fill=(255, 191, 36) if hold else (29, 216, 185),
        )
    if len(xyz) < 20 or test.sum() < 5 or (~test).sum() < 14:
        return None, dict(status="insufficient", points=len(xyz)), image
    try:
        result = recover(cam, ref, xyz, q, test)
    except ValueError as err:
        return (
            None,
            dict(status="insufficient", reason=str(err), points=len(xyz)),
            image,
        )
    c = result.camera(cam)
    # Independent descriptor matches are supplementary evidence only.
    sift, obs = points(tag).mutual(points(row["key"]))
    xf, inside3 = lifted(cam, sift, depth)
    ok = inside3 & selection(xf, ref, width, mode) & (sample(inside, sift) > 0.99)
    tgt = apply(m, obs[ok])
    pairs = [
        np.linalg.norm(h.project(xf[ok])[:, :2] - tgt, axis=1) / cam.focal
        for h in (cam, c)
    ]
    sift_readings = [
        {
            "within": int((d < 1.0).sum()),
            "median": float(np.median(d)) if len(d) else None,
        }
        for d in pairs
    ]
    ice = np.asarray(row["neutral"])[LAND]
    ask = cam.back(np.c_[ice, cam.project(ref)[2] * np.ones(len(ice))])
    shift = (c.project(ask)[:, :2] - ice) / cam.focal
    meta = dict(
        status="estimated",
        **result.json(),
        shift=shift.tolist(),
        features=len(tgt),
        sift=sift_readings,
    )
    return c, meta, image


def run(tag, cache="fixedmotion1", mode="wide", fold=0, unwarp=False):
    start = monotonic()
    out, folder = OUT / valid(tag), OUT / valid(cache)
    out.mkdir()
    allrows = {}
    for actor in CAST:
        cfg, pin = inputs(actor)
        raw = prepared(CAMS / (actor + "dev1"), cfg)
        v, t = raw["limit"], triangles(raw["q"])
        centers = np.array([v[ring].mean(0) for ring in raw["rings"]])
        ref = centers.mean(0)
        width = np.linalg.norm(centers[0] - centers[1]) / 63.0
        records = cfg["records"]
        if unwarp:
            import copy

            records = copy.deepcopy(records)
            for record in records.values():
                for obs in record["series"].values():
                    obs["marks"] = apply(
                        invert(np.asarray(obs["warp"])), np.asarray(obs["marks"])
                    ).tolist()
                    obs["warp"] = np.eye(2, 3).tolist()
        cams = [camera(records[k]) for k in ("front", "turn")]
        data = {}
        anchors = []
        for view, cam in zip(("front", "turn"), cams, strict=True):
            depth = raster(cam.project(v), t, *[int(j) for j in cam.size])[2]
            cells = []
            for act, row in records[view]["series"].items():
                key = "_".join((actor, view, act))
                if row["rejected"]:
                    data[view + "_" + act] = (None, dict(status="rejected"))
                    continue
                new, report, img = track(
                    folder, key, row, cam, depth, ref, width, mode, fold
                )
                data[view + "_" + act] = new, report
                title = act + "  "
                if new is not None:
                    d = np.array(report["shift"])[[0, -1], 1].round(2)
                    y = report["after"][1][0]
                    title += f"{report['train']} / {report['test']}    {y:.2f} mm"
                    print(
                        key,
                        "train",
                        report["train"],
                        "test",
                        report["test"],
                        "baseline",
                        round(report["before"][1][0], 2),
                        "held",
                        round(y, 2),
                        "dy",
                        d.tolist(),
                        report["features"],
                        flush=True,
                    )
                else:
                    print(key, report)
                    title += "insufficient"
                cells.append((img, title))
            anchors.append(cells)
        panel(("AA", "Brow", "Smile"), (261, 326), anchors).save(
            out / (actor + ".jpg"), quality=95, subsampling=0
        )
        book = {}
        for act in ("neutral", "aa", "brow", "smile"):
            poses = (
                [data[view + "_" + act][0] for view in ("front", "turn")]
                if act != "neutral"
                else cams
            )
            if act != "neutral" and any(
                records[view]["series"][act]["rejected"] for view in ("front", "turn")
            ):
                continue
            base = displacements(records, act, cams)
            post = (
                displacements(records, act, poses)
                if all(v is not None for v in poses)
                else None
            )
            book[act] = dict(
                before=base.tolist(), after=post.tolist() if post is not None else None
            )
            print(
                actor,
                act,
                "disparity",
                base[:, :2].round(2).tolist(),
                post[:, :2].round(2).tolist() if post is not None else None,
            )
        allrows[actor] = dict(
            pair=pin, cameras={k: v[1] for k, v in data.items()}, disparity=book
        )
    write(
        out / "motion.json",
        dict(
            cast=allrows,
            mode=mode,
            fold=fold,
            unwarp=unwarp,
            cache=cache,
            marks=LAND,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--cache", default="fixedmotion1")
    cli.add_argument("--mode", choices=["wide", "bone", "inner"], default="wide")
    cli.add_argument("--unwarp", action="store_true")
    cli.add_argument("--fold", type=int, default=0)
    run(**vars(cli.parse_args()))
