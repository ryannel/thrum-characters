"""Cross the fixed physical assembly with pre-screened alternate vowel exposures."""

from time import monotonic
import argparse
import cv2
import numpy as np
from PIL import Image
from archive101 import CACHE
from correspond import BASE
from poses109 import OUT, valid, digest, write, read, load
from local108 import Model, View
from separate109 import pose, material
from proof109 import picture, edges
from window109 import extract
from overlay109 import mark
from evidence107 import patch
from smile104 import panel
from depth_inputs import REF
from mouth import GROUPS
from inspection.visibility import infer, dice
from vowel_check import read_frame
from vowel_matrix import judge


def compose(m):
    return np.vstack([np.asarray(m), [0.0, 0.0, 1.0]])


def recrop(case, v, db, method, ref, codec=None):
    item = db[method]
    k = v.name
    # Inverse sampling from the prior's 0.16 mm crop, through the fixed
    # neutral head into the common native-pixel smile crop. The camera and
    # the crop origin are identical for the entire sweep.
    neutral = ref["pairs"][k]["tests"]["neutral"]
    if not neutral["reliable"] or not item["pose"]["reliable"]:
        return
    transform = (
        compose(db["smile"]["crop"])
        @ compose(neutral["matrix"])
        @ compose(v.z["affine"])
    )
    key = item["probe"]["key"]
    if len(key) != 64 or any(j not in "0123456789abcdef" for j in key):
        raise ValueError("Check probe")
    file = BASE / "vowel_readings" / (key + ".npz")
    if item["probe"]["sha"] != digest(file):
        raise ValueError("Replaced observation")
    with np.load(file) as z:
        prob = z["prob"]
    n, x, stat, _ = cv2.connectedComponentsWithStats(
        (prob.mean(0).argmax(-1) > 0).astype("B")
    )
    if n < 2:
        raise ValueError("Missing mouth")
    support = cv2.dilate(np.uint8(x == 1 + stat[1:, 4].argmax()), np.ones((7, 7), "B"))
    support = cv2.resize(support, (600, 400), interpolation=cv2.INTER_NEAREST) > 0
    full, _, sha = read_frame(case, method)
    if sha != item["sha"]:
        raise ValueError("Replaced photograph")
    grid = np.linalg.inv(compose(item["crop"])) @ transform
    rgb = cv2.warpAffine(
        full, grid[:2], (600, 400), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    )
    row = {"rgb": rgb, "affine": v.z["affine"]}
    if codec is not None:
        from vowel_check import probe
        from inspection.sam import stamp
        from archive101 import Sample

        shot = Sample("v" + stamp(rgb)[:32], rgb, None, sha, case[0], k, case[1])
        fields, _, receipt = probe(*codec, shot)
        row["reading"] = receipt
        for kind, g in fields.items():
            for field in ("likely", "core", "possible"):
                row[kind + "_" + field] = getattr(g, field)
        # Reconstruct the union on the same support for the conflict detector.
        with np.load(BASE / "vowel_readings" / (receipt["key"] + ".npz")) as z:
            prob = z["prob"]
        n, x, stat, _ = cv2.connectedComponentsWithStats(
            (prob.mean(0).argmax(-1) > 0).astype("B")
        )
        support = (
            cv2.resize(
                cv2.dilate(
                    np.uint8(x == 1 + stat[1:, 4].argmax()), np.ones((7, 7), "B")
                ),
                (600, 400),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        whole = infer(prob, tuple(range(1, 8)), support.shape, support)
        for field in ("likely", "core", "possible"):
            row["whole_" + field] = getattr(whole, field)
        result = View.build(k, row, v.frame.lens)
        result.shell = v.shell
        return result
    for kind, c in {**GROUPS, "whole": tuple(range(1, 8))}.items():
        h = infer(prob, c, support.shape, support)
        if kind in item["area"] and int(h.likely.sum()) != item["area"][kind]:
            raise ValueError("Changed evidence")
        for field in ("likely", "core", "possible"):
            row[kind + "_" + field] = (
                cv2.warpAffine(
                    getattr(h, field).astype("B"),
                    transform[:2],
                    (600, 400),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
                )
                > 0
            )
    out = View.build(k, row, v.frame.lens)
    out.shell = v.shell
    return out


def run(
    tag,
    cache,
    source="exposure4",
    actions=("aa", "ee"),
    views=("low", "right45"),
    methods=("prior", "still", "seen", "info", "pair"),
    physical=False,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, db = load(cache)
    m = Model(d["src"], d["travel"])
    if m.seal["geometry"] != d["shape"] or m.seal["motion"] != d["motion"]:
        raise ValueError("Rig changed")
    path = CACHE / valid(source) / "edits.json"
    codec = None
    if physical:
        from archive101 import encoder
        from calibrate101 import restore

        sensor = encoder()
        codec = (sensor, restore(sensor, CACHE / "readout2"))
    entries = read(path)
    ref = read(REF)
    res = {}
    try:
        for a in actions:
            p = pose(m, db[a], 0, "live")
            sheets = []
            for k in views:
                original = m.views[a][k]
                r = entries[a + "_" + k]
                case = ("nessa", a, k)
                frame, b = picture(m, original, p, 58)
                y, x = np.nonzero(original.z["opening_likely"])
                center = np.array([np.median(x), np.median(y)])

                def tile(im):
                    return patch(im, center, (173, 107))

                fields = {}
                for method in methods:
                    record = r[method]
                    flags = judge(record)[1]
                    column = fields[method] = dict(flags=flags, sha=record["sha"])
                    v = recrop(case, original, r, method, ref, codec)
                    if v is None:
                        print(a, k, method, flags, "failed camera", flush=True)
                        continue
                    if codec:
                        column["reading"] = v.z["reading"]
                    test = extract(v)
                    refpic = tile(Image.fromarray(v.z["rgb"]))
                    if method == "prior":
                        same = original.z["rgb"]
                        absdiff = abs(v.z["rgb"].astype(float) - same)
                        column["control"] = dict(
                            rgb_mae=float(absdiff.mean()),
                            overlap={
                                f: dice(v.z[f + "_likely"], original.z[f + "_likely"])
                                for f in GROUPS
                            },
                        )
                        if absdiff.mean() > 4.0:
                            raise ValueError(("Check registration", column))
                    s, lab = m.project(v, p)
                    if not np.array_equal(b, lab):
                        raise ValueError("Pose or camera moved")
                    column.update(
                        chords=edges(v, None),
                        fit=material(v, s, b),
                        exclude=sorted(v.exclude),
                    )
                    fits = []
                    if test is not None and test.width > 0:
                        marked = tile(mark(v, b, test))
                        for extra in (0.0, 0.32, 0.64, 1.0):
                            fits.append(
                                test.check(b == 7, b == 3, b >= 3, allowance=extra)
                            )
                        column.update(space=fits)
                        q = fits[0]
                        summary = [
                            q["width"],
                            q["upper_mm"],
                            q["possible"]["rejected_mm"],
                            fits[2]["possible"]["rejected_mm"],
                        ]
                        msg = (
                            "Shortage in %.2f of %.2f mm" % (summary[2], summary[1])
                            if summary[1] > 0
                            else "No upper row"
                        )
                        print(
                            a,
                            k,
                            method,
                            flags,
                            summary,
                            round(column["fit"]["fields"]["opening"]["dice"], 3),
                            flush=True,
                        )
                    else:
                        marked = refpic
                        msg = "Insufficient visible enamel"
                        print(a, k, method, flags, msg, flush=True)
                    if method in ("prior", "still"):
                        caption = (
                            "Source screen passed"
                            if not flags
                            else "Flagged    " + ", ".join(flags[:2])
                        )
                        row = [
                            (refpic, k + "    " + method.title() + "    " + a.upper()),
                            (tile(frame), caption),
                            (marked, msg),
                        ]
                        sheets.append(row)
                res[a + "_" + k] = fields
            panel(
                ["Photograph", "Same sculpt", "Teal limit  /  Gold upper edge"],
                (422, 260),
                sheets,
            ).save(out / (a + ".png"))
    finally:
        m.close()
    write(
        out / "alternate.json",
        dict(
            cache=cache,
            sha=digest(OUT / cache / "study.json"),
            targets=m.seal,
            physical=physical,
            inputs=digest(path),
            source=source,
            frame=digest(REF),
            results=res,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("cache")
    cli.add_argument("--source", default="exposure4")
    cli.add_argument("--physical", action="store_true")
    run(**vars(cli.parse_args()))
