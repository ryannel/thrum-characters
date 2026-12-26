"""Audit native text-only portraits and inspect changes at matched eye spacing."""

import sys
import cv2
import numpy as np
from PIL import Image
from krea_tint import ROOT, BASE, OLD, planned, digest, read, encode, exact
from krea_seed_review import reception
from krea_cast_compare import eyes
from krea_cast_review import level
from krea_fill_audit import small_marks
from krea_review import report, distance
from capture_light import landmarks


def lip(points):
    """Three upper and lower thicknesses excluding the opening. Scale to IPD 144."""
    p = np.asarray(points)
    dx = p[473] - p[468]
    right = dx / np.linalg.norm(dx)
    down = right[::-1] * [-1, 1]
    vertical = p @ down * (144 / np.linalg.norm(dx))
    upper = vertical[[82, 13, 312]] - vertical[[37, 0, 267]]
    lower = vertical[[84, 17, 314]] - vertical[[87, 14, 317]]
    gap = vertical[[87, 14, 317]] - vertical[[82, 13, 312]]
    return dict(
        height=round(float(np.mean(upper + lower)), 3),
        top=round(float(upper.mean()), 3),
        bottom=round(float(lower.mean()), 3),
        gap=round(float(gap.mean()), 3),
        width=round(
            float(np.linalg.norm(p[61] - p[291]) * 144 / np.linalg.norm(dx)), 3
        ),
    )


def hair(pic):
    """Unmodified pixels from the crown and two waves in this fixed composition."""
    if pic.shape != (960, 768, 3):
        raise ValueError("Check capture size")
    region = {}
    for label, cut in dict(
        crown=np.s_[128:162, 343:451],
        left=np.s_[448:623, 116:164],
        right=np.s_[365:638, 569:609],
        skin=np.s_[264:301, 375:425],
    ).items():
        rgb = pic[cut].reshape(-1, 3)
        # Exclude clipped shadows and backdrop.
        p = rgb[
            (rgb[:, 0] > 42)
            & (rgb[:, 0] < 247)
            & (rgb[:, 0].astype(int) > rgb[:, 2].astype(int) + 20)
        ]
        if len(p) < 128:
            raise ValueError("Check patch " + label)
        lab = cv2.cvtColor((p[:, None, :].astype("f") / 255), cv2.COLOR_RGB2LAB)[
            :, 0, :
        ]
        region[label] = dict(
            n=len(p),
            lab=np.round(np.median(lab.astype("d"), axis=0), 2).tolist(),
            rgb=np.median(p, axis=0).tolist(),
        )
    region["red"] = round(
        float(np.mean([region[k]["lab"][1] for k in ("left", "right", "crown")])), 2
    )
    return region


def measurements(p):
    ref = read(OLD / "portraits.json")["records"]["direct5b"]["face"]
    target = read(BASE / "series/casting.json")["concept"]["face"]
    r = report(p, True)
    with Image.open(p) as raw:
        img = raw.convert("RGB")
        pixels = np.array(img)
        f = r["face"]
        if not f:
            raise ValueError("Missing portrait " + p.name)
        r.update(
            hair=hair(pixels),
            lips=lip(landmarks(pixels)),
            iris=eyes(level(img, f)),
            roll=round(float(np.degrees(np.arctan2(*f["axis"][::-1]))), 2),
            change=distance(ref, f),
            ciara=distance(target, f),
            peaks=small_marks(img, f)["counts"],
        )
    return r


def quick(rows):
    for n, r in rows.items():
        h = r["hair"]
        print(
            n.ljust(13),
            r["change"],
            r["ciara"],
            h["red"],
            *[h[k]["lab"][1] for k in ("crown", "left", "right", "skin")],
            r["iris"]["primary_g_minus_r"],
            r["iris"]["primary_g_minus_b"],
            r["lips"]["height"],
            r["lips"]["width"],
            r["peaks"]["5"],
            flush=True,
        )


def records(names=None, measure=True, *, root=ROOT, graphs=None):
    full = planned() if graphs is None else graphs
    ids = set()
    rows = {}
    for n in names if names else full:
        r = reception(n, full[n], directory=root)
        if r["request"] in ids:
            raise ValueError("Repeated request " + n)
        ids.add(r["request"])
        p = root / (n + ".png")
        with Image.open(p) as original:
            if original.size != (768, 960):
                raise ValueError(n)
            original.load()
        r["history"] = digest(p.with_suffix(".history"))
        r["size"] = [768, 960]
        ev = read(p.with_suffix(".history"))["status"]["messages"]
        r["cache"] = [
            k for code, d in ev if code == "execution_cached" for k in d["nodes"]
        ]
        if measure:
            r.update(measurements(p))
            quick({n: r})
        rows[n] = r
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["--base"]:
        quick({"5B": measurements(OLD / "direct5b.png")})
    elif sys.argv[1:] == ["--verify"]:
        sent = sorted(p.stem for p in ROOT.glob("*.sent"))
        if not sent or any(
            sorted(p.stem for p in ROOT.glob("*." + ext)) != sent
            for ext in ("sha", "history")
        ):
            raise ValueError("Check receipts")
        rows = records(sent, False)
        print(len(rows), "unique requests, all final samples ran")
    else:
        d = records(sys.argv[1:] or None)
        for k, r in d.items():
            exact(ROOT / (k + ".metrics"), encode(r), True)
