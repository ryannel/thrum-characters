"""Audit material thickness and the changing section of the live lip wall.

These statistics identify engineering risks in a proposed deformation.
They are independent of the photographic aperture comparison.
"""

import argparse
from time import monotonic
from itertools import combinations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from plates import label, INK, MINT, MUTED, BG, AMBER
from perform_views import Face
from lip_rings import BOOTH
from oral_contact import gather
from perform import change
from articulation100 import blend
from target import read, HOME, SUBJECT
from cache100 import valid, ROOT
from inspection.records import Record, signature, contract, checksum
from harness.labial_shell import Band
from conform import islands
from archive101 import CACHE


def cut(p, t, group, axis, x):
    val = p[t, axis] - x
    m = (val.min(1) <= 0) & (val.max(1) > 0)
    v = p[t[m]]
    a = val[m]
    b = np.roll(a, 1, 1)
    i, j = np.where((a <= 0) != (b <= 0))
    k = b[i, j] / (b[i, j] - a[i, j])
    sec = v[i, j] * k[:, None] + v[i, j - 1] * (1 - k)[:, None]
    return sec.reshape(-1, 2, 3), group[m]


def profile(d, k, kind=0, q=1.8):
    p = d[k]
    t = d["t"]
    r = d["r"]
    B = d["B"]
    s, tag = cut(p, t, r, kind, q)
    w, h = 447, 389
    img = Image.new("RGB", (w * 2, h * 2), BG)
    dr = ImageDraw.Draw(img)
    pal = {
        0: (230, 151, 121),
        4: (240, 234, 216),
        5: (207, 112, 151),
        6: (154, 111, 113),
    }
    ax = (2, 1) if kind == 0 else (0, 2)
    span = 58 if kind == 0 else 85
    cen = np.array([-17, -9]) if kind == 0 else np.array([0, -19])

    def proj(s):
        return (s[..., list(ax)] - cen) * [w * 2 / span, -w * 2 / span] + [w, h]

    for j in range(-105, 52, 5):
        a, b = proj(np.array([j, j, j]))
        dr.line([(a, 0), (a, h * 2)], fill=(36, 45, 55), width=1)
        dr.line([(0, b), (2 * w, b)], fill=(36, 45, 55), width=1)
    for line, g in zip(proj(s), tag):
        if g not in pal:
            continue
        dr.line([tuple(a) for a in line], fill=pal[g], width=5 if g in (4, 0) else 3)
    if kind == 0:
        for c in (0, 19):
            v = p[B[0, :, c]]
            for j, (a, b) in enumerate(proj(v)[:9]):
                if j in (2, 7):
                    col = MINT if j == 2 else AMBER
                    dr.ellipse((a - 6, b - 6, a + 6, b + 6), fill=col, outline=BG)
    else:
        for u in B:
            for j in (2, 7):
                path = proj(p[u[j]])
                dr.line(
                    [tuple(v) for v in path], fill=MINT if j == 2 else AMBER, width=5
                )
    return img.resize((w, h), Image.Resampling.LANCZOS)


RED = (248, 128, 100)
BLUE = (114, 169, 221)


def layout(master, title, d, band, v):
    # Same 5 mm grid at rest and in the active state.
    screen = Image.new("RGB", (1373, 860), BG)
    dr = ImageDraw.Draw(screen)
    for i, k in enumerate(("rest", "pose")):
        x = 450 * i
        screen.paste(profile(d, k), (x, 40))
        screen.paste(profile(d, k, 1, 2), (x, 432))
        label(
            dr,
            (x + 12, 7),
            master + "   /   " + ("Rest" if not i else title),
            20,
            INK,
            True,
        )
    label(
        dr,
        (10, 826),
        "Incisors above    /    Plan below      ·      Grid    5 mm      ·      Wet margin in green",
        16,
        MUTED,
    )
    x = 920
    label(dr, (x, 8), "Lip wall    /    Relative to rest", 20, INK, True)
    tau, area, _, _ = band.data(v)
    length = tau / band.T
    gap = np.full((2, 6, 20), np.nan)
    for i, (name, field) in enumerate(
        (
            ("Signed thickness", length),
            ("Local area", area),
            ("Volume proxy", length * area),
        )
    ):
        y = 49 + i * 248
        gap.ravel()[band.idx] = field
        label(dr, (x, y), name, 19)
        label(
            dr,
            (x, y + 28),
            "Upper                       Corner                     Lower",
            14,
            MUTED,
        )
        for h in range(2):
            for r in range(6):
                for c in range(20):
                    z = gap[h, r, c]
                    col = (55, 73, 91)
                    if np.isfinite(z):
                        k = np.clip(abs(z - 1.0) / 0.70, 0.0, 1.0)
                        col = tuple(
                            np.rint(
                                np.array(RED if z < 1.0 else BLUE) * k
                                + np.array((180, 204, 192)) * (1 - k)
                            ).astype(int)
                        )
                        if z <= 0:
                            col = (251, 43, 52)
                    a = x + c * 21
                    b = y + 51 + h * 78 + r * 12
                    dr.rectangle([a, b, a + 18, b + 10], fill=col)
        stats = []
        for zone in ("upper", "corner", "lower"):
            sel = band.zones[zone] & band.unique
            stats.append("%+.0f%%" % (100 * (np.median(field[sel]) - 1.0)))
        for j, t in enumerate(stats):
            label(dr, (x + j * 164, y + 209), t, 19, INK, True)
    for i, (t, col) in enumerate(
        (("Loss", RED), ("Rest", MINT), ("Gain", BLUE), ("Unknown", MUTED))
    ):
        label(dr, (x + 100 * i, 798), t, 16, col, True)
    label(
        dr, (x, 827), "Two sides   ·   Each cell follows a material column", 15, MUTED
    )
    return screen


def states(f, actions, sweep):
    poses = {k: f.rec["actions"][k]["controls"] for k in actions}
    for k in actions:
        yield k, "full", poses[k]
    if sweep:
        for a, b in combinations(["rest", *sorted(poses)], 2):
            for u in (0.25, 0.5, 0.75):
                yield a + "-" + b, "at" + str(int(100 * u)), blend(
                    poses.get(a, {}), poses[b], u
                )


def checks(book, key, band, stats, v):
    t, area, _, _ = band.data(v)
    length = t / band.T
    for name, g in band.zones.items():
        subset = g & band.unique
        observed = stats[name]
        expected = len(
            np.unique(
                band.b.ravel()[np.isin(np.indices(band.b.shape)[2].ravel(), COLS[name])]
            )
        )
        coverage = observed["sites"] / expected
        for meter, field, tol, threshold in (
            ("thinning", np.maximum(0.0, 1.0 - length), 3.0, 33.0),
            ("volume", abs(1.0 - area * length), 4.0, 42.0),
            ("dilation", np.maximum(0.0, area - 1.0), 6.0, 65.0),
        ):
            vals = 100.0 * field[subset]
            value = float(np.median(vals))
            status = (
                "excess"
                if value > threshold
                else "inspect" if value > 0.67 * threshold else "close"
            )
            stations = {
                str(i): float(u) for i, u in zip(band.outer[subset], vals, strict=True)
            }
            book.add(
                key,
                name,
                meter,
                status,
                "pp",
                error=value,
                tolerance=tol,
                coverage=coverage,
                details=observed,
                stations=stations,
            )
        count = observed["reversed"]
        book.add(
            key,
            name,
            "reversal",
            "failed" if count else "close",
            "columns",
            error=count,
            coverage=coverage,
            details=observed,
        )


COLS = {"upper": range(7), "corner": range(8, 15), "lower": range(16, 20)}


def evaluate(master, label, actions=None, sweep=False):
    tick = monotonic()
    path = HOME / valid(master)
    sha = checksum(path / SUBJECT.blend)
    if sha != read(path / "master.json")["sha256"]:
        raise ValueError("Check rig receipt")
    out = CACHE / valid(label)
    if out.exists():
        raise FileExistsError(label)
    f = Face(master, "angles")
    if not actions:
        actions = sorted(k for k in f.rec["actions"] if k not in ("blink", "seal"))
    if not set(actions) <= set(f.rec["actions"]) or len(set(actions)) != len(actions):
        raise ValueError("Check states")
    q, _, isl = islands()
    b = np.asarray(BOOTH)
    v0, p0 = gather(f, None)
    band = Band(b, q, isl == 1, f.L, v0)
    rules = contract(
        [
            Path(__file__),
            ROOT / "pipeline/harness/labial_shell.py",
            Path(__file__).with_name("oral_contact.py"),
        ]
    )
    book = Record(SUBJECT.stem, master, sha, "stress", "lipwall", rules)
    out.mkdir()
    top = {}
    for k, stage, ctrl in states(f, actions, sweep):
        p = change(f.keys, ctrl) + f.origin
        v = p[: len(f.rest)]
        case = book.case(
            k,
            stage,
            dict(
                pose=k,
                phase=stage,
                chart=signature(b.tolist()),
                topology=signature(q.tolist()),
            ),
            recipe=signature(ctrl),
        )
        stats = band.stats(v)
        checks(book, case, band, stats, v)
        fn = k + "_" + stage + ".jpg"
        # Display every endpoint and each pair's worst interval for that pair.
        score = max(1 - g["thickness"][0] + g["reversed"] for g in stats.values())
        if k not in top or score > top[k][0]:
            top[k] = (score, case, fn, p)
        print(
            case,
            [round(g["thickness"][1], 2) for g in stats.values()],
            sum(g["reversed"] for g in stats.values()),
        )
    for score, case, fn, p in top.values():
        d = dict(t=f.t, r=f.r, B=b, rest=p0 - f.seam, pose=p - f.seam)
        layout(master, case, d, band, p[: len(v0)]).save(
            out / fn, quality=95, subsampling=0
        )
        book.cases[case]["plate"] = fn
    book.save(
        out,
        seconds=round(monotonic() - tick, 2),
        sweep=sweep,
        actions=actions,
        possible=int(len(np.unique(band.b))),
        measured=int(band.unique.sum()),
        basis=checksum(path / "recipes.json"),
    )
    print(label, len(book.cases), len(book.rows), round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+")
    cli.add_argument("--sweep", action="store_true")
    evaluate(**vars(cli.parse_args()))
