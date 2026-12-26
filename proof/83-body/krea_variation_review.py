"""Verify A and minor cheek and eye variants offline."""

import argparse
import csv
from io import StringIO
import time
from urllib.parse import parse_qsl, urlencode, urlsplit
import cv2
import numpy as np
from PIL import Image
from krea_cast_review import level
from krea_review import distance
from krea_variation import ROOT, SMILE, HERE, PRIOR, planned, account
from krea_smile_review import check, geometry
from krea_tint import BASE, digest, read, encode, exact
from krea_tint_review import records
from krea_tint_pack import backup, export, NOTE
from krea_spend import ledger

PIN = HERE / "krea-variation.json"
ARCHIVE = BASE / "Orla-707-variation-tests.zip"
PICKS = BASE / "Orla-707-variation.zip"
NOTE = """Orla | Softer smile, natural cheek and slightly brighter eyes

00 is the original 5B 707. Compare the three faces below.

A    control    The selected softer smile (firstbold5), regenerated on a
                new worker. The PNG is identical to the earlier original.
A1   plain      Removes only the sentence asking for a dimple.
A2   light03    As A1, with "catching the light" in the iris description.

Gleam tests the eyes alone. Light01 shows a more saturated alternative.
The measurements CSV also includes the other trials.
All PNGs are the original 768 x 960 outputs.
No input photo, regional sampling, geometric change, LoRA or retouching.
Use the matching API graph with the listed weights and seed.

""" + NOTE[NOTE.index("The CSV includes") :]


def checks(a):
    """Local contrast at the reported mark and iris lightness on a shared scale."""
    if a.shape != (450, 360, 3) or a.dtype != np.uint8:
        raise ValueError("Check common scale")
    light = cv2.cvtColor(a.astype("f") / 255, cv2.COLOR_RGB2LAB)[:, :, 0]
    y, x = np.indices(light.shape)
    d = np.hypot(abs(x - 180) - 72, y - 180)
    iris = (d >= 5) & (d <= 10) & (abs(y - 180) <= 5)
    cheeks = (abs(x - 180) > 55) & (abs(x - 180) < 97) & (y >= 224) & (y < 262)
    shade = cv2.GaussianBlur(light, (0, 0), sigmaX=2, sigmaY=5)
    # Look on the outer cheek pictured at left, away from the smile fold.
    # Only a dark groove flanked by lighter skin on *both* sides scores high.
    trough = (
        np.minimum(shade[300:342, 48:77], shade[300:342, 68:97]) - shade[300:342, 58:87]
    )
    return {
        k: round(float(v), 3)
        for k, v in dict(
            irisLeft=np.median(light[iris & (x < 180)]),
            irisRight=np.median(light[iris & (x > 180)]),
            iris=np.median(light[iris]),
            skin=np.median(light[cheeks]),
            groove=max(0.0, trough.max()),
        ).items()
    }


def measurements(root, name, r):
    with Image.open(root / (name + ".png")) as photo:
        return checks(level(photo.convert("RGB"), r["face"]))


def compare():
    a = read(SMILE / "firstbold5.metrics")
    buf = StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        [
            "sample",
            "A distance",
            "Ciara distance",
            "left iris",
            "right iris",
            "iris",
            "skin",
            "cheek dip",
            "upper",
            "lower",
            "width",
            "hair red",
            "G minus R",
        ]
    )
    for k in ["control", *sorted(n for n in planned() if n != "control")]:
        p = ROOT / (k + ".metrics")
        if not p.is_file():
            continue
        r = read(p)
        m = measurements(ROOT, k, r)
        table.writerow(
            [
                k,
                distance(a["face"], r["face"]),
                r["ciara"],
                *m.values(),
                *[r["lips"][j] for j in ("top", "bottom", "width")],
                r["hair"]["red"],
                r["iris"]["primary_g_minus_r"],
            ]
        )
    return buf.getvalue()


def verify(second=True):
    data = check(second, root=ROOT, graphs=planned(), prior=SMILE, archive=ARCHIVE)
    if data["control"]["photo"] != digest(SMILE / "firstbold5.png"):
        print("Control differs from previous worker")
    return data


def against_a(urls, original):
    """Keep A in the left pane instead of the earlier unmodified 5B."""
    ref = dict(parse_qsl(urlsplit(original).query))
    if ref["v"] != "firstbold5":
        raise ValueError("Check prior A")
    result = {}
    for k, url in urls.items():
        target = urlsplit(url)
        params = dict(parse_qsl(target.query))
        params.update(a=ref["b"], u=ref["v"])
        result[k] = target._replace(query=urlencode(params)).geturl()
    return result


def measure(names=None, follow=False):
    data = planned()
    pending = list(names or data)
    if not set(pending) <= data.keys():
        raise ValueError("Check measurement list")
    stop = time.monotonic() + 1800
    base = read(SMILE / "firstbold5.metrics")
    while pending:
        for n in list(pending):
            if follow and not all(
                (ROOT / (n + ext)).is_file() for ext in (".sha", ".history", ".png")
            ):
                continue
            r = records([n], root=ROOT, graphs=data)[n]
            exact(ROOT / (n + ".metrics"), encode(r), True)
            s = geometry(r, base)
            print(n, *s, flush=True)
            pending.remove(n)
        if pending:
            if time.monotonic() >= stop:
                raise TimeoutError(pending)
            time.sleep(2)


def pin(names):
    total = account(closed=True)
    item = ledger(ROOT, require_closed=True)["leases"][0]
    raw = verify()
    old = read(HERE / "krea-smile.json")
    if digest(ROOT / "lease/krea.json") != old["models"]:
        raise ValueError("Check model hashes")
    urls = export(
        names,
        root=ROOT,
        graphs=planned(),
        picks=PICKS,
        label="707 eye brightness",
        control=SMILE / "firstbold5.png",
        note=NOTE,
    )
    controls = {"control": raw["control"]["photo"] == old["photographs"]["firstbold5"]}
    urls = against_a(urls, old["links"]["firstbold5"])
    exact(ROOT / "features.csv", compare().encode(), True)
    return dict(
        previous=PRIOR,
        models=old["models"],
        count=len(raw),
        finalSamplers=len(raw),
        controls=controls,
        receipts=digest(ROOT / "receipts.json"),
        report=digest(ROOT / "report.json"),
        features=digest(ROOT / "features.csv"),
        versions=digest(ROOT / "camera-versions.txt"),
        selected=names,
        photographs={k: raw[k]["photo"] for k in names},
        archives={
            z.name: dict(bytes=z.stat().st_size, sha256=digest(z))
            for z in [PICKS, ARCHIVE]
        },
        links=urls,
        home=urls[names[0]],
        begin=item["started"],
        end=item["through"],
        status=item["state"],
        site=item["region"],
        seconds=item["seconds"],
        rate=item["rate"],
        newUSD=item["estimatedUSD"],
        totalUSD=total["estimatedUSD"],
        budgetUSD=total["budgetUSD"],
        signed=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--backup", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--measure", action="store_true")
    action.add_argument("--compare", action="store_true")
    action.add_argument("--follow", nargs="+")
    action.add_argument("--pin", nargs="+")
    args = cli.parse_args()
    if args.backup:
        verify(False)
        backup(root=ROOT, archive=ARCHIVE, graphs=planned())
        verify()
    elif args.verify:
        verify()
    elif args.compare:
        print(compare(), end="")
    elif args.measure or args.follow:
        measure(args.follow, bool(args.follow))
    else:
        selected = args.pin or read(PIN)["selected"]
        exact(PIN, encode(pin(selected)), bool(args.pin))
        print("Verified", digest(PIN))
