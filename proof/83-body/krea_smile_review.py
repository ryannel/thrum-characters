"""Audit 707 raw-prompt tests, verify the second copy and pin the closed job."""

import argparse
import csv
from io import StringIO
from zipfile import ZipFile
import numpy as np
from krea_smile import ROOT, TINT, PREVIOUS, planned, account
from krea_spend import ledger
from krea_tint import HERE, BASE, digest, read, exact, encode
from krea_tint_pack import audit, backup, export, NOTE
from krea_tint_review import records
from krea_cast_review import compare
from measure import POINTS

PIN = HERE / "krea-smile.json"
ARCHIVE = BASE / "Orla-707-smile-tests.zip"
PICKS = BASE / "Orla-707-smile.zip"
README = """Orla | copper hair, emerald eyes and fuller lips

00 is the original 5B 707. Compare the new portraits with 00 at the
same eye spacing. These are candidates for the design, not captures.

fixedlip4 is the recommended relaxed mouth with a fuller upper lip.
firstbold5 retains a smile and the closest shape to the supplied portrait
among these examples. The extra fullness is subtle.
fixedlip2 used an exaggerated cosmetic description to test the upper limit.
The cheeks, chin and expression also changed.
bothbold5 keeps the original first step and a slight smile.
control repeats the previous copper and emerald wording on a new worker.

Each PNG is the original file generated at 768 x 960. The TXT and ComfyUI
API graph specify every step, seed and guidance value. Start from noise.
There is no photo input, LoRA, regional transfer, local resize or retouching.
The first 49 share a final positive prompt. The stronger trials put lip
shape first. All retain the selected copper and emerald wording.

""" + NOTE[NOTE.index("The CSV includes") :]


def check(check_copy=True, *, root=ROOT, graphs=None, prior=TINT, archive=ARCHIVE):
    if graphs is None:
        graphs = planned()
    raw = audit(root=root, graphs=graphs)
    if {r["request"] for r in raw.values()} & {
        r["request"] for r in read(prior / "receipts.json").values()
    }:
        raise ValueError("Check prior requests")
    if (
        len(raw) != len(graphs)
        or not raw
        or any(r["samplerCached"] for r in raw.values())
    ):
        raise ValueError("Check samples")
    if check_copy:
        exact(root / "receipts.json", encode(raw), False)
        with ZipFile(archive) as z:
            if z.testzip() is not None or len(z.namelist()) != 1 + 3 * len(raw):
                raise ValueError("Check archive")
            if z.read("receipts.json") != encode(raw):
                raise ValueError("Check archived receipts")
            for n, r in raw.items():
                for ext in (".png", ".json", ".txt"):
                    if (
                        z.read(r["group"] + "/" + n + ext)
                        != (root / (n + ext)).read_bytes()
                    ):
                        raise ValueError("Archive mismatch " + n)
    print(
        len(graphs),
        "verified original PNGs, graphs and executed final samplers",
        flush=True,
    )
    return raw


def geometry(r, ref):
    """Keep the four changing mouth points out of the other-face comparison."""
    if POINTS[-4:] != [61, 291, 0, 17]:
        raise ValueError("Check mouth landmarks")
    points, baseline = [np.array(x["face"]["points"]) for x in (r, ref)]
    delta = np.linalg.norm(points[:-4] - baseline[:-4], axis=1)
    lips = r["lips"]
    return [
        round(float(delta.mean()), 4),
        r["change"],
        r["ciara"],
        r["roll"],
        lips["top"],
        lips["bottom"],
        lips["height"],
        lips["width"],
        lips["gap"],
        round(lips["height"] / lips["width"], 4),
        r["iris"]["primary_g_minus_r"],
        r["peaks"]["5"],
    ]


def comparisons(names):
    current = read(ROOT / "report.json")["records"]
    base = read(TINT / "control.metrics")
    rows = {
        "5B": base,
        "Emerald once": read(TINT / "fern0.metrics"),
        "Ruby": read(TINT / "ruby.metrics"),
        **current,
    }
    buf = StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        "sample,5B distance excluding mouth,5B distance,Ciara distance,roll,upper,lower,lip height,lip width,opening,height per width,G minus R,dark peaks".split(
            ","
        )
    )
    for k, r in rows.items():
        table.writerow([k, *geometry(r, base)])
    exact(ROOT / "shape.csv", buf.getvalue().encode(), True)
    frames = {"fill/direct5b": dict(base, variant="5B", seed=707)}
    for k in names:
        if k != "control":
            frames["smile/" + k] = dict(current[k], variant=k, seed=707)
    info = dict(concept=read(BASE / "series/casting.json")["concept"], frames=frames)
    for aligned, name in [(True, "aligned"), (False, "portraits")]:
        compare(info, frames.keys(), ROOT / (name + ".png"), aligned=aligned, ipd=144)


def pin(names):
    total = account(closed=True)
    item = ledger(ROOT, require_closed=True)["leases"][0]
    raw = check()
    if digest(ROOT / "lease/krea.json") != read(HERE / "krea-tint.json")["models"]:
        raise ValueError("Check stock weights")
    urls = export(
        names,
        root=ROOT,
        graphs=planned(),
        picks=PICKS,
        label="707 smile tests",
        control=TINT / "tulip0.png",
        note=README,
    )
    report = read(ROOT / "report.json")
    comparisons(names)
    return dict(
        previous=PREVIOUS,
        models=digest(ROOT / "lease/krea.json"),
        count=len(raw),
        finalSamplers=len(raw),
        control=report["control"],
        receipts=digest(ROOT / "receipts.json"),
        report=digest(ROOT / "report.json"),
        shape=digest(ROOT / "shape.csv"),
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
    action.add_argument("--pin", nargs="+")
    args = cli.parse_args()
    if args.backup:
        check(False)
        backup(root=ROOT, archive=ARCHIVE, graphs=planned())
        check()
    elif args.verify:
        check()
    elif args.measure:
        for n, r in records(root=ROOT, graphs=planned()).items():
            exact(ROOT / (n + ".metrics"), encode(r), True)
    else:
        selected = args.pin or read(PIN)["selected"]
        exact(PIN, encode(pin(selected)), bool(args.pin))
        print("Verified", digest(PIN))
