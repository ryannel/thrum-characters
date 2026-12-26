"""Verify the closed private Krea run offline and pin a small public evidence file."""

from argparse import ArgumentParser
from hashlib import sha256
from zipfile import ZipFile
from krea_camera import HOME, HERE, CAMERAS, VIEWS, verify, digest
from krea_review import TARGET, PORTRAIT, bank
from krea_spend import ledger

LOCK = HERE / "krea-series.json"
BUNDLES = (
    "Orla-Turbo-text",
    "Ciara-Krea-native",
    "Ciara-bob-to-auburn",
    "Ciara-A8-Turbo",
    "Orla-Krea-front",
    "Orla-Krea-soft",
    "Orla-Krea-turn",
    "Orla-Krea-heads",
    "Orla-Krea-normals",
    "Orla-Krea-directions16",
    "Krea-mapped-repeats",
)
REPORTS = (
    "series/casting",
    "series/optics",
    "series/bob",
    "series/pilots",
    "series/marks-spacing",
    "series/marks-facecast",
    "series/fresh-warm",
    "series/mapped-evidence",
    "series/head-turn",
    "series/overlaps",
    "series/catalog",
    "series/camera-review",
    "observations/cameras",
    "observations/evidence",
    "observations/head-directions/evidence",
)


def receipts():
    queued = {p.stem for p in HOME.glob("*.sent")}
    pictures = {p.stem for p in HOME.glob("*.sha")}
    if queued - pictures != {"orbit90", "orbit180"} or pictures - queued:
        raise ValueError("Check Krea queue")
    runs = {}
    requests = set()
    for k in sorted(pictures):
        proof = verify(k)
        history = HOME / (k + ".history")
        uid = bank.read(history)["prompt"][1]
        if uid in requests or proof["samplerCached"]:
            raise ValueError("Cached or shared request " + k)
        requests.add(uid)
        runs[k] = dict(
            graph=proof["graph"],
            picture=proof["photo"],
            history=digest(history),
            inputs=proof["inputs"],
        )
    receipt = bank.encode(runs)
    (HOME / "series" / "receipts.json").write_bytes(receipt)
    return dict(
        submitted=len(queued),
        pictures=len(runs),
        independent=len(requests),
        cancelled=sorted(queued - pictures),
        receiptSHA=sha256(receipt).hexdigest(),
    )


def package(n):
    path = HOME / (n + ".zip")
    with ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Check " + n)
        count = len(z.namelist())
    return dict(bytes=path.stat().st_size, sha256=digest(path), members=count)


def evidence():
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Check supplied image")
    costs = ledger(require_closed=True)
    counts = receipts()
    bundles = {n: package(n) for n in BUNDLES}
    reports = {n: digest(HOME / (n + ".json")) for n in REPORTS}
    data = {n: bank.read(HOME / (n + ".json")) for n in REPORTS}
    cast = data["series/casting"]
    mapped = data["series/mapped-evidence"]
    heads = data["series/head-turn"]
    sensors = data["observations/evidence"]
    angles = {v: list(VIEWS[v]) for v in CAMERAS}
    if (
        mapped["cameras"] != angles
        or set(heads["records"]) != set(angles)
        or set(sensors["records"]) != set(angles)
        or len(mapped["subjects"]) != 2
        or any(d["inputs"] or d["samplerCached"] for d in cast["frames"].values())
    ):
        raise ValueError("Incomplete evidence")
    return dict(
        target=PORTRAIT,
        records=counts,
        privateReports=reports,
        privateZips=bundles,
        budgetUSD=costs["budgetUSD"],
        estimatedUSD=costs["estimatedUSD"],
        leases=[
            {k: v[k] for k in ("lease", "state", "rate", "seconds", "estimatedUSD")}
            for v in costs["leases"]
        ],
        cast=dict(
            count=len(cast["frames"]), shortlist=cast["shortlist"], urls=cast["viewers"]
        ),
        cameras=angles,
        subjects=[
            dict(subject=s["subject"], summary=s["summary"], url=s["url"])
            for s in mapped["subjects"]
        ],
        scheduledRepeats={
            k: mapped["sequences"]["fresh-warm"][k] for k in ("cold", "warm", "repeat")
        },
        assembled=data["series/catalog"]["urls"],
        headViews=heads["urls"],
        sensorViews=sensors["urls"],
        directionViews=data["observations/head-directions/evidence"]["urls"],
        sameGuideForBoth=True,
        signed=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument(
        "--pin",
        action="store_true",
        help="Write the first evidence pin after checking the closed receipts",
    )
    args = cli.parse_args()
    data = evidence()
    payload = bank.encode(data)
    if args.pin:
        with LOCK.open("xb") as f:
            f.write(payload)
    if LOCK.read_bytes() != payload:
        raise ValueError("Unexpected change to evidence")
    print(
        "Verified", data["records"], len(data["privateZips"]), "archives", digest(LOCK)
    )
