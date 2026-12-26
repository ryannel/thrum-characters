"""Audit the local 707 portrait, three repeat pairs, and six closed Krea workers."""

from argparse import ArgumentParser
from hashlib import sha256
from zipfile import ZipFile

from krea_archive import package
from krea_camera import CAMERAS, VIEWS, HERE
from krea_flash_checks import TRACES
from krea_flash_proof import receipts, config, pair, RUNS, GUARDED, TURNS, COPPER
from krea_latent_pick import recipe
from krea_latent_review import path
from krea_latent_run import ROOT, account, PREV, prior
from krea_review import digest, bank
from krea_seed_pin import PIN as EARLIER
from krea_spend import ledger
from krea_switch import FIRST


PIN = HERE / "krea-latent.json"
PACKS = {
    "raw": "Orla-Krea-text-latents",
    "camera-proof": "Orla-Krea-camera-latents",
    "aperture-proof": "Orla-Krea-skin-samples",
}


def audit():
    cost = account(closed=True)
    latest = ledger(ROOT, require_closed=True)["leases"][0]
    prev = bank.read(EARLIER)
    if prev["estimatedUSD"] != prior(closed=True)["estimatedUSD"] or prev[
        "receipts"
    ] != digest(PREV / "all-receipts.json"):
        raise ValueError("Check prior receipts")
    earlier = {
        bank.read(p)["prompt"][1]
        for origin in (FIRST, PREV)
        for p in origin.glob("*.history")
        if p.with_suffix(".sent").exists()
    }
    data = receipts()
    if any(t["request"] in earlier for t in data.values()):
        raise ValueError("Reused request")
    sources = {}
    packages = {}
    for filename, name in PACKS.items():
        p = ROOT / (filename + ".json")
        packages[name] = package(name)
        with ZipFile(FIRST / (name + ".zip")) as z:
            if z.read("evidence.json") != p.read_bytes():
                raise ValueError("Unexpected report")
        sources[filename] = bank.read(p)
    raw, cam, check = (sources[k] for k in PACKS)
    if check["cameras"] != digest(ROOT / "camera-proof.json") or cam["angles"] != {
        v: list(VIEWS[v]) for v in CAMERAS
    }:
        raise ValueError("Camera evidence")
    groups = config()
    if set(cam["records"]) != {n for g in groups.values() for n in g}:
        raise ValueError("Camera plan")
    for group, posed in ((raw, False), (cam, True)):
        if set(group["records"]) != {
            n for n, item in data.items() if bool(item["inputs"]) == posed
        }:
            raise ValueError("Evidence partition")
        for n, r in group["records"].items():
            if any(r[k] != v for k, v in data[n].items() if k != "history"):
                raise ValueError("Changed original " + n)
    for n, r in cam["sources"].items():
        if raw["records"][n] != r:
            raise ValueError("Changed origin " + n)
    for n, s in {**cam["inputs"], **cam["extra"]}.items():
        if digest(ROOT / "inputs" / n) != s:
            raise ValueError(n)
    pairs = {}
    for (a, b), label in zip(
        (RUNS, GUARDED, TURNS), ("repeat", "guardedRepeat", "redRepeat"), strict=True
    ):
        diff = {v: pair(a + v, b + v, data) for v in CAMERAS}
        if diff != cam[label]:
            raise ValueError("Changed repeat " + a)
        pairs[a] = dict(
            exact=sum(v["identical"] for v in diff.values()),
            over8=sum(v["over8"] for v in diff.values()),
        )
        doc = check["sets"][a]
        if doc["marks"] != TRACES[a] or set(doc["views"]) != set(CAMERAS):
            raise ValueError(a)
        for n, item in doc["files"].items():
            if n in data or digest(path(n)) != item["photo"]:
                raise ValueError("Changed derivative " + n)
    name = "Ciara-707-Orla"
    packages[name] = package(name)
    graph = path(COPPER).with_suffix(".json")
    with ZipFile(FIRST / (name + ".zip")) as z:
        if z.read("prompt.txt") != recipe(bank.read(graph)).encode() or any(
            z.read(p.name) != p.read_bytes() for p in (graph, path(COPPER))
        ):
            raise ValueError("Changed selection")
    receipt = bank.encode(data)
    (ROOT / "all-receipts.json").write_bytes(receipt)
    return dict(
        previous=digest(EARLIER),
        receipts=sha256(receipt).hexdigest(),
        pictures=len(data),
        finalSamplers=len(data),
        textOnly=len(raw["records"]),
        pose=len(cam["records"]),
        angles=cam["angles"],
        repeat=pairs,
        choice=cam["redChoice"],
        originals={n: raw["records"][n]["photo"] for n in cam["sources"]},
        low={
            a: {v: d["medianPx"] for v, d in x["low"].items()}
            for a, x in check["sets"].items()
        },
        packages=packages,
        begin=latest["started"],
        end=latest["through"],
        status=latest["state"],
        seconds=latest["seconds"],
        rate=latest["rate"],
        estimatedUSD=cost["estimatedUSD"],
        budgetUSD=cost["budgetUSD"],
        portrait=raw["urls"][COPPER],
        links=cam["urls"],
        checks=check["sets"][TURNS[0]]["urls"],
        signed=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pin", action="store_true")
    args = cli.parse_args()
    evidence = bank.encode(audit())
    if args.pin:
        with PIN.open("xb") as f:
            f.write(evidence)
    if PIN.read_bytes() != evidence:
        raise ValueError("Check closed 707 trials")
    print("Verified", digest(PIN))
