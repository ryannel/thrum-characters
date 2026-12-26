"""Cross-check all five closed rentals, original camera evidence, and new trials."""

from argparse import ArgumentParser
from hashlib import sha256
from zipfile import ZipFile

from krea_camera import HERE, CAMERAS, VIEWS
from krea_archive import package, LOCK
from krea_review import digest, bank
from krea_rawpod import account, roster, verify_plans
from krea_seed_review import get, reception
from krea_seed_proof import sequences, CHOICE, NAMES, RUNS, PARTS
from krea_switch import ROOT, FIRST
from krea_seed_export import timing
from krea_spend import ledger

PIN = HERE / "krea-seed.json"
PACKS = {
    "timing-audit": "Orla-Krea-text-timing",
    "pilots-audit": "Orla-Krea-seed-pilots",
    "turn-audit": "Orla-Krea-seed-turn",
    "checks": "Orla-Krea-seed-checks",
}


def audit():
    cost = account(closed=True)
    latest = ledger(ROOT, require_closed=True)["leases"][0]
    prev = bank.read(LOCK)
    if prev["estimatedUSD"] != ledger(FIRST, require_closed=True)["estimatedUSD"]:
        raise ValueError("Check prior receipts")
    reports = {}
    packages = {}
    for filename, name in PACKS.items():
        p = ROOT / (filename + ".json")
        packages[name] = package(name)
        with ZipFile(FIRST / (name + ".zip")) as z:
            if z.read("evidence.json") != p.read_bytes():
                raise ValueError("Wrong proof in " + name)
        reports[filename] = bank.read(p)
    plan = roster()
    verify_plans(list(plan))
    if len(plan) != 145 or any(
        {p.stem for p in ROOT.glob("*." + ext)} != set(plan)
        for ext in ["sent", "history", "sha"]
    ):
        raise ValueError("Incomplete sequence")
    receipts = {}
    requests = {
        bank.read(p)["prompt"][1]
        for p in FIRST.glob("*.history")
        if p.with_suffix(".sent").exists()
    }
    for key in ("timing", "pilots", "turn"):
        report = reports[key + "-audit"]
        if key == "timing":
            if report["sequence"] != timing(report["records"]):
                raise ValueError("Check raw prompts")
        else:
            for g, trial in sequences(key == "pilots").items():
                for n, graph in trial.items():
                    graph["save"]["inputs"]["filename_prefix"] = n
                    if (
                        bank.read(get(n).with_suffix(".json")) != graph
                        or report["records"][n]["group"] != g
                    ):
                        raise ValueError("Check generation method " + n)
            for n, sha in report["masks"].items():
                if digest(ROOT / "inputs" / n) != sha:
                    raise ValueError(n)
        for n, r in report["records"].items():
            record = reception(n, plan[n])
            if (
                n in receipts
                or record["request"] in requests
                or any(r[k] != v for k, v in record.items())
            ):
                raise ValueError("Missing or repeated sample " + n)
            requests.add(record["request"])
            receipts[n] = dict(**record, history=digest(get(n).with_suffix(".history")))
    if set(receipts) != set(plan):
        raise ValueError("Incomplete records")
    turn = reports["turn-audit"]
    raw = reports["timing-audit"]
    marks = reports["checks"]
    if turn["angles"] != {v: list(VIEWS[v]) for v in CAMERAS} or turn[
        "shape"
    ] != bank.read(ROOT / "shapes.json"):
        raise ValueError("Camera evidence")
    for group in (turn["joins"], marks["annotations"], marks["samples"]):
        for n, r in group.items():
            if digest(get(n)) != r["photo"] or n in receipts:
                raise ValueError("Missing or incorrect derivative " + n)
    for v in CAMERAS:
        if marks["views"][v]["photo"] != receipts["oneahead" + v]["photo"]:
            raise ValueError(v)
        for r in RUNS:
            for c in NAMES:
                for p in PARTS:
                    if (
                        turn["joins"][r + c + "join" + v][p]
                        != receipts[r + c + p + v]["photo"]
                    ):
                        raise ValueError("Join evidence")
    receipt = bank.encode(receipts)
    (ROOT / "all-receipts.json").write_bytes(receipt)
    return dict(
        previous=digest(LOCK),
        receipts=sha256(receipt).hexdigest(),
        pictures=len(receipts),
        independent=len(receipts),
        textOnly=len(raw["records"]),
        pilots=len(reports["pilots-audit"]["records"]),
        cameras=len(turn["records"]),
        angles=turn["angles"],
        choice=CHOICE,
        repeat={
            k: {i: r[i] for i in ("exact", "over8")} for k, r in turn["repeat"].items()
        },
        body=turn["shape"]["one14"]["gap"],
        originals={
            n: raw["records"][n]["photo"]
            for n in ("equal", "purecolour", "irisi1", "outlinedummy3")
        },
        low={v: d["medianPx"] for v, d in marks["low"].items()},
        packages=packages,
        begin=latest["started"],
        end=latest["through"],
        status=latest["state"],
        seconds=latest["seconds"],
        rate=latest["rate"],
        estimatedUSD=cost["estimatedUSD"],
        budgetUSD=cost["budgetUSD"],
        links=turn["urls"],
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
        raise ValueError("Check closed seed trials")
    print("Verified", digest(PIN))
