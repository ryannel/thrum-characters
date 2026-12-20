"""One reviewed turntable for every pixel, including the front.

The ordinary capture checks remain active for the seeded turntable prompt.
Map requests send just the hash-checked colour atlas. The original photograph
can condition the atlas and identify the subject but supplies no map pixels.
"""

import argparse
import importlib.util
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "78-depth"))
from common import ROOT, sha, save, read
from turnaround import capture, admit, conditioning


def _accounting():
    # Earlier studies also have a script called capture.py. Never make one
    # script depend on which study happened to run first in this process.
    spec = importlib.util.spec_from_file_location(
        "thrum_accounting78", HERE.parent / "78-depth" / "capture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.charge


charge = _accounting()

PRIOR = HERE.parent / "79-turntable" / "ledger.json"
BANK = ROOT / ".cache/turntable79/hybrid"
DEST = ROOT / ".cache/surface80/sheets"


VARIANTS = (
    "hybrid",
    "shaved",
    "hybrid-skin",
    "shaved-skin",
    "bare",
    "lashless",
    "skin",
    "polypaint",
    "prepared",
    "spheres",
    "cast",
    "pigment",
    "clean",
)


@contextmanager
def recipe(seed, variant="hybrid"):
    if variant not in VARIANTS:
        raise ValueError("Unknown capture protocol")
    normal = (
        "head-ray-skin" if variant.endswith("-skin") or variant == "clean" else "head-ray-normal"
    )
    sheet = "head-turntable-" + ("bare" if variant == "clean" else variant.removesuffix("-skin"))
    config = dict(capture.CONFIG, seed=int(seed))
    map_config = dict(capture.FORMAT)
    if variant == "cast":
        config["imageConfig"] = dict(config["imageConfig"], imageSize="4K")
        map_config["image_size"] = "4K"
    with (
        patch.dict(capture.TEMPLATES, sheet=sheet, normal=normal),
        patch.object(capture, "CONFIG", config),
        patch.object(capture, "FORMAT", map_config),
    ):
        yield


def location(name, seed, variant="hybrid"):
    if variant not in VARIANTS:
        raise ValueError("Unknown capture protocol")
    return DEST / name / (str(int(seed)) + ("" if variant == "hybrid" else "-" + variant))


def approved(name, seed, review, variant="hybrid"):
    portrait = ROOT / "sources" / name / "front.png"
    variant = variant.removesuffix("-skin")
    fresh = location(name, seed, variant) / "colour"
    if (fresh / "sheet-submission.json").exists() or variant == "clean":
        ref = reference(portrait, fresh)
        with recipe(seed, variant):
            return admit.approved(fresh, ref, review), ref
    if variant != "hybrid":
        raise ValueError("Missing capture")
    atlas = BANK / name / str(seed)
    receipt = read(PRIOR)
    found = [row for row in receipt["attempts"] if row["run"] == "hybrid/" + name + "/" + str(seed)]
    if len(found) != 1 or found[0]["colourBlocked"] or found[0]["status"] != "received":
        raise ValueError("Missing or blocked turntable")
    with recipe(seed, variant):
        plate = admit.approved(atlas, portrait, review)
    if found[0]["output"] != sha(plate) or found[0]["source"] != sha(portrait):
        raise ValueError("Turntable differs from reviewed capture")
    return plate, portrait


def ledger():
    before = read(PRIOR)
    if (
        any(v.get("estimate") is None for v in before["attempts"])
        or read(HERE.parent / "78-depth/attempts.json")["unknownCharges"]
    ):
        raise ValueError("Earlier usage is unknown")
    records = []
    for req in sorted(
        [
            *DEST.glob("*/*/fields/*-submission.json"),
            *DEST.glob("*/*/fields/rejected/*-submission.json"),
            *DEST.glob("*/*/colour/sheet-submission.json"),
            *DEST.glob("*/*/portrait/sheet-submission.json"),
        ]
    ):
        if req.is_symlink():
            if not req.resolve().is_relative_to(DEST):
                raise ValueError("Untracked request")
            continue
        role = req.name.split("-")[0]
        receipt = req.with_name(role + "-outcome.json")
        outcome = read(receipt) if receipt.exists() else {"status": "unknown"}
        records.append(
            dict(
                path=str(req.relative_to(ROOT)),
                request=read(req),
                outcome=outcome,
                estimatedUSD=charge(outcome.get("usage")),
            )
        )
    estimate = round(before["estimatedUSD"] + sum(x["estimatedUSD"] or 0 for x in records), 6)
    doc = dict(
        prior=sha(PRIOR),
        priorUSD=before["estimatedUSD"],
        allowance=before["allowance"],
        estimatedUSD=estimate,
        unknownCharges=sum(r["estimatedUSD"] is None for r in records),
        billingChanged=False,
        attempts=records,
    )
    save(HERE / "map-receipts.json", doc)
    return doc


def portrait_source(portrait, folder):
    if (folder / "illumination.png").exists():
        return conditioning.conditioned(portrait, folder)
    return portrait


@contextmanager
def source_edit(seed):
    config = dict(
        capture.CONFIG, seed=int(seed), imageConfig=dict(aspectRatio="1:1", imageSize="2K")
    )
    with (
        patch.dict(capture.TEMPLATES, sheet="head-prep-skin"),
        patch.object(capture, "CONFIG", config),
    ):
        yield


def reference(portrait, folder):
    original = portrait_source(portrait, folder)
    prior = folder.parent / "portrait"
    if not prior.is_dir():
        return original
    with source_edit(folder.parent.name.split("-")[0]):
        source = capture.plate(prior)
        capture.check(source, "sheet", original)
    return source


def prepare_source(name, seed, digest, paid=False, correct=False, variant="prepared"):
    if variant != "prepared":
        raise ValueError("Choose a separate portrait conditioning run")
    origin = ROOT / "sources" / name / "front.png"
    if sha(origin) != digest:
        raise ValueError("Different source")
    target = location(name, seed, variant)
    book = ledger()
    if paid and book["estimatedUSD"] + book["unknownCharges"] + 1 >= book["allowance"]:
        raise ValueError("Check remaining allowance")
    if correct:
        conditioning.conditioned(origin, target / "colour", create=True)
    ref = portrait_source(origin, target / "colour")
    try:
        with source_edit(seed):
            item = capture.submit("sheet", ref, target / "portrait", paid=paid, expected=sha(ref))
            if item:
                capture.check(item, "sheet", ref)
                print("Source for visual inspection", item, sha(item))
    finally:
        if paid:
            print("Usage estimate", ledger()["estimatedUSD"], flush=True)


def colour(name, seed, digest, paid=False, correct=False, variant="hybrid"):
    """Retry the same turntable with verified portrait-only exposure correction."""
    if variant == "clean" or variant.endswith("-skin"):
        raise ValueError("This protocol uses an existing sheet")
    original = ROOT / "sources" / name / "front.png"
    if sha(original) != digest:
        raise ValueError("Different portrait")
    folder = location(name, seed, variant) / "colour"
    book = ledger()
    if paid and book["estimatedUSD"] + book["unknownCharges"] + 1 >= book["allowance"]:
        raise ValueError("Check remaining allowance")
    if (location(name, seed, variant) / "fields").exists():
        raise ValueError("Capture already has fields")
    if correct:
        source = conditioning.conditioned(original, folder, create=True)
    else:
        source = original
    if variant == "prepared":
        source = reference(original, folder)
        if source.parent != folder.parent / "portrait":
            raise ValueError("Missing prepared portrait")
    if reference(original, folder) != source:
        raise ValueError("Different source")
    try:
        with recipe(seed, variant):
            sheet = capture.submit("sheet", source, folder, paid=paid, expected=sha(source))
            if sheet:
                capture.check(sheet, "sheet", source)
                admit.review(folder, source, read(original.parent / "recipe.json"))
    finally:
        if paid:
            print("Usage estimate", ledger()["estimatedUSD"], flush=True)


def confirm_skin(name, seed, review, variant, plate):
    """A colour pass cannot override a rejection at native resolution."""
    decisions = HERE / "skin-decisions.json"
    row = (read(decisions) if decisions.exists() else {}).get(review)
    if row is None:
        if variant in ("hybrid", "shaved", "hybrid-skin", "shaved-skin"):
            return
        raise ValueError("Inspect the skin sheet and log the decision before map capture")
    if (
        row["result"] != "retain"
        or row["sheet"] != sha(plate)
        or row["blocked"]
        or row["subject"] != name
        or row["attempt"] != location(name, seed, variant).name
    ):
        raise ValueError("This exact skin input did not pass review")


def archive_rejection(folder, role, plate, review):
    """Retain a definite HTTP rejection. No retry after an ambiguous transport."""
    entry = folder / (role + "-submission.json")
    outcome = folder / (role + "-outcome.json")
    item = read(entry)
    result = read(outcome)
    expected = sha(plate)
    if (
        result.get("status") != "failed"
        or result.get("http") != 400
        or result.get("outputs")
        or result.get("source") != expected
        or result.get("role") != role
        or entry.is_symlink()
        or outcome.is_symlink()
        or item.get("model") != capture.MODEL
        or item.get("inputs") != {plate.name: expected}
        or item.get("approvedReview") != review
        or item.get("prompt") != capture.prompt(role)
        or item.get("config") != capture.FORMAT
        or (folder / (role + ".png")).exists()
    ):
        raise ValueError("Expected a definite rejection of the same request")
    target = folder / "rejected"
    target.mkdir(exist_ok=True)
    if (target / entry.name).exists() or (target / outcome.name).exists():
        raise ValueError("Already made a second attempt")
    entry.rename(target / entry.name)
    outcome.rename(target / outcome.name)


def request(name, seed, review, role, paid=False, variant="hybrid", *, retry=False):
    plate, portrait = approved(name, seed, review, variant)
    confirm_skin(name, seed, review, variant, plate)
    folder = location(name, seed, variant) / "fields"
    if variant.endswith("-skin"):
        if role != "normal":
            raise ValueError("Only the normal prompt changes")
        # One controlled difference. The exact same depth file and receipts
        # are reused, with one billing record and no new depth submission.
        source = location(name, seed, variant.removesuffix("-skin")) / "fields"
        receipt = capture.check(source / "depth.png", "depth", plate)
        if receipt.get("approvedReview") != review:
            raise ValueError("Different source depth")
        folder.mkdir(exist_ok=True, parents=True)
        for fname in ("depth.png", "depth.json", "depth-submission.json", "depth-outcome.json"):
            path = folder / fname
            if not path.exists():
                path.symlink_to(source / fname)
            if not path.samefile(source / fname):
                raise ValueError("Control depth is not the original")
    book = ledger()
    if paid and book["estimatedUSD"] + book["unknownCharges"] + 1 >= book["allowance"]:
        raise ValueError("Check the existing allowance before any new request")
    if retry:
        if not paid or variant != "clean":
            raise ValueError("Expected a paid, reviewed skin map")
        with recipe(seed, variant):
            archive_rejection(folder, role, plate, review)
    if (
        paid
        and (folder / (role + "-submission.json")).exists()
        and not (folder / (role + ".png")).exists()
    ):
        raise ValueError("This attempt has no result. Do not retry an ambiguous submission.")
    print(role, "one source", sha(plate), "review", review, flush=True)
    try:
        with recipe(seed, variant):
            item = capture.submit(
                role,
                plate,
                folder,
                paid=paid,
                expected=sha(plate),
                portrait=portrait,
                review=review,
            )
            if item:
                record = capture.check(item, role, plate)
                if record["approvedReview"] != review:
                    raise ValueError("Different review")
                print(role, record["size"], sha(item), flush=True)
    finally:
        if paid:
            print("Usage estimate", ledger()["estimatedUSD"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("seed", type=int)
    cli.add_argument("review")
    cli.add_argument("role", choices=["depth", "normal", "sheet", "portrait"])
    cli.add_argument(
        "--correct", action="store_true", help="Meter the original portrait for a new sheet"
    )
    cli.add_argument("--paid", action="store_true")
    cli.add_argument("--retry-rejected", action="store_true")
    cli.add_argument("--variant", choices=VARIANTS, default="hybrid")
    args = cli.parse_args()
    if args.role == "portrait":
        prepare_source(args.name, args.seed, args.review, args.paid, args.correct, args.variant)
    elif args.role == "sheet":
        colour(args.name, args.seed, args.review, args.paid, args.correct, args.variant)
    else:
        if args.correct:
            cli.error("Use --correct with sheet")
        request(
            args.name,
            args.seed,
            args.review,
            args.role,
            args.paid,
            args.variant,
            retry=args.retry_rejected,
        )
