"""Bind private outputs, prior receipts and the closed worker for offline replay."""

import argparse
from krea_tint import HERE, PRIOR, ROOT, OLD, read, encode, digest, exact
from krea_tint_run import account
from krea_tint_pack import audit, export, ARCHIVE, PICKS
from krea_spend import ledger

PIN = HERE / "krea-tint.json"


def review(names):
    total = account(closed=True)
    job = ledger(ROOT, require_closed=True)["leases"][0]
    originals = audit()
    previous = read(OLD / "all-receipts.json")
    if len(names) != len(set(names)) or not set(names) <= originals.keys():
        raise ValueError("Check shortlist")
    if {r["request"] for r in previous.values()} & {
        r["request"] for r in originals.values()
    }:
        raise ValueError("Check earlier receipts")
    urls = export(names)
    record = read(ROOT / "report.json")
    models = read(ROOT / "lease/krea.json")
    manifest = read(HERE / "krea.json")
    if set(models) != {
        "diffusion_models/krea2_turbo_fp8_scaled.safetensors",
        "text_encoders/qwen3vl_4b_bf16.safetensors",
        "vae/wan_2.1_vae.safetensors",
    } or any(manifest[k] != v for k, v in models.items()):
        raise ValueError("Check model manifest")
    return dict(
        previous=PRIOR,
        models=digest(ROOT / "lease/krea.json"),
        count=len(originals),
        finalSamplers=len(originals),
        control=record["control"],
        receipts=digest(ROOT / "receipts.json"),
        versions=digest(ROOT / "camera-versions.txt"),
        report=digest(ROOT / "report.json"),
        selected=names,
        photographs={k: originals[k]["photo"] for k in names},
        archives={
            z.name: dict(bytes=z.stat().st_size, sha256=digest(z))
            for z in [PICKS, ARCHIVE]
        },
        links=urls,
        home=urls[names[0]],
        begin=job["started"],
        end=job["through"],
        status=job["state"],
        seconds=job["seconds"],
        rate=job["rate"],
        newUSD=job["estimatedUSD"],
        totalUSD=total["estimatedUSD"],
        budgetUSD=total["budgetUSD"],
        signed=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin", nargs="+")
    args = cli.parse_args()
    selection = args.pin or read(PIN)["selected"]
    token = encode(review(selection))
    exact(PIN, token, bool(args.pin))
    print("Verified", digest(PIN))
