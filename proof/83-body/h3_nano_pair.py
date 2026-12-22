"""One 8K Nano Banana sheet for feather48. Dry run unless explicitly pinned."""
import argparse
import io
import json
import os
from pathlib import Path
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "82-references"))
import capture
from ledger import price

ROOT = HERE.parents[1] / ".cache/body83"
SOURCE = ROOT / "realism/feather48/image.png"
BANK = ROOT / "nano-pair"
PHOTO = "cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45"
TRANSFER = "a019364b30a7771c0ce51312f1f893aa7d32d276ba2bb14d4a39653f5d6b0d2a"
DESIGN = "3c8622bf14b54809f9d9483509be5e12c8d2370d6d4f61f18c66c8ddb229d471"
OUTCOME = "77696baab6600e15ec01d146de24e6ab75b014803ab05a3f92ce88dd34c29530"
PROMPT = """Return a single non-photographic technical data sheet for a 3D modelling team. Use the attached full-length front of a fictional adult in opaque blue scan coverings as the exact raster template. Compute one visible surface and encode it twice.
Layout: 4:3 landscape PNG. Two equal 2:3 panels side by side, depth LEFT, surface normals RIGHT. Each panel repeats the exact complete source frame, including margins. No gap, divider, labels or text. Pure black background, including the spaces between fingers, arms, thighs and feet.
Keep the pose, proportions, silhouette, scalp, eyelids, lips, knuckles and toes at their original relative pixel coordinates in BOTH panels. Every pixel must correspond to the same point in both. Keep all opaque coverings in place as smooth featureless continuous surfaces. Exclude all surface colour, including the blue pigment, from BOTH encodings. No seams, material boundaries, outlines, freckles, lighting or shadows.
LEFT: linear orthographic camera depth, identical R G B values. Nearer = brighter. Torso middle plane gray 128. A surface 25 cm nearer is 240, 25 cm farther is 16. Use this same metric for the entire figure. Preserve depth steps at overlaps.
RIGHT: camera-space unit surface normals of the SAME geometry. Image X right, Y up, Z towards lens. RGB = 127.5 times (1-nx,1+ny,1+nz). Flat front (128,128,255), left-facing red (255,128,128), right-facing teal (0,128,128), upward green (128,255,128), downward purple (128,0,128). Encode only local slope, including on the coverings."""


def read(path):
    return json.loads(path.read_bytes())


def plan(*, transfer=None):
    raw = SOURCE.read_bytes()
    receipt = read(SOURCE.with_name("receipt.json"))
    if (capture.digest(raw) != PHOTO or receipt["sha256"] != PHOTO or receipt["variant"] != "feather48"
            or receipt["inputs"]["signed.png"] != DESIGN or receipt["design"] != DESIGN
            or receipt["study"]["angle"] != [0, 0] or capture.MODEL != "gemini-nano-banana-3"):
        raise ValueError("Check feather48, its signed source and the pinned model")
    # Replay the submitted bytes even when another libjpeg build would encode
    # the same PNG differently. Both the source and JPEG have independent pins.
    data = capture.reference_bytes(raw) if transfer is None else transfer
    if capture.digest(data) != TRANSFER:
        raise ValueError("Check the full-frame transfer copy")
    with Image.open(io.BytesIO(data)) as photo:
        if photo.size != (5632, 8448) or photo.format != "JPEG":
            raise ValueError("Check the full-frame transfer copy")
    row = dict(subject="orla", role="front-map-sheet", attempt="first", design=DESIGN,
               parent=PHOTO, input=TRANSFER, bytes=len(data), format="JPEG", size=[5632, 8448],
               model=capture.MODEL, thinking="high", seed=12345, calls=1, retries=0, forecastUSD=.5,
               config=dict(type="image", mime_type="image/png", image_size="8K", aspect_ratio="4:3"),
               prompt=PROMPT)
    return capture.digest(json.dumps(row, sort_keys=True).encode()), row, data


def submit(pin):
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    key, row, data = plan()
    if key != pin:
        raise ValueError("Review the current one-call plan")
    # Match the Orla-only scope of h3_front_nano. Leave concurrent fence changes intact.
    fence = capture.BANK / "limit-to"
    before = fence.read_bytes() if fence.exists() else None
    if before is not None and before.strip() not in (b"paused", b"orla"):
        raise ValueError("Another cast session is active")
    BANK.mkdir(parents=True, exist_ok=False)
    (BANK / "plan.json").write_text(json.dumps(row, indent=2))
    (BANK / "reference.bin").write_bytes(data)
    fence.write_bytes(b"orla")
    try:
        capture.send(BANK / "sheet", row, data)
    finally:
        if fence.exists() and fence.read_bytes() == b"orla":
            if before is None:
                fence.unlink()
            else:
                fence.write_bytes(before)


def results():
    transfer = (BANK / "reference.bin").read_bytes()
    key, row, data = plan(transfer=transfer)
    sheet = BANK / "sheet"
    if (read(BANK / "plan.json") != row or transfer != data
            or read(sheet / "submission.json") != row):
        raise ValueError("Mismatched Nano Banana input or submission")
    out = read(sheet / "outcome.json")
    path = sheet / "image.png"
    if out["status"] == "received" or path.exists():
        if (out["status"] != "received" or out["http"] != 200 or out["outputs"] != 1 or out["model"] != row["model"]
                or capture.sha(sheet / "outcome.json") != OUTCOME or capture.sha(path) != out["sha256"]):
            raise ValueError("Changed Nano Banana result")
        with Image.open(path) as im:
            if im.format != "PNG" or list(im.size) != out["size"]:
                raise ValueError("Changed output format or resolution")
    fields = ("status", "model", "seconds", "http", "outputs", "sha256", "size")
    return dict(plan=key, source=PHOTO, transfer=TRANSFER, estimateUSD=price(out["usage"])
                if out.get("usage") else None, **{k: out.get(k) for k in fields})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--submit", metavar="PLAN_SHA")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.submit:
        submit(args.submit)
    if args.submit or args.check:
        print(json.dumps(results(), indent=2))
    else:
        key, row, _ = plan()
        print(json.dumps(dict(**row, pin=key, started=BANK.exists()), indent=2))
