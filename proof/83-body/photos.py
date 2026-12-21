"""Reopen individual orbit exposures without asking the provider for replacements."""
import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import orbit
import bank
import designs
import ledger
import measure

WORK = bank.ROOT / ".cache/body83"
PINNED = orbit.HERE / "photos.json"
LABEL = dict(front="Front", left45="L 45", left="Left", left135="L 135", rear="Rear",
             right135="R 135", right="Right", right45="R 45", high="High", low="Low")


def check(attempt, expected):
    plan = orbit.archived(attempt)
    folder = orbit.ROOT / attempt
    request = bank.read(folder / "submission.json")
    outcome = bank.read(folder / "outcome.json")
    raw = (folder / "image.png").read_bytes()
    if (outcome["status"] != "received" or outcome["outputs"] != 1
            or outcome["sha256"] != expected or bank.digest(raw) != expected
            or request != plan or request["model"] != outcome["model"]):
        raise ValueError(f"Restore {expected} and its receipts in {folder}")
    return raw, request, outcome


def costs(records):
    """Include the unsuccessful attempts and the unused high-resolution alternative."""
    outputs = {r["attempt"]: r["sha256"] for r in records.values()}
    extras = ("front-8k", "front-8k-scan", "front-8k-panels", "right135-4k-locked",
              "low-4k-locked", "front-4k-depth", "front-4k-normal")
    rows = {}
    for attempt in (*outputs, *extras):
        folder = orbit.ROOT / attempt
        req = bank.read(folder / "submission.json")
        result = bank.read(folder / "outcome.json")
        row = dict(forecastUSD=req["forecastUSD"], request=orbit.pin(req),
                   seconds=result["seconds"], status=result["status"])
        if attempt in outputs or attempt == "front-8k-scan":
            sha = outputs.get(attempt, result["sha256"])
            check(attempt, sha)
            row.update(sha256=sha, estimatedUSD=round(ledger.price(result["usage"]), 8))
        else:
            if req != orbit.archived(attempt) or result["status"] != "failed":
                raise ValueError(f"Check failed request {attempt}")
            row["code"] = bank.read(folder / "provider-error.json")["error"]["code"]
        rows[attempt] = row
    return rows


def silhouette(rgb):
    """Keep cyan kit and warm skin, reject near-neutral floor shadows."""
    lo, hi = rgb.min(2), rgb.max(2)
    sample = ((hi - lo > 19) | (lo < 136)).astype("uint8")
    contours, _ = cv2.findContours(sample, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Empty frame")
    outside = max(contours, key=cv2.contourArea)
    # Keep air between the arms and torso. Fill only enclosed non-white highlights.
    inner = cv2.drawContours(np.zeros_like(sample), [outside], -1, 1, -1)
    seed = (inner & (sample | (lo < 194))).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    if n < 2:
        raise ValueError("No character found")
    mask = labels == 1 + np.argmax(stats[1:, 4])
    return mask, cv2.boundingRect(mask.astype("uint8"))


def preview(cache, info, raw):
    # Estimate silhouette and pose at a bounded scale. Never resample the review RGB.
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        orig = im.convert("RGB")
    small = orig.copy()
    small.thumbnail((1920, 2560), Image.Resampling.LANCZOS)
    rgb = np.asarray(small)
    mask, rect = silhouette(rgb)
    x, y, width, height = rect
    box = dict(box=rect, margin=min(x, y, small.width - x - width, small.height - y - height))
    if info in ("Left", "Right"):
        box["profile"] = measure.contour(mask, rect, info == "Right")
    scale = h / small.height
    box["box"] = [round(a * scale) for a in box["box"]]
    box["margin"] = round(box["margin"] * scale)
    if info == "Front":
        pad = round(height * .107)
        mid = x + width // 2
        crop = [round(a * scale) for a in (mid - pad, max(0, y - height // 50),
                                           mid + pad, y + height * .21)]
        face = bank.detect(np.asarray(orig.crop(crop)))
        if face:
            face["eyes"] = [face["eyes"][i] + crop[i] for i in range(2)]
        box["face"] = face
    small.thumbnail((150, 150))
    return dict(images=dict(colour=cache.blob(raw, "png"),
                            mask=bank.image(cache, cv2.resize(mask.astype("uint8") * 255,
                                                             (w, h), interpolation=cv2.INTER_NEAREST))),
                thumb=bank.image(cache, np.asarray(small)), crop=[0, 0, w, h], **box)


def publish(records, role="orbit83", title="Orla · rejected views"):
    cache = bank.Cache(bank.BANK, False)
    asset, source, a = designs.review_image(cache, orbit.SUBJECT)
    frames, files, inputs = {}, {}, {}
    total = 0
    for camera, desc in records.items():
        if desc["attempt"].split("-")[0] != camera:
            raise ValueError(f"Wrong camera assigned to {camera}")
        name = LABEL[camera]
        raw, req, receipt = check(desc["attempt"], desc["sha256"])
        path = WORK / "frames" / bank.digest(Path(__file__).read_bytes()) / (desc["sha256"] + ".json")
        if path.is_file() and all((bank.REVIEW / x).is_file() and bank.filehash(bank.REVIEW / x) == x.split(".")[0]
                                  for x in bank.read(path)["images"].values()):
            f = bank.read(path)
        else:
            f = preview(cache, name, raw)
            bank.atomic(path, bank.encode(f))
        if f["crop"][2:] != receipt["size"]:
            raise ValueError("Check capture dimensions")
        frames[name] = f
        files[name] = receipt["sha256"]
        inputs[name] = orbit.pin(req)
        total += ledger.price(receipt["usage"])
        print(name, f["crop"][2:], f["box"], f.get("digits", f.get("profile", "")))
    face = frames.get("Front", {}).get("face")
    if face:
        print("Pupils", face["pupil"], "mouth", face["mouth"], "mean landmark gap in eye spans",
              measure.distance(source["frames"]["Front"]["face"], face))
    row = dict(name=orbit.SUBJECT, role=role, kind="body", size=next(iter(frames.values()))["crop"][2:],
               inputs=dict(parent=asset["sha256"], files=files, plans=inputs,
                           height=asset["cm"] / 100, model=orbit.capture.MODEL),
               frames=frames, views=list(frames), stats={})
    b = cache.blob(bank.encode(row), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        index[orbit.SUBJECT][role] = dict(title=title, key=b, views=list(frames), kind="body")
    print("Successful requests in this selection USD", round(total, 5))
    print(f"http://127.0.0.1:5204/references/?person=orla&a={a}&b={b}")
    return b


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish", action="store_true", help="Restore the private review from existing files")
    args = cli.parse_args()
    records = bank.read(PINNED)
    rows = costs(records)
    if rows != bank.read(orbit.HERE / "attempts.json"):
        raise ValueError("Archived requests or outcomes have changed. Check the original receipts.")
    if args.publish:
        publish(records)
    else:
        print(json.dumps(rows, indent=2))
