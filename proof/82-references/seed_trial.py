"""Orla 2K seed test. Plan first, submit only missing attempts, never retry."""
import argparse
import json
from pathlib import Path

import capture
import character_sheet

HERE = Path(__file__).resolve().parent
CHANGE = " with pronounced additional forward projection in profile and three-quarter view"


def plans():
    original = json.loads((HERE / "looks/orla-4.json").read_bytes())
    phrase = "a very full bust"
    if original["build"].count(phrase) != 1:
        raise ValueError("Check baseline brief")
    revised = dict(original, build=original["build"].replace(phrase, phrase + CHANGE))
    rows = []
    for label, brief in zip("abc", (original, original, revised)):
        entry, image = character_sheet.prepare(brief, "seed-" + label)
        if image is not None or entry["seed"] != 12345 or entry["retries"]:
            raise ValueError("Expected text only with seed 12345 and zero retries")
        entry["config"]["image_size"] = "2K"
        entry["forecastUSD"] = 0.08
        rows.append(entry)
    a, b, c = rows
    if dict(b, attempt=a["attempt"]) != a or dict(
        c, attempt=a["attempt"], prompt=c["prompt"].replace(CHANGE, "")
    ) != a or c["prompt"].count(CHANGE) != 1:
        raise ValueError("Unexpected difference between trials")
    return rows


def slot(entry):
    return capture.BANK / "inputs" / entry["subject"] / entry["role"] / entry["attempt"]


def submit(rows):
    for entry in rows:
        folder = slot(entry)
        if folder.exists():
            if json.loads((folder / "submission.json").read_bytes()) != entry:
                raise ValueError("Request changed")
            saved = json.loads((folder / "outcome.json").read_bytes())
            if saved["status"] != "received" or capture.sha(folder / "image.png") != saved["sha256"]:
                raise ValueError("Stop after failed or incomplete trial")
            continue
        capture.send(folder, entry, None)


def projection(profile, threshold):
    """Horizontal offset of the green tank's leading edge from its waist line."""
    import numpy as np

    r, g, b = profile.astype("int16").transpose(2, 0, 1)
    tank = (g - r > threshold) & (g > b)

    def edge(percent):
        y = round(len(tank) * percent / 100)
        strip = tank[y - 5:y + 6]
        strip = strip[strip.sum(axis=1) >= 25]
        if len(strip) < 6:
            raise ValueError("Check profile crop and tank colour")
        return int(np.median(strip.argmax(axis=1)))

    return edge(39) - min(edge(y) for y in range(28, 37))


def compare(rows):
    """Verify all private receipts before comparing untouched decoded pixels."""
    import numpy as np
    from PIL import Image
    from ledger import price
    from measure import distance

    panels, pixels, faces = {}, {}, {}
    for label, entry in zip("ABC", rows):
        folder = slot(entry)
        key, record = character_sheet.review(folder, entry)
        result = json.loads((folder / "outcome.json").read_bytes())
        if result["model"] != entry["model"]:
            raise ValueError(f"{label} used a different model")
        with Image.open(folder / "image.png") as im:
            pixels[label] = np.asarray(im.convert("RGB"))
            profile = np.asarray(im.crop(record["frames"]["Left"]["crop"]).convert("RGB"))
        faces[label] = record["frames"]["Front"]["face"]
        panels[label] = dict(
            key=key, sha256=result["sha256"], size=list(record["size"]),
            pixels=capture.digest(pixels[label].tobytes()),
            seconds=result["seconds"], usd=price(result["usage"]),
            pupil=faces[label]["pupil"] if faces[label] else None,
            mouth=faces[label]["mouth"] if faces[label] else None,
            tankProjectionPx={str(t): projection(profile, t) for t in (8, 16)},
        )
    pairs = {}
    for a, b in ("AB", "AC", "BC"):
        x, y = pixels[a], pixels[b]
        pairs[a + b] = dict(
            sameFile=panels[a]["sha256"] == panels[b]["sha256"],
            sameRGB=np.array_equal(x, y),
            fractionChanged=round(float(np.any(x != y, axis=2).mean()), 6)
            if x.shape == y.shape else None,
            landmarkGapInEyeSpans=distance(faces[a], faces[b]),
        )
    return dict(model=rows[0]["model"], seed=rows[0]["seed"], addedInC=CHANGE,
                panels=panels, pairs=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--submit", metavar="PIN")
    mode.add_argument("--review", action="store_true")
    args = cli.parse_args()
    rows = plans()
    pin = capture.digest(json.dumps(rows, sort_keys=True).encode())
    if args.review:
        report = compare(rows)
        print(json.dumps(report, indent=2))
        saved = HERE / "seed_trial.json"
        if saved.exists() and json.loads(saved.read_bytes()) != report:
            raise ValueError("Check seed trial against the recorded results")
    elif args.submit is None:
        print(json.dumps(dict(baseline=rows[0], addedInC=CHANGE, pin=pin,
                              remaining=[r["attempt"] for r in rows if not slot(r).exists()]), indent=2))
    elif args.submit != pin:
        cli.error("Plan changed")
    else:
        submit(rows)
