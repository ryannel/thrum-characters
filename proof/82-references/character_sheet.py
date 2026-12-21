"""Plan a new four-view design or edit a pinned sheet. Replay either offline."""

import argparse
import json
from pathlib import Path
import re

import capture

# Keep these stable across prompt changes and attempt names. The numbers are
# arbitrary. Numeric proximity says nothing about the likeness of two images.
SEEDS = {"orla": 12345, "arun": 70481, "mara": 92317, "ivar": 36809, "ren": 51973}

# Only these archived proposals predate seed control. Never infer a historical
# seed from the character name or silently accept a missing seed on a new sheet.
UNSEEDED = {
    ("orla", "projection"): "f020c549ccdcb8120fe34a29a0c34417528fde0a1a041eaca926de5b05e2310a",
    ("orla", "projection-edit"): "a7b947335705cf472ff47781035fed1678b73a9e447b43c571dcad748b17fe06",
}

VIEWS = ("Front", "L 45", "Left", "Rear")
LAYOUT = """Exactly four complete head-to-toe figures in one horizontal row of four
equal cells. Left to right: direct front, front three-quarter turned 45 degrees
toward image left, exact profile facing image left, direct back. Rotate the same
person, including head and feet, in one relaxed stance with arms slightly clear
of waist, fingers loose and feet hip-width apart. Keep facial features, hair,
body proportions, outfit and fabric fit consistent from every angle.
Level camera at waist height, long lens with minimal perspective. Identical scale,
aligned crowns and soles, clear margins around every figure. Soft diffuse studio
light on a seamless light grey background. Crisp natural photographic detail.
No labels, borders, extra figures or text."""


def request(name, attempt, prompt, parent=None):
    return dict(
        subject=name, role="character-sheet", attempt=attempt, model=capture.MODEL,
        config=dict(type="image", mime_type="image/png", image_size="4K", aspect_ratio="21:9"),
        thinking="high", seed=SEEDS[name], prompt=prompt, input=parent, parent=parent,
        calls=1, retries=0, forecastUSD=0.17,
    )


def plan(brief, attempt="first"):
    name = brief["subject"]
    if name not in capture.DEV or not re.fullmatch("[a-z0-9-]+", attempt):
        raise ValueError("Choose a development subject and a safe attempt name")
    lines = [brief[k].strip() for k in ("build", "identity", "wardrobe")]
    if not all(lines):
        raise ValueError("Describe build, identity and wardrobe")
    prompt = "\n\n".join([
        "Photorealistic character design sheet of one fictional adult for 3D modelling.",
        *lines, LAYOUT,
    ])
    return request(name, attempt, prompt)


def prepare(brief, attempt):
    if "seed" in brief:
        raise ValueError("Seeds belong to the character, not the revision brief")
    if "face_reference" in brief:
        if "source" in brief or "edit" in brief:
            raise ValueError("Choose either a portrait or a sheet edit")
        # Older text-only briefs carry a historical 'portrait' digest. Only
        # face_reference opts into attaching the original concept photograph.
        data = plan(brief, attempt)
        path = capture.ROOT / "sources" / data["subject"] / "concept.png"
        image = path.read_bytes()
        parent = capture.digest(image)
        if parent != brief["face_reference"]:
            raise ValueError(f"Restore the exact portrait at {path}")
        data.update(parent=parent, input=parent, sourceKind="portrait", forecastUSD=0.10)
        data["config"]["image_size"] = "2K"
        return data, image
    if "edit" not in brief and "source" not in brief:
        return plan(brief, attempt), None
    name = brief["subject"]
    source = brief["source"]
    if name not in capture.DEV or not all(
        re.fullmatch("[a-z0-9-]+", value)
        for value in (attempt, source["role"], source["attempt"])
    ):
        raise ValueError("Invalid subject or sheet slot")
    root = (capture.BANK / "inputs" / name).resolve()
    path = (root / source["role"] / source["attempt"] / "image.png").resolve()
    if not path.is_relative_to(root) or not brief["edit"].strip():
        raise ValueError("Check sheet path and edit")
    image = path.read_bytes()
    parent = capture.digest(image)
    if parent != source["sha256"]:
        raise ValueError(f"Restore the exact source sheet at {path}")
    if source["role"] == "character-sheet" and parent != UNSEEDED.get((name, source["attempt"])):
        saved = json.loads(path.with_name("submission.json").read_bytes())
        if saved.get("seed") != SEEDS[name]:
            raise ValueError("Source sheet seed differs from the character seed")
    return request(name, attempt, brief["edit"], parent), image


def frames(cache, im):
    """Preserve each full panel. Studio shadows and clothing invalidate skin masks."""
    import bank
    import numpy as np

    result = {}
    for i, angle in enumerate(VIEWS):
        crop = bank.cell(im, i, (4, 1))
        tile = im.crop(crop).convert("RGB")
        w, h = tile.size
        rgb = np.asarray(tile)
        tile.thumbnail((150, 150))
        frame = dict(
            images=dict(colour=bank.image(cache, rgb)),
            thumb=bank.image(cache, np.asarray(tile)),
            crop=crop, box=[0, 0, w, h],
        )
        if angle == "Front":
            frame["face"] = bank.detect(rgb, [w // 4, 0, w // 2, h // 4])
        result[angle] = frame
    return result


def review_seed(request, saved, output_sha):
    expected = request.copy()
    if UNSEEDED.get((request["subject"], request["attempt"])) == output_sha:
        expected.pop("seed")
    if saved != expected:
        raise ValueError("Check character brief, seed and submission receipt")
    return expected.get("seed")


def review(folder, request):
    import bank
    from PIL import Image

    path = folder / "image.png"
    outcome = bank.read(folder / "outcome.json")
    if (outcome["status"] != "received" or outcome["outputs"] != 1
            or bank.filehash(path) != outcome["sha256"]):
        raise ValueError("Check character brief, receipt and saved sheet")
    seed = review_seed(request, bank.read(folder / "submission.json"), outcome["sha256"])
    cache = bank.Cache(bank.BANK, False)
    name = request["subject"]
    role = request["role"] + "-" + request["attempt"]
    with Image.open(path) as im:
        row = dict(name=name, role=role, kind="body", size=im.size,
                   frames=frames(cache, im), views=VIEWS, stats={},
                   inputs=dict(files=dict(colour=outcome["sha256"]),
                               prompt=bank.digest(request["prompt"].encode()),
                               model=outcome["model"], parent=request["parent"]))
    title = ("Sheet edit · " if request["parent"] else "Text proposal · ") + request["attempt"]
    if request.get("sourceKind") == "portrait":
        title = "Original portrait · " + request["attempt"]
        row["inputs"]["sourceKind"] = "portrait"
    if seed is not None:
        row["inputs"]["seed"] = seed
        title += f" · seed {seed}"
    key = cache.blob(bank.encode(row), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        index.setdefault(name, {})[role] = dict(
            title=title, key=key, views=VIEWS, kind="body"
        )
    print(f"http://127.0.0.1:5204/references/?person={name}&a={key}&b={key}&v=Left&free=1")
    return key, row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief", type=Path)
    cli.add_argument("--attempt", default="first")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--submit", metavar="PIN")
    mode.add_argument("--review", action="store_true")
    args = cli.parse_args()
    data, attachment = prepare(json.loads(args.brief.read_bytes()), args.attempt)
    pin = capture.digest(json.dumps(data, sort_keys=True).encode())
    slot = capture.BANK / "inputs" / data["subject"] / data["role"] / args.attempt
    if args.review:
        review(slot, data)
    elif args.submit is None:
        print(json.dumps(dict(data, pin=pin, exists=slot.exists()), indent=2))
    elif args.submit != pin or slot.exists():
        cli.error("Plan changed or already attempted")
    else:
        capture.send(slot, data, attachment)
