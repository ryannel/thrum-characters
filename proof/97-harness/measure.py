"""Adapt the signed design bank to the shared offline fitter. No service access."""

from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import re
import time

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = HERE.parent / "82-references"
sys.path[:0] = [str(ROOT / "pipeline"), str(BANK)]
import designs  # noqa: E402
from harness.observe import capture  # noqa: E402

CACHE = ROOT / ".cache/harness97"
DEV = ("orla", "mara", "arun")
RESERVE = ("ivar", "ren")


def brief(name, record):
    slot = record["path"].split("/")[2]
    attempts = []
    for p in (BANK / "looks").glob(name + "*.json"):
        row = json.loads(p.read_bytes())
        if row.get("slot") == slot or (
            slot == "character-sheet"
            and p.stem == name + "-" + record["path"].split("/")[3]
        ):
            attempts.append(p)
    (path,) = attempts
    spec = json.loads(path.read_bytes())
    build = spec["build"].lower()
    age = re.search(r"(\d\d)(?= years old|[ -]year[ -]old|,)", build)
    if re.search(r"\b(woman|female)\b", build):
        frame = "female"
    elif re.search(r"\b(man|male)\b", build):
        frame = "male"
    else:
        # Legacy short briefs can omit the template field. Carry only the
        # author's frame label, never the older height, images or morphs.
        frame = json.loads((ROOT / "sources" / name / "recipe.json").read_bytes())[
            "frame"
        ]
    return dict(
        height=record["cm"] * 0.01,
        frame=frame,
        years=int(age[1]) if age else None,
        build=spec["build"],
        outfit=record["outfit"],
        wardrobe=spec["wardrobe"],
        brief=sha256(path.read_bytes()).hexdigest(),
    )


def collect(name, audit=False):
    start = time.monotonic()
    record, raw = designs.approved(name)
    info = brief(name, record)
    sheet = Image.open(io.BytesIO(raw))
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    views = {"front": 0}
    steps = 1
    if record.get("layout") == "four-view":
        steps = 4
        views = {"angle": 1, "back": 3} if audit else {"front": 0, "profile": 2}
    elif audit:
        raise ValueError("No unused cameras in this design")
    for view, k in views.items():
        tile = sheet.crop(
            (
                round(k * sheet.width / steps),
                0,
                round((k + 1) * sheet.width / steps),
                sheet.height,
            )
        )
        capture(tile, out / (view + ".npz"), record["sha256"], view == "front")
    if not audit:
        info.update(
            source=record["sha256"],
            top=record["top"],
            sole=record["sole"],
            views=list(views),
        )
        (out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        name,
        info["frame"],
        info["years"],
        info["height"],
        list(views),
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name != "--audit":
            collect(name, "--audit" in sys.argv)
