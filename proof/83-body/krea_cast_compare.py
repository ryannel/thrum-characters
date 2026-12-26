"""Audit the four text-only runs on the same pupil scale. Offline measurements only."""

import csv
from io import StringIO
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from krea_cast_review import level
from krea_archive import package
from krea_fill import FIRST, PREV, ROOT
from krea_fill_audit import small_marks
from krea_review import TARGET, PORTRAIT, bank, digest, distance
from krea_switch import ROOT as TIMING

GROUPS = (
    (FIRST, "series/casting.json", "frames", 78),
    (TIMING, "timing-audit.json", "records", 44),
    (PREV, "raw.json", "records", 93),
    (ROOT, "portraits.json", "records", 25),
)

PICKS = (
    "direct5b",
    "focuscopper707s1",
    "uopen",
    "laten",
    "repeatportrait",
    "casto606",
)

NOTE = """Orla | Small stock Krea 2 Turbo portraits | private review

01 direct5b              Closest 25-point layout of these trials, darker eyes
02 focuscopper707s1      Greener eyes, lighter freckles
03 uopen                 One prompt, closer mouth and nose width
04 laten                 Straighter head, fuller cheeks
05 repeatportrait        Earlier 707, repeated exactly on a second A40
06 casto606              Original O 606, single-prompt body study anchor

Each PNG is the original unaltered Krea output from noise. Use the same
numbered TXT for text, seeds, timing and guidance. The JSON is the exact
ComfyUI API graph. No input photograph or adapter was used. The photos
have different lighting and are for likeness review only.

The CSV compares 240 renders with the supplied Ciara portrait. File paths
in the CSV are relative to the project cache .cache/krea83. The six picks
are included here. The other photos remain in their experiment archives.
The gap is the mean distance across 25 points, in pupil spacings, after
matching the eye centres. Mouth, nose and jaw widths use 240 pixels between
pupils. Roll is in degrees. The remaining measures use a common spacing of
144 pixels. The three peaks columns count local dark marks in the forehead
and cheeks at increasing contrast thresholds. These include pores and grain.
The eye columns are median display code differences in two small rings
around the pupils, measuring only pixels within five rows of the eye line.
The radii are 5 to 10 for primary, 4 to 8 for inner, 7 to 11 for outer.
L and R are green minus red on the two image sides. The rings may include
reflections or eyelids. Light colour and white balance also affect them.
These measurements describe appearance, with no identity or depth score.
"""


def describe(g):
    s = g["sampler"]["inputs"]
    seed = s.get("seed", s.get("noise_seed"))
    text = [
        f"Stock Krea 2 Turbo, seed {seed}, 768 x 960, 8 steps, Euler, simple",
        "Text only. Use one continuous schedule. Add noise only at step 1.",
    ]
    previous = 0
    for key in ("early", "continued", "sampler"):
        if key not in g:
            continue
        sam = g[key]["inputs"]
        first = sam.get("start_at_step", 0) + 1
        last = sam.get("end_at_step", 8)
        if (
            previous != first - 1
            or last < first
            or sam["steps"] != 8
            or sam.get("seed", sam.get("noise_seed")) != seed
            or sam.get("add_noise", "enable") != ("enable" if first == 1 else "disable")
            or sam["sampler_name"] != "euler"
            or sam["scheduler"] != "simple"
        ):
            raise ValueError(key)
        duration = f"Step {first}" if first == last else f"Steps {first} to {last}"
        text.extend(
            [
                f"{duration}, guidance {sam['cfg']}",
                g[sam["positive"][0]]["inputs"]["text"],
            ]
        )
        negative = g[sam["negative"][0]]["inputs"].get("text")
        if negative:
            text.extend(["Negative prompt", negative])
        previous = last
    if previous != 8:
        raise ValueError("Incomplete sampler")
    return "\n\n".join(text) + "\n"


def select(rows, data):
    name = "Orla-Turbo-shortlist"
    archive = FIRST / (name + ".zip")
    by_name = {r["name"]: r for r in rows if r["name"] in PICKS}
    if sum(r["name"] in PICKS for r in rows) != len(PICKS):
        raise ValueError("Check shortlist")
    with ZipFile(archive, "w") as z:
        z.writestr(ZipInfo("README.txt"), NOTE.encode())
        z.writestr(ZipInfo("text-comparison.csv"), data)
        for i, k in enumerate(PICKS, 1):
            p = FIRST / by_name[k]["file"]
            token = f"{i:02}-{k}"
            txt = describe(bank.read(p.with_suffix(".json")))
            if p.parent == ROOT and p.with_suffix(".txt").read_text() != txt:
                raise ValueError(k)
            for ext in (".png", ".json"):
                z.writestr(ZipInfo(token + ext), p.with_suffix(ext).read_bytes())
            z.writestr(ZipInfo(token + ".txt"), txt.encode())
    print(name, package(name))


def eyes(a):
    """Fixed rings on either side of the pupils. These describe displayed RGB only."""
    if a.shape != (450, 360, 3) or a.dtype != np.uint8:
        raise ValueError("Check common scale")
    y, x = np.indices(a.shape[:2])
    x, y = x - 180, y - 180
    d = np.hypot(abs(x) - 72, y)
    r, g, b = a.astype(float).transpose(2, 0, 1)
    result = {}
    for key, lo, hi in (("primary", 5, 10), ("inner", 4, 8), ("outer", 7, 11)):
        pick = (d >= lo) & (d <= hi) & (abs(y) <= 5)
        for tag, values in (("g_minus_r", g - r), ("g_minus_b", g - b), ("green", g)):
            result[key + "_" + tag] = float(np.median(values[pick]))
        for side, half in (("L", x < 0), ("R", x > 0)):
            result[key + "_" + side] = float(np.median((g - r)[pick & half]))
    return result


def index():
    target = bank.read(FIRST / "series/casting.json")["concept"]
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Check Ciara")
    yield "Ciara", TARGET, target
    ids = set()
    for folder, source, key, expected in GROUPS:
        items = bank.read(folder / source)[key]
        if len(items) != expected:
            raise ValueError(source)
        for name, row in items.items():
            src = folder / (name + ".png")
            graph = src.with_suffix(".json")
            nodes = bank.read(graph)
            kinds = {v["class_type"] for v in nodes.values()}
            if (
                row["inputs"]
                or row["samplerCached"]
                or row["request"] in ids
                or digest(src) != row["photo"]
                or digest(graph) != row["graph"]
                or row["size"] != [768, 960]
                or any("lora" in n.lower() or "loadimage" in n.lower() for n in kinds)
            ):
                raise ValueError("Check the text-only graph " + name)
            ids.add(row["request"])
            yield name, src, row


def survey():
    data = list(index())
    target = data[0][2]["face"]
    for name, source, row in data:
        with Image.open(source) as im:
            img = im.convert("RGB")
            aligned = level(img, row["face"])
            peaks = small_marks(img, row["face"])["counts"]
        mouth, nose, jaw = row["proportions"]["mouthNoseJaw"]
        yield dict(
            name=name,
            file=str(source.relative_to(FIRST)),
            gap=distance(target, row["face"]),
            roll=row["roll"],
            mouth=mouth,
            nose=nose,
            jaw=jaw,
            peaks3=peaks["3"],
            peaks5=peaks["5"],
            peaks7=peaks["7"],
            **eyes(aligned),
            sha256=row["photo"],
        )


def save():
    rows = list(survey())
    buf = StringIO()
    table = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    p = ROOT / "text-comparison.csv"
    data = buf.getvalue().encode()
    if not p.exists():
        p.write_bytes(data)
    if p.read_bytes() != data:
        raise ValueError("Comparison changed")
    select(rows, data)
    print(
        len(rows) - 1,
        "portraits",
        len({r["sha256"] for r in rows[1:]}),
        "unique",
        digest(p),
    )


if __name__ == "__main__":
    save()
