"""Pack raw Krea prompt controls, with no paid replay or image processing."""

from zipfile import ZipFile, ZipInfo
from urllib.parse import urlencode
import sys
import csv
import io
import numpy as np
from PIL import Image
from krea_seed_review import get, rows, gallery
from krea_switch import switches, hair, flash_trials, silhouette_trials, ROOT, FIRST
from krea_review import bank, digest, URL


def verify_archive(path):
    with ZipFile(path) as a:
        if len(set(a.namelist())) != len(a.namelist()) or a.testzip() is not None:
            raise ValueError("Check archive")
        count = len(a.namelist())
    print(path.name, count, digest(path), flush=True)


def add_capture(z, n, folder, record, include_inputs):
    graph = get(n).with_suffix(".json")
    if digest(graph) != record["graph"] or digest(get(n)) != record["photo"]:
        raise ValueError(n)
    z.writestr(ZipInfo(folder + "/graphs/" + graph.name), graph.read_bytes())
    z.writestr(ZipInfo(folder + "/photographs/" + n + ".png"), get(n).read_bytes())
    include_inputs.update(record["inputs"])


def difference(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        d = abs(
            np.array(a.convert("RGB"), np.int16) - np.array(b.convert("RGB"), np.int16)
        )
    return dict(
        meanAbsoluteRGB=round(float(d.mean()), 6),
        maximum=int(d.max()),
        over8=int((d.max(axis=2) > 8).sum()),
        identical=digest(first) == digest(second),
    )


def present(key, angle):
    ref = bank.read(FIRST / "results.json")["keys"]["target"]
    return (
        URL
        + ref
        + "&"
        + urlencode(dict(b=key, u="Front", v=angle, region="Face", free=1))
    )


def prompts(n):
    g = bank.read(get(n).with_suffix(".json"))
    fields = []
    if "initial" in g:
        fields.append(f"First {g['early']['inputs']['end_at_step']} steps")
        fields.append(g["initial"]["inputs"]["text"])
        fields.append("Remaining steps")
    fields.append(g["positive"]["inputs"]["text"])
    if "text" in g["negative"]["inputs"]:
        fields += ["Negative prompt", g["negative"]["inputs"]["text"]]
    return "\n\n".join(fields) + "\n"


def timing(record):
    ordered = {**switches(), **hair()}
    if any(v["group"] == "focus" for v in record.values()):
        ordered.update({**flash_trials(), **silhouette_trials()})
    if set(ordered) != set(record):
        raise ValueError("Check timing list")
    for n, r in ordered.items():
        r["save"]["inputs"]["filename_prefix"] = n
        if r != bank.read(get(n).with_suffix(".json")):
            raise ValueError(n)
    out = {}
    for n in record:
        if record[n]["inputs"]:
            raise ValueError("Input in raw study")
        g = bank.read(get(n).with_suffix(".json"))
        part = g["sampler"]["inputs"]
        seed = part.get("noise_seed", part.get("seed"))
        if seed not in (606, 707):
            raise ValueError("Check seed")
        out[n] = dict(seed=seed, cfg=part["cfg"], switch=part.get("start_at_step", 0))
    return out


RAW = """Vanilla Krea 2 Turbo · text-only lighting, hair and prompt timing

These are individual 768 × 960 generations from noise. Both positive prompts
are given for split trials. No input photograph or adapter was used. In each
workflow the total is eight Euler steps with the simple schedule. Use the
given exact model names and the offline copies for inspection.

equal          O 606, same prompt and seed as the earlier casting experiment
split          same controls with a pause after three steps
text           change the wording from the start
first/late/last switch after one, three or five steps
e, f, i, n     open shade, flash, Northern Irish and other natural light tests
uopen, ulate   U 707 in even light from step zero or after three steps
fill, balance  alternate lighting and negative conditioning after step two
cue/start/carry baldness and hair conditioning tests
pure/iris      selected flash prompt and the indicated iris or shape text
outline        initial silhouette language changes to bald portrait text

The light numbers use three paired regions on the original capture. All
three include pigmentation and shape. A low side median can hide a strong
shadow on a different region. Compare the pictures and each pair. The
geometric gaps are 25-point errors in units of pupil separation. They do
not measure personal identity. Some split trials reuse a prefix in the
Comfy cache. Every final sampler must execute for a trial to be included.
"""


def pack_text(extra=()):
    names = list(switches()) + list(hair()) + list(extra)
    record = rows(names)
    sequence = timing(record)
    views = {}
    for k in ("light", "hair", "focus"):
        titles = {n: n for n, s in record.items() if s["group"] == k}
        if titles:
            views[k] = gallery(k + " text", titles, record)
    links = [
        present(views[k], n)
        for k, n in (("light", "textf"), ("light", "firsti"), ("hair", "cueb1"))
    ]
    if extra:
        links.append(present(views["focus"], extra[0]))
    check = {n: difference(FIRST / "casto606.png", get(n)) for n in ("equal", "split")}
    proof = bank.encode(
        dict(
            records=record, comparison=check, sequence=sequence, keys=views, urls=links
        )
    )
    (ROOT / "timing-audit.json").write_bytes(proof)
    table = io.StringIO()
    w = csv.writer(table)
    w.writerow(
        [
            "exposure",
            "seed",
            "step of change",
            "final CFG",
            "gap to original",
            "gap to O606",
            "side EV",
            "cheek EV",
            "forehead EV",
            "temple EV",
            "cached early",
            "seconds",
        ]
    )
    p = FIRST / "Orla-Krea-text-timing.zip"
    with ZipFile(p, "w") as z:
        z.writestr(ZipInfo("README.txt"), RAW.encode())
        z.writestr(ZipInfo("evidence.json"), proof)
        for n in names:
            r, s = record[n], sequence[n]
            pairs = r.get("exposure", {}).get("pairs", {})
            w.writerow(
                [
                    n,
                    s["seed"],
                    s["switch"],
                    s["cfg"],
                    r.get("ciaraGap"),
                    r.get("castGap"),
                    r.get("side"),
                    pairs.get("cheek"),
                    pairs.get("forehead"),
                    pairs.get("temple"),
                    r["cachedEarly"],
                    r["seconds"],
                ]
            )
            add_capture(z, n, r["group"], r, {})
            z.writestr(
                ZipInfo(r["group"] + "/prompts/" + n + ".txt"), prompts(n).encode()
            )
        z.writestr(ZipInfo("results.csv"), table.getvalue().encode())
    verify_archive(p)


if __name__ == "__main__":
    extra = (
        list(flash_trials()) + list(silhouette_trials())
        if "--focus" in sys.argv
        else []
    )
    pack_text(extra)
