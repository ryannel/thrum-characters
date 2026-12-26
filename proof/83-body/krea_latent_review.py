"""Private per-exposure audit and archive, with no paid replay."""

import csv
import io
import sys
from zipfile import ZipFile, ZipInfo
from PIL import Image

from krea_camera import CAMERAS
from krea_latent_run import ROOT, check
from krea_seed_review import reception
from krea_cast_review import describe
from krea_switch import FIRST, ROOT as BEFORE
from krea_review import digest, bank, report, exposure, distance, publish
from krea_seed_export import verify_archive, present, difference


def path(name):
    return ROOT / (name + ".png")


def verify(names):
    manifest = check(recreate=True)
    if not names or not set(names) <= manifest.keys() or len(set(names)) != len(names):
        raise ValueError("Check exposure list")
    raw = bank.read(BEFORE / "timing-audit.json")["records"]["purecolour"]
    concept = bank.read(FIRST / "series/casting.json")["concept"]
    result = {}
    for n in names:
        p = path(n)
        row = reception(n, manifest[n], directory=ROOT)
        g = bank.read(p.with_suffix(".json"))
        cfg = g["sampler"]["inputs"]
        view = next(
            (v for v in sorted(CAMERAS, key=len, reverse=True) if n.endswith(v)), None
        )
        with Image.open(p) as original:
            if original.size != (768, 960):
                raise ValueError(n)
            pic = original.convert("RGB")
        row.update(
            seed=cfg.get("seed", cfg.get("noise_seed")),
            size=list(pic.size),
            camera=view,
            step=cfg.get("start_at_step", 0),
        )
        if view in (None, "front"):
            row.update(report(p, True))
            if row["face"]:
                f = row["face"]
                row.update(
                    ciaraGap=distance(concept["face"], f),
                    rawGap=distance(raw["face"], f),
                )
                if (
                    min(*f["eyes"], *(s - x for s, x in zip(pic.size, f["eyes"])))
                    > f["pupil"]
                ):
                    row["exposure"] = exposure(
                        pic, list(map(round, [*f["eyes"], f["pupil"]]))
                    )
                describe(pic, row)
        result[n] = row
        print(
            n,
            row.get("ciaraGap"),
            row.get("rawGap"),
            row.get("roll"),
            row.get("exposure", {}).get("side"),
            (row.get("proportions") or {}).get("opening"),
            row["seconds"],
            flush=True,
        )
    if len(set(r["request"] for r in result.values())) != len(names):
        raise ValueError("Check independent samples")
    return result


def gallery(role, names, record):
    paths = {angle: "trajectory/" + n for angle, n in names.items()}
    return publish(role, paths, {"trajectory/" + n: record[n] for n in names.values()})


def prompt(n):
    g = bank.read(path(n).with_suffix(".json"))
    fields = []
    for name, node in g.items():
        t = node["inputs"].get("text", node["inputs"].get("prompt"))
        if t:
            fields.extend((name, t))
    return "\n\n".join(fields) + "\n"


TEXT = """Krea 2 Turbo · two text trajectories, 768 x 960.

A trial without an input image can still use spatial guidance. The graphs
with only a positive prompt are ordinary text to image. Some graphs switch
prompts partway through one sample. The eye and face controls combine
partially sampled latents using procedural masks. The branches start from
the same random seed. There is no reference photo, adapter, or decoding
before the last step. Some initial branches were reused by Comfy, but
every final sampler executed. Check each graph for the exact sequence.

The reference image and the previous 606 portrait were only used in local
review. A small 25-point gap in pupil spacings is not proof of identity.
Some views retain hair, skin highlights and shadows. Originals are unedited.
"""


def raw_archive():
    names = [k for k, d in check(recreate=True).items() if not d["inputs"]]
    record = verify(names)
    cache = {}
    for group in sorted({r["group"] for r in record.values()}):
        titles = {n: n for n, r in record.items() if r["group"] == group}
        cache[group] = gallery(group + " raw", titles, record)
    links = {n: present(cache[r["group"]], n) for n, r in record.items()}
    a = difference(BEFORE / "purecolour.png", path("lookcolour606"))
    proof = bank.encode(dict(records=record, referenceRepeat=a, keys=cache, urls=links))
    (ROOT / "raw.json").write_bytes(proof)
    table = io.StringIO()
    w = csv.writer(table)
    w.writerow(
        [
            "exposure",
            "group",
            "seed",
            "step of last change",
            "gap to original",
            "gap to flash 606",
            "side EV",
            "roll",
            "seconds",
        ]
    )
    dest = FIRST / "Orla-Krea-text-latents.zip"
    with ZipFile(dest, "w") as z:
        z.writestr(ZipInfo("README.txt"), TEXT.encode())
        z.writestr(ZipInfo("evidence.json"), proof)
        for n, r in record.items():
            w.writerow(
                [
                    n,
                    r["group"],
                    r["seed"],
                    r["step"],
                    r.get("ciaraGap"),
                    r.get("rawGap"),
                    r.get("exposure", {}).get("side"),
                    r.get("roll"),
                    r["seconds"],
                ]
            )
            for ext, field in ((".json", "graph"), (".png", "photo")):
                p = path(n).with_suffix(ext)
                if digest(p) != r[field]:
                    raise ValueError(n)
                z.writestr(
                    ZipInfo(r["group"] + "/" + field + "s/" + p.name), p.read_bytes()
                )
            z.writestr(
                ZipInfo(r["group"] + "/prompts/" + n + ".txt"), prompt(n).encode()
            )
        z.writestr(ZipInfo("results.csv"), table.getvalue().encode())
    verify_archive(dest)


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        raw_archive()
    else:
        captures = verify(
            sys.argv[1:]
            or [k for k in check() if path(k).with_suffix(".history").exists()]
        )
        (ROOT / "recent.json").write_bytes(bank.encode(captures))
