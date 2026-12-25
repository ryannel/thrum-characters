"""One closure report over the complete grid. Keep the two diagnostic axes distinct."""

from time import monotonic
import argparse
from pathlib import Path
import shutil
import numpy as np
from PIL import Image, ImageDraw
from correspond import ROOT, BASE, ORDER, checksum, valid, read
from inspection.records import Record, contract, signature
from inspection.seal_visibility import PARTS
from target import HOME, SUBJECT
from archive101 import CACHE
from seal_check import CLOSED, PROBES
from plates import label, BG, MINT, AMBER, INK, MUTED
from ray_plot import VIEWS


def open_run(master, parts):
    entries = {}
    for name in parts:
        d = BASE / valid(name)
        r = read(d / "seal.json")
        key = r["level"]
        if key in entries or r["results"][master]["asset"] != checksum(
            HOME / valid(master) / SUBJECT.blend
        ):
            raise ValueError("Check rig and level")
        common = {k: r[k] for k in ["step", "calibration", "origin", "extra", "photos"]}
        if entries and common != evidence:
            raise ValueError("Changed evaluation plan")
        evidence = common
        data = r["results"][master]["states"]
        if set(data) != set(CLOSED) or any(
            set(q) != set((*ORDER, *PROBES)) for q in data.values()
        ):
            raise ValueError("Incomplete seal sweep")
        entries[key] = (d, data)
    if set(entries) != {0, 1, 2}:
        raise ValueError("Expect three levels")
    return entries, evidence


def run(tag, master, parts, movie=None):
    begin = monotonic()
    rows, common = open_run(master, parts)
    out = CACHE / valid(tag)
    out.mkdir()
    module = Path(__file__)
    inspector = ROOT / "pipeline/inspection"
    rules = contract(
        [
            module,
            module.with_name("seal_check.py"),
            inspector / "projection.py",
            inspector / "seal_visibility.py",
            module.parent.parent / "101-alignment/registered.py",
        ]
    )
    sha = checksum(HOME / master / SUBJECT.blend)
    record = Record(SUBJECT.stem.lower(), tag, sha, "development", "closed_lips", rules)
    extra = {}
    if movie:
        source = CACHE / valid(movie)
        rec = read(source / "passage.json")
        if rec["sha"] != sha:
            raise ValueError("Movie from different asset")
        shutil.copyfile(source / "orbit.mp4", out / "orbit.mp4")
        extra["clip"] = "orbit.mp4"
    for level, (path, data) in rows.items():
        for key in ["comparison", "independent"]:
            shutil.copyfile(path / (key + ".png"), out / (key + str(level) + ".png"))
        for action in CLOSED:
            for k, vals in data[action].items():
                name = k + "_l" + str(level)
                ref = k in ORDER
                a = "comparison" if ref else "independent"
                b = "independent" if ref else "comparison"
                case = record.case(
                    action,
                    name,
                    common,
                    plate=a + str(level) + ".png",
                    detail=b + str(level) + ".png",
                    **extra,
                )
                for zone in PARTS:
                    r = vals["areas"][zone]
                    for channel, unit in [("area", "mm2"), ("peak", "mm")]:
                        record.add(
                            case,
                            zone,
                            channel,
                            "excess" if r["samples"] else "within",
                            unit,
                            error=r[channel],
                            details=r,
                        )
    record.save(out, controls=common, tags=parts, seconds=round(monotonic() - begin, 3))
    print(
        tag,
        len(record.rows),
        sum(r["status"] == "excess" for r in record.rows.values()),
    )


def summary(target, first, last):
    a = read(CACHE / valid(first) / "report.json")
    b = read(CACHE / valid(last) / "report.json")
    if (
        a["rules"] != b["rules"]
        or set(a["cases"]) != set(b["cases"])
        or any(x["inputs"] != b["cases"][k]["inputs"] for k, x in a["cases"].items())
    ):
        raise ValueError("Check source")
    col = 362
    line = 149
    dx = 159
    out = Image.new("RGB", (dx + 3 * col + 14, 105 + 3 * line + 60), BG)
    g = ImageDraw.Draw(out)
    label(g, (15, 9), "Lip contact    /    reopened in Blender", 27, INK, True)
    label(g, (16, 47), "Teeth", 18, MINT, True)
    label(g, (98, 47), "Gum", 18, (158, 184, 245), True)
    label(g, (158, 47), "Tongue", 18, (232, 134, 153), True)
    label(g, (253, 47), "Estimated lining", 18, AMBER)
    label(g, (825, 47), "Level 2    ·    0.06 mm sample spacing", 18, MUTED)
    for i, k in enumerate(("front", "low", "right45")):
        x = dx + i * col
        label(g, (x + 4, 79), VIEWS[k], 19, INK, True)
        x0 = 156 + ORDER.index(k) * 284
        for j, (folder, base) in enumerate([(first, 70), (first, 187), (last, 187)]):
            y = 105 + j * line
            if not i:
                label(
                    g,
                    (13, y + 54),
                    ("Rest photo", "Earlier fit", "Lip roll")[j],
                    19,
                    INK,
                    True,
                )
            with Image.open(CACHE / folder / "comparison2.png") as picture:
                cell = picture.crop((x0, base, x0 + 280, base + 111))
            out.paste(
                cell.resize((col - 4, line - 6), Image.Resampling.LANCZOS), (x, y)
            )

    def misses(report):
        return len(
            {
                "/".join(k.split("/")[:2])
                for k, row in report["rows"].items()
                if row["status"] != "within"
            }
        )

    label(
        g,
        (15, 566),
        f"Visible oral objects in closed poses     {misses(a)} of {len(a['cases'])} before     /     {misses(b)} of {len(b['cases'])} after",
        19,
        INK,
        True,
    )
    out.save(BASE / (valid(target) + ".png"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("parts", nargs="*")
    cli.add_argument("--movie")
    cli.add_argument("--summary", action="store_true")
    args = vars(cli.parse_args())
    if args.pop("summary"):
        summary(args["tag"], args["master"], *args["parts"])
    else:
        run(**args)
