"""Link every image acquisition trial and its motion, edge and visibility evidence."""

from pathlib import Path
import argparse
from time import monotonic
from PIL import Image, ImageDraw
from inspect110 import OUT
from archive101 import CACHE
from cache100 import read, valid, digest, verify, proof
from ray_plot import BG, MUTED, AMBER, MINT, INK, label
from vowel_check import record
from inspection.records import Record, contract


def run(tag, source):
    out = CACHE / valid(tag)
    out.mkdir()
    tick = monotonic()
    report = OUT / valid(source) / "edits.json"
    d = read(report)
    here = Path(__file__).parent
    other = here.parent / "102-bearings"
    lib = here.parents[1] / "pipeline/inspection"
    rules = contract(
        [
            Path(__file__),
            here / "inspect110.py",
            other / "vowel_check.py",
            other / "vowel_matrix.py",
            *[
                lib / (n + ".py")
                for n in (
                    "expression_guard",
                    "incisor_gap",
                    "incisal_edge",
                    "aperture_conflict",
                    "frame_evidence",
                )
            ],
        ]
    )
    doc = Record(
        "development", tag, digest(report), "development", "source_anchors", rules
    )
    for part, rows in d["results"].items():
        actor, a, k = part.split("_")
        view = actor + "_" + k
        case = record(doc, (view, a, k), out, rows)
        pic = report.parent / (valid(part) + ".jpg")
        with Image.open(pic) as f:
            if f.height != 1022:
                raise ValueError("Check display version")
            f.save(out / (case + ".jpg"), quality=97, subsampling=0)
        header = Image.new("RGB", (len(rows) * 344 + 18, 830), BG)
        ink = ImageDraw.Draw(header)
        for i, name in enumerate(("smile", *d["methods"])):
            col = rows[name]
            if col["sha"] != verify(col["source"])["sha"]:
                raise ValueError("Check original")
            x = 10 + i * 344
            label(ink, (x, 10), name.title(), 20, INK, True)
            rgb = proof(col["source"])
            header.paste(rgb.resize((336, 420), Image.Resampling.LANCZOS), (x, 50))
            if name == "smile":
                continue
            state = col["action"]
            label(ink, (x, 484), "Action    /    " + state["state"], 17, INK, True)
            for j, (r, value) in enumerate(state.get("bias", {}).items()):
                s = "%+.2f" % value if value is not None else "unknown"
                label(
                    ink,
                    (x, 516 + j * 28),
                    r + "    " + s,
                    16,
                    AMBER if r in state["carryover"] else MUTED,
                )
            info = col.get("matched", {})
            if info.get("eligible"):
                label(ink, (x, 616), "Same %d columns" % info["columns"], 17, INK, True)
                label(
                    ink,
                    (x, 646),
                    "Prior %+.1f     This edit %+.1f px"
                    % (col["matched_prior"]["median"], info["median"]),
                    16,
                    MUTED,
                )
            else:
                label(ink, (x, 616), "Insufficient common pixels", 15, MUTED)
            flags = col["flags"]
            for j, r in enumerate(flags or ["Review"]):
                label(ink, (x, 687 + 22 * j), r, 15, AMBER if flags else MINT, True)
        header.save(out / (case + "_detail.jpg"), quality=95, subsampling=0)
    doc.save(out, source=source, seconds=round(monotonic() - tick, 2))
    print(tag, len(doc.rows), round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    run(**vars(cli.parse_args()))
