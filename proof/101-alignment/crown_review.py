"""Evaluate teeth on static assignments. A missing crown is an error.

Include the unoccluded dental view to distinguish bad geometry from
an opening that reveals the wrong part of the arch.
"""

from pathlib import Path
import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from tooth_address import locked, annotate
from registered import performance
from inspection.crown_address import screen, name
from inspection.records import Record, signature, checksum, contract
from inspection.visibility import add, measure, Evidence
from inspection.projection import draw
from archive101 import CACHE, ROOT, valid
from target import SUBJECT
from plates import label, clay, MINT, INK, AMBER, MUTED, BG
from windows import frame


def card(master, s, p, ids, first, details):
    box = Image.new("RGB", (1224, 1106), BG)
    b = ImageDraw.Draw(box)
    label(b, (11, 10), f"{master}    /    {s.action}   ·   {s.bearing}", 22, INK, True)
    label(b, (8, 50), "Observed tooth labels", 18, MUTED)
    label(b, (616, 50), "Visible teeth on the rig", 18, MUTED)
    a = s.rgb.copy()
    annotate(a, [(i, v.likely, True) for i, v in ids.items()])
    c = np.array(frame(s.plane, s.camera, p.action, p.tri, p.part, -43))
    annotate(c, [(i, first == i, True) for i in ids])
    box.paste(Image.fromarray(a), (8, 76))
    box.paste(Image.fromarray(c), (616, 76))
    label(b, (8, 490), "With lips and cheek", 18, MUTED)
    label(b, (616, 490), "Same pose with the dental arch isolated", 18, MUTED)
    for j, z in enumerate([np.ones(len(p.part), bool), np.isin(p.part, [5, 6, 8])]):
        box.paste(
            frame(s.plane, s.camera, p.action, p.tri[z], p.part[z], 42),
            (8 + j * 608, 516),
        )
    label(
        b,
        (12, 932),
        "Slot    /    Dice    /    Width and height errors in projected mm",
        17,
        MUTED,
    )
    if not ids:
        label(
            b,
            (12, 980),
            "No reliable individual assignments. This view cannot validate crown geometry.",
            19,
            AMBER,
        )
    for j, (k, r) in enumerate(sorted(details.items())):
        m = r["details"]
        x = 10 + 303 * (j // 5)
        y = 965 + 26 * (j % 5)
        spans = "hidden"
        if "width_delta" in m:
            spans = f"{m['width_delta']:+.1f}     {m['height_delta']:+.1f}"
        label(
            b,
            (x, y),
            f"{name(k)}      {m.get('dice',0):.2f}      {spans}",
            17,
            MINT if r["status"] == "close" else AMBER,
        )
    return box


def run(master, label_out, slots="slots1", level=1):
    start = monotonic()
    out = CACHE / valid(label_out)
    if out.exists():
        raise FileExistsError(label_out)
    data, cases = locked(slots)
    slot_hash = checksum(CACHE / slots / "slots.json")
    root = ROOT / "pipeline/inspection"
    here = Path(__file__)
    rules = contract(
        [
            here,
            here.with_name("tooth_address.py"),
            here.with_name("registered.py"),
            here.with_name("cast101.py"),
            *[
                root / (n + ".py")
                for n in (
                    "tooth_instances",
                    "tooth_depth",
                    "crown_address",
                    "visibility",
                    "plane",
                )
            ],
        ]
    )
    book = None
    actions = sorted({s.action for s, _, _, _ in cases.values()})
    out.mkdir()
    all_scores = []
    for k, p in performance(master, actions, level):
        if book is None:
            book = Record(
                SUBJECT.stem, master, p.sha, data["split"], "dentition", rules
            )
        for key, (s, _, ids, info) in cases.items():
            if k != s.action:
                continue
            fn = key + ".jpg"
            case = book.case(
                k,
                s.bearing,
                dict(
                    slot_hash=slot_hash,
                    camera=signature(
                        [
                            s.camera.R.tolist(),
                            s.camera.center.tolist(),
                            s.camera.origin.tolist(),
                            float(s.camera.focal),
                            float(s.camera.inverse),
                            s.plane.center.tolist(),
                            s.plane.step,
                            float(s.plane.pitch),
                            float(s.residual),
                        ]
                    ),
                    level=level,
                ),
                recipe=signature(p.recipe),
                plate=fn,
            )
            first = screen(s, p)
            details = {}
            for i, r in sorted(ids.items()):
                score = measure(
                    Evidence(r.likely, r.core, r.possible, r.agreement),
                    first == i,
                    s.plane.step,
                    max(0.3, s.residual),
                )
                add(book, case, name(i), score)
                details[i] = score
            ratio = len(ids) / max(info["count"], 1)
            book.add(
                case,
                "labels",
                "ambiguous",
                "inspect" if ids else "weak",
                "ratio",
                coverage=ratio,
                error=1.0 - ratio if ids else None,
                details=dict(
                    count=info["count"], accepted=len(ids), chroma=info["chroma"]
                ),
            )
            card(master, s, p, ids, first, details).save(
                out / fn, quality=95, subsampling=0
            )
            a = [r["details"]["dice"] for r in details.values()]
            all_scores += a
            print(case, len(a), round(float(np.mean(a)), 4) if a else "-")
    elapsed = round(monotonic() - start, 2)
    book.save(out, slots=slots, level=level, seconds=elapsed)
    print(
        master,
        len(all_scores),
        "mean",
        np.round(np.mean(all_scores), 4) if all_scores else "-",
        elapsed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_out")
    cli.add_argument("--slots", default="slots1")
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
