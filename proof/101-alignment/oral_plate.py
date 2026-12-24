"""Direct comparison in equal camera crops, including both profiles."""

import argparse
from PIL import Image
import numpy as np
from cast101 import sources
from inspection.plane import Plane
from registered import performance
from windows import frame, sheet
from face_angles import observed
from cache100 import verify, proof


def run(
    tag,
    masters,
    states,
    titles=None,
    pixels=348,
    level=1,
    light=-42,
    records="angles",
    width=77.0,
    aspect=0.575,
    isolate=False,
    reserve=False,
):
    if titles and len(masters) != len(titles):
        raise ValueError("Check captions")
    rows = {}
    entries = {}
    actions = list(dict.fromkeys(k.split("/")[0] for k in states))
    if not len(actions) or len(set(states)) != len(states):
        raise ValueError("Check list of cases")
    for s in sources(actions, records, reserve=reserve):
        name = s.action + "/" + s.bearing
        if name not in states:
            continue
        row = observed(records, s.action, [s.bearing], check=reserve)[s.bearing]
        scale = width * (0.85 if s.profile else 1.0)
        w = round(pixels * 2.0)
        plane = Plane(s.plane.center, s.plane.pitch, (w, round(aspect * w)), scale / w)
        entries[name] = (plane, s.camera)
        rows[name] = [
            Image.fromarray(
                plane.photo(np.asarray(proof(row["key"])), np.array(row["warp"]))
            )
        ]
    if not set(states) == rows.keys():
        raise ValueError("Unavailable cameras")
    for m in masters:
        for k, p in performance(m, actions, level):
            for name, (plane, cam) in entries.items():
                if name.split("/")[0] != k:
                    continue
                use = (
                    np.isin(p.part, [5, 6, 8])
                    if isolate
                    else np.ones(len(p.part), bool)
                )
                rows[name].append(
                    frame(plane, cam, p.action, p.tri[use], p.part[use], light)
                )
    sheet(
        tag,
        ["Reference"] + list(titles or masters),
        [(k.replace("/", "   ·    "), rows[k]) for k in states],
        pixels,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument(
        "--states",
        nargs="+",
        default=["smile/front", "smile/right45", "smile/left", "aa/front"],
    )
    cli.add_argument("--titles", nargs="+")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--pixels", type=int, default=348)
    cli.add_argument("--width", type=float, default=77.0)
    cli.add_argument("--aspect", type=float, default=0.575)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--light", type=float, default=-42.0)
    cli.add_argument("--isolate", action="store_true")
    cli.add_argument("--reserve", action="store_true")
    run(**vars(cli.parse_args()))
