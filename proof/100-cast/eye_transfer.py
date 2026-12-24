"""Evaluate the fixed optical boundary detector on two archived sensors."""

from atlas100 import source, measure
from cache100 import digest, REVIEW
from micro100 import GROUPS, IPD_MM
from target import write
from PIL import Image
import numpy as np
from iris100 import estimate, boundaries, result
from studio import save, board
import argparse
import time


def run(group):
    folder = REVIEW / "optics"
    folder.mkdir(exist_ok=True, parents=True)
    for who in GROUPS[group]:
        tick = time.monotonic()
        first, second, box = source(who)
        views = []
        rows = []
        for i, path in enumerate((first, second)):
            with Image.open(path) as img:
                crop = box if i else (0, 0, *img.size)
                im = img.crop(crop).convert("RGB")
            rgb = np.array(im)
            sha = digest(path)
            pts = measure(rgb, sha, crop)
            ipd = float(np.linalg.norm(pts[473] - pts[468]))
            rec = dict(ipd=ipd, source=sha)
            try:
                obs = estimate(rgb, pts, IPD_MM)
                rec.update(obs)
                views.append(boundaries(im, obs))
            except ValueError as e:
                rec["rejected"] = str(e)
                pair = []
                for k in [468, 473]:
                    m = np.array([0.30, 0.145]) * ipd
                    pair.append(
                        im.crop(tuple(np.r_[pts[k] - m, pts[k] + m])).resize((540, 260))
                    )
                views.append(pair)
            rows.append(rec)
        info = dict(records=rows, seconds=round(time.monotonic() - tick, 3))
        if all("eyes" in x for x in rows):
            for prop in ("iris", "pupil"):
                try:
                    info[prop] = result(rows, prop)
                except ValueError as e:
                    info[prop] = str(e)
        save(
            board(views, ["Right", "Left"], f"{who.title()}   /   Boundary transfer"),
            folder / f"{who}.jpg",
        )
        write(folder / f"{who}.json", info)
        print(
            who,
            [(int(k["ipd"]), k.get("rejected", "ok")) for k in rows],
            info.get("iris"),
            info.get("pupil"),
            info["seconds"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=list(GROUPS))
    run(cli.parse_args().group)
