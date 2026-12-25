"""Veto probe. Explore a missed source patch without promoting a colour to a target."""

from registered import performance
from pose_seed import plates
from mouth import label_mesh, material_rows
from inspection.projection import draw
from raster import raster
from outline_run import calibration
from inspection.oral_checks import challenge
from inspection.tooth_depth import order
from inspection.visibility import dice
from mouth103 import OUT, compare_rows, write, valid, identity, CACHE, checksum
from windows import frame
from PIL import Image
import numpy as np
from time import monotonic
import argparse
import cv2 as cv


def histogram(a, q, area):
    return {str(k.item()): area(q & (a == k)) for k in np.unique(a[q])}


def run(tag, masters, action="aa", view="left", level=2, setting="origin2"):
    t = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    s, g, receipt = next(q for q in plates(action) if q[0].bearing == view)
    test = challenge(s.rgb, s.plane.step, g["opening"].possible, g["enamel"].likely)
    if test.status != "failed" or s.split != "fit":
        raise ValueError("Check failure case on development set")
    lenses = calibration(setting)[1]
    pitch = s.plane.step
    m = test.missed

    def area(mask):
        return round(float(mask.sum() * pitch**2), 4)

    stats = dict(
        action=action,
        view=view,
        level=level,
        test=test.stats,
        source=s.source,
        probe=receipt,
        cameras=checksum(CACHE / setting / "placement.json"),
        models={},
    )
    print(test.status, test.stats)
    for master in masters:
        cells = []
        pose = next(performance(master, [action], level))[1]
        stamp = identity(master)
        band = material_rows(pose)
        tri = pose.tri[pose.part == 6]
        ids, mid = order(pose.neutral, tri)
        rows = {}
        for k, item in lenses.items():
            c = item[view]
            pic = draw(c, s.plane, pose.action, pose.tri, pose.part)
            vals = label_mesh(pic, pose.tri, band)
            seen = pic.part == 6
            hit, _, z = raster(s.plane.clip(c.project(pose.action)), tri, *s.plane.size)
            crown = np.where(hit >= 0, ids[hit], 0)
            raw = crown != 0
            reach = raw & m
            if (seen & ~raw).any():
                raise ValueError("Check lower depth pass")
            depth = pic.depth - z
            if depth[reach].min(initial=0.0) < -0.03:
                raise ValueError("Depth disagreement")

            def distance(x):
                if not x.any():
                    return None
                field = cv.distanceTransform(
                    (~x).astype("B"), cv.DIST_L2, cv.DIST_MASK_PRECISE
                )
                return float(np.median(field[m])) * pitch

            blocked = reach & ~seen
            rows[k] = dict(
                turn_deg=float(np.degrees(np.arccos(c.R[2, 2]))),
                overlap=dice(vals >= 3, g["opening"].likely),
                visible=area(seen),
                front=area(seen & m),
                behind=area(blocked),
                absent=area(m & ~raw),
                surface=histogram(vals, m, area),
                order=histogram(crown, m, area),
                distance=distance(raw),
                distance_visible=distance(seen),
                gap=(
                    np.percentile(depth[blocked], [10, 50, 90]).round(3).tolist()
                    if blocked.any()
                    else None
                ),
            )
            print(master, k, rows[k], flush=True)
            im = frame(s.plane, c, pose.action, pose.tri, pose.part, -44)
            overlay = s.rgb.copy()
            overlay[reach] = [35, 162, 210]
            overlay[m & ~reach] = [255, 120, 56]
            overlay[m & seen] = [80, 230, 121]
            x = np.array(im).copy()
            x[seen] = [80, 230, 121]
            x[cv.dilate(m.astype("B"), np.ones((4, 4), "B")).astype(bool) & ~m] = [
                253,
                190,
                120,
            ]
            cells.append(
                (
                    master + "   /   " + k,
                    [
                        Image.fromarray(s.rgb),
                        im,
                        Image.fromarray(x),
                        Image.fromarray(overlay),
                    ],
                )
            )
        stats["models"][master] = dict(asset=stamp, angles=rows)
        compare_rows(
            (
                ["Reference", "Reopened", "Visible lower teeth", "Raw row coverage"],
                cells,
            ),
            out / (master + ".jpg"),
            306,
        )
    stats["seconds"] = round(monotonic() - t, 2)
    write(out / "coverage.json", stats)
    print(tag, stats["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--action", default="aa")
    cli.add_argument("--view", default="left")
    cli.add_argument("--level", type=int, default=2)
    run(**vars(cli.parse_args()))
