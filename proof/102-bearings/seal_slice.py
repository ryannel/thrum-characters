"""Cross-sections through the same physical stations on reopened mouths."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from seal_check import CLOSED, performance, material_rows
from correspond import BASE, valid, write
from inspection.tissue_gap import measure, sections, margins
from plates import label, INK, BG, MINT, AMBER, MUTED
from lip_rings import BOOTH


def comparison(tiles, level, state, station):
    width = 335
    h = 331
    canvas = Image.new("RGB", (len(tiles) * width, h + 126), BG)
    b = ImageDraw.Draw(canvas)
    label(
        b,
        (12, 6),
        "Lip separation    /    " + state.title() + f"    /    Level {level}",
        20,
        INK,
        True,
    )
    label(b, (12, 36), "Upper lip", 16, MINT)
    label(b, (100, 36), "Lower lip", 16, AMBER)
    label(b, (196, 36), f"Cut at x = {station:+.2f} mm       Anterior →", 16, MUTED)
    for j, (name, ab, reading, stats) in enumerate(tiles):
        start = j * width
        origin = np.array([start + width // 2, h // 2 + 84])
        center = 0.5 * (
            np.asarray(tiles[0][2]["upper"]) + np.asarray(tiles[0][2]["lower"])
        )
        scale = 36.0

        def project(p):
            x, y = origin + scale * ((np.asarray(p) - center)[::-1] * [1.0, -1.0])
            return (float(x - start), float(y))

        label(b, (start + 12, 63), name, 19, INK, True)
        tile = Image.new("RGB", (width - 4, 274), (27, 38, 47))
        draw = ImageDraw.Draw(tile)

        def local(p):
            x, y = project(p)
            return x, y - 92

        for line, color in zip(ab, (MINT, AMBER), strict=True):
            for a, c in line.segments():
                draw.line([local(a), local(c)], fill=color, width=3)
        pair = [local(reading[k]) for k in ("upper", "lower")]
        draw.line(pair, fill=INK, width=2)
        for x, y in pair:
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=INK)
        draw.line([(13, 253), (13 + scale, 253)], fill=MUTED, width=2)
        label(draw, (58, 243), "1 mm", 14, MUTED)
        canvas.paste(tile, (start + 2, 92))
        label(
            b,
            (start + 12, 376),
            f"At this cut    {reading['gap']:.2f} mm",
            17,
            INK,
            True,
        )
        label(b, (start + 12, 402), f"Median    {stats['gap'][1]:.2f} mm", 17, INK)
        label(
            b,
            (start + 12, 425),
            f"Widest of {stats['count']} cuts    {stats['gap'][2]:.2f} mm",
            16,
            MUTED,
        )
    return canvas


def run(tag, masters, levels=(0, 1, 2), fractions=(0.0, 0.61)):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    if len(set(masters)) != len(masters) or len(masters) < 2:
        raise ValueError("Compare at least two distinct assets")
    angles = np.arange(-90.0, 91.0)
    result = {}
    assets = {}
    sample = {}
    for level in sorted(set([0, *levels])):
        many = {}
        for master in masters:
            rec = {}
            for j, (action, pose) in enumerate(performance(master, CLOSED[1:], level)):
                if not j:
                    band = material_rows(pose)
                    faces = margins(pose.tri[pose.part == 1], band)
                    assets[master] = pose.sha
                for state, p in ([("rest", pose.neutral)] if not j else []) + [
                    (action, pose.action)
                ]:
                    if state not in sample:
                        corners = np.asarray(BOOTH)[:, 2, 12]
                        rows = np.searchsorted(pose.source_indices, corners)
                        if level or not np.array_equal(
                            pose.source_indices[rows], corners
                        ):
                            raise ValueError("Check commissures")
                        left, right = sorted(p[rows, 0])
                        sample[state] = np.linspace(
                            0.92 * left + 0.08 * right, 0.08 * left + 0.92 * right, 45
                        )
                    if level not in levels:
                        continue
                    xs = sample[state]
                    stats = measure(p, faces, xs, angles)
                    if any("gap" not in r for r in stats):
                        raise ValueError("Missing surface")
                    summary = {
                        k: np.quantile([r[k] for r in stats], [0.0, 0.5, 1.0]).tolist()
                        for k in ["gap", "width"]
                    }
                    summary.update(count=len(stats))
                    rec[state] = dict(summary=summary, sections=stats)
                    print(
                        master,
                        level,
                        state,
                        np.round(summary["gap"], 3),
                        np.round(summary["width"], 3),
                        flush=True,
                    )
                    for f in fractions:
                        i = int(np.rint((len(xs) - 1) * (0.5 + 0.5 * f)))
                        ab = [sections(p, t, xs[i]) for t in faces]
                        many.setdefault((state, i), []).append(
                            (master, ab, stats[i], summary)
                        )
            if level in levels:
                result.setdefault(str(level), {})[master] = rec
            else:
                break
        for (state, i), tiles in many.items():
            comparison(tiles, level, state, sample[state][i]).save(
                out / f"l{level}_{state}_{i}.png"
            )
    write(
        out / "sections.json",
        dict(assets=assets, levels=result, seconds=round(monotonic() - begin, 3)),
    )
    print(tag, round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument(
        "--levels", type=int, choices=[0, 1, 2], nargs="+", default=[0, 1, 2]
    )
    run(**vars(cli.parse_args()))
