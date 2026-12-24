"""Show both knee and neighbouring thigh. Keep poorly observed rows visible."""

import argparse
from history import CACHE, open_run
from inspection.records import token, compare
from PIL import Image, ImageDraw
from plates import label, INK, MINT, MUTED, AMBER, BG


def bars(before, after, output, zone="right", action="bend"):
    a, _ = open_run(before)
    b, _ = open_run(after)
    compare(a, b)
    if a["kind"] != "body":
        raise ValueError("Check body chart")
    img = Image.new("RGB", (998, 514), BG)
    brush = ImageDraw.Draw(img)
    label(
        brush,
        (20, 16),
        f"{b['actor']}    /    {action.title()}    ·    {zone} leg",
        26,
        INK,
        True,
    )
    label(
        brush,
        (20, 58),
        "Change in projected width, mm. Median of paired cross sections that stay visible.",
        18,
        MUTED,
    )
    for x, s, c in [
        (22, "Camera", INK),
        (152, "Area", INK),
        (306, "Image", MINT),
        (483, "Before", (147, 170, 213)),
        (626, "After", AMBER),
        (797, "Support", INK),
    ]:
        label(brush, (x, 104), s, 17, c, True)
    for i, (angle, k) in enumerate(
        [(v, k) for k in ("thigh", "knee") for v in ("front", "back", "side")]
    ):
        y = 144 + i * 51
        entry = f"{action}/{angle}/{zone}_{k}/width_change"
        r, t = a["rows"][entry], b["rows"][entry]
        if "observed" not in t["details"] or "mesh" not in r["details"]:
            raise ValueError("No matching width sample")
        stats = t["details"]
        brush.line((20, y - 9, 971, y - 9), fill=(43, 55, 66))
        label(brush, (23, y + 4), angle.title(), 18, INK)
        label(brush, (151, y + 4), k.title(), 18, INK)
        for x, v, c in [
            (305, stats["observed"], MINT),
            (482, r["details"]["mesh"], (147, 170, 213)),
            (625, stats["mesh"], AMBER),
        ]:
            label(brush, (x, y + 3), f"{v:+.0f}", 18, c, True)
            brush.line([x + 58, y + 14, x + 58 + v, y + 14], fill=c, width=6)
        gap = t["status"] == "weak"
        label(
            brush,
            (795, y + 4),
            f"{t['coverage']:.0%}" + ("    ·   weak" if gap else ""),
            17,
            MUTED if not gap else AMBER,
        )
    label(
        brush,
        (22, 457),
        f"Before   {a['stage']}      /      After   {b['stage']}     ·     These views disagree. Check pose and clothing before editing.",
        17,
        MUTED,
    )
    with (CACHE / (token(output) + ".png")).open("xb") as f:
        img.save(f, "PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "after", "output"):
        cli.add_argument(k)
    cli.add_argument("--zone", choices=["left", "right"], default="right")
    bars(**vars(cli.parse_args()))
