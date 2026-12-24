"""Direct before and after comparisons in the neutral profile frame."""

import argparse
from PIL import Image, ImageDraw
from target import read
from history import CACHE, open_run, compare, token
from plates import label, INK, BG, MINT, AMBER, MUTED


def run(tag, before, after, actions):
    a, _ = open_run(before)
    b, _ = open_run(after)
    if a["kind"] != "crest" or not 1 <= len(actions) <= 6:
        raise ValueError("Check comparison")
    compare(a, b)
    refs, cur = [read(CACHE / k / "motion.json") for k in (before, after)]
    if refs["level"] != cur["level"] or refs["cameras"] != cur["cameras"]:
        raise ValueError("Different camera or subdivision")
    out = CACHE / token(tag)
    out.mkdir()
    width, height = 323, 264
    dy = height + 63
    board = Image.new("RGB", (1011, 91 + dy * len(actions) + 38), BG)
    b = ImageDraw.Draw(board)
    label(b, (12, 10), "Upper lip    /    Measured travel from rest", 23, INK, True)
    label(b, (670, 15), "Rest", 16, AMBER, True)
    label(b, (759, 15), "Active", 16, MINT, True)
    label(b, (865, 15), "Units in mm", 16, MUTED)
    for i, title in enumerate(["Reference", "Before", "Trial"]):
        label(b, (12 + 332 * i, 58), title, 18, INK, True)
    for row, sample in enumerate(actions):
        k = token(sample.replace("/", "_"))
        v0, v1 = [q["cases"][k] for q in (refs, cur)]
        if v0["receipt"] != v1["receipt"]:
            raise ValueError("Check photo settings")
        for i, (folder, rec, kind) in enumerate(
            ((before, v0, "photo"), (before, v0, "recorded"), (after, v1, "recorded"))
        ):
            with Image.open(CACHE / folder / (k + "_layers.jpg")) as im:
                if im.size != (1011, 580):
                    raise ValueError("Unexpected plate")
                left = 12 + (664 if i else 0)
                data = im.crop((left, 139, left + width, 139 + height))
            x = 12 + 332 * i
            y = 89 + row * dy
            board.paste(data, (x, y))
            m = rec["measures"][kind]
            if m["complete"]:
                fields = m["main"]
                lift = fields["rise"]
                back = fields["back"]
                text = f"Lift   {lift:+.1f}       Back   {back:+.1f}"
            else:
                text = "Insufficient"
            label(b, (x, y + height + 7), text, 17, MINT if i == 0 else INK, True)
            if i == 0:
                label(
                    b,
                    (x, y + height + 31),
                    sample.replace("/", "     /     ").capitalize(),
                    15,
                    MUTED,
                )
    label(
        b,
        (12, board.height - 32),
        "Same camera through each pose. A negative Back value means the crest moved forward.",
        16,
        MUTED,
    )
    board.save(out / "travel.jpg", quality=97, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("actions", nargs="+")
    run(**vars(cli.parse_args()))
