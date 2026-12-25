"""Show the opened parent and predicted revisions in identical camera crops."""

import argparse
from time import monotonic
from PIL import Image, ImageDraw
import numpy as np
from plates import label, INK, BG, MUTED
from proof109 import picture
from fit116 import OUT, valid, write, read, digest, Response, STEP, dice, GROUPS


def predictions(r, tags, action):
    result = {}
    for tag in tags:
        base = OUT / valid(tag)
        doc = read(base / "result.json")
        file = base / (valid(action) + ".npz")
        if action not in doc["actions"]:
            continue
        row = doc["actions"][action]
        if digest(file) != row["file"] or doc["seal"] != r.seal:
            raise ValueError("Check input readings")
        with np.load(file) as s:
            result[tag] = s["d"][-1]
    return result


def panel(out, r, positions, opposed=False):
    a = r.a
    cams = [
        k for k in ("left", "right", "right45", "front", "low") if k in r.m.views[a]
    ]
    w, h, pad = 382, 250, 6
    board = Image.new(
        "RGB", (len(cams) * (w + pad) + pad, (1 + len(positions)) * (h + 31) + 45), BG
    )
    ink = ImageDraw.Draw(board)
    for i, k in enumerate(cams):
        view = r.m.views[a][k]
        y, x = np.where(view.z["whole_likely"])
        cx, cy = int(np.mean([x.min(), x.max()])), int(np.mean([y.min(), y.max()]))
        X = int(np.clip(cx - w // 2, 0, view.z["rgb"].shape[1] - w))
        Y = int(np.clip(cy - h // 2, 0, view.z["rgb"].shape[0] - h))
        left = pad + i * (w + pad)
        label(ink, (left, 9), a.upper() + "    /    " + k, 20, INK, True)
        box = (X, Y, X + w, Y + h)
        board.paste(Image.fromarray(view.z["rgb"]).crop(box), (left, 38))
        label(ink, (left, 41 + h), "Reference", 17, MUTED)
        for j, (n, p) in enumerate(positions.items()):
            light = (51 if k == "left" else -57) * (-1 if opposed else 1)
            rgb, lab = picture(r.m, view, p, light)
            top = 38 + (j + 1) * (h + 31)
            board.paste(rgb.crop(box), (left, top))
            if view.sign:
                f = r.m.project(view, p)[0]
                z = view.trace(f.part > 0)
                value = f"Profile   {np.mean(z*z)**.5:.2f} mm"
            else:
                q = dice(np.isin(lab, GROUPS["opening"]), view.z["opening_likely"])
                value = f"Opening   {q*100:.1f}%"
            label(ink, (left, top + h + 3), n + "      " + value, 17, MUTED)
    board.save(
        out / (a + ("_reverse" if opposed else "") + ".jpg"), quality=96, subsampling=0
    )


def run(
    tag,
    tags,
    actions=("aa", "smile", "bite"),
    src="live6",
    ledger="shift3",
    opposed=False,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    r = Response(src, ledger)
    try:
        for a in actions:
            r.action(a)
            positions = {"Parent": r.p}
            for k, d in predictions(r, tags, a).items():
                positions[k] = r.p + r.m.op @ d
            if len(positions) < 2:
                continue
            panel(out, r, positions)
            if opposed:
                panel(out, r, positions, True)
    finally:
        r.close()
    print(tag, round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("tags", nargs="+")
    cli.add_argument("--actions", nargs="+", default=("aa", "smile", "bite"))
    cli.add_argument("--opposed", action="store_true")
    run(**vars(cli.parse_args()))
