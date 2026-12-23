"""Audit 120 Hz pose agreement, samples at eye closure, and hard-seek visibility."""

from sheet import CACHE
from PIL import Image, ImageDraw
import json, sys, cv2
import numpy as np


def probe(folder):
    result = {}
    labels = ["look", "lookAgain", "probe0-0", "probe1-0"]
    board = Image.new("RGB", (1080, 415), "#22313e")
    d = ImageDraw.Draw(board)
    for i, k in enumerate(labels):
        text = [
            "Hard seek   /   first frame",
            "Same pose   /   second frame",
            "Default bounds   /   ID pass",
            "Supplied bounds   /   ID pass",
        ][i]
        with Image.open(folder / (k + ".png")) as im:
            x, y = i % 2 * 540, i // 2 * 207
            board.paste(im.crop((100, 215, 640, 390)), (x, y + 32))
            d.text((x + 10, y + 5), text, fill="#f3d9b4", font_size=17)
    board.save(folder / "jump.jpg", quality=97)
    for pass_id in range(2):
        for i in range(3):
            k = f"probe{pass_id}-{i}"
            a = cv2.imread(str(folder / (k + ".png"))).astype(int)
            st = cv2.connectedComponentsWithStats(
                np.uint8(a[:, :, 1] - a[:, :, [0, 2]].max(2) > 100)
            )[2][1:, 4]
            result[k] = sorted(st[st > 20].tolist())
    return result


def audit(n, tag="bounded", source="clean"):
    d = CACHE / n
    info = {}
    for k in (source, tag):
        folder = d / k

        def read(t):
            return json.loads((folder / (t + ".json")).read_text())

        record = read("record")
        if k == tag and read("bounds")["assetSHA256"] != record["glb"]:
            raise ValueError(f"{n} mismatched bounds")
        if k == source:
            identity = record["glb"]
        elif record["glb"] != identity:
            raise ValueError(f"{n} changed GLB between controls")
        diff = read("difference")
        visible = read("visibility")
        closed = max(visible["closed" + str(i)] for i in range(3))
        opened = min(visible["open" + str(i)] for i in range(3))
        err = max(
            m[f] for m in diff.values() for f in ("HeadMm", "LeftFootMm", "RightFootMm")
        )
        w = max(
            m[f]
            for m in diff.values()
            for f in m
            if not f.endswith("Mm") and f != "drift"
        )
        drift = max(m["drift"] for clip, m in diff.items() if clip != "ReachControl")
        info[k] = dict(
            seconds=record["seconds"],
            positionMm=err,
            morph=w,
            driftMm=drift,
            closed=closed,
            opened=opened,
            sha=identity,
        )
        if k == tag:
            seek = probe(folder)
            info[k]["seek"] = seek
            for i in range(3):
                areas = seek[f"probe1-{i}"]
                if len(areas) != 2 or areas != seek["probe1-2"]:
                    raise ValueError(f"{n} unstable eye draws {seek}")
            if (
                max(err / 0.01, w / 0.0001, drift / 1.0) > 1
                or closed != 0
                or opened < 500
            ):
                raise ValueError(f"{n} agreement {info}")
    print(n, info, flush=True)
    (d / tag / "verification.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        audit(n)
