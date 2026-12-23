"""Assemble the actual clean-engine reloads for local visual inspection."""

from pathlib import Path
import sys, json
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/engine95"
FRAMES = ["seat", "rise", "walk", "look", "voice", "smile", "blink", "end"]


def sheet(n, tag):
    folder = CACHE / n / tag
    board = Image.new("RGB", (4 * 320, 2 * 388), "#202834")
    d = ImageDraw.Draw(board)
    for i, k in enumerate(FRAMES):
        im = Image.open(folder / (k + ".png")).convert("RGB")
        im.thumbnail((320, 360), Image.Resampling.LANCZOS)
        x, y = i % 4 * 320, i // 4 * 388
        board.paste(im, (x, y + 28))
        d.text(
            (x + 10, y + 5),
            f"{n.title()}   /  {tag}   /  {k}",
            font_size=15,
            fill="#f3d9b4",
        )
    board.save(folder / "sheet.jpg", quality=96)
    if not (folder / "closed0.png").exists():
        return
    counts = {}
    panel = Image.new("RGB", (2 * 540, 5 * 164), "#1d252c")
    d = ImageDraw.Draw(panel)
    for i, k in enumerate(
        [
            "blink",
            "paint",
            "clay",
            "open0",
            "closed0",
            "open1",
            "closed1",
            "open2",
            "closed2",
            "look",
        ]
    ):
        im = Image.open(folder / (k + ".png")).convert("RGB")
        a = np.array(im, dtype="i")
        green = a[:, :, 1] - a[:, :, [0, 2]].max(2) > 100
        counts[k] = int(green.sum())
        x, y = i % 2 * 540, i // 2 * 164
        ox, oy = 320, 335
        if k.startswith(("closed", "open")):
            mask = np.asarray(
                Image.open(folder / ("open" + k[-1] + ".png")).convert("RGB"), dtype="i"
            )
            yy, xx = np.nonzero(mask[:, :, 1] - mask[:, :, [0, 2]].max(2) > 100)
            if len(xx):
                ox = int(np.clip(np.mean(xx), 270, 370))
                oy = int(np.clip(np.mean(yy), 70, 650))
        panel.paste(im.crop((ox - 270, oy - 70, ox + 270, oy + 70)), (x, y + 24))
        d.text(
            (x + 10, y + 3),
            f"{n.title()}   /  {k}    ·    {counts[k]} green px",
            font_size=14,
            fill="#f3d9b4",
        )
    panel.save(folder / "lid.jpg", quality=97)
    (folder / "visibility.json").write_text(json.dumps(counts, indent=2))
    print(n, counts)


if __name__ == "__main__":
    for n in sys.argv[2:]:
        sheet(n, sys.argv[1])
