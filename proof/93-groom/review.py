"""Inspect both temples, opposing winds and moving light in a fresh GLB load."""

from rig import CACHE
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
from pathlib import Path
import math, io, time, argparse

VIEWS = [
    ("Front", 4.53, 7, 0, 0),
    ("Left ear", 5.13, -71, 9, 0),
    ("Right ear", 5.74, 84, -4, 0),
    ("Crown", 5.28, -34, 61, 0),
    ("Nape", 4.72, 173, -8, 0),
    ("Rise", 0.61, 52, 5, 0),
    ("Step", 2.62, -107, 2, 0),
    ("Air left", 5.02, 33, 1, -1),
    ("Air right", 5.02, 33, 1, 1),
    ("Smile", 5.83, -23, -10, 0),
]


def inspect(browser, n, asset, fast=False):
    start = time.monotonic()
    size = 340 if not fast else 256
    page = browser.new_page(viewport=dict(width=size, height=size))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:5293/?still&asset={asset}&person={n}&room")
    page.wait_for_function("!!window.shot", timeout=90000)
    count = 5 if fast else len(VIEWS)
    board = Image.new("RGB", (size * 5, (size + 30) * (count // 5)), "#202830")
    draw = ImageDraw.Draw(board)
    for i, (tag, t, az, el, wind) in enumerate(VIEWS[:count]):
        if asset != "speech":
            page.evaluate("(v)=>window.wind(v)", wind)
        a = [
            t,
            math.radians(az),
            math.radians(el),
            0.796,
            1.58,
            -1.34 + 0.316 * i,
            False,
        ]
        h = page.evaluate("(a)=>window.shot(...a)", a)[1]
        a[4] = h + 0.075
        page.evaluate("(a)=>window.shot(...a)", a)
        pic = Image.open(io.BytesIO(page.screenshot()))
        x, y = i % 5 * size, i // 5 * (size + 30)
        board.paste(pic, (x, y + 30))
        draw.text(
            (x + 10, y + 6),
            f"{n}   /   {tag}     {t:.2f} s",
            fill="#f3d9b4",
            font_size=15,
        )
    page.close()
    if errors:
        raise ValueError(errors)
    path = CACHE / n / (asset + ("-fast" if fast else "") + ".jpg")
    board.save(path, quality=95)
    print(path, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("people", nargs="+")
    args.add_argument("--asset", default="groom")
    args.add_argument("--fast", action="store_true")
    args.add_argument("--gpu", action="store_true")
    a = args.parse_args()
    with sync_playwright() as pw:
        versions = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        with pw.chromium.launch(
            executable_path=str(versions[-1]) if versions else None,
            args=["--enable-gpu"] if a.gpu else ["--enable-unsafe-swiftshader"],
        ) as browser:
            for n in a.people:
                inspect(browser, n, a.asset, a.fast)
