"""Matched new angles in a fresh Three.js load. First two columns have no relief."""

from pathlib import Path
import math, io, time, argparse
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/diff94"
ANGLES = [
    (4.29, 27, -10, -1.62),
    (5.16, -46, 7, 1.46),
    (5.94, 6, 1, -1.33),
    (6.31, 65, -3, 0.58),
]
STAGES = [
    ("groom", True, "93   Bare"),
    ("sculpt", True, "94   Bare"),
    ("groom", False, "93   Prior skin"),
    ("combined", False, "94   Stacked"),
    ("sculpt", False, "94   Residual"),
]


def inspect(browser, n, size=378):
    t0 = time.monotonic()
    board = Image.new(
        "RGB", (size * (len(STAGES) + 1), len(ANGLES) * (size + 28)), "#1d252e"
    )
    text = ImageDraw.Draw(board)
    for i, (t, y, p, l) in enumerate(ANGLES):
        h = i * (size + 28)
        ref = [
            ROOT / ".cache/take84" / n / "front.png",
            ROOT / ".cache/relief90" / n / "left45-rgb.png",
            ROOT / ".cache/take84" / n / "front.png",
            ROOT / ".cache/relief90" / n / "right45-rgb.png",
        ][i]
        with Image.open(ref) as f:
            im = f.convert("RGB")
            im.thumbnail((size, size))
        board.paste(im, ((size - im.width) // 2, h + 28 + (size - im.height) // 2))
        text.text(
            (10, h + 5),
            f"{n.title()}    " + ("Portrait" if i % 2 == 0 else "Generated check view"),
            fill="#f3d9b4",
            font_size=16,
        )
    for asset in dict.fromkeys(a for a, _, _ in STAGES):
        page = browser.new_page(viewport=dict(width=size, height=size))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:5294/?still&asset={asset}&person={n}&room")
        page.wait_for_function("!!window.shot", timeout=90000)
        for k, (model, clay, title) in enumerate(STAGES):
            if model != asset:
                continue
            for i, (t, y, p, l) in enumerate(ANGLES):
                a = [t, math.radians(y), math.radians(p), 0.545, 1.55, l, clay]
                a[4] = page.evaluate("(a)=>window.shot(...a)", a)[1] + 0.085
                page.evaluate("(a)=>window.shot(...a)", a)
                im = Image.open(io.BytesIO(page.screenshot()))
                x, h = (k + 1) * size, i * (size + 28)
                board.paste(im, (x, h + 28))
                text.text(
                    (x + 10, h + 5),
                    f"{title}     {t:.2f} s",
                    fill="#f3d9b4",
                    font_size=16,
                )
        page.close()
        if errors:
            raise ValueError(errors)
    board.save(CACHE / n / "comparison.jpg", quality=96)
    print(n, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    with sync_playwright() as pw:
        bins = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        with pw.chromium.launch(
            executable_path=str(bins[-1]) if bins else None,
            args=["--enable-gpu"] if args.gpu else ["--enable-unsafe-swiftshader"],
        ) as browser:
            for n in args.names:
                inspect(browser, n)
