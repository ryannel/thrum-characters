"""Reopen GLBs without styling. Use the same light and camera in each comparison."""

from pathlib import Path
import io, sys, os
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(".cache/eyes88")
assets = os.getenv("ASSETS", "take eyes").split()
with sync_playwright() as pw:
    versions = sorted(
        (Path.home() / "Library/Caches/ms-playwright").glob(
            "chromium_headless_shell-*/*/chrome-headless-shell"
        )
    )
    browser = pw.chromium.launch(
        executable_path=str(versions[-1]) if versions else None,
        args=["--enable-unsafe-swiftshader"],
    )
    for n in sys.argv[1:]:
        w, h = 440, 180
        board = Image.new("RGB", (w * len(assets), h * 5 + 32), "#222b34")
        for col, asset in enumerate(assets):
            ImageDraw.Draw(board).text(
                (col * w + 12, 7), n + "  /  " + asset, font_size=15
            )
            page = browser.new_page(viewport=dict(width=w, height=h))
            page.on("pageerror", lambda e: print(e, flush=True))
            page.goto(
                "http://127.0.0.1:5288/?still&room&asset=" + asset + "&person=" + n
            )
            page.wait_for_function("!!window.shot", timeout=30000)
            height = (
                page.evaluate(
                    "async ()=> (await(await fetch('"
                    + n
                    + "/take.json')).json()).height"
                )
                - 0.116
            )
            for i, (t, yaw, angle, light, clay) in enumerate(
                [
                    (6.98, 0, 0, 0.33, False),
                    (6.31, 0, 0, -0.8, False),
                    (6.31, 0.41, -0.09, 0.77, True),
                    (5.27, -0.28, 0.04, -0.31, False),
                    (4.59, 0.48, -0.07, 1.1, False),
                ]
            ):
                page.evaluate(
                    "(a)=>window.shot(...a)",
                    [t, yaw, angle, 0.249, height, light, clay],
                )
                board.paste(
                    Image.open(io.BytesIO(page.screenshot())), (col * w, 32 + i * h)
                )
            page.close()
        board.save(ROOT / n / ("-".join(assets) + ".jpg"), quality=96)
        print(n, flush=True)
    browser.close()
