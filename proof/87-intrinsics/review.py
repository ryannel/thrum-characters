"""Matched light sweep after Blender re-export. Keep the control in every sheet."""

from pathlib import Path
import io, sys, os
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(".cache/light87")
assets = os.getenv("ASSETS", "packed hero").split()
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
        w, h = 360, 394
        board = Image.new("RGB", (w * 4, (h + 32) * len(assets)), "#222b34")
        for row, asset in enumerate(assets):
            ImageDraw.Draw(board).text(
                (12, row * (h + 32) + 6), n + "  /  " + asset, font_size=15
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
            for i, (t, yaw, angle, light) in enumerate(
                [
                    (6.98, 0, 0, -1.2),
                    (6.98, 0, 0, 1.2),
                    (6.31, -0.65, -0.10, 0.17),
                    (5.27, 1.14, 0.08, -0.62),
                ]
            ):
                page.evaluate(
                    "(a)=>window.shot(...a)",
                    [t, yaw, angle, 0.60, height, light, False],
                )
                board.paste(
                    Image.open(io.BytesIO(page.screenshot())),
                    (i * w, 32 + row * (h + 32)),
                )
            page.close()
        board.save(ROOT / n / ("-".join(assets) + ".jpg"), quality=96)
        print(n, flush=True)
    browser.close()
