"""Fresh Three.js GLTFLoader instances, with fixed camera stations outside the fit."""

import sys, io, os
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

asset = os.environ.get("ASSET", "take")
OUT = Path(".cache/take84")
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=str(
            next(
                (Path.home() / "Library/Caches/ms-playwright").glob(
                    "chromium_headless_shell-*/*/chrome-headless-shell"
                )
            )
        ),
        args=["--enable-unsafe-swiftshader"],
    )
    for n in sys.argv[1:]:
        page = browser.new_page(viewport=dict(width=320, height=448))
        page.on("pageerror", lambda e: print(e, flush=True))
        page.on(
            "console",
            lambda m: print(m.text[:250], flush=True) if m.type == "error" else None,
        )
        page.goto("http://127.0.0.1:5284/?still&asset=" + asset + "&person=" + n)
        page.wait_for_function("!!window.shot", timeout=15000)
        height = page.evaluate(
            "async ()=> (await(await fetch('" + n + "/take.json')).json()).height"
        )
        board = Image.new("RGB", (320 * 4, 448 * 2))
        ref = Image.open(OUT / n / "front.png").convert("RGB")
        ref.thumbnail((320, 448))
        board.paste(ref, (0, 448))
        for i, args in enumerate(
            [
                [0, 1.3, 0.05, 3.2, 0.72, -0.55],
                [0.84, -0.74, 0.22, 3.65, 0.8, 0.83, True],
                [2.67, 2.52, -0.08, 3.85, 0.92, -1.2],
                [3.3, 0.18, 0.04, 3.85, 0.92, 0.6],
                None,
                [6.9, 0, 0, 0.68, height - 0.115, -0.45],
                [5.27, -0.63, -0.17, 0.69, height - 0.115, 1.1],
                [5.93, 1.08, 0.24, 0.68, height - 0.115, 0.6, True],
            ]
        ):
            if args:
                page.evaluate("(a)=>window.shot(...a)", args)
                board.paste(
                    Image.open(io.BytesIO(page.screenshot())),
                    (320 * (i % 4), 448 * (i // 4)),
                )
        board.save(OUT / n / (asset + "-review.jpg"), quality=93)
        print(n, flush=True)
        page.close()
    browser.close()
