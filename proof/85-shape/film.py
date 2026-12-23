"""Re-render exact poses in the browser, independent of display frame rate."""

from pathlib import Path
import base64, subprocess, sys, io
from PIL import Image
from playwright.sync_api import sync_playwright

root = Path(".cache/shape85")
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
        page = browser.new_page(viewport=dict(width=640, height=720))
        page.on("pageerror", lambda e: print(e, flush=True))
        page.goto("http://127.0.0.1:5285/?still&asset=layer&person=" + n)
        page.wait_for_function("!!window.frame", timeout=30000)
        assert not page.locator("#layer").evaluate("(o)=>o.hidden")
        board = Image.new("RGB", (960, 540))
        height = (
            page.evaluate(
                "async ()=> (await(await fetch('" + n + "/take.json')).json()).height"
            )
            - 0.116
        )
        stations = [
            [4.01, 1.34, 0.04, 0.57, height, 0.72, True],
            [5.27, -1.34, -0.03, 0.58, height, -0.8, True],
            [5.69, 0.55, 0.12, 0.59, height, 0.94],
            [6.91, -0.21, 0.04, 0.61, height, -0.39],
        ]
        for i, station in enumerate(stations):
            for j in range(2):
                page.locator("#fit").evaluate("(o,v)=>o.checked=v", bool(j))
                page.evaluate("(a)=>window.shot(...a)", station)
                board.paste(
                    Image.open(io.BytesIO(page.screenshot())).resize((240, 270)),
                    (i * 240, j * 270),
                )
        board.save(root / n / "layer.jpg", quality=95)
        print(n, flush=True)
        import os

        if os.getenv("MOVIE"):
            cmd = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "image2pipe",
                "-c:v",
                "mjpeg",
                "-framerate",
                "24",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(root / n / "take.mp4"),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
                for f in range(168):
                    pipe.stdin.write(
                        base64.b64decode(page.evaluate("(t)=>window.frame(t)", f / 24))
                    )
                pipe.stdin.close()
                if pipe.wait():
                    raise RuntimeError("ffmpeg")
        page.close()
    browser.close()
