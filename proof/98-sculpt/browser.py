"""Exercise the actual local glTF in a new WebGL process."""

import argparse
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image, ImageOps
from target import SUBJECT, HOME, read, write, digest
from studio import save, board


def check(label, port=5298, gpu=False):
    started = time.monotonic()
    out = HOME / label
    runtime = read(out / "runtime.json")
    assert digest(out / SUBJECT.glb) == runtime["sha256"]
    errors = []
    base = f"http://127.0.0.1:{port}/"
    with sync_playwright() as pw:
        bins = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(
            executable_path=str(bins[-1]) if bins else None,
            args=["--enable-gpu"] if gpu else ["--enable-unsafe-swiftshader"],
        )
        p = browser.new_page(viewport={"width": 1280, "height": 832})
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on(
            "console",
            lambda msg: (
                print(msg.type, msg.text[:300], flush=True)
                if msg.type in ("warning", "error")
                else None
            ),
        )
        p.on(
            "response",
            lambda r: (
                errors.append(r.url + " " + str(r.status)) if r.status >= 400 else None
            ),
        )
        p.goto(base + "?view=front&compare")
        p.wait_for_function("window.sculptReview !== undefined", timeout=60000)
        assert p.evaluate("window.sculptReview.tag") == runtime["sha256"], (
            "First select the right file with serve.py --select"
        )
        p.locator("#ref img").evaluate("img=>img.decode()")
        p.screenshot(path=out / "browser.png")
        p.locator("#side").click()
        p.set_viewport_size({"width": 390, "height": 844})
        p.wait_for_timeout(270)
        p.screenshot(path=out / "small.png")
        p.set_viewport_size({"width": 1196, "height": 840})
        p.locator("#play").click()
        p.wait_for_function("window.sculptReview.readback().time>0.14")
        p.locator("#play").click()
        p.locator("#wire").click()
        p.locator("#wire").click()
        assert p.locator("#wire").get_attribute("aria-pressed") == "false"
        p.locator("#angle").select_option("free")
        study = {}
        frames = []
        for i, (frame, y, pitch, light, part) in enumerate(
            [
                (1, -22, 5, -36, "whole"),
                (17, 14, -4, 40, "bust"),
                (43, 27, 8, -53, "whole"),
                (71, -94, 4, 43, "whole"),
                (97, -42, 10, 53, "whole"),
                (104, 132, -7, -37, "whole"),
                (145, -9, 0, -59, "palm"),
                (1, 7, 0, -41, "bust"),
            ]
        ):
            p.evaluate(
                "a=>window.sculptReview.inspect(...a)",
                [(frame - 1) / runtime["fps"], y, pitch, light, part],
            )
            state = p.evaluate("window.sculptReview.readback(1536)")
            study[str(frame)] = state
            if not i:
                print(
                    len(state["bones"]),
                    len(state["weights"]),
                    state["tris"],
                    list(state["vertices"]),
                    flush=True,
                )
            assert len(state["weights"]) == len(runtime["meshes"]["Master"]["morphs"])
            assert len(state["bones"]) == runtime["bones"]
            from io import BytesIO

            img = Image.open(BytesIO(p.locator("#view").screenshot())).convert("RGB")
            frames.append(
                ImageOps.fit(img, (444, 470), method=Image.Resampling.LANCZOS)
            )
        browser.close()
    if errors:
        raise ValueError(errors)
    save(board([frames[:4], frames[4:]]), out / "webgl.jpg")
    elapsed = time.monotonic() - started
    write(
        out / "webgl.json",
        dict(source=runtime["sha256"], seconds=round(elapsed, 2), frames=study),
    )
    print("ok", round(elapsed, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--gpu", action="store_true")
    cli.add_argument("--port", default=5298, type=int)
    args = cli.parse_args()
    check(args.label, args.port, args.gpu)
