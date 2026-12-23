"""Show seen and unseen dialogue positions under moving light in a fresh player."""

from scratch import ROOT, CACHE, cues
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys, io, json

sys.path.insert(0, str(ROOT / "pipeline"))
from take_voice import events


def view(browser, n):
    w = 265
    h = 229
    assets = [("relief", "Approach"), ("speech", "Approach"), ("speech", "Reply")]
    if (CACHE / n / "Pickup.json").exists():
        assets.append(("speech", "Pickup"))
    board = Image.new("RGB", (w * 6, (h + 30) * len(assets)), "#27313b")
    for row, (asset, line) in enumerate(assets):
        data, _ = cues(n, line)
        poses = events(data)
        picks = {"Approach": "mbiwɛp", "Reply": "ltmʃOu", "Pickup": "pʊtbæl"}[line]
        page = browser.new_page(viewport=dict(width=w, height=h))
        page.on("pageerror", lambda e: print(e, flush=True))
        page.goto(
            f"http://127.0.0.1:5292/?still&room&mouth&asset={asset}&person={n}&clip={line}"
        )
        page.wait_for_function("!!window.shot", timeout=60000)
        if page.locator("#clip").input_value() != line:
            raise ValueError("Missing clip")
        metadata = json.loads((ROOT / ".cache/take84" / n / "take.json").read_text())
        y = metadata["height"] - 0.167
        for i, k in enumerate(picks):
            at = next(t for sym, t, width in poses if sym == k)
            # Locate the actual moving head, then frame the mouth tightly.
            p = page.evaluate("(v)=>window.shot(...v)", [at, 0, 0, 0.49, y, 0, False])
            yaw = [0.23, -0.33, 0, 0.42, -0.19, 0.08][i]
            page.evaluate(
                "(v)=>window.shot(...v)",
                [at, yaw, 0.02, 0.286, p[1] + 0.019, -1.3 + 0.49 * i, False],
            )
            img = Image.open(io.BytesIO(page.screenshot()))
            board.paste(img, (i * w, row * (h + 30) + 30))
            ImageDraw.Draw(board).text(
                (i * w + 6, row * (h + 30) + 7),
                f"{n}   {asset}   {dict(ɛ='eh', ʃ='sh', ʊ='uh', æ='ae').get(k, k)}   {at:.3f}s",
                font_size=14,
            )
        page.close()
    board.save(CACHE / n / "compare.jpg", quality=96)
    print(n, flush=True)


if __name__ == "__main__":
    with sync_playwright() as pw:
        versions = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        with pw.chromium.launch(
            executable_path=str(versions[-1]) if versions else None,
            args=["--enable-unsafe-swiftshader"],
        ) as browser:
            for n in sys.argv[1:]:
                view(browser, n)
