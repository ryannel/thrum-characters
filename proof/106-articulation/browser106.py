"""Exercise the GLBs and the comparison controls in Chromium after reload."""

import argparse
from pathlib import Path
from time import monotonic
from playwright.sync_api import sync_playwright
from export106 import OUT, valid, write, digest


def run(tag, port=5302):
    out = OUT / valid(tag)
    out.mkdir()
    tick = monotonic()
    with sync_playwright() as pw:
        bins = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(
            executable_path=str(bins[-1]) if bins else None,
            args=["--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            viewport={"width": 1280, "height": 920}, device_scale_factor=1
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: (
                (errors.append(m.text[:1200]), print(m.text[:620], flush=True))
                if m.type == "error"
                else None
            ),
        )
        page.goto(f"http://127.0.0.1:{port}/?frame=102.5&map=1&region=eye&yaw=-8")

        def snap(key):
            page.wait_for_selector("#play:enabled", timeout=30000)
            page.wait_for_timeout(250)
            if not page.evaluate("document.documentElement.scrollWidth <= innerWidth"):
                raise ValueError("Overflow")
            page.screenshot(path=out / (key + ".png"))
            print(key, page.locator("#stamp").inner_text(), flush=True)

        snap("blink")
        assert page.locator("#score0").inner_text() == "0.2672 mm"
        page.reload()
        snap("reloaded")
        assert page.locator("#score0").inner_text() == "0.2672 mm"
        page.click("#mode")
        page.get_by_role("button", name="Smile", exact=True).click()
        snap("smile")
        page.mouse.move(460, 340)
        page.mouse.down()
        page.mouse.move(309, 376)
        page.mouse.up()
        page.get_by_role("button", name="Open", exact=True).click()
        snap("open")
        page.click("#reset")
        page.click("#play")
        page.wait_for_selector(
            "#canvas[data-step]:not([data-step='256'])", timeout=12000
        )
        page.click("#play")
        snap("motion")
        page.set_viewport_size(dict(width=390, height=844))
        page.get_by_role("button", name="Round", exact=True).click()
        snap("mobile")
        browser.close()
        write(
            out / "result.json",
            dict(
                images={f.name: digest(f) for f in out.glob("*.png")},
                errors=errors,
                seconds=round(monotonic() - tick, 2),
            ),
        )
        if errors:
            raise ValueError(errors[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--port", type=int, default=5302)
    run(**vars(cli.parse_args()))
