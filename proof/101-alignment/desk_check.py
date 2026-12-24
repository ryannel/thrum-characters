"""Exercise the actual local viewer in a clean browser and save private proofs."""

import argparse
from pathlib import Path
from urllib.parse import urlencode
from playwright.sync_api import sync_playwright
from history import CACHE
from inspection.records import token


def check(label, study="expression", sample="smile/right45", port=5301):
    out = CACHE / token(label)
    out.mkdir(exist_ok=False, parents=True)
    with sync_playwright() as pw:
        bins = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(executable_path=str(bins[-1]) if bins else None)
        page = browser.new_page(viewport={"width": 1370, "height": 955})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        base = f"http://127.0.0.1:{port}/"
        page.goto(base + "?" + urlencode(dict(study=study, case=sample)))

        def ready():
            page.locator("#plate[src], #error:not([hidden])").first.wait_for(
                state="attached", timeout=6000
            )
            if errors or page.locator("#error").is_visible():
                raise RuntimeError([errors, page.locator("#error").inner_text()])
            page.locator("#plate").evaluate("img=>img.decode()")
            assert page.locator("#error").is_hidden()
            assert page.locator("#metrics tr").count() > 1
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
            return page.locator("#plate").get_attribute("src")

        after = ready()
        assert (
            page.locator("nav [aria-pressed=true]").get_attribute("data-key") == sample
        )
        page.screenshot(path=out / "desktop.png")
        if page.locator("#before").is_visible():
            page.click("#before")
            before = ready()
            assert before != after
            page.click("#after")
            assert ready() == after
        page.locator("#status").select_option("gaps")
        page.locator("#region").fill("never-a-zone")
        assert "No measurements" in page.locator("#metrics").inner_text()
        page.locator("#region").fill("")
        page.locator("#status").select_option("all")
        page.set_viewport_size({"width": 390, "height": 844})
        ready()
        page.screenshot(path=out / "mobile.png")
        browser.close()
        if errors:
            raise ValueError(errors[:4])
        print(study, sample, after, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--study", default="expression")
    cli.add_argument("--sample", default="smile/right45")
    cli.add_argument("--port", default=5301, type=int)
    check(**vars(cli.parse_args()))
