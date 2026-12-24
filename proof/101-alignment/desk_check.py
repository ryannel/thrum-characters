"""Exercise the actual local viewer in a clean browser and save private proofs."""

import argparse
from time import monotonic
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
        if sample == "cohort":
            url = f"http://127.0.0.1:{port}/?" + urlencode(
                dict(
                    study=study,
                    instruments="detail840",
                    motions="brow",
                    find="forehead",
                )
            )
            page.goto(url)
            page.wait_for_selector("#castRows a", timeout=12000)
            n = page.locator("#castRows tr").count()
            assert n == 4, n
            page.screenshot(path=out / "cast.png")
            page.locator("#castRows a").first.click()
            page.wait_for_selector("#metrics tr")
            page.locator("#plate").evaluate("(e) => e.decode()")
            assert page.locator("#metrics tr").count() == 1
            assert "detail" in page.locator("#plate").get_attribute("src")
            page.locator("#return").click()
            page.wait_for_selector("#castRows a")
            assert page.locator("#castRows tr").count() == 4
            page.locator("#concern").select_option("risk")
            page.locator("#motions").select_option("")
            page.locator("#instruments").select_option("")
            page.locator("#find").fill("")
            page.wait_for_selector("#castRows .lost")
            page.screenshot(path=out / "flags.png")
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=out / "mobile.png")
            assert page.locator("body").evaluate("(e)=>e.scrollWidth<=e.clientWidth")
            browser.close()
            if errors:
                raise ValueError(errors[:4])
            print(study, n, "cohort", flush=True)
            return
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        base = f"http://127.0.0.1:{port}/"
        page.goto(base + "?" + urlencode(dict(study=study, case=sample)))

        def scrolled():
            visual = page.locator("#visual")
            until = monotonic() + 8.0
            while monotonic() < until:
                if visual.evaluate("node => node.scrollTop") > 0:
                    return
                page.wait_for_timeout(40)
            raise AssertionError("Did not reach the selected material row")

        def ready(minimum=2):
            page.locator("#plate[src], #error:not([hidden])").first.wait_for(
                state="attached", timeout=6000
            )
            if errors or page.locator("#error").is_visible():
                raise RuntimeError([errors, page.locator("#error").inner_text()])
            page.locator("#plate").evaluate("img=>img.decode()")
            assert page.locator("#error").is_hidden()
            assert page.locator("#metrics tr").count() >= minimum
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
            return page.locator("#plate").get_attribute("src")

        after = ready()
        assert (
            page.locator("nav [aria-pressed=true]").get_attribute("data-key") == sample
        )
        page.screenshot(path=out / "desktop.png")
        if page.locator("#fine").is_visible():
            page.click("#fine")
            detail = ready()
            assert detail != after and "plate=detail" in page.url
            page.reload()
            assert ready() == detail
            page.screenshot(path=out / "detail.png")
            page.click("#anatomy")
            assert ready() == after
        if page.locator("#before").is_visible():
            page.click("#before")
            before = ready()
            assert before != after
            page.click("#after")
            assert ready() == after
        page.click("#overview summary")
        assert page.locator("#map button").count() > 0
        page.screenshot(path=out / "map.png")
        if page.locator("#chart").is_visible():
            zone = page.locator("#chart option").last.get_attribute("value")
            metric = (
                "width"
                if page.locator('#overviewMetric option[value="width"]').count()
                and "rigid replay" in page.locator("#notes").inner_text()
                else "turn_deg"
            )
            page.locator("#overviewMetric").select_option(metric)
            page.locator(
                f'#map button[data-key="{sample}"][data-zone="{zone}"]'
            ).click()
            scrolled()
            assert page.locator("#chart").input_value() == zone
            assert len(page.locator("#metrics tr").all()) == 1
            page.reload()
            ready(1)
            assert page.locator("#chart").input_value() == zone
            assert page.locator("#metric").input_value() == metric
            if metric == "width":
                assert "paired" in page.locator("#metrics tr").first.inner_text()
            scrolled()
            page.screenshot(path=out / "focus.png")
            page.click("#native")
            assert page.locator("#visual").get_attribute("class") == "native"
            page.click("#width")
            page.locator("#chart").select_option("")
            page.locator("#metric").select_option("")
        else:
            page.click("#overview summary")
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
