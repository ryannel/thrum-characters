"""Exercise browser seeking on the paired local surface reports."""

import argparse
from urllib.parse import urlencode
from pathlib import Path
from playwright.sync_api import sync_playwright
from history import CACHE
from inspection.records import token


def check(label, study, port, region, metric):
    out = CACHE / token(label)
    out.mkdir(exist_ok=False)
    with sync_playwright() as pw:
        browser = (
            pw.chromium.launch(channel="chrome")
            if Path("/Applications/Google Chrome.app").exists()
            else pw.chromium.launch()
        )
        p = browser.new_page(viewport={"width": 1370, "height": 955})
        p.set_default_timeout(12000)
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        statuses = []
        p.on(
            "response",
            lambda r: statuses.append(r.status) if r.url.endswith(".mp4") else None,
        )
        p.goto(
            f"http://127.0.0.1:{port}/?"
            + urlencode(
                dict(
                    study=study,
                    case="bend/body",
                    region=region,
                    metric=metric,
                )
            )
        )
        b = p.locator(".locate")
        b.first.wait_for()
        assert b.count() == 1
        frame = int(b.first.inner_text().split()[1])
        b.click()

        def verify(f):
            p.wait_for_function(
                """f=>{const v=document.getElementById("film");return !v.seeking&&v.readyState>=2&&Math.floor(v.currentTime*24+.001)+1===f}""",
                arg=f,
            )
            assert int(p.locator("#scrub").input_value()) == f
            assert p.locator("#filmError").is_hidden()
            assert f"frame={f}" in p.url
            assert not errors, errors
            return p.locator("#film").get_attribute("src")

        after = verify(frame)
        p.locator("#visual").screenshot(path=out / "film.png")
        p.click("#backFrame")
        verify(frame - 1)
        p.click("#nextFrame")
        verify(frame)
        p.click("#before")
        assert verify(frame) != after
        p.reload()
        verify(frame)
        p.click("#after")
        assert verify(frame) == after
        p.click("#play")
        p.wait_for_function(
            'f=>Number(document.getElementById("scrub").value)>f', arg=frame
        )
        p.click("#play")
        p.locator("#scrub").fill("100")
        verify(100)
        p.set_viewport_size({"width": 390, "height": 844})
        assert p.evaluate("document.body.scrollWidth <= innerWidth+1")
        p.locator("#visual").screenshot(path=out / "film_mobile.png")
        p.click("#fine" if p.locator("#fine").is_visible() else "#watch")
        assert p.locator("#film").is_hidden()
        assert "frame=" not in p.url
        print(study, frame, len(statuses), statuses[-6:], flush=True)
        assert 206 in statuses
        browser.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--study", default="limb1")
    cli.add_argument("--port", default=5301, type=int)
    cli.add_argument("--region", default="right knee back")
    cli.add_argument("--metric", default="compressed")
    check(**vars(cli.parse_args()))
