"""Reopen the private 8K sheet links in the shared loopback viewer."""
import argparse
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from h3_nano_pair_maps import REVIEW, links
from h3_review_check import BASE, OUT, sync_playwright


def verify(browser):
    OUT.mkdir(exist_ok=True, parents=True)
    for label, url in links(REVIEW, 4672/5632).items():
        expected = parse_qs(urlsplit(url).query)
        p = browser.new_page(viewport=dict(width=1380, height=945))
        p.route("**/*", lambda r: r.continue_() if r.request.url.startswith(BASE) else r.abort())
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        p.goto(url, wait_until="networkidle")
        p.locator("body[data-ready=true], #error:visible").first.wait_for(timeout=15000)
        if label == "cover":
            p.reload(wait_until="networkidle")
            if p.locator("#note").input_value() != expected["note"][0]:
                raise ValueError("Lost cover mark on reload")
        if p.locator("#error").is_visible() or errors:
            raise ValueError([label, errors, p.locator("#error").inner_text()])
        for i, key in enumerate("lr"):
            field = expected[key][0]
            if (p.locator(".pick").nth(i).input_value() != REVIEW
                    or p.locator(".channel").nth(i).input_value() != field):
                raise ValueError("Changed review or panel")
            if field != "colour" and label != "sheet":
                if "4672 × 7008 px · 1.00×" not in p.locator(".readout").nth(i).inner_text():
                    raise ValueError("Panel is no longer at native scale")
        p.screenshot(path=OUT / ("nano-pair-" + label + ".png"))
        print(label, p.url, flush=True)
        p.context.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser")
    exe = cli.parse_args().browser
    with sync_playwright() as pw:
        if not exe and not Path(pw.chromium.executable_path).exists():
            matches = sorted((Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"))
            exe = str(matches[-1]) if matches else None
        engine = pw.chromium.launch(executable_path=exe)
        verify(engine)
        engine.close()
