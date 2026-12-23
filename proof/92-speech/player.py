"""Exercise sound, scrubbing, and clip changes using the actual review controls."""

from pathlib import Path
from playwright.sync_api import sync_playwright
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("people", nargs="+")
parser.add_argument("--asset", default="speech")
parser.add_argument("--gpu", action="store_true")
parser.add_argument("--port", type=int, default=5292)
args = parser.parse_args()

with sync_playwright() as pw:
    versions = sorted(
        (Path.home() / "Library/Caches/ms-playwright").glob(
            "chromium_headless_shell-*/*/chrome-headless-shell"
        )
    )
    with pw.chromium.launch(
        executable_path=str(versions[-1]) if versions else None,
        args=[
            "--enable-gpu" if args.gpu else "--enable-unsafe-swiftshader",
            "--mute-audio",
        ],
    ) as browser:
        for name in args.people:
            p = browser.new_page(viewport=dict(width=1170, height=755))
            errors = []
            p.on("pageerror", lambda exc: errors.append(str(exc)))
            p.add_init_script(
                "window.Audio=class extends Audio{constructor(){super();window.testVoice=this}}"
            )
            p.goto(
                f"http://127.0.0.1:{args.port}/?asset={args.asset}&room&person=" + name
            )
            p.wait_for_function("!!window.frame", timeout=90000)
            if p.locator("#hair").count():
                p.locator("#hair").uncheck()
                p.locator("#hair").check()
                for value in ["-1", "1", "0"]:
                    p.locator("#wind").fill(value)
                    assert p.locator("#wind").input_value() == value
            p.locator("#audio").click()
            p.wait_for_function("!testVoice.paused && testVoice.currentTime>.2")
            for k in ("Approach", "Reply", "Pickup"):
                if not p.locator(f'#clip option[value="{k}"]').count():
                    continue
                p.locator("#clip").select_option(k)
                p.wait_for_function(
                    '(k)=>testVoice.src.endsWith(k+".wav") && !testVoice.paused && testVoice.duration===7',
                    arg=k,
                )
                p.locator("#play").click()
                p.locator("#time").fill("4.713")
                assert p.evaluate("testVoice.paused")
                p.locator("#play").click()
                p.wait_for_function(
                    "!testVoice.paused && testVoice.currentTime>=4.7 && testVoice.currentTime<5.8"
                )
            p.locator("#clip").select_option("ReachControl")
            assert (
                p.evaluate("testVoice.paused") and not p.locator("#audio").is_visible()
            )
            if errors:
                raise ValueError(errors)
            p.close()
            print(name, "sound and dialogue switching passed", flush=True)
