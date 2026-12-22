"""Fresh-browser checks on the shared server, restricted to loopback."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:5204/"


def inspect(browser, output, rows, guide=False):
    errors = []

    def open_page(url):
        page = browser.new_page(viewport=dict(width=1380, height=935))
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(BASE)
                else route.abort()
            ),
        )
        page.goto(url)
        page.wait_for_selector("main:not([hidden]), #error:not([hidden])")
        page.wait_for_load_state("networkidle")
        return page

    def load(url):
        page = open_page(url)
        assert not page.locator("#error").is_visible(), page.locator(
            "#error"
        ).inner_text()
        assert page.locator("#angles img").evaluate_all(
            "(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth)"
        )
        assert page.locator("#image").evaluate("(i)=>i.complete&&i.naturalWidth")
        args = parse_qs(urlsplit(url).query)
        for k in ("a", "b"):
            assert page.locator("#" + k).input_value() == args[k][0]
        assert page.locator("#angles button[aria-pressed=true]").count() == 1
        assert (
            page.locator("#angles button")
            .nth(int(args.get("v", ["0"])[0]))
            .get_attribute("aria-pressed")
            == "true"
        )
        assert (
            page.locator("body").get_attribute("data-mode")
            == args.get("mode", ["clay"])[0]
        )
        assert (
            page.locator("#source").input_value() == args.get("source", ["source"])[0]
        )
        if args.get("mode") == ["errors"]:
            page.wait_for_function(
                "()=>document.querySelectorAll('canvas.difference[data-ready]').length===2"
            )
            assert page.locator("canvas.difference[data-ready]:visible").count() == 2
        return page

    def snap(page, name):
        page.wait_for_load_state("networkidle")
        data = page.screenshot(path=output / (name + ".png"), full_page=True)
        return sha256(data).hexdigest()

    def close(page):
        page.context.close()

    report = {}
    if guide:
        page = open_page(BASE + "sculpt/?guide=1")
        page.wait_for_selector("#guide[open] #cases a")
        assert parse_qs(urlsplit(page.url).query)["guide"] == ["1"]
        refs = page.locator("#cases a").evaluate_all(
            "(links)=>links.map(a=>a.search.slice(1))"
        )
        assert len(refs) == 10
        assert page.locator("#cases img").evaluate_all(
            "(images)=>images.every(i=>i.complete&&i.naturalWidth)"
        )
        report["guide"] = dict(url=page.url, sha256=snap(page, "guide"))
        page.get_by_role("button", name="Close findings").click()
        page.wait_for_function("()=>!new URLSearchParams(location.search).has('guide')")
        close(page)
        for i, href in enumerate(refs):
            rows[f"finding-{i}"] = href
    for label, record in rows.items():
        url = BASE + "sculpt/?" + record
        page = load(url)
        report[label] = dict(url=page.url, sha256=snap(page, label))
        close(page)
    first = next(iter(rows.values()))
    page = load(BASE + "sculpt/?" + first)
    page.locator("#angles button").nth(1).click()
    page.locator("#light").press("ArrowRight")
    page.get_by_role("button", name="Normals", exact=True).click()
    page.locator("#source").select_option("depth")
    canvas = page.locator("figure").last
    # A perfectly centred wheel gesture leaves both pan values at zero.
    # Move off the axes so the link must round-trip nonzero x and y.
    canvas.hover(position={"x": 99, "y": 165})
    page.mouse.wheel(0, -195)
    page.wait_for_function("()=>new URLSearchParams(location.search).has('z')")
    rect = canvas.bounding_box()
    page.mouse.down()
    page.mouse.move(rect["x"] + 120, rect["y"] + 168, steps=4)
    page.mouse.up()
    page.locator("#mark").click()
    canvas.click(position={"x": 120, "y": 195})
    page.locator("#note").fill("Revisit this point & adjacent outline")
    page.locator("#cause").fill("Possible occlusion?")
    page.locator("#cause").blur()
    url = page.url
    params = parse_qs(urlsplit(url).query)
    for k in [
        "a",
        "b",
        "z",
        "x",
        "y",
        "source",
        "mode",
        "v",
        "yaw",
        "pitch",
        "mx",
        "my",
        "light",
        "note",
        "cause",
    ]:
        assert k in params, k
    visible = page.locator("figure i").evaluate_all(
        "(els)=>els.map(e=>[e.style.left,e.style.top])"
    )
    close(page)
    page = load(url)
    assert page.locator("figure i:visible").count() == 3
    assert (
        page.locator("figure i").evaluate_all(
            "(els)=>els.map(e=>[e.style.left,e.style.top])"
        )
        == visible
    )
    assert page.locator("#note").input_value() == params["note"][0]
    assert page.locator("#cause").input_value() == params["cause"][0]
    assert page.url == url
    report["restore"] = dict(url=url, sha256=snap(page, "mark"))
    close(page)
    assert not errors, errors
    page = open_page(url.replace(params["a"][0], "0" * 64))
    assert (
        page.locator("main").is_hidden()
        and "Missing requested build" in page.locator("#error").inner_text()
    )
    close(page)
    report["missing"] = "refused"
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser", type=Path)
    cli.add_argument(
        "--out", type=Path, default=HERE.parents[1] / ".cache/sculpt81/browser"
    )
    cli.add_argument("--public", action="store_true")
    cli.add_argument(
        "--links", action="store_true", help="Also open the pinned local study links"
    )
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    links = {}

    def pair(name, data, left, right, v):
        links[name] = f"a={data[left]}&b={data[right]}&v={v}"

    if args.public:
        run = json.loads((args.out.parent / "reel.jsonl").read_text())
        pair("control", run["builds"], "depth", "both", 10)
        pair("bore", run["builds"], "both", "open", 11)
        links["bore"] += "&mode=errors&source=mask&z=2"
    else:
        for run in json.loads((HERE / "initial.json").read_text())["first"]:
            pair("old-" + run["subject"], run["builds"], "strict", "fit", 0)
        for subject, data in json.loads((HERE / "trials.json").read_text()).items():
            ids = {k: v["key"] for k, v in data["stages"].items()}
            right = "planes" if subject == "gatehouse" else "guided"
            for v in range(10):
                pair(subject + str(v), ids, "fit", right, v)
        for subject, data in json.loads((HERE / "withheld.json").read_text()).items():
            ids = {k: v["key"] for k, v in data["stages"].items()}
            pair(subject + "-withheld", ids, "strict", "both", 8)
        pair(
            "design",
            json.loads((HERE / "design.json").read_text())["builds"],
            "fit",
            "guided",
            0,
        )
    if args.links:
        for source in [
            HERE / "README.md",
            HERE / "control.md",
            HERE / "HANDOFF.md",
            HERE.parents[1] / "docs/roadmap.md",
        ]:
            for link in re.findall(
                re.escape(BASE + "sculpt/?") + r"([^)\s]+)", source.read_text()
            ):
                if link not in links.values() and "a=" in link and "b=" in link:
                    links["link-" + str(len(links))] = link
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.browser, args=["--enable-unsafe-swiftshader"]
        )
        result = inspect(browser, args.out, links, args.links)
        browser.close()
        print(json.dumps(result, indent=2))
