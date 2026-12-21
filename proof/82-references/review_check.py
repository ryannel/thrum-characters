"""Exercise the shared viewer on saved studies, including failure and fresh-session paths."""

import argparse
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from playwright.sync_api import sync_playwright
import json

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / ".cache/references82"
URL = "http://127.0.0.1:5204/"
LEGACY = "references/?a=6969c7fce4cd24e276e5e2405c04bab44aad013d6a964a08fac477496c82579c&b=91d39fdd98f2017fb81b5aaaf65d14c54784057f077fbef80d7da503ae430436&person=orla&region=Torso&study=cut&areas=1"


def openings(visit, names, controls):
    """Compare browser scanlines with an independent integer pixel-centre test."""
    data = json.loads(Path(__file__).with_name("openings.json").read_text())

    def counts(page, label, view, a, b):
        scores = page.locator(".openingScore").evaluate_all(
            "els=>els.map(e=>JSON.parse(e.dataset.score))"
        )
        expected = [data[label][view][key] for key in (a, b)]
        assert scores == expected, (label, view, scores, expected)

    keys = list(names)
    if controls:
        keys += ["zoneplane", "recutplane", "contourplane"]
    for label in keys:
        key = data[label]["key"]
        person = label if label in names else "orla"
        query = f"references/?person={person}&a={key}&b={key}&l=eight&r=eight"
        page = visit(query + "&region=Neckline&opening=v&drop=26&dropB=31", 390)
        counts(page, label, "Front", "v26", "v31")
        page.locator("#outlines button", has_text="Hip sides").click()
        page.locator("#dropB").press("End")
        counts(page, label, "Front", "hip44", "hip49")
        page.locator(".view").first.select_option("Rear")
        page.wait_for_function("new URLSearchParams(location.search).get('u')==='Rear'")
        counts(page, label, "Rear", "hip44", "hip49")
        pinned = page.url[len(URL) :]
        page.close()
        page = visit(pinned)
        counts(page, label, "Rear", "hip44", "hip49")
        page.close()
    print(6 * len(keys), "projected opening counts matched", flush=True)


def check(browser, names, full=False, approved_only=False):
    errors = []

    def visit(path, w=1360, ready=True):
        page = browser.new_page(
            viewport=dict(width=w, height=900), device_scale_factor=1
        )

        def local(route):
            if route.request.url.startswith(URL):
                route.continue_()
            else:
                errors.append("Remote " + route.request.url)
                route.abort()

        page.route("**/*", local)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL + path)
        if ready:
            page.wait_for_selector("body[data-ready=true], #error:not([hidden])")
            assert not page.locator("#error").is_visible(), page.locator(
                "#error"
            ).inner_text()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), path
        else:
            page.wait_for_selector("#error:not([hidden])")
        return page

    with (STORE / "review/catalog.json").open() as f:
        index = json.load(f)
    if approved_only:
        page = visit(
            "references/?set=" + index[names[0]]["contour"]["review"] + "&tab=transfer"
        )
    else:
        page = visit(LEGACY)
        assert "32.2%" in page.locator(".windows").first.inner_text()
        assert "83.7%" in page.locator(".windows").last.inner_text()
    page.locator("#pixels").click()
    assert "1.00×" in page.locator(".readout").first.inner_text()
    page.locator("#mark").click()
    page.locator("canvas").first.click(position={"x": 130, "y": 150})
    page.locator("#note").fill("Fractional zoom & skin?")
    page.locator("#cause").fill("Test a colour edge")
    page.locator("#report").evaluate("el=>el.open=false")
    page.locator("#copy").click()
    page.wait_for_function("document.getElementById('copy').textContent!=='Copy link'")
    current = page.url
    query = parse_qs(urlsplit(current).query)
    assert query["on"] == ["a"] and query["mx"] and query["my"]
    page.close()
    page = visit(current[len(URL) :])
    assert page.locator("#note").input_value() == "Fractional zoom & skin?"
    assert page.locator("#cause").input_value() == "Test a colour edge"
    assert page.locator("figure i").first.is_visible()
    assert page.url == current
    page.locator(".view").first.select_option("Rear")
    page.wait_for_function("new URLSearchParams(location.search).get('u')==='Rear'")
    assert page.locator(".view").last.input_value() == "Rear"
    assert not page.locator("#annotation").is_visible()
    page.close()
    missing = visit("references/?set=" + "0" * 64, ready=False)
    assert "Missing" in missing.locator("#error").inner_text()
    missing.close()
    if any(v.get("contour", {}).get("review") for v in index.values()):
        page = visit("references/?batch=current&tab=slopes")
        n = sum(bool(v.get("contour", {}).get("review")) for v in index.values())
        assert page.locator("#gallery canvas").count() == n
        assert page.locator("#numbers tbody tr").count() == n
        pinned = page.url[len(URL) :]
        assert "current" not in pinned
        page.close()
        page = visit(pinned, 390)
        assert page.locator("#gallery canvas").count() == n
        href = page.locator("#gallery a").first.get_attribute("href")
        page.close()
        page = visit("references/" + href)
        assert page.locator(".view").first.input_value() == "Front"
        assert page.locator(".channel").last.input_value() in ["normal", "canonical"]
        page.close()
    if full and not approved_only and "cut-hip" in index.get("orla", {}):
        edits = json.loads(Path(__file__).with_name("cuts.json").read_text())["edits"]
        page = visit("references/?study=hiparea&opening=hip&drop=44", 390)
        scores = page.locator(".openingScore").evaluate_all(
            "els=>els.map(e=>JSON.parse(e.dataset.score))"
        )
        expected = [
            edits[k]["openings"]["edit"]["Rear"]["hip44"] for k in ("inlay", "hip")
        ]
        assert scores == expected, (scores, expected)
        page.close()
    if full and not approved_only and "mannequin" in index.get("orla", {}):
        page = visit("references/?study=shell", 390)
        page.get_by_text("Hip 1∶1", exact=True).click()
        page.wait_for_url("**/*study=dots*")
        page.wait_for_selector("body[data-ready=true]")
        assert page.locator(".view").last.input_value() == "L 45"
        assert "1.00×" in page.locator(".readout").last.inner_text()
        page.close()
    both = ("sanaa", "lev")
    if full and all(index.get(n, {}).get("colour-tolerance") for n in both):
        for tab, study in (("surface", "selected"), ("shift", "tolerance")):
            page = visit("references/?batch=first&tab=" + tab, 390)
            assert page.locator("#mapKey").is_visible()
            pinned = page.url[len(URL) :]
            stamps = parse_qs(urlsplit(pinned).query)["maps"][0].split(".")
            assert len(stamps) == 2
            text = page.locator("#numbers").inner_text()
            page.close()
            page = visit(pinned)
            assert page.locator("#numbers").inner_text() == text
            page.locator("#gallery a").last.click()
            page.wait_for_url("**/*study=" + study + "*")
            page.wait_for_selector("body[data-ready=true]")
            assert page.url.count(stamps[1]) == 2
            page.close()
            page = visit(pinned.replace(stamps[0], stamps[1]), ready=False)
            assert "Wrong observation" in page.locator("#error").inner_text()
            page.close()
    if full and all(index.get(n, {}).get("contour", {}).get("review") for n in both):
        first = json.loads(Path(__file__).with_name("first.json").read_text())[
            "subjects"
        ]
        page = visit("references/?batch=first&tab=leftface", 390)
        assert "before visual review" in page.locator("#totals").inner_text()
        links = page.locator("#gallery a").evaluate_all("els=>els.map(el=>el.href)")
        assert len(links) == 2
        page.close()
        for name, link in zip(both, links, strict=True):
            page = visit(link[len(URL) :])
            assert first[name]["set"] in page.url
            assert page.locator(".view").last.input_value() == "L 45"
            page.locator("#set button", has_text="Review decision").click()
            page.wait_for_selector("body[data-ready=true]")
            assert index[name]["contour"]["review"] in page.url
            assert first[name]["report"] in page.locator("#stamp").get_attribute("href")
            page.locator("#set button", has_text="First attempt").click()
            page.wait_for_selector("body[data-ready=true]")
            assert first[name]["set"] in page.url
            assert page.locator(".view").first.input_value() == "L 45"
            page.close()
    if "survey-recut" in index.get("orla", {}) and "survey-contour" in index["orla"]:
        page = visit("references/?study=cutsurface", 390)
        assert page.locator("#legend").is_visible()
        assert page.locator("#survey tbody tr").count() == 18
        trace = page.locator(
            "#examples a", has_text="V colour mask · Neckline"
        ).get_attribute("href")
        page.close()
        page = visit("references/" + trace)
        assert page.locator(".view").first.input_value() == "Front"
        assert page.locator(".view").last.input_value() == "L 45"
        assert page.locator("figure i").first.is_visible()
        assert page.locator("#note").input_value().startswith("Candidate colour")
        assert page.locator(".readout").first.inner_text().find("1.00×") >= 0
        page.close()
    if full and all(
        index.get(n, {}).get("contour", {}).get("review")
        for n in ("orla", "arun", "mara", "ivar", "ren")
    ):
        page = visit("references/?batch=development&guide=1", 390)
        assert page.locator("#guide").evaluate("el=>el.open")
        assert page.locator("#findings > :visible").count() == 4
        page.locator("#chapters button[data-chapter=clothing]").click()
        assert "chapter=clothing" in page.url
        assert page.locator("#findings > :visible").count() >= 5
        page.reload()
        page.wait_for_selector("body[data-ready=true]")
        assert page.locator("#chapters [aria-pressed=true]").inner_text() == "Clothing"
        page.locator("#chapters button[data-chapter=all]").click()
        assert page.locator("#findings > :visible").count() >= 25
        chapter_links = page.locator("#findings a").evaluate_all(
            "els=>els.map(el=>el.href)"
        )
        assert len(chapter_links) >= 9
        page.close()
        for href in chapter_links:
            assert href.startswith(URL)
            if href.startswith(URL + "references/"):
                page = visit(href[len(URL) :])
                page.close()
    if full and all("survey-approved" in index[name] for name in names):
        openings(
            visit, names, not approved_only and "survey-recut" in index.get("orla", {})
        )
    if full and all("survey-approved" in index.get(k, {}) for k in ("orla", "sanaa")):
        page = visit(
            "references/?study=selected&l=eight&r=eight&region=Neckline&opening=v&drop=26&dropB=31"
        )
        page.locator("#mark").click()
        page.locator("canvas").first.click(position={"x": 256, "y": 194})
        page.locator("#note").fill("Orla only")
        page.locator("#people button", has_text="Sanaa").click()
        page.wait_for_url("**/*person=sanaa*")
        page.wait_for_selector("body[data-ready=true]")
        assert "Orla" not in page.url and "mx=" not in page.url
        assert page.locator("#dropB").input_value() == "31"
        assert page.locator("#drop").input_value() == "26"
        assert [x.input_value() for x in page.locator(".channel").all()] == [
            "eight"
        ] * 2
        assert index["sanaa"]["survey-approved"]["key"] in page.url
        page.close()
    for name in names:
        pointer = index[name]["contour"]["review"]
        expected = json.loads((STORE / "review" / (pointer + ".json")).read_text())
        page = visit("references/?set=" + pointer + "&tab=transfer&evidence=1")
        assert "eligible colours" in page.locator(".readout").last.inner_text()
        assert page.locator("#report").evaluate("el=>el.open")
        assert page.locator("#directions tbody tr").count() == 8
        assert page.locator("#evidence tbody tr").count() == 5
        assert ("Approved" in page.locator("#verdict").inner_text()) == bool(
            expected["review"]
        )
        links = page.locator("#links a").evaluate_all("els=>els.map(el=>el.href)")
        assert len(links) == 4
        page.locator("#tabs button", has_text="Part maps").click()
        page.wait_for_function(
            "document.body?.dataset.ready==='true' && new URLSearchParams(location.search).get('tab')==='part'"
        )
        assert page.locator(".channel").first.input_value() == "depth"
        assert page.locator(".view").first.input_value() == "Palm"
        page.close()
        if "confidence-body" in index[name]:
            page = visit("references/?study=headtrust&person=" + name, 390)
            assert page.locator("#support").is_visible()
            assert "retained" in page.locator(".readout").last.inner_text()
            page.close()
        if "projection" in index[name]:
            page = visit("references/?study=offset&person=" + name)
            assert "below head" in page.locator(".readout").first.inner_text()
            page.close()
        if "turn-contour-sample" in index[name]:
            page = visit("references/?study=contourmatch&person=" + name)
            assert "7 characters" in page.locator("#bandscore").inner_text()
            assert "reflected" in page.locator(".readout").last.inner_text()
            other = page.locator("#origin").get_attribute("href")
            page.locator("#mark").click()
            page.locator("canvas").last.click(position={"x": 298, "y": 192})
            query = parse_qs(urlsplit(page.url).query)
            assert query["on"] == ["b"]
            original = page.url[len(URL) :]
            dot = page.locator("figure i").last
            assert dot.is_visible()
            box = dot.bounding_box()
            page.close()
            page = visit(original)
            assert page.locator("figure i").last.bounding_box() == box
            page.close()
            page = visit("references/" + other, 390)
            assert "Control only" in page.locator("#topic").inner_text()
            assert (
                page.locator("article strong").last.inner_text()
                != "B · " + name.title()
            )
            page.close()
        if "mask-edges" in index[name]:
            page = visit("references/?study=edges&person=" + name, 390)
            assert page.locator("#bend").is_visible()
            trace = page.locator(
                "#edgeNumbers a", has_text="Rear · Waistband"
            ).get_attribute("href")
            page.close()
            page = visit("references/" + trace)
            assert "11 columns" in page.locator("#note").input_value()
            assert page.locator(".view").last.input_value() == "Rear"
            assert page.locator("figure i").first.is_visible()
            page.locator(".channel").last.select_option("depth")
            page.wait_for_selector("#bend", state="hidden")
            assert page.locator("figure i").first.is_visible()
            page.close()
        if "body-warp" in index[name]:
            page = visit("references/?study=bodyskin&person=" + name, 390)
            assert "RGB gap" in page.locator("#bandscore").inner_text()
            origin = page.locator("#origin").get_attribute("href")
            page.locator("#tabs button", has_text="Reduction control").click()
            page.wait_for_selector("body[data-ready=true]")
            assert "half size" in page.locator("#bandscore").inner_text()
            assert page.locator("#origin").is_hidden()
            page.close()
            page = visit("references/" + origin)
            assert "reprojected" in page.locator("#note").input_value()
            assert page.locator("figure i").first.is_visible()
            page.close()
        if "survey-approved" in index[name]:
            page = visit("references/?study=selected&person=" + name, 390)
            assert page.locator("#survey tbody tr").count() == 9
            expected_maps = page.locator("#cards canvas").evaluate_all(
                "els=>els.map(c=>c.toDataURL())"
            )
            page.close()
        if "colour-subsets" in index[name]:
            page = visit(
                "references/?study=angles&person=" + name + "&chooseA=85&chooseB=255",
                390,
            )
            assert page.locator("#angleNumbers tbody tr").count() == 6
            assert len(expected_maps) == 2 and expected_maps[0] != expected_maps[1]
            assert (
                page.locator("#cards canvas").evaluate_all(
                    "els=>els.map(c=>c.toDataURL())"
                )
                == expected_maps
            ), "Interactive four- and eight-camera maps differ from published images"
            page.locator(".sources").first.locator("button", has_text="L 45").click()
            page.locator(".preset").last.locator("button", has_text="None").click()
            assert "0.0% eligible" in page.locator(".readout").last.inner_text()
            page.locator(".view").first.select_option("Rear")
            page.wait_for_function(
                "new URLSearchParams(location.search).get('u')==='Rear'"
            )
            query = parse_qs(urlsplit(page.url).query)
            assert query["chooseA"] == ["87"] and query["chooseB"] == ["0"]
            original = page.url[len(URL) :]
            table = page.locator("#angleNumbers").inner_text()
            page.close()
        if "colour-tolerance" in index[name]:
            page = visit("references/?study=tolerance&person=" + name, 390)
            assert page.locator("#angleNumbers tbody tr").count() == 6
            assert (
                page.locator("#cards canvas").first.evaluate("c=>c.toDataURL()")
                == expected_maps[1]
            )
            page.locator(".channel").last.select_option("two")
            page.wait_for_function(
                "new URLSearchParams(location.search).get('r')==='two'"
            )
            assert "native px" in page.locator(".readout").last.inner_text()
            page.close()
        if "colour-subsets" in index[name]:
            page = visit(original)
            assert page.locator("#angleNumbers").inner_text() == table
            assert (
                page.locator(".sources").first.locator("[aria-pressed=true]").count()
                == 5
            )
            assert (
                page.locator(".sources").last.locator("[aria-pressed=true]").count()
                == 0
            )
            page.close()
        if "skin-turned" in index[name]:
            page = visit("references/?study=cheekturn&person=" + name)
            old = page.locator("#origin").get_attribute("href")
            page.locator("#mark").click()
            page.locator("canvas").first.click(position={"x": 249, "y": 149})
            link = page.locator("#origin").get_attribute("href")
            assert old != link
            page.close()
            page = visit("references/" + link)
            assert "cheek correspondence" in page.locator("#note").input_value()
            assert page.locator("figure i").first.is_visible()
            assert "1.00×" in page.locator(".readout").last.inner_text()
            page.close()
        for w in [390, 768, 1280] if full else [390]:
            mobile = visit("references/?set=" + pointer, w)
            mobile.screenshot(path=STORE / f"review-{name}-{w}.png", full_page=True)
            mobile.close()
        if full:
            for i, link in enumerate(links):
                assert link.startswith(URL + "sculpt/?")
                p = browser.new_page(viewport=dict(width=1290, height=880))
                p.route(
                    "**/*",
                    lambda route: (
                        route.continue_()
                        if route.request.url.startswith(URL)
                        else route.abort()
                    ),
                )
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.goto(link)
                p.wait_for_load_state("networkidle")
                assert p.locator("main").is_visible(), p.locator("body").inner_text()[
                    :250
                ]
                assert (
                    parse_qs(urlsplit(p.url).query)["a"]
                    == parse_qs(urlsplit(link).query)["a"]
                )
                if i < 2:
                    p.screenshot(path=STORE / f"rough-{name}-{i}.png", full_page=True)
                p.close()
        print(name, pointer, "restored", flush=True)
    assert not errors, errors


def linked_pages(browser):
    """Open the local references and rough comparisons in the Phase 2 documents."""
    folder = Path(__file__).parent
    phase = (
        (ROOT / "docs/roadmap.md")
        .read_text()
        .split("## Phase 2.")[1]
        .split("## Phase 3.")[0]
    )
    pages = [phase] + [
        (folder / name).read_text() for name in ("README.md", "HANDOFF.md", "freeze.md")
    ]
    urls = sorted(
        set(
            re.findall(
                re.escape(URL) + r"(?:references|sculpt)/[^\s)]*", "\n".join(pages)
            )
        )
    )
    errors = []
    loaded = []
    for link in urls:
        page = browser.new_page(viewport=dict(width=1380, height=935))
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(URL)
                else route.abort()
            ),
        )
        page.on("pageerror", lambda e: errors.append((link, str(e))))
        page.on(
            "response",
            lambda response: (
                errors.append((link, response.status, response.url))
                if response.status >= 400
                else None
            ),
        )
        try:
            page.goto(link)
            if "/references/" in link:
                page.wait_for_selector(
                    "body[data-ready=true], #error:not([hidden])", timeout=9000
                )
                if page.locator("#error").is_visible():
                    raise ValueError(page.locator("#error").inner_text())
                if not page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                ):
                    raise ValueError("Overflow")
            else:
                page.wait_for_load_state("networkidle", timeout=12000)
                if not page.locator("main").is_visible():
                    raise ValueError(page.locator("body").inner_text()[:250])
            before = parse_qs(urlsplit(link).query)
            after = parse_qs(urlsplit(page.url).query)
            for k in (
                "set",
                "a",
                "b",
                "study",
                "chooseA",
                "chooseB",
                "opening",
                "drop",
                "dropB",
                "mx",
                "my",
                "tab",
            ):
                if k in before and before[k] != after.get(k):
                    raise ValueError(f"{k} changed to {after.get(k)}")
            loaded.append(dict(request=link, opened=page.url))
        except Exception as exc:
            errors.append((link, str(exc)))
        finally:
            page.close()
    (STORE / "links.json").write_text(
        json.dumps(dict(opened=loaded, errors=errors), indent=2)
    )
    print(len(loaded), "of", len(urls), "links restored", flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="*")
    cli.add_argument("--full", action="store_true")
    cli.add_argument(
        "--approved-only",
        action="store_true",
        help="Require only the seven selected sets",
    )
    cli.add_argument("--port", type=int, default=5204)
    cli.add_argument("--links", action="store_true")
    cli.add_argument("--chrome")
    args = cli.parse_args()
    URL = f"http://127.0.0.1:{args.port}/"
    if args.links and (args.port != 5204 or args.approved_only):
        cli.error("--links needs the complete archive at the published address")
    if not args.names and not args.links:
        cli.error("Supply names or --links")
    with sync_playwright() as pw:
        exe = args.chrome
        if not exe and not Path(pw.chromium.executable_path).exists():
            candidates = sorted(
                (Path.home() / "Library/Caches/ms-playwright").glob(
                    "chromium_headless_shell-*/*/chrome-headless-shell"
                )
            )
            if candidates:
                exe = str(candidates[-1])
        browser = pw.chromium.launch(
            executable_path=exe, args=["--enable-unsafe-swiftshader"]
        )
        if args.names:
            check(browser, args.names, args.full, args.approved_only)
        if args.links:
            linked_pages(browser)
        browser.close()
