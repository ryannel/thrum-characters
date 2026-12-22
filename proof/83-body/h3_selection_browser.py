"""Only visit the shared local viewer using the pinned front records."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

from h3_review_check import BASE,OUT,sync_playwright


def verify(browser):
    pin=json.loads(Path(__file__).with_name("front-selection.json").read_bytes())["review"]
    ctx=browser.new_context(viewport=dict(width=1380,height=945),
                            permissions=["clipboard-write","clipboard-read"])
    ctx.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())
    ctx.add_init_script("""Object.defineProperty(navigator, "clipboard",
        { value: {writeText: async t => {window.copied = t}, readText: async () => window.copied} })""")
    p=ctx.new_page()
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)

    def ready():
        try:
            p.locator("#desk[aria-busy=false],#error:visible").first.wait_for(timeout=30000)
        except Exception:
            print(p.url,errors,p.locator("body").inner_text()[:360],flush=True)
            raise
        if p.locator("#error").is_visible() or errors:
            raise ValueError([p.url,errors,p.locator("#error").inner_text()])

    def query():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    p.goto(BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["run"])
    ready()
    p.locator("#project").click()
    option=p.locator("#projects section",has_text="Orla · Front study")
    assert option.count()==1
    assert option.locator("a").all_text_contents()==["References","Sculpt","Compare"]
    compare=option.get_by_role("link",name="Compare")
    if pin["report"] not in compare.get_attribute("href"):
        study=json.loads(Path(__file__).with_name("feather-edges.json").read_bytes())
        has_edges=study["review"]["report"] in compare.get_attribute("href")
        if has_edges or study["parent"] in compare.get_attribute("href"):
            compare.click()
        else:
            # The front menu can point at a newer same-photo study. Its
            # navigation has a separate test. Replay the archived controls.
            menu=json.loads(Path(__file__).with_name("front-menu.json").read_bytes())
            assert any(json.loads(Path(__file__).with_name(r["file"]+".json").read_bytes())["report"]
                       in compare.get_attribute("href") for r in menu)
            p.goto(BASE+"sculpt/?walk="+study["review"]["report"]+"&run=confirm&before=1&versus=joint")
            has_edges=True
        p.wait_for_url("**/*versus=joint*")
        ready()
        assert p.locator("#film button").count()==6
        assert query()["run"]=="confirm"
        p.locator("#area").click()
        ready()
        assert "Why keep Supported turns?" in p.locator("#inspectBody h3").all_text_contents()
        if has_edges:
            p.locator(".coverCheck summary").click()
            assert "9.0° / 2.7°" in p.locator(".coverCheck").inner_text()
        for width in (320,390,1380):
            p.set_viewport_size(dict(width=width,height=945))
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
        if has_edges:
            for label in ("Left", "Right", "Waist", "Lower"):
                p.locator(".coverCheck").get_by_role("button", name=label+" ↗", exact=True).click()
                ready()
                state=query()
                assert state["region"]=="torso" and state["run"]=="confirm"
                assert all(k not in state for k in ("panel","before","versus","qa"))
                for k,v in study["edges"]["views"][label].items():
                    assert abs(float(state[k])-v)<.00001
                p.locator("#copy").click()
                p.wait_for_function("async () => await navigator.clipboard.readText() === location.href")
                p.reload()
                ready()
                assert query()==state
                p.locator("#area").click()
                ready()
            print("Edges", study["review"]["report"], flush=True)
        for label,method,zoom in [("forehead","locally","19"),("eyelid","joint","23")]:
            p.get_by_role("button",name="Compare "+label,exact=True).click()
            ready()
            state=query()
            assert state["run"]=="confirm" and state["before"]=="1"
            assert state["region"]=="head" and state["versus"]==method
            assert state["z"]==zoom and "qa" not in state and "panel" not in state
            p.locator("#copy").click()
            p.wait_for_function("async () => await navigator.clipboard.readText() === location.href")
            p.reload()
            ready()
            assert query()==state
            p.screenshot(path=OUT/("probe-"+label+".png"))
            print("Probe",p.url,flush=True)
            p.locator("#area").click()
            ready()
        # Older shared links must retain their own five choices and mark coordinates.
        p.goto(BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["run"]+"&before=1&versus=previous")
        ready()
    else:
        p.screenshot(path=OUT/"pick-front.png")
        compare.click()
        p.wait_for_url("**/*versus=previous*")
        ready()
    assert p.locator("#film button").count()==5
    p.locator("#area").click()
    p.get_by_role("button",name="Hand on left",exact=True).click()
    ready()
    assert query()["region"].startswith("hand")
    assert "Hand on left" in p.locator("#inspectBody h3").all_text_contents()[-1]
    p.locator("#drawerCopy").click()
    url=p.evaluate("navigator.clipboard.readText()")
    assert query()["panel"]=="quality" and "qa" in query() and p.url==url
    p.reload()
    ready()
    assert "Hand on left" in p.locator("#inspectBody h3").all_text_contents()[-1]
    for width in (320,390,1380):
        p.set_viewport_size(dict(width=width,height=850))
        p.locator("#inspectBody table").last.scroll_into_view_if_needed()
        assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
        if width==320:
            p.screenshot(path=OUT/"pick-narrow.png")
    p.locator("#inspectBody table").last.get_by_role("button",name="Face + hands").click()
    ready()
    assert query()["run"]=="three" and query()["mode"]=="normal" and query()["before"]=="1"
    assert "panel" not in query()
    p.reload()
    ready()
    p.locator("#area").click()
    p.get_by_role("button",name="Compare the two crops").click()
    ready()
    assert query()["against"]=="tile" and query()["sensor"]=="wide"
    p.reload()
    ready()
    assert not errors,errors
    print("Verified",url)
    ctx.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--browser",required=True)
    with sync_playwright() as runner:
        browser=runner.chromium.launch(executable_path=cli.parse_args().browser,headless=True)
        try:
            verify(browser)
        finally:
            browser.close()
