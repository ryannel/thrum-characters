"""Replay a point through the two exported surfaces, reserved ranges and original inputs."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

from h3_review_check import BASE,OUT,sync_playwright


def verify(browser):
    context=browser.new_context(viewport=dict(width=1150,height=830))
    context.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())
    context.add_init_script("""Object.defineProperty(navigator,'clipboard',
        {value:{writeText:async t=>{window.copied=t}}})""")
    p=context.new_page()
    p.set_default_timeout(12000)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
    root=Path(__file__).parent
    pin=json.loads((root/"joint-study.json").read_bytes())
    address=BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["choice"]+"&step=1"
    OUT.mkdir(exist_ok=True,parents=True)

    def state():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    def ready():
        p.locator("#desk[aria-busy=false],#error:visible").first.wait_for(timeout=45000)
        if p.locator("#error").is_visible() or errors:
            raise ValueError([p.url,errors,p.locator("#error").inner_text()])
        p.wait_for_function("() => !document.querySelector('#imageInfo').textContent.includes('Loading')")
        assert p.locator("#desk.cleanFront").count()==1
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),p.url

    def go(selector):
        p.locator(selector).click()
        ready()

    def copy():
        original=state()
        p.locator("#drawerCopy" if p.locator("#drawerCopy").is_visible() else "#copy").click()
        p.wait_for_function("window.copied===location.href")
        p.reload()
        ready()
        assert state()==original,(state(),original)

    def watch(x,y,source="normal"):
        u,v=(x+.5)/5632,(y+.5)/8448
        target=f"&region=head&mx={u}&my={v}&z=15&x={u-.5}&y={v-.5}&panel=details&feed=body"
        p.goto(address+target+"&source="+source+"&split=44")
        ready()
        assert state()["run"]=="joint"
        p.get_by_text("Change from prior fit",exact=True).wait_for()
        return p.locator("#inspectBody").inner_text()

    panel=p.locator("#inspectBody")
    try:
        for x,y,kind,delta,grid,status in [
                (2941,881,"normal","0.000 mm","712, 213","Fixed"),
                (2790,615,"depth","-0.298 mm","675, 149","Adjustable")]:
            reading=watch(x,y,kind)
            assert all(t in reading for t in (delta,grid,status)),reading
            copy()
            p.get_by_text("Change from prior fit",exact=True).wait_for()
            assert delta in panel.inner_text() and state()["split"]=="44"
            assert state()["source"]==kind
        print("Reopened a fixed lid and a moving forehead on the original and selected inputs",flush=True)
        go('#inspectTabs button[data-panel="quality"]')
        assert "Front remains open" in panel.inner_text()
        assert "415,749" in panel.inner_text() and "211,111" in panel.inner_text()
        summary=panel.locator("summary",has_text="Which regions")
        summary.click()
        cells=summary.locator("..").inner_text()
        for delta in ("+1,639","+1,170","-120","-70","-698"):
            assert delta in cells,cells
        for width in (320,390,1150):
            p.set_viewport_size(dict(width=width,height=830))
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
        p.mouse.move(1,1)
        summary.scroll_into_view_if_needed()
        p.screenshot(path=OUT/"joint-reserve.png")
        print("Verified saved exclusions, both gains and three regressions",flush=True)
        go('button:text-is("Compare with Shared edges")')
        assert state()["versus"]=="hinges" and state()["before"]=="1"
        assert state()["run"]=="joint" and state()["walk"]==pin["report"]
        copy()
        assert "Shared edges" in p.locator("#referencePane").inner_text()
        print("Replayed the prior/current mesh pair",flush=True)
        assert not errors,errors
    finally:
        context.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",required=True)
    opt=cli.parse_args()
    with sync_playwright() as runtime:
        with runtime.chromium.launch(executable_path=opt.browser,headless=True) as browser:
            verify(browser)
