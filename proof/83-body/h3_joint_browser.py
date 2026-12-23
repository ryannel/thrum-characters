"""Replay a point through the two exported surfaces, reserved ranges and original inputs."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

from h3_review_check import BASE,OUT,sync_playwright


def verify(browser,*,banks=False,bends=False,sides=False):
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
    pin=json.loads((root/("seams-study.json" if sides else "bends-study.json" if bends else "banks-study.json" if banks else "joint-study.json")).read_bytes())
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
        assert state()["run"]==pin["choice"]
        p.get_by_text("Change from prior fit",exact=True).wait_for()
        return p.locator("#inspectBody").inner_text()

    panel=p.locator("#inspectBody")
    try:
        if sides:
            assert "Unchanged" in watch(2941,881)
            copy()
            trial=json.loads((root/"seams-fit.json").read_bytes())
            readings=json.loads((root/"seams-contacts.json").read_bytes())["hands"]
            score=f'{trial["methods"][pin["choice"]]["allThree"][0]:,}'
            for hand,part in (("Left","hand0"),("Right","hand1")):
                photo=", ".join(map(str,readings[part]["probe"]))
                go('#inspectTabs button[data-panel="quality"]')
                assert all(t in panel.inner_text() for t in ("Front remains open",score,"Withheld pair and normal"))
                panel.locator("summary",has_text=hand+" hand · fit").click()
                for width in (320,390,1150):
                    p.set_viewport_size(dict(width=width,height=830))
                    assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
                go('button:text-is("'+hand+' input")')
                for _ in range(2):
                    p.get_by_text("Read normal at",exact=True).wait_for()
                    q=state()
                    assert q["feed"]=="contacts" and q["region"]==part and q["crop"]=="1",q
                    assert photo in panel.inner_text() and "From the same side" in panel.inner_text()
                    assert "From triangle centre" in panel.inner_text() and "Sample centres" not in panel.inner_text()
                    assert "1,152 × 1,536" in p.locator("#mapSize").inner_text()
                    if not _:
                        copy()
                p.screenshot(path=OUT/("sides-"+part+".png"))
                go('#inspectTabs button[data-panel="quality"]')
                go('#inspectBody button:text-is("Compare '+hand.lower()+'")')
                assert state()["versus"]=="bends" and state()["before"]=="1",state()
                copy()
                p.screenshot(path=OUT/("sides-"+part+"-prior.png"))
                go("#detailsOpen")
            assert not errors,errors
            print("Checked finger changes, visible samples and links on both hands",flush=True)
            return
        if bends:
            assert "Unchanged" in watch(2941,881)
            copy()
            go('#inspectTabs button[data-panel="quality"]')
            assert all(t in panel.inner_text() for t in ("Front remains open","415,790","Withheld pair and normal"))
            panel.locator("summary",has_text="Where did the creases change?").click()
            assert "1,025" in panel.inner_text() and "1,080" in panel.inner_text() and "866" in panel.inner_text()
            for width in (320,390,1150):
                p.set_viewport_size(dict(width=width,height=830))
                assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
            go('button:text-is("Compare fingers")')
            assert state()["versus"]=="banks" and state()["before"]=="1",state()
            assert state()["region"]=="hand0" and state()["light"]=="-65"
            copy()
            p.screenshot(path=OUT/"bends-crease.png")
            go("#detailsOpen")
            go('#inspectTabs button[data-panel="quality"]')
            go('button:text-is("Show triangles")')
            assert state()["versus"]=="localbend" and state()["mode"]=="facets"
            copy()
            p.screenshot(path=OUT/"bends-planes.png")
            assert not errors,errors
            print("Checked held offsets, shared edges, both clay and triangle links",flush=True)
            return
        if banks:
            assert "Fixed" in watch(2941,881)
            expected=("632, 322","-16.966 mm","15.482 mm","1.418 mm","-17.440 mm",
                      "-16.299 mm","0.329111 model units","1.53°")
            for kind in ("depth","normal"):
                view=watch(2611,1331,kind)
                assert all(t in view for t in expected),view
                copy()
                p.get_by_text("Change from prior fit",exact=True).wait_for()
                assert all(t in panel.inner_text() for t in expected)
                assert state()["split"]=="44" and state()["source"]==kind
            go('#inspectTabs button[data-panel="quality"]')
            assert all(t in panel.inner_text() for t in ("Front remains open","415,752","211,111"))
            panel.locator("summary",has_text="What do these jaw").click()
            assert "10.94 → 3.36 mm" in panel.inner_text()
            for width in (320,390,1150):
                p.set_viewport_size(dict(width=width,height=830))
                assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
            go('button:text-is("Check neck depth")')
            p.get_by_text("Change from prior fit",exact=True).wait_for()
            assert all(t in panel.inner_text() for t in expected) and state()["source"]=="depth",state()
            copy()
            go('#inspectTabs button[data-panel="quality"]')
            go('button:text-is("Compare jaw")')
            assert state()["versus"]=="joint" and state()["before"]=="1",state()
            copy()
            assert "Joint fit" in p.locator("#referencePane").inner_text() and not errors
            print("Replayed the jaw comparison and the independent depth and normal readings")
            return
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
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--sides",action="store_true",help="Review the split finger targets")
    mode.add_argument("--bends",action="store_true",help="Review the hands, feet and finger crease")
    mode.add_argument("--banks",action="store_true",help="Review the later two-sided jaw fit")
    opt=cli.parse_args()
    with sync_playwright() as runtime:
        with runtime.chromium.launch(executable_path=opt.browser,headless=True) as browser:
            verify(browser,banks=opt.banks,bends=opt.bends,sides=opt.sides)
