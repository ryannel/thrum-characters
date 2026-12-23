"""Reopen the reported hand framing, select its native fields and verify navigation."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from h3_review_check import BASE, OUT, sync_playwright


def verify(browser):
    context = browser.new_context(viewport=dict(width=1150,height=830))
    context.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())
    context.add_init_script("""Object.defineProperty(navigator,'clipboard',
        {value:{writeText:async t=>{window.copied=t}}})""")
    p=context.new_page()
    p.set_default_timeout(12000)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
    root=Path(__file__).parent
    pin=json.loads((root/"seams-study.json").read_bytes())
    address=BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["choice"]+"&step=1"
    OUT.mkdir(exist_ok=True,parents=True)

    def state():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    def ready():
        p.locator("#desk[aria-busy=false],#error:visible").first.wait_for(timeout=45000)
        if p.locator("#error").is_visible() or errors:
            raise ValueError([p.url,errors,p.locator("#error").inner_text()])
        p.wait_for_function("() => !document.querySelector('#imageInfo').textContent.includes('Loading')")
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),p.url

    def go(selector):
        p.locator(selector).click()
        ready()

    def copy():
        original=state()
        p.locator("#copy").click()
        p.wait_for_function("window.copied===location.href")
        p.goto(p.evaluate("window.copied"))
        ready()
        assert state()==original,(state(),original)

    def size():
        return p.locator("#otherImage").evaluate("e => [e.naturalWidth,e.naturalHeight]")

    try:
        p.goto(address+"&page=inputs&field=normal&light=65&region=hand1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744")
        ready()
        assert size()==[1364,2046] and p.locator("#refMap").input_value()=="score"
        assert not p.locator("#film").is_visible()
        q=state()
        go("#compareMap")
        for control in ("normal","depth","mask","normal"):
            go("#rightModes [data-kind="+control+"]")
            assert state()["ref"]=="photo" and state()["crop"]=="1",state()
            assert all(state()[k]==q[k] for k in ("x","y","z"))
            assert size()==([5632,8448] if control=="mask" else [768,1024]),size()
        src=p.locator("#otherImage").get_attribute("src")
        go("#refOriginal")
        assert p.locator("#otherImage").get_attribute("src")==src and not p.locator(".excluded:visible").count()
        copy()
        go("#refPhoto")
        assert p.locator("#resultPane .excluded:visible").count()==1
        for width in (320,390,704,805,900,1150):
            p.set_viewport_size(dict(width=width,height=830))
            ready()
            assert p.evaluate("""() => [...document.querySelectorAll('#rail,.paneTitle,.footline,#refControls')].
                every(e=>e.scrollWidth<=e.clientWidth+1)"""),width
            if width==390:
                p.screenshot(path=OUT/"hand-map-mobile.png")
        go("#markHere")
        p.locator("#resultPane figure").click(position=dict(x=233,y=246))
        p.locator("#observation").fill("Check fold")
        p.wait_for_function("new URLSearchParams(location.search).get('note')==='Check fold'")
        copy()
        mark=state()
        go("#compareMap")
        assert state()["feed"]=="rotation" and state().get("page","sculpt")=="sculpt",state()
        assert all(state()[k]==mark[k] for k in ("mx","my","note","z"))
        assert p.locator("#referencePane .excluded:visible").count()==0
        go("#destinations [data-page=inputs]")
        assert state()["ref"]=="photo" and state()["field"]=="normal"
        go("#regionLinks [data-region=hand0]")
        assert p.locator("#refMap").input_value()=="local"
        go("#rightModes [data-kind=depth]")
        go("#compareMap")
        assert state()["feed"]=="body" and state()["source"]=="depth",state()
        go("#destinations [data-page=inputs]")
        go("#regionLinks [data-region='']")
        assert size()==[682,1023],size()
        for region in ("head","torso","hand0","hand1","foot0","foot1"):
            go("#regionLinks [data-region="+region+"]")
            assert size()==[768,1024] and state()["crop"]=="1"
        p.locator("#refMap").select_option("frame")
        ready()
        assert size()==[682,1023]
        go("#destinations [data-page=sculpt]")
        go("#destinations [data-page=inputs]")
        assert size()==[768,1024] and not errors,errors
        print("Verified native references, linked controls, both map panels and six region views")
    finally:
        context.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",required=True)
    opt=cli.parse_args()
    with sync_playwright() as runtime:
        with runtime.chromium.launch(executable_path=opt.browser,headless=True) as browser:
            verify(browser)
