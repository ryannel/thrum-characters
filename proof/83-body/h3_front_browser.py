"""Verify independent left/right map selection and exact private round trips."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from h3_review_check import BASE, OUT, sync_playwright


def verify(browser):
    path=Path(__file__).with_name("front-fields.json")
    pin=json.loads(path.read_bytes())["review"]
    query="walk="+pin["report"]+"&run="+pin["run"]+"&page=inputs&sensor=s2048&field=normal"
    url=BASE+"sculpt/?"+query+"&region=head&x=-.024858&y=-.402936&z=15"
    ctx=browser.new_context(viewport=dict(width=1380,height=945),
                            permissions=["clipboard-write","clipboard-read"])
    errors=[]
    ctx.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())

    def open_page(url):
        page=ctx.new_page()
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
        page.goto(url)
        ready(page)
        return page

    def ready(page):
        try:
            page.locator("#desk[aria-busy=false]").wait_for(timeout=30000)
        except Exception:
            print(page.url,errors,page.locator("body").inner_text()[:250],flush=True)
            raise
        if errors or page.locator("#error").is_visible():
            raise ValueError([errors,page.locator("#error").inner_text()])

    def files(page):
        return page.evaluate("()=>['photo','otherImage'].map(k=>document.getElementById(k).src)")

    p=open_page(url)
    p.locator("#leftMap").select_option("map-raw")
    ready(p)
    assert p.locator("#photo").evaluate("(el)=>el.naturalWidth") == 682
    assert p.locator("#otherImage").evaluate("(el)=>el.naturalWidth") == 1364
    p.locator("#markHere").click()
    p.locator("#referencePane figure").click()
    p.locator("#observation").fill("Compare upper lid & fold")
    p.locator("#copy").click()
    saved=p.evaluate("navigator.clipboard.readText()")
    assert saved==p.url
    args=parse_qs(urlsplit(saved).query)
    assert args["against"]==["raw"] and args["peer"]==["normal"] and "mx" in args
    q=open_page(saved)
    assert q.url==saved and files(q)==files(p)
    assert q.locator("#observation").input_value()=="Compare upper lid & fold"
    q.locator("#detailsOpen").click()
    q.locator("#inspector[open]").wait_for()
    assert q.locator("#inspector").inner_text().count("Native map")==2
    q.keyboard.press("Escape")
    q.locator("#removeNote").click()
    q.locator('#film [data-run=mono]').click()
    ready(q)
    assert files(q)[0]==files(p)[0] and files(q)[1]!=files(p)[1]
    q.locator("#leftMap").select_option("same")
    ready(q)
    assert "against" not in q.url and files(q)[0]==files(q)[1]
    q.locator("#leftMap").select_option("map-raw")
    ready(q)
    q.locator('#leftModes [data-kind=normal]').click()
    ready(q)
    assert files(q)[0]==files(p)[0]
    q.locator('#film [data-run=s2048]').click()
    ready(q)
    OUT.mkdir(parents=True,exist_ok=True)
    for width in (320,390,680,820,995,1380):
        q.set_viewport_size(dict(width=width,height=915))
        q.evaluate("()=>new Promise(requestAnimationFrame)")
        fits=q.evaluate("""()=>['body','#referencePane .paneTitle','#referencePane .footline','#leftModes',
          '#resultPane .paneTitle'].filter(q=>{
            const e=document.querySelector(q)
            return e.scrollWidth>e.clientWidth+1
          })""")
        if fits:
            raise ValueError((width,fits))
        assert q.locator("#film button[aria-pressed=true]").evaluate("""b=>{
          const r=b.getBoundingClientRect()
          return r.left>=0 && r.right<=innerWidth
        }"""),width
        if width in (320,820,1380):
            q.screenshot(path=OUT/f"fields-{width}.png")
    q.locator('#leftModes [data-kind=source]').click()
    ready(q)
    q.wait_for_function("()=>document.getElementById('photo').naturalWidth===5632")
    assert "against" not in q.url and "peer" not in q.url
    q.locator('#destinations [data-page=sculpt]').click()
    ready(q)
    assert not q.locator("#leftMap").is_visible()
    assert "sensor" not in q.url
    phase=json.loads(path.with_name("front-phase-maps.json").read_bytes())["review"]
    a=open_page(BASE+"sculpt/?walk="+phase["report"]+"&run="+phase["run"]+
                "&page=inputs&sensor=four&field=normal")
    a.locator('#film [data-run=tile]').click()
    ready(a)
    assert parse_qs(urlsplit(a.url).query)["region"]==["head"]
    a.locator("#leftMap").select_option("map-wide")
    ready(a)
    def placement(page):
        return page.evaluate("""()=>['photo','otherImage'].map(k=>{
          const el=document.getElementById(k)
          return ['left','top','width','height'].map(f=>parseFloat(el.style[f]))
        })""")
    for role,side in (("Head","head"),("Hand on left","hand0"),("Foot on right","foot0")):
        a.locator("#focusPicker").click()
        a.locator("#picks").get_by_role("button",name=role,exact=True).click()
        ready(a)
        params=parse_qs(urlsplit(a.url).query)
        assert params["region"]==[side],params
        left,right=placement(a)
        assert abs(left[2]/right[2]-1.25)<.001
        assert abs(left[3]/right[3]-1.25)<.001
        assert left[0]<=right[0]+.01 and left[1]<=right[1]+.01
        for selector,width in (("#actual",614.4),("#mapPixels",768)):
            a.locator(selector).click()
            ready(a)
            l,r=placement(a)
            assert abs(r[2]-width)<.02,(l,r)
    b=open_page(a.url)
    assert files(a)==files(b) and placement(a)==placement(b)
    a.locator("#focusPicker").click()
    a.locator("#picks").get_by_role("button",name="Whole body",exact=True).click()
    ready(a)
    assert "sensor=" not in a.url and "against=" not in a.url
    for tab in (a,b,p,q):
        tab.close()
    trial=json.loads(path.with_name("front-transfer.json").read_bytes())
    entry=BASE+"sculpt/?walk="+trial["report"]+"&run=select&before=1&region=head&z=6.6&y=-.3925"
    first=open_page(entry)
    first.locator("#leftTrial").select_option("frame")
    ready(first)
    assert first.locator("#labelLeft").inner_text()=="Full frame"
    assert first.locator("#labelRight").inner_text()=="Selective"
    first.locator("#markHere").click()
    first.locator("#resultPane figure").click()
    first.locator("#observation").fill("Compare the eyelid")
    first.locator("#copy").click()
    link=first.evaluate("navigator.clipboard.readText()")
    assert first.url==link and "versus=frame" in link
    second=open_page(link)
    assert second.locator("#leftTrial").input_value()=="frame"
    assert second.locator("#observation").input_value()=="Compare the eyelid"
    def assets(page):
        return sorted(page.evaluate("""()=>performance.getEntriesByType('resource')
                      .map(e=>e.name).filter(s=>s.endsWith('.glb'))"""))
    assert assets(first)[-1:] and len(assets(second))==2
    assert set(assets(second)).issubset(assets(first))
    second.locator("#removeNote").click()
    second.locator("#film [data-run=frame]").click()
    ready(second)
    assert second.locator("#leftTrial").input_value()=="select"
    assert second.locator("#labelRight").inner_text()=="Full frame"
    second.locator("#leftTrial").select_option("windows")
    ready(second)
    for width in (320,390,680,820,995,1380):
        second.set_viewport_size(dict(width=width,height=915))
        second.evaluate("()=>new Promise(requestAnimationFrame)")
        fits=second.evaluate("""()=>['body','#referencePane .paneTitle','#referencePane .footline',
          '#leftModes','#resultPane .paneTitle'].filter(q=>{
            const e=document.querySelector(q)
            return e.scrollWidth>e.clientWidth+1
          })""")
        if fits:
            raise ValueError((width,fits))
        if width in (320,820,1380):
            second.screenshot(path=OUT/f"transfer-{width}.png")
    second.locator("#destinations [data-page=inputs]").click()
    ready(second)
    assert not second.locator("#leftTrial").is_visible()
    assert "versus" not in second.url
    assert not errors,errors
    ctx.close()
    print("Verified",saved)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--browser",required=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=cli.parse_args().browser,headless=True)
        try:
            verify(browser)
        finally:
            browser.close()
