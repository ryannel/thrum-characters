"""Walk Orla's working front in the local viewer and check what was actually painted."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

import cv2
import numpy as np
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
    menu=json.loads((root/"front-menu.json").read_bytes())[0]
    pin=json.loads((root/(menu["file"]+".json")).read_bytes())
    address=BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["choice"]
    head="&step=1&crop=1&region=head&light=45&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125"
    figure=p.locator("#referencePane figure")
    select=p.locator("#mapChoice")
    OUT.mkdir(exist_ok=True,parents=True)

    def state():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    def ready():
        p.locator("#desk[aria-busy=false],#error:visible").first.wait_for(timeout=45000)
        if p.locator("#error").is_visible() or errors:
            raise ValueError([p.url,errors,p.locator("#error").inner_text()])
        p.wait_for_function("() => !document.querySelector('#imageInfo').textContent.includes('Loading')")
        assert p.locator("#desk.cleanFront").count()==1
        assert p.locator("#film").is_hidden()
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),p.url

    def go(selector):
        p.locator(selector).click()
        ready()

    def locate(name):
        go('#regionLinks [data-region="'+name+'"]')
        assert state().get("region","")==name

    def stage(name):
        go('#processing [data-layer="'+name+'"]')
        assert p.locator('#processing [aria-pressed=true]').get_attribute("data-layer")==name

    def choose(value):
        select.select_option(value)
        ready()
        assert select.input_value()==value,(value,p.url)

    def save(name):
        p.mouse.move(1,1)
        p.screenshot(path=OUT/("review-"+name+".png"))

    def copy():
        expected=state()
        inside=p.locator("#inspector").is_visible()
        p.locator("#drawerCopy" if inside else "#copy").click()
        p.wait_for_function("window.copied===location.href")
        p.reload()
        ready()
        assert state()==expected,(expected,p.url)

    def close():
        p.keyboard.press("Escape")
        p.wait_for_function("!location.search.includes('panel=')")

    def pixels():
        p.mouse.move(1,1)
        png=figure.screenshot()
        return cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR).astype(int)

    def reduce(old,new):
        assert old.shape==new.shape,(old.shape,new.shape)
        added=int(np.sum((new>old).any(axis=2)))
        assert added==0,(added,(new-old).max(),p.url)
        return int(np.sum((new<old).any(axis=2)))

    def raw_key():
        return p.locator("#otherImage").evaluate("el=>el.src")

    def camera():
        return tuple(state().get(k) for k in ("x","y","z","region","light","mx","my","note"))

    def mask_test():
        location=camera()
        stage("model")
        key=raw_key()
        original=pixels()
        stage("preview")
        clipped=pixels()
        assert raw_key()==key and camera()==location
        score="crop-score" if state().get("crop") else "frame-score"
        choose(score)
        filtered=pixels()
        assert raw_key()==key and camera()==location
        change=reduce(original,clipped),reduce(clipped,filtered)
        print(state().get("region"),state().get("source"),score,"darker",change,"brighter 0",flush=True)
        assert change[0]>0
        return change

    try:
        p.goto(address+head)
        ready()
        assert figure.bounding_box()["height"]>570
        original_box=figure.bounding_box()
        go('#leftModes [data-kind="normal"]')
        assert figure.bounding_box()==original_box
        assert select.input_value()=="crop"
        mask_test()
        copy()
        stage("fit")
        assert state()["feed"]=="rotation"
        stage("model")
        back=state()
        stage("preview")
        p.go_back()
        ready()
        assert state()==back
        p.go_forward()
        ready()
        assert select.input_value()=="crop"
        choose("frame")
        mask_test()
        go('#leftModes [data-kind="depth"]')
        mask_test()
        stage("fit")
        fixed=camera()
        for key in ("coverage","body","repeat","chart","bias","support","integrated","paired","bounded","rim","secondrim",
                    "offset0","offset1","offset2","offset3"):
            choose(key)
            assert camera()==fixed and state()["feed"]==key
        copy()
        go('#leftModes [data-kind="normal"]')
        for key in ("coverage","body","chart","support","fingers","normal1024","normal1536","detail","rotation","localchart"):
            choose(key)
            assert camera()==fixed and state()["feed"]==key
        go('#rightModes [data-kind="normal"]')
        for name in ("head","hand0","hand1","foot1","foot0","torso",""):
            locate(name)
            assert state()["mode"]==state()["source"]=="normal" and "feed" in state()
            if name in ("head","hand0","hand1","foot1","foot0"):
                choose("rotation")
            save(name or "body")
        locate("head")
        stage("preview")
        go('#rightModes [data-kind="clay"]')
        for name in ("head","hand0","hand1","foot1","foot0"):
            locate(name)
            choose("crop")
            mask_test()
        print("Verified prediction, mask and sculpt input cameras",flush=True)
        mark="&region=head&light=45&x=.0021994134897361&y=-.33137829912023462&z=15"
        p.goto(address+mark+"&source=normal&feed=body")
        ready()
        go("#markHere")
        figure.click()
        ready()
        p.locator("#observation").fill("Chin gap")
        p.wait_for_function("location.search.includes('Chin+gap')")
        fixed=camera()
        choose("coverage")
        assert "Gold" in p.locator("#mapNote").inner_text()
        assert p.locator("#otherImage").is_visible() and p.locator("#modelDisplay").is_hidden()
        copy()
        choose("support")
        assert camera()==fixed
        go("#detailsOpen")
        assert "Inferred support" in p.locator("#inspectBody").inner_text()
        assert "Grazing" in p.locator("#inspectBody").inner_text()
        save("point")
        copy()
        p.get_by_label("Outline",exact=True).select_option("photo")
        ready()
        assert camera()==fixed and state()["edge"]=="photo" and state()["feed"]=="support"
        copy()
        go("#clearLayer")
        assert "edge" not in state() and state()["feed"]=="support"
        go("#detailsOpen")
        go('#inspectTabs button[data-panel="section"]')
        assert p.locator(".sectionChart").is_visible()
        go('#inspectTabs button[data-panel="quality"]')
        assert p.locator(".frontSummary").is_visible()
        go('#inspectTabs button[data-panel="details"]')
        assert "Inferred support" in p.locator("#inspectBody").inner_text()
        close()
        assert camera()==fixed
        go("#removeNote")
        locate("hand1")
        choose("rotation")
        for width in (320,390,540,640,768,820,960,1100,1420):
            p.set_viewport_size(dict(width=width,height=890))
            ready()
            save(str(width))
            a,b=(p.locator("#"+n+"Pane figure").bounding_box() for n in ("reference","result"))
            assert a["height"]==b["height"] and a["y"]==b["y"],(width,a,b)
            overflow=p.evaluate("""()=>[...document.querySelectorAll('#rail,.paneTitle,.footline,#processing,#mapLine,header')].
              filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+1).map(e=>[e.id||e.className,e.scrollWidth,e.clientWidth])""")
            assert not overflow,(width,overflow)
            if width<580:
                go("#detailsOpen")
                assert p.locator("#inspector").evaluate("e=>e.scrollWidth<=e.clientWidth+1")
                close()
                p.locator("#regionChoice").select_option("head")
                ready()
                assert state()["region"]=="head" and state()["feed"]=="rotation"
        assert not errors,errors
        print("Replayed mark, panel, links, history and narrow layouts",flush=True)
    finally:
        if errors:
            print(errors)
        context.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",required=True)
    with sync_playwright() as runner:
        browser=runner.chromium.launch(executable_path=cli.parse_args().browser,headless=True)
        try:
            verify(browser)
        finally:
            browser.close()
