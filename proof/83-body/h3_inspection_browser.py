"""Walk Orla's working front in the local viewer and check what was actually painted."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

import cv2
import numpy as np
from h3_review_check import BASE,OUT,sync_playwright


def verify(browser,*,compare_only=False,study=None):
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
    options=json.loads((root/"front-menu.json").read_bytes())
    menu=next(item for item in options if not study or item["file"]==study)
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
        p.locator("#drawerCopy" if p.locator("#drawerCopy").is_visible() else "#copy").click()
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

    mark="&region=head&light=45&x=.0021994134897361&y=-.33137829912023462&z=15"
    def compare_maps():
        bar=p.get_by_role("slider",name="Original map visible")
        def native(layer):
            # Hash every RGBA pixel before the browser scales to screen.
            # Moving a clipping layer can change a display rounding tie.
            return p.locator(layer).evaluate("""async node=>{
                const target=document.createElement('canvas')
                target.width=node.naturalWidth||node.width
                target.height=node.naturalHeight||node.height
                const ctx=target.getContext('2d')
                ctx.drawImage(node,0,0)
                const rgba=ctx.getImageData(0,0,target.width,target.height).data
                return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgba)))
            }""")
        def rendered(a,b):
            difference=np.abs(a-b)
            assert difference.max()<=1 and np.count_nonzero(difference)<a.size/10000,(
                difference.max(),np.count_nonzero(difference),a.shape)
            return int(np.count_nonzero(difference))
        for kind,crop,selection in (("normal",False,"body"),("normal",True,"rotation"),
                                    ("depth",False,"rim"),("depth",True,None)):
            x="&crop=1" if crop else ""
            p.goto(address+mark+"&source="+kind+x+"&backdrop=1")
            ready()
            start=camera()
            shown="#modelDisplay" if kind=="normal" else "#otherImage"
            original=native(shown)
            before=pixels()
            stage("fit" if selection else "preview")
            if selection:
                choose(selection)
            after=pixels()
            processed=native(shown)
            assert camera()==start
            go("#compareMap")
            assert state()["split"]=="50" and camera()==start
            assert bar.get_attribute("aria-valuenow")=="50"
            both=pixels()
            assert before.shape==after.shape==both.shape,(before.shape,after.shape,both.shape)
            half=before.shape[1]//2
            # Exclude only the divider and its two labels.
            assert native(".mapOriginal "+("canvas" if kind=="normal" else "img"))==original
            assert native(shown)==processed
            ties=rendered(before[43:,:half-21],both[43:,:half-21])+rendered(after[43:,half+21:],both[43:,half+21:])
            assert (before!=after).any()
            bar.press("ArrowRight")
            assert state()["split"]=="51" and camera()==start
            bar.press("End")
            assert state()["split"]=="100"
            bar.press("Home")
            assert state()["split"]=="0"
            b=figure.bounding_box()
            y=b["y"]+.75*b["height"]
            p.mouse.move(b["x"]+2,y)
            p.mouse.down()
            p.mouse.move(b["x"]+.38*b["width"],y,steps=6)
            p.mouse.up()
            assert state()["split"]=="38" and camera()==start,state()
            copy()
            assert state()["split"]=="38" and camera()==start
            go("#compareMap")
            np.testing.assert_array_equal(pixels(),after)
            assert "split" not in state()
            print(kind,selection or "preview","exact RGBA, one-level screen differences",ties,"drag, keyboard and link passed",flush=True)
        p.goto(address+mark+"&source=depth&feed=support&split=44&panel=details&mx=.5021994134897361&my=.16862170087976538")
        ready()
        for term in ("Original height","Selected height","Sample centres","685, 343"):
            assert term in p.locator("#inspectBody").inner_text(),term
        copy()
        go('#leftModes [data-kind="normal"]')
        assert state()["split"]=="44" and state()["feed"]=="support"
        choose("detail")
        assert "1,536 prediction pixel" in p.locator("#inspectBody").inner_text()
        close()
        choose("rotation")
        for width in (320,390,540,640,768,820,960,1100,1420):
            p.set_viewport_size(dict(width=width,height=890))
            ready()
            overflow=p.evaluate("""()=>[...document.querySelectorAll('#rail,.paneTitle,.footline,#processing,#mapLine,header')].
              filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+1).map(e=>[e.id||e.className,e.scrollWidth,e.clientWidth])""")
            assert not overflow,(width,overflow)
            assert bar.is_visible() and p.locator("#compareMap").is_visible()
            if width in (390,820,1100):
                save("split-"+str(width))
        go('#leftModes [data-kind="source"]')
        assert bar.is_hidden() and "split" not in state()
        print("Verified comparison readings, small displays and return to photo",flush=True)

    try:
        if compare_only:
            compare_maps()
            return
        p.goto(address+head)
        ready()
        assert figure.bounding_box()["height"]>570
        original_box=figure.bounding_box()
        go('#leftModes [data-kind="normal"]')
        assert figure.bounding_box()==original_box,(original_box,figure.bounding_box())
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
        stage("model")
        stage("preview")
        stage("fit")
        assert select.input_value()=="offset3" and camera()==fixed
        go('#leftModes [data-kind="normal"]')
        for key in ("coverage","body","chart","support","fingers","normal1024","normal1536","detail","rotation","localchart"):
            choose(key)
            assert camera()==fixed and state()["feed"]==key
        stage("model")
        stage("fit")
        assert select.input_value()=="localchart" and camera()==fixed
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
        point_info=p.locator("#inspectBody").inner_text()
        assert "Grazing" in point_info
        assert "685, 345" in point_info and "685, 345" in p.locator("#where").get_attribute("title")
        assert p.locator("#where").inner_text().endswith("2828, 1424") and "2828, 1424" in point_info
        assert p.locator("#inspector.reading").is_visible()
        assert "685, 343" in point_info
        save("point")
        copy()
        # A map can change under the docked inspector without losing the point.
        p.get_by_text("Source pixels of the copied point",exact=True).click()
        assert "Original weight kept" in p.locator("#inspectBody").inner_text()
        p.wait_for_function("() => location.search.includes('weights=1') && document.querySelector('#inspector').scrollTop > 0")
        copy()
        p.wait_for_function("() => document.querySelector('#inspector').scrollTop > 0")
        assert "Original weight kept" in p.locator("#inspectBody").inner_text()
        save("contributions")
        for index in ("model","preview","fit"):
            stage(index)
            assert camera()==fixed and p.locator("#inspector.reading").is_visible()
            assert "Original weight kept" in p.locator("#inspectBody").inner_text()
            assert "685, 343" in p.locator("#inspectBody").inner_text()
        assert select.input_value()=="support"
        go('#leftModes [data-kind="depth"]')
        go('#rightModes [data-kind="normal"]')
        assert state()["feed"]=="support" and state()["panel"]=="details" and state()["source"]=="depth"
        assert "Log height" in p.locator("#inspectBody").inner_text()
        go('#leftModes [data-kind="normal"]')
        go('#rightModes [data-kind="clay"]')
        for w in (999,1000,1130,1161,1280,1311,1430,1640,1150):
            p.set_viewport_size(dict(width=w,height=830))
            p.wait_for_function("() => !document.querySelector('#inspector').matches(':modal') === (innerWidth>=1000)")
            if w>=1000:
                a=p.locator("#resultPane").bounding_box()
                b=p.locator("#inspector").bounding_box()
                assert a["x"]+a["width"]<=b["x"]+1
                overflow=p.evaluate("""()=>[...document.querySelectorAll('#rail,.paneTitle,.footline,#processing,#mapLine,#markerTools,#inspector')].
                  filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+1).map(e=>[e.id||e.className,e.scrollWidth,e.clientWidth])""")
                assert not overflow,(w,overflow)
        assert camera()==fixed
        p.get_by_label("Outline",exact=True).select_option("photo")
        ready()
        assert camera()==fixed and state()["edge"]=="photo" and state()["feed"]=="support"
        copy()
        go("#clearLayer")
        assert "edge" not in state() and state()["feed"]=="support"
        if not p.locator("#inspector").is_visible():
            go("#detailsOpen")
        go('#inspectTabs button[data-panel="section"]')
        assert p.locator(".sectionChart").is_visible()
        if menu["file"] in ("offset-study","native-study","gap-study","map-review","joint-study","banks-study","bends-study","seams-study"):
            p.get_by_role("button",name="Check passes",exact=True).click()
            ready()
            assert state()["cut"].startswith("pairs-")
            assert "Diagnostic only" in p.locator("#inspectBody").inner_text()
            copy()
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
        if "probes" in pin:
            p.set_viewport_size(dict(width=1150,height=830))
            for name,q in pin["probes"].items():
                a,b=q["xy"]
                u,v=(a+.5)/5632,(b+.5)/8448
                args=f"&region=head&mx={u}&my={v}&z=15&x={u-.5}&y={v-.5}"
                p.goto(address+args+"&panel=details&surface=1&source=normal&feed=body")
                ready()
                reading=p.locator("details",has=p.get_by_text("On the exported sculpt",exact=True))
                if q["triangle"]<0:
                    p.get_by_text("The camera ray misses",exact=False).wait_for()
                else:
                    p.get_by_text("Triangle normal",exact=True).wait_for()
                    summary=reading.inner_text()
                    assert f'{q["triangle"]:,}' in summary and f'{q["heightMm"]:.3f} mm' in summary
                    assert f'{q["angle"]:.2f}°' in summary
                    for k in ("triangleNormal","clayNormal"):
                        label="Triangle normal" if k=="triangleNormal" else "Clay normal"
                        line=reading.get_by_text(label,exact=True).locator("..").inner_text()
                        values=line.partition(label)[-1].strip()
                        np.testing.assert_allclose(np.fromstring(values,sep=","),q[k],atol=.00002)
                    if name=="eye":
                        copy()
                        go('#leftModes [data-kind="depth"]')
                        assert state()["surface"]=="1"
                        p.get_by_text("Triangle normal",exact=True).wait_for()
                        assert f'{q["triangle"]:,}' in reading.inner_text()
                save("surface-"+name)
            p.goto(address+"&source=normal&feed=body&region=hand1&z=9&x=.384&y=-.089")
            ready()
            original=pixels()
            go("#detailsOpen")
            for edge in ("contour","difference"):
                p.get_by_label("Outline",exact=True).select_option(edge)
                ready()
                assert state()["edge"]==edge and state()["feed"]=="body"
                copy()
            close()
            assert np.any(pixels()!=original)
            go("#clearLayer")
            np.testing.assert_array_equal(pixels(),original)
            go("#detailsOpen")
            p.get_by_label("Compare with",exact=True).select_option("contour")
            ready()
            assert state()["versus"]=="contour" and state()["before"]=="1"
            copy()
            for mode in ("normal","depth","clay"):
                go('#rightModes [data-kind="'+mode+'"]')
                assert "misses" in p.locator("#imageInfo").inner_text()
            go("#detailsOpen")
            go('button:text-is("Check trial edge on photo")')
            assert state()["edge"]=="contour" and "before" not in state()
            print("Matched the offline GLB rasteriser, reopened the trial and verified reversible changed pixels",flush=True)
        if menu["file"] in ("gap-study","map-review"):
            a,b=5260,3476
            u,v=(a+.5)/5632,(b+.5)/8448
            camera_view=f"&region=hand1&z=40&x={u-.5}&y={v-.5}"
            p.goto(address+camera_view+f"&mx={u}&my={v}&edge=difference&panel=details")
            ready()
            p.get_by_text("Removed inside mask",exact=True).wait_for()
            copy()
            p.get_by_text("Removed inside mask",exact=True).wait_for()
            close()
            p.goto(address+camera_view)
            ready()
            original=pixels()
            go("#detailsOpen")
            p.get_by_label("Outline",exact=True).select_option("difference")
            ready()
            close()
            rgb=pixels()[:,:,::-1]
            assert ((rgb[:,:,0]>241)&(rgb[:,:,1]<110)&(rgb[:,:,2]>129)).any()
            go("#clearLayer")
            np.testing.assert_array_equal(pixels(),original)
            for name,lost in (("gap-study",0),("gap-colour",2)):
                check=json.loads((root/(name+".json")).read_bytes())
                url=address.replace(pin["report"],check["report"])+camera_view
                p.goto(url+"&before=1&versus=contour&panel=details")
                ready()
                p.get_by_text(f"{lost} of 1,125,101",exact=True).wait_for()
                copy()
                assert "Pinched finger gaps" in p.locator("#inspectBody").inner_text()
            print("Marked a gap, checked both GLB comparisons and removed the overlay without changing the image",flush=True)
        if "display" in pin or menu["file"] in ("joint-study","banks-study","bends-study","seams-study"):
            compare_maps()
    finally:
        if errors:
            print(errors)
        context.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",required=True)
    cli.add_argument("--compare-only",action="store_true")
    cli.add_argument("--study",help="Saved entry, e.g. map-review for the archived contour comparison")
    args=cli.parse_args()
    with sync_playwright() as runner:
        browser=runner.chromium.launch(executable_path=args.browser,headless=True)
        try:
            verify(browser,compare_only=args.compare_only,study=args.study)
        finally:
            browser.close()
