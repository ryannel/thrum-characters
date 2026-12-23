"""Exercise the shared front menu, a copied marker and reopened score drawers."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from h3_review_check import BASE, sync_playwright


def verify(browser):
    context = browser.new_context(viewport=dict(width=1220,height=900))
    context.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())
    # Check the copied value without replacing the user's clipboard.
    context.add_init_script("""Object.defineProperty(navigator, "clipboard",
        { value: { writeText: async t => {window.copied = t} } })""")
    p = context.new_page()
    errors = []
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
    pins = {}
    for entry in json.loads(Path(__file__).with_name("front-menu.json").read_bytes()):
        name = entry["file"]
        pins[name] = dict(entry,**json.loads(Path(__file__).with_name(name+".json").read_bytes()))

    def query():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    def ready():
        p.locator("#desk[aria-busy=false],#error:visible").first.wait_for(timeout=45000)
        if p.locator("#error").is_visible() or errors:
            raise ValueError([p.url,errors,p.locator("#error").inner_text()])
        if p.locator("#film button[aria-pressed=true]").count()!=1:
            raise ValueError("No current comparison")
        assert p.locator("body").evaluate("e => e.scrollWidth <= window.innerWidth+1")

    def copy_and_open():
        expected = query()
        p.locator("#drawerCopy" if p.locator("#drawerCopy").is_visible() else "#copy").click()
        p.wait_for_function("() => window.copied === location.href")
        p.reload()
        ready()
        assert query()==expected

    def choose(name):
        pin = pins[name]
        p.get_by_label("Front comparison",exact=True).select_option(value=pin["report"])
        p.wait_for_url("**/*walk="+pin["report"]+"*")
        ready()
        assert p.get_by_label("Front comparison",exact=True).input_value()==pin["report"]
        assert query()["run"]==pin["choice"] and query()["versus"]==pin["compare"]
        assert query()["panel"]=="quality" and "qa" in query()

    # The same mark should remain in the close-up when the camera orbits.
    pin = pins.get("shift-study")
    if pin:
        uri = BASE+"sculpt/?walk="+pin["report"]+"&run="+pin["choice"]
        p.goto(uri+"&region=head&x=.001&y=-.3783&z=22&mode=clay&light=45")
        ready()
        box = p.locator("#resultPane figure").bounding_box()
        x,y = box["x"]+box["width"]*.5,box["y"]+box["height"]*.5
        p.mouse.move(x,y)
        p.mouse.down()
        p.mouse.move(x+78,y+55)
        p.mouse.up()
        p.wait_for_function("() => new URLSearchParams(location.search).has('pivot')",timeout=6000)
        fixed = query()
        assert len(fixed["pivot"].split(","))==3 and float(fixed["yaw"])<0 and float(fixed["pitch"])<0
        print("Close-up",p.url,flush=True)
        sculpt = p.locator("#resultPane figure")
        p.mouse.move(1,1)
        first = sculpt.screenshot()
        copy_and_open()
        assert sculpt.screenshot()==first,"Local orbit changed after copying the link"
        p.mouse.dblclick(x,y)
        ready()
        assert query()["z"]=="22" and query()["region"]=="head" and not set(query())&{"pivot","yaw","pitch"}
        p.locator("#area").click()
        ready()
        p.locator("#inspectBody summary",has_text="How much fine relief").click()
        for w in (320,390,1220):
            p.set_viewport_size(dict(width=w,height=925))
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),w
        p.get_by_role("button",name="Left lower",exact=True).click()
        ready()
        assert query()["cut"]=="crop-y-fold" and "band" not in query()
        assert "-0.463 mm" in p.locator("#inspectBody").inner_text()
        copy_and_open()
        assert "Mark · Head crop · Pixel 308, 459" in p.locator("#inspectBody").inner_text()
    pin = pins["contact-fit"]
    p.goto(BASE+"sculpt/?walk="+pin["report"]+"&run=contact&region=foot0&x=.2195&y=.4564&z=23")
    ready()
    p.locator("#markHere").click()
    p.locator("#referencePane figure").click()
    p.locator("#observation").fill("Check this toe")
    p.locator("#area").click()
    ready()
    p.locator("#inspectBody .bands button").first.click()
    ready()
    old = query()
    assert old["note"]=="Check this toe" and old["band"]=="0"
    copy_and_open()
    for name in ("digits-fit","lens-full","lens-half"):
        choose(name)
        for k in ("x","y","z","region","mx","my","note","band"):
            assert query()[k]==old[k],k
    copy_and_open()
    for width in (320,390,1220):
        p.set_viewport_size(dict(width=width,height=925))
        assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
    p.locator("#inspectBody summary",has_text="Camera").first.click()
    parallel = p.locator("#inspectBody a",has_text="original parallel camera")
    assert pins["digits-fit"]["report"] in parallel.get_attribute("href")
    p.get_by_role("button",name="Compare eyelid",exact=True).click()
    ready()
    assert query()["versus"]=="body" and query()["z"]=="23" and "mx" not in query()
    copy_and_open()
    p.locator("#area").click()
    ready()
    p.locator("#inspectBody summary",has_text="Repeat depth").click()
    p.locator("#inspectBody button",has_text="Largest depth miss").click()
    ready()
    assert query()["err"]=="both" and "mx" in query()
    copy_and_open()
    p.locator("#project").click()
    row = p.locator("#projects section",has_text="Orla · Front study")
    first = next(iter(pins))
    def simple():
        return bool(p.locator("#desk.cleanFront").count())

    def open_panel(name):
        if simple():
            p.locator("#detailsOpen").click()
            ready()
            p.locator('#inspectTabs button[data-panel="'+name+'"]').click()
        else:
            p.locator("#sectionOpen" if name=="section" else "#area").click()

    select = row.get_by_role("link",name="Compare",exact=True)
    assert pins[first]["report"] in select.get_attribute("href")
    select.click()
    p.wait_for_url("**/*versus="+pins[first]["compare"]+"*")
    ready()
    open_panel("quality")
    ready()
    current = p.locator("#inspectBody table.accuracy:has(td button)").first.locator('tr[aria-current="step"]')
    current.locator("td").last.locator("button").click()
    ready()
    assert query()["err"]=="both" and query()["run"]==pins[first]["choice"]
    open_panel("quality")
    ready()
    p.get_by_role("button",name="Compare forehead",exact=True).click()
    ready()
    assert query()["versus"]=="detail" and query()["run"]==pins[first]["choice"]
    copy_and_open()
    if first in ("shift-study","profile-study","source-study","inputs-study","offset-study","native-study","gap-study","map-review","joint-study","banks-study","bends-study","seams-study"):
        for key in ("whole","head","lid","jaw","hand","foot","edge","error"):
            if simple():
                p.locator("#detailsOpen").click()
                ready()
                p.get_by_label("Saved check",exact=True).select_option(key)
            else:
                p.locator('#film button[data-stop="'+key+'"]').click()
            ready()
            assert p.locator('#film button[aria-pressed=true]').get_attribute("data-stop")==key,query()
            if key=="hand" and first in ("source-study","inputs-study","offset-study","native-study","gap-study","map-review","joint-study","banks-study","bends-study","seams-study"):
                p.locator('#leftModes [data-kind="normal"]').click()
                ready()
                p.locator("#mapChoice").select_option("crop-rotated")
                ready()
                assert query()["aligned"]=="1" and "rotation" in p.locator("#stepInfo").inner_text()
                p.locator("#mapChoice").select_option("frame")
                ready()
                assert p.locator("#referencePane .excluded:visible").count()==1
                p.locator('#processing [data-layer="model"]').click()
                ready()
                assert query()["backdrop"]=="1"
                copy_and_open()
                assert not p.locator("#referencePane .excluded:visible").count()
                assert "crop" not in query() and p.locator("#modelDisplay").evaluate("c=>c.width===682 && c.height===1023")
                p.locator("#detailsOpen").click()
                ready()
                p.get_by_text("Outline checks",exact=True).click()
                p.get_by_role("button",name="Open earlier filtered preview",exact=True).click()
                ready()
                assert query()["masked"]=="1" and "backdrop" not in query() and p.locator("#photo").evaluate("c=>c.naturalWidth===1364")
                copy_and_open()
                p.locator("#mapChoice").select_option("frame")
                ready()
                p.locator("#detailsOpen").click()
                ready()
                assert "Original body pixel" in p.locator("#inspectBody").inner_text()
                copy_and_open()
                for w in (320,390,1220):
                    p.set_viewport_size(dict(width=w,height=925))
                    assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),w
                p.keyboard.press("Escape")
                p.wait_for_function("() => !location.search.includes('panel=')")
                p.locator('#leftModes [data-kind="source"]').click()
                ready()
                assert not any(k in query() for k in ("panel","masked","crop","aligned","qa"))
            if key=="lid":
                assert query()["crop"]=="1" and query()["source"]==query()["mode"]=="normal"
                assert query()["aligned"]=="1"
                copy_and_open()
                if simple():
                    assert p.locator("#mapChoice").input_value()=="crop-rotated"
                else:
                    assert "Rotated" in p.locator("#resultInfo").inner_text()
                for control,aligned in (("localMap",False),("alignedMap",True)):
                    if simple():
                        p.locator("#mapChoice").select_option("crop-rotated" if aligned else "crop")
                    else:
                        p.locator("#"+control).click()
                    ready()
                    assert ("aligned" in query())==aligned
                    assert p.locator("#modelDisplay").evaluate("""e => {
                        const ctx=e.getContext("2d")
                        return [[290,447],[442,446]].every(([x,y])=>ctx.getImageData(x,y,1,1).data[2]>100)
                    }""")
                    assert p.locator("#"+control).get_attribute("aria-pressed")=="true"
                for w in (320,390,1220):
                    p.set_viewport_size(dict(width=w,height=925))
                    assert p.locator("#processing" if simple() else "#mapStage").evaluate("e => e.scrollWidth <= e.clientWidth+1"),w
                open_panel("section")
                ready()
                chart = p.locator("#inspectBody .sectionChart svg")
                assert query()["panel"]=="section" and chart.is_visible()
                assert p.locator(".sectionGuide:visible").count()==2
                controls = p.locator("#inspectBody .sectionControls")
                controls.get_by_role("button",name="Local relief",exact=True).click()
                ready()
                assert query()["cut"]=="crop-y-fold"
                copy_and_open()
                view = p.locator("#inspectBody").inner_text()
                if first in ("banks-study","bends-study","seams-study"):
                    assert view.count("-0.690 mm")==2 and "-0.628 mm" in view and "-0.530 mm" in view,view
                else:
                    assert "-0.691 mm" in view,view
                for w in (320,390,1220):
                    p.set_viewport_size(dict(width=w,height=925))
                    assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),w
                    assert chart.is_visible()
                for span in ("fine","broad"):
                    p.get_by_label("Relief span").select_option(value=span)
                    ready()
                    assert query()["cut"]=="crop-y-"+span and chart.is_visible()
                copy_and_open()
                assert p.get_by_label("Relief span").input_value()=="broad"
                for label in ("Height","Horizontal","Body depths"):
                    controls.get_by_role("button",name=label,exact=True).click()
                    ready()
                assert query()["cut"]=="frame-x" and "First depth" in p.locator("#inspectBody").inner_text()
                copy_and_open()
                p.keyboard.press("Escape")
                p.wait_for_function("() => !location.search.includes('panel=')")
                assert "cut" not in query() and not p.locator(".sectionGuide:visible").count()
            if key=="head":
                assert query()["versus"]=="body"
        assert query()["err"]=="pair" and query()["band"]=="0"
        p.locator("#markHere").click()
        p.locator("#referencePane figure").click()
        p.locator("#observation").fill("Check this depth")
        ready()
        copy_and_open()
        assert query()["note"]=="Check this depth" and "Mean" in p.locator("#guideLine").inner_text()
        open_panel("section")
        ready()
        p.locator("#inspectBody").get_by_role("button",name="Body depths",exact=True).click()
        ready()
        copy_and_open()
        assert query()["note"]=="Check this depth" and query()["err"]=="pair"
        assert "Mark · Body grid" in p.locator("#inspectBody").inner_text()
        p.keyboard.press("Escape")
        p.wait_for_function("() => !location.search.includes('panel=')")
        assert query()["note"]=="Check this depth" and "cut" not in query()
        open_panel("quality")
        ready()
        p.locator("#inspectBody summary",has_text="Regional checks").click()
        for width in (320,390,1220):
            p.set_viewport_size(dict(width=width,height=925))
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
        p.locator("#inspectBody").get_by_role("button",name="Right hand",exact=True).click()
        ready()
        assert query()["region"]=="hand1" and query()["err"]=="pair"
        assert "mx" not in query()
        open_panel("quality")
        ready()
        if first in ("profile-study","source-study","inputs-study","offset-study","native-study","gap-study","map-review","joint-study","banks-study","bends-study","seams-study"):
            p.get_by_role("button",name="All three",exact=True).click()
            ready()
            assert query()["err"]=="allThree" and query()["region"]=="hand1"
            copy_and_open()
            checks = {"joint-study":"joint-checks.json","banks-study":"banks-checks.json",
                      "bends-study":"bends-checks.json","seams-study":"seams-checks.json"}.get(first,"profile-checks.json")
            quality = json.loads(Path(__file__).with_name(checks).read_bytes())
            part = quality["fans"][pins[first]["choice"]]["shift"]["parts"]["hand1"]
            assert f'{part["success"]:,} of {part["valid"]:,}' in p.locator("#resultInfo").get_attribute("title")
            for index in (1,2,0):
                p.locator("#threshold button").nth(index).click()
                ready()
                assert int(query().get("band",2))==index
            open_panel("quality")
            ready()
            expected="Withheld pair and normal" if first in ("joint-study","banks-study","bends-study","seams-study") else "Unexpected bumps"
            assert expected in p.locator("#inspectBody").inner_text()
            p.get_by_role("button",name="Finger section",exact=True).click()
            ready()
            assert query()["cut"]=="crop-x-fine" and query()["region"]=="hand0"
            assert query()["aligned"]=="1" and query()["run"]==pins[first]["choice"]
            copy_and_open()
            view = p.locator("#inspectBody")
            assert "Prior sculpt" in view.locator(".sectionKey").inner_text()
            for width in (920,1150,1440,1220):
                p.set_viewport_size(dict(width=width,height=925))
                panel = p.locator("#inspector").bounding_box()
                for mark in p.locator(".sectionGuide:visible").all():
                    b = mark.bounding_box()
                    assert b["x"]+b["width"]<=panel["x"],(width,b,panel)
            prior="+0.131 mm" if first=="joint-study" else "+0.063 mm"
            readings=view.inner_text()
            if first=="seams-study":
                assert readings.count("+0.156 mm")==2,readings
            elif first=="bends-study":
                assert "+0.131 mm" in readings and "+0.156 mm" in readings,readings
            elif first=="banks-study":
                assert readings.count("+0.131 mm")==2,readings
            else:
                assert prior in readings and "+0.130 mm" in readings,readings
            assert "+0.213 mm" in readings and "+0.233 mm" in readings,readings
            p.keyboard.press("Escape")
            p.wait_for_function("() => !location.search.includes('panel=')")
            open_panel("quality")
            ready()
            view.locator("summary",has_text="How much fine relief").click()
            for width in (320,390,1220):
                p.set_viewport_size(dict(width=width,height=925))
                assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
            choose("profile-base")
            p.get_by_role("button",name="Finger section",exact=True).click()
            ready()
            assert query()["run"]=="safespan" and "+0.012 mm" in view.inner_text()
            p.keyboard.press("Escape")
            p.wait_for_function("() => !location.search.includes('panel=')")
            open_panel("quality")
            ready()
            choose("shift-study")
        p.get_by_role("button",name="Direct pull",exact=True).click()
        ready()
        assert query()["run"]=="directpull"
        p.locator('#film button[data-run="guardedshift"]').click()
        ready()
        assert p.locator('#film [data-stop]').count()==8
    if "tangent-study" in pins:
        p.locator("#area").click()
        ready()
        if first!="tangent-study":
            choose("tangent-study")
        for label,zoom in (("Compare nose",31),("Check nose normals",31),
                            ("Compare finger",38),("Compare toes",18)):
            p.locator("#inspectBody summary",has_text="Fine detail · extra creases").click()
            p.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="tangent" and query()["z"]==str(zoom),query()
            if "normals" in label:
                assert query()["source"]==query()["mode"]=="normal" and query()["crop"]=="1",query()
            else:
                assert query()["versus"]=="corner" and query()["light"]=="60",query()
            if zoom==31:
                copy_and_open()
            if zoom!=18:
                p.locator("#area").click()
                ready()
    if "chord-study" in pins:
        p.locator("#area").click()
        ready()
        choose("chord-study")
        p.locator("#inspectBody summary",has_text="Colour edge · test the ridge").click()
        p.get_by_role("button",name="Compare rim",exact=True).click()
        ready()
        assert query()["run"]=="radial" and query()["versus"]=="tangent"
        assert p.locator("#film button[data-run]").count()==3
        p.locator("#film .moreTrials").click()
        assert p.locator("#film button[data-run]").count()==len(pins["chord-study"]["methods"])
        p.locator("#film .moreTrials").click()
        assert p.locator("#film button[data-run]").count()==3
        p.locator("#area").click()
        ready()
        chart = p.locator("#inspectBody .rimDetail svg")
        assert chart.is_visible() and chart.locator("polyline").count()==4
        for width in (320,390,1220):
            p.set_viewport_size(dict(width=width,height=925))
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
        p.get_by_role("button",name="Mark largest difference",exact=True).click()
        ready()
        assert query()["z"]=="20" and "mx" in query() and "my" in query()
        copy_and_open()
    if "grazing-study" in pins:
        p.locator("#area").click()
        ready()
        choose("grazing-study")
        for label,yaw,versus in (("Rotate left side",-45,"tangent"),("Rotate right side",45,"tangent"),
                                  ("Paired only",45,"shared"),("Strong correction",45,"grazing"),
                                  ("Planes alone",45,"planes"),("Original normals",0,None)):
            panel = p.locator("#inspectBody .armDetail")
            if not panel.locator("table").is_visible():
                panel.locator("summary").click()
            assert panel.locator("table tr").count()==6
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="protect" and query().get("versus")==versus,query()
            assert float(query().get("yaw",0))==yaw and query()["z"]=="20"
            if versus is None:
                assert query()["source"]=="normal" and "before" not in query()
            if label in ("Rotate right side","Paired only"):
                assert query()["light"]=="-60"
                copy_and_open()
            if label!="Original normals":
                p.locator("#area").click()
                ready()
                if label=="Rotate left side":
                    for width in (320,390,1220):
                        p.set_viewport_size(dict(width=width,height=925))
                        assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1"),width
    if "arm-fit" in pins:
        p.locator("#area").click()
        ready()
        choose("arm-fit")
        for label,yaw in (("Rotate left side",-45),("Rotate right side",45),("From the front",0)):
            panel = p.locator("#inspectBody .overlapDetail")
            assert panel.locator("table tr").count()==4
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="separate" and query()["versus"]=="protect",query()
            assert float(query().get("yaw",0))==yaw
            assert p.locator("#film button[data-run]").count()==3
            if yaw==45:
                copy_and_open()
            if yaw:
                p.locator("#area").click()
                ready()
    if "neck-study" in pins:
        p.locator("#area").click()
        ready()
        choose("neck-study")
        for label in ("Crop normals","Photo","Strong limit","Before"):
            panel = p.locator("#inspectBody .neckDetail")
            assert panel.locator("table tr").count()==6
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="adaptive" and query()["region"]=="head",query()
            assert p.locator("#film button[data-run]").count()==5
            if label=="Crop normals":
                assert query()["crop"]=="1" and query()["source"]=="normal"
                copy_and_open()
            if label in ("Strong limit","Before"):
                assert query()["versus"]==("firm" if label=="Strong limit" else "protect")
                assert query().get("before")=="1"
            else:
                assert "before" not in query()
            if label!="Before":
                p.locator("#area").click()
                ready()
    if "chin-study" in pins:
        p.locator("#area").click()
        ready()
        choose("chin-study")
        for label in ("Crop normals","Triangle normals","Look up","More triangles alone","Before"):
            panel = p.locator("#inspectBody .chinDetail")
            assert panel.locator("table tr").count()==6
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="inset" and query()["region"]=="head",query()
            if label=="Before":
                score = p.locator('#film button[data-run="inset"] .scoreLine').text_content()
                assert "normals" in score and " / " in score,score
            assert p.locator("#film button[data-run]").count()==5
            if label=="Crop normals":
                assert query()["crop"]=="1" and query()["source"]=="normal"
            if label=="Look up":
                assert query()["yaw"]=="25" and query()["pitch"]=="25"
                copy_and_open()
            if label=="More triangles alone":
                assert query()["versus"]=="divided"
            if label!="Before":
                p.locator("#area").click()
                ready()
    if "broad-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["broad-study"]["report"]:
            choose("broad-study")
        for label,metric in (("Depth pair","pair"),("Every triangle","fan"),("Shorter spacing","pair"),("Clay","")):
            panel = p.locator("#inspectBody .broadDetail")
            assert panel.locator("table tr").count()==8
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="shared" and query()["region"]=="torso",query()
            assert query().get("err","")==metric
            assert query()["versus"]==("shorter" if label=="Shorter spacing" else "inset")
            if label=="Depth pair":
                copy_and_open()
            if label=="Clay":
                assert "µm" in p.locator('#film button[data-run="shared"] .scoreLine').text_content()
            p.locator("#area").click()
            ready()
        feet = p.locator("#inspectBody .footShift")
        feet.locator("summary").click()
        feet.get_by_role("button",name="Compare feet in clay").click()
        ready()
        assert query()["region"]=="foot0" and query()["versus"]=="inset"
        copy_and_open()
    if "web-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["web-study"]["report"]:
            choose("web-study")
        for label in ("Right in photo","Compare normals","Depth pair","Left in photo","Crop normals","Photo"):
            panel = p.locator("#inspectBody .fingerDetail")
            assert panel.locator("table tr").count()==6
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            assert q["run"]=="web" and q["region"]==("hand1" if label in
                ("Right in photo","Compare normals","Depth pair") else "hand0"),q
            if label in ("Left in photo","Right in photo"):
                assert q["versus"]=="shared"
                assert p.locator("#film button[data-run]").count()==5
                assert "steps" in p.locator('#film button[data-run="web"] .scoreLine').text_content()
            if label=="Compare normals":
                assert q["mode"]=="normal" and q["versus"]=="shared"
                copy_and_open()
            if label=="Depth pair":
                assert q["err"]=="pair"
            if label=="Crop normals":
                assert q["crop"]=="1" and q["source"]=="normal"
            if label!="Photo":
                p.locator("#area").click()
                ready()
    if "perimeter-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["perimeter-study"]["report"]:
            choose("perimeter-study")
        for label in ("Right in photo","Compare clay","Little finger","Left in photo","Crop normals","Photo"):
            panel = p.locator("#inspectBody .outlineDetail")
            assert panel.locator("table tr").count()==6
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            assert q["run"]=="perimeter" and q["region"]==("hand1" if label in
                ("Right in photo","Compare clay") else "hand0"),q
            if label in ("Left in photo","Right in photo","Little finger"):
                assert q["mode"]=="normal" and q["versus"]=="web"
                assert p.locator("#film button[data-run]").count()==5
                assert "steps" in p.locator('#film button[data-run="perimeter"] .scoreLine').text_content()
            if label=="Little finger":
                assert q["z"]=="38"
                copy_and_open()
            if label=="Compare clay":
                assert q.get("mode","clay")=="clay" and q["versus"]=="web"
            if label=="Crop normals":
                assert q["crop"]=="1" and q["source"]=="normal"
            if label!="Photo":
                p.locator("#area").click()
                ready()
    if "arc-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["arc-study"]["report"]:
            choose("arc-study")
        for label in ("Compare clay","Side light","Left edge","Source normals","Compare normals","Depth errors"):
            panel = p.locator("#inspectBody .arcDetail")
            assert panel.locator("table tr").count()==6
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            assert q["run"]=="arcs" and q["region"]=="torso",q
            if label!="Source normals":
                assert q["versus"]=="perimeter",q
                assert p.locator("#film button[data-run]").count()==5
            if label=="Side light":
                assert q["light"]=="70"
                copy_and_open()
            if label=="Left edge":
                assert q["z"]=="16"
            if label=="Source normals":
                assert q["source"]=="normal" and q["mode"]=="normal" and not q.get("before"),q
            if label=="Compare normals":
                assert "ridges" in p.locator('#film button[data-run="arcs"] .scoreLine').text_content()
            if label=="Depth errors":
                assert q["err"]=="depth" and q["band"]=="0"
                copy_and_open()
            else:
                p.locator("#area").click()
                ready()
    if "patch-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["patch-study"]["report"]:
            choose("patch-study")
        for label in ("Face in clay","Eyelid normals","Two depths","Depth and normal","Foot tradeoff"):
            panel = p.locator("#inspectBody .patchDetail")
            assert panel.locator("table tr").count()==6
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            foot = label=="Foot tradeoff"
            assert q["run"]==("windows" if foot else "headrange") and q["region"]==("foot1" if foot else "head"),q
            if label=="Eyelid normals":
                assert q["crop"]=="1" and q["source"]=="normal" and not q.get("before")
                assert "all three" in p.locator('#film button[data-run="headrange"] .scoreLine').text_content()
            else:
                assert q["versus"]=="arcs" and q["before"]=="1"
            if label in ("Two depths","Depth and normal","Foot tradeoff"):
                assert q["err"]==("both" if label=="Depth and normal" else "pair") and q["band"]=="0"
            if label in ("Eyelid normals","Foot tradeoff"):
                copy_and_open()
            if not foot:
                p.locator("#area").click()
                ready()
    if "opening-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["opening-study"]["report"]:
            choose("opening-study")
        for label in ("Right gap","Left gap","Source normals","Strong outline","Normal errors","Depth errors"):
            panel = p.locator("#inspectBody .openingDetail")
            assert panel.locator("table tr").count()==7
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            assert q["run"]==("rimtight" if label=="Strong outline" else "opening") and q["region"]=="torso",q
            if label=="Source normals":
                assert q["source"]=="normal" and not q.get("before")
                assert "inside" in p.locator('#film button[data-run="opening"] .scoreLine').text_content()
            else:
                assert q["before"]=="1" and q["versus"]=="headrange"
            if "gap" in label:
                assert float(q["yaw"])==(-45 if label=="Left gap" else 45)
            if "errors" in label:
                assert q["err"]==label.split()[0].lower() and q.get("band","2")==("2" if label=="Normal errors" else "0")
            if label in ("Normal errors","Right gap"):
                copy_and_open()
            if label!="Depth errors":
                p.locator("#area").click()
                ready()
    if "scalp-study" in pins:
        p.locator("#area").click()
        ready()
        if query()["walk"]!=pins["scalp-study"]["report"]:
            choose("scalp-study")
        for label in ("Turn 55°","Tight outline","Source normals","Depth errors"):
            panel = p.locator("#inspectBody .scalpDetail")
            assert panel.locator("table tr").count()==6
            assert p.locator("#inspector").evaluate("e => e.scrollWidth <= e.clientWidth+1")
            panel.get_by_role("button",name=label,exact=True).click()
            ready()
            q = query()
            assert q["run"]==("captaut" if label=="Tight outline" else "scalp") and q["region"]=="head",q
            if label=="Source normals":
                assert q["source"]=="normal" and not q.get("before")
                assert "inside" in p.locator('#film button[data-run="scalp"] .scoreLine').text_content()
            else:
                assert q["before"]=="1" and q["versus"]=="opening"
            if label=="Depth errors":
                assert q["err"]=="depth" and q.get("band","2")=="0"
            elif label!="Source normals":
                assert float(q["yaw"])==55.
            if label in ("Turn 55°","Depth errors"):
                copy_and_open()
            if label!="Depth errors":
                p.locator("#area").click()
                ready()
    if "diagonal-study" in pins:
        p.locator("#area").click()
        ready()
        if first!="diagonal-study":
            choose("diagonal-study")
        p.locator("#inspectBody summary",has_text="Normal errors · do the close-ups").click()
        p.get_by_role("button",name="Lip errors · 25°",exact=True).click()
        ready()
        assert query()["err"]=="normal" and query().get("band","2")=="2" and query()["versus"]=="body"
        p.locator("#markHere").click()
        p.locator("#referencePane figure").click()
        p.locator("#observation").fill("Lip seam")
        ready()
        assert "Wider" in p.locator("#guideLine").inner_text()
        copy_and_open()
        assert "Wider" in p.locator("#guideLine").inner_text()
        for width in (320,390,1220):
            p.set_viewport_size(dict(width=width,height=925))
            ready()
    if "fan-study" in pins:
        p.locator("#area").click()
        ready()
        if first!="fan-study":
            choose("fan-study")
        p.locator("#inspectBody summary",has_text="Adjacent triangles").click()
        p.get_by_role("button",name="Compare torso",exact=True).click()
        ready()
        assert query()["err"]=="fan" and query()["versus"]=="lines"
        p.locator("#markHere").click()
        p.locator("#referencePane figure").click()
        p.locator("#observation").fill("Which triangle?")
        ready()
        assert "Worst" in p.locator("#guideLine").inner_text(),(p.url,p.locator("#guideLine").inner_text())
        copy_and_open()
        assert "Worst" in p.locator("#guideLine").inner_text(),(p.url,p.locator("#guideLine").inner_text())
    folds = "line-study" if "line-study" in pins else "edge-study"
    if folds in pins:
        p.locator("#area").click()
        ready()
        if first!=folds:
            choose(folds)
        for label in ("Compare knuckle","Check hand map"):
            p.locator("#inspectBody summary",has_text="Knuckle folds").click()
            p.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]==pins[folds]["choice"] and query()["region"]=="hand0" and query()["z"]=="38"
            if label=="Compare knuckle":
                assert query()["versus"]==("fixed" if folds=="line-study" else "local")
            else:
                assert query()["crop"]=="1" and query()["source"]=="normal" and query()["mode"]=="normal"
            copy_and_open()
            if label=="Compare knuckle":
                p.locator("#area").click()
                ready()
        if folds=="line-study":
            p.locator("#area").click()
            ready()
            p.locator("#inspectBody summary",has_text="Local detail").click()
            p.get_by_role("button",name="Check forehead dents",exact=True).click()
            ready()
            assert query()["versus"]=="split" and query()["z"]=="19"
            copy_and_open()
    if "confirmed-study" in pins:
        p.locator("#area").click()
        ready()
        if first!="confirmed-study":
            choose("confirmed-study")
        p.locator("#inspectBody summary",has_text="Folds · which").click()
        p.get_by_role("button",name="Compare lips",exact=True).click()
        ready()
        assert query()["run"]=="bends" and query()["versus"]=="midpoints"
        copy_and_open()
        p.locator("#area").click()
        ready()
        p.locator("#inspectBody .bands button").first.click()
        ready()
        p.locator("#inspectBody summary",has_text="Repeat depth").click()
        p.get_by_role("button",name="Compare depth readings",exact=True).click()
        ready()
        assert query()["err"]=="pair" and query()["band"]=="0"
        p.locator("#markHere").click()
        p.locator("#referencePane figure").click()
        p.locator("#observation").fill("Check this fold")
        ready()
        assert "Mean" in p.locator("#guideLine").inner_text()
        copy_and_open()
        assert "Mean" in p.locator("#guideLine").inner_text()
    if "jaw-study" in pins:
        p.locator("#area").click()
        ready()
        choose("jaw-study")
        for label,yaw,comparison in [("Compare jaw",0,"paired"),("Rotate jaw",35,"strip")]:
            p.locator("#inspectBody summary",has_text="Under the chin").first.click()
            p.get_by_role("button",name=label,exact=True).click()
            ready()
            assert query()["run"]=="follow" and query()["versus"]==comparison
            assert float(query().get("yaw",0))==yaw and query()["z"]=="13"
            copy_and_open()
            p.locator("#area").click()
            ready()
    print("Verified pinned reports, score links, photo mark, error spot and facial probes.")
    context.close()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",required=True)
    with sync_playwright() as runner:
        browser = runner.chromium.launch(executable_path=cli.parse_args().browser,headless=True)
        try:
            verify(browser)
        finally:
            browser.close()
