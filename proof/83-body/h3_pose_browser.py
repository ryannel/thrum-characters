"""Exercise the published pose comparisons including marks and camera switches."""
import argparse
import json
from urllib.parse import parse_qs, urlsplit

from h3_review_check import BASE, OUT, sync_playwright


def verify(browser):
    record=json.loads((OUT.parents[1]/"front/pose-review.json").read_bytes())
    views,keys=record["urls"],record["refs"]
    if any(not v.startswith(BASE+"references/?") for v in views.values()):
        raise ValueError("Check loopback address")
    errors=[]
    ctx=browser.new_context(viewport=dict(width=1380,height=945),
                            permissions=["clipboard-write","clipboard-read"])
    ctx.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())

    def ready(p):
        p.wait_for_load_state("networkidle")
        if errors or p.locator("#error").is_visible():
            raise ValueError([errors,p.locator("#error").inner_text()])
        p.wait_for_selector("#copy:enabled",timeout=5000)
        assert p.locator(".pick").first.locator("option").count()==5
        assert p.locator("#regions button[aria-pressed=true]").count()==1
        assert p.locator("#angleNumbers tbody tr").count() in (4,8)

    def visit(url):
        page=ctx.new_page()
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
        page.goto(url)
        ready(page)
        return page

    p=visit(views["jaw"])
    assert p.locator("#regions button[aria-pressed=true]").inner_text()=="Under chin"
    assert p.locator(".channel").last.input_value()=="tiltTwelve"
    p.locator("#mark").click()
    p.locator("#cards canvas").first.click(position={"x":310,"y":225})
    note="Check this patch & follow the arm"
    p.locator("#note").fill(note)
    p.locator("#copy").click()
    url=p.evaluate("navigator.clipboard.readText()")
    q=visit(url)
    assert q.url==url and q.locator("#note").input_value()==note
    params=parse_qs(urlsplit(url).query)
    assert params["poses"]==[record["poses"]] and params["l"]==["baseTen"] and "mx" in params
    assert q.locator("figure i").first.is_visible()
    q.locator(".pick").last.select_option(keys["raised"])
    q.wait_for_url("**/*"+keys["raised"]+"*")
    ready(q)
    assert q.locator(".channel").first.input_value()=="baseTen"
    assert q.locator(".view").last.input_value()=="Low L"
    assert "mx=" not in q.url
    q.locator(".view").last.select_option("Top R")
    ready(q)
    assert q.locator(".view").first.input_value()=="Top R"
    q.locator("#regions").get_by_role("button",name="Right hand").click()
    ready(q)
    for width in (320,390,680,820,995,1380):
        q.set_viewport_size(dict(width=width,height=915))
        q.reload()
        ready(q)
        assert q.locator("#regions button[aria-pressed=true]").inner_text()=="Right hand"
        assert not q.evaluate("document.documentElement.scrollWidth>innerWidth")
        assert q.locator(".film [aria-pressed=true], #regions [aria-pressed=true]").evaluate_all("""bs=>bs.every(b=>{
          const r=b.getBoundingClientRect()
          return r.left>=0 && r.right<=innerWidth
        })"""),width
        if width in (320,820,1380):
            q.screenshot(path=OUT/f"pose-{width}.png",full_page=True)
    for k,url in views.items():
        page=visit(url)
        assert page.locator(".film button").count()==28
        assert page.locator(".film [aria-pressed=true]").count()==2
        page.close()
    ctx.close()
    print("Verified",len(views),"comparisons, marked link, camera controls and six widths")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser")
    args=cli.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.browser)
        verify(browser)
        browser.close()
