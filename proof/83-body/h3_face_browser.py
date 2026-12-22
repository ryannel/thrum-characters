"""Exercise the local measured face links and compare the submitted inputs."""
import argparse
from pathlib import Path
import json
from urllib.parse import parse_qs,urlsplit

from h3_review_check import BASE,OUT,sync_playwright


def verify(browser,trial):
    folder=Path(__file__).resolve().parents[2]/".cache/body83/realism"
    links=json.loads((folder/"face-colour-links.json").read_bytes())
    doc=json.loads((folder/"face-colour.json").read_bytes())
    if trial=="panel":
        url=json.loads((folder/"panel-links.json").read_bytes())["face"]
    elif trial=="head":
        file=folder.parents[1]/"references82/inputs/orla/face-sheet/portrait/links.json"
        url=json.loads(file.read_bytes())["portrait"]
    else:
        url=links[trial+"face"]
    if not url.startswith(BASE+"references/?"):
        raise ValueError("Use the local review host")
    ctx=browser.new_context(viewport=dict(width=1380,height=945),
                            permissions=["clipboard-write","clipboard-read"])
    ctx.route("**/*",lambda r:r.continue_() if r.request.url.startswith(BASE) else r.abort())
    p=ctx.new_page()
    failures=[]
    p.on("pageerror",lambda e:failures.append(str(e)))
    p.on("console",lambda msg:failures.append(msg.text) if msg.type=="error" else None)

    def ready():
        p.locator("body[data-ready=true],#error:visible").first.wait_for(timeout=15000)
        if p.locator("#error").is_visible() or failures:
            raise ValueError([p.url,failures,p.locator("#error").inner_text()])
        p.wait_for_load_state("networkidle")
        p.locator("#copy:enabled").wait_for(timeout=15000)

    def query():
        return {k:v[0] for k,v in parse_qs(urlsplit(p.url).query).items()}

    def sources():
        p.wait_for_function("""() => [...document.querySelectorAll('.pictureInputs img')]
            .every(img=>img.complete && img.naturalWidth)""",timeout=6000)
        return p.locator(".pictureInputs img").evaluate_all(
            "imgs=>imgs.map(img=>[img.naturalWidth,img.naturalHeight])")

    p.goto(url)
    ready()
    if trial in ("panel","head"):
        head=trial=="head"
        expected=[[2048,2048]] if head else [[765,1312],[1024,1536],[256,256]]
        if head:
            p.locator("#tabs a",has_text="Approved sheet").click()
            ready()
            assert p.locator(".pick").first.input_value()==query()["a"]
            assert "319" in p.locator("#reason").inner_text()
        else:
            assert "missing eyes" in p.locator("#topic").inner_text().lower()
            assert not p.locator("#sampleTable").is_visible()
        p.locator("#tabs button",has_text="Prompt & input").click()
        assert sources()==expected
        p.locator("#prompts .copyPrompt").click()
        assert p.evaluate("navigator.clipboard.readText()")==p.locator("#prompts p").text_content()
        p.locator("#mark").click()
        p.locator("#cards canvas").last.click(position=dict(x=275,y=189))
        p.locator("#note").fill("Check this point")
        p.locator("#copy").click()
        copied=p.evaluate("navigator.clipboard.readText()")
        assert copied==p.url and query()["note"]=="Check this point" and "mx" in query()
        p.reload()
        ready()
        assert p.locator("#note").input_value()=="Check this point" and sources()==expected
        for width in (320,390,1380):
            p.set_viewport_size(dict(width=width,height=890))
            assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1"),width
        assert not failures,failures
        print("Verified",copied)
        ctx.close()
        return
    assert p.locator("#sampleNumbers tbody tr").count()==2
    assert query()["faces"]==doc["report"]
    p.get_by_role("button",name="Prompt & inputs").click()
    key=query()["b"]
    expected=[[765 if trial=="flush" else 3061,1312],[1024,1536]]
    if trial not in ("axis","bones"):
        expected.append([1530,2624] if trial=="flush" else [256,256])
    assert sources()==expected
    p.locator("#prompts .copyPrompt").click()
    assert p.evaluate("navigator.clipboard.readText()")==p.locator("#prompts p").text_content()
    p.locator("#areas").click()
    assert p.locator(".windows:visible").count()==2
    p.locator("#copy").click()
    copied=p.evaluate("navigator.clipboard.readText()")
    assert copied==p.url and query()["areas"]==query()["prompts"]=="1"
    p.reload()
    ready()
    assert p.locator(".windows:visible").count()==2 and sources()==expected
    p.locator("#sampleNumbers").scroll_into_view_if_needed()
    p.screenshot(path=OUT/(trial+"numbers.png"))
    for width in (320,390,1380):
        p.set_viewport_size(dict(width=width,height=890))
        p.locator("#prompts").scroll_into_view_if_needed()
        assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1"),width
        if width==390:
            p.screenshot(path=OUT/(trial+"narrow.png"))
    p.get_by_role("button",name="Prompt & inputs").click()
    other=doc["order"][doc["order"].index(key)-1]
    if other!=doc["signed"]:
        p.locator(".pick").first.select_option(value=other)
        p.wait_for_url(lambda u:"a="+other in u)
        ready()
        assert query()["b"]==key and query()["faces"]==doc["report"]
        assert p.locator("#sampleNumbers tbody tr").count()==3
        p.get_by_role("button",name="Compare prompts").click()
        assert p.locator("#prompts article").count()==2
        p.locator("#prompts .copyPrompt").last.click()
        assert p.evaluate("navigator.clipboard.readText()")==p.locator("#prompts p").last.text_content()
        assert p.locator("#prompts mark").count()>=1
        p.reload()
        ready()
        assert p.locator(".pictureInputs").count()==2
        assert sources()[-len(expected):]==expected
        assert p.locator("#prompts mark").count()>=1
    assert not failures,failures
    print("Verified",copied)
    ctx.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--browser",required=True)
    cli.add_argument("--trial",default="axis")
    args=cli.parse_args()
    with sync_playwright() as runner:
        browser=runner.chromium.launch(executable_path=args.browser,headless=True)
        try:
            verify(browser,args.trial)
        finally:
            browser.close()
