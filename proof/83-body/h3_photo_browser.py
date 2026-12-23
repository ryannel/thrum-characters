"""Exercise the local front-map controls on the real private previews."""
import argparse
from urllib.parse import parse_qs,urlsplit
from playwright.sync_api import sync_playwright

from h3_photo_maps import OUT, HERE, read, sha

ORIGIN = "http://127.0.0.1:5204"
HOME = OUT/"screens"


def loaded(page):
    page.wait_for_function("document.body.dataset.ready==='true' || !document.querySelector('#error').hidden")
    if page.locator("#error").is_visible():
        raise ValueError(page.locator("#error").inner_text())
    page.wait_for_function("!document.querySelector('#copy').disabled")


def state(page):
    return {k:v[0] for k,v in parse_qs(urlsplit(page.url).query).items()}


def check(browser):
    home = read(HERE/"photo-front.json")
    data = OUT/"front"/home["keys"]["maps"][:16]
    pins = read(data/"readme.json")["files"]
    ctx = browser.new_context(viewport=dict(width=1380,height=934),accept_downloads=True)
    # Isolate tests from the user's clipboard. Verify the string handed to it.
    ctx.add_init_script("""Object.defineProperty(navigator,'clipboard',{value:{
        writeText:async text=>{window.pendingCopy=text}
    }})""")
    ctx.route("**/*",lambda route:route.continue_() if route.request.url.startswith(ORIGIN+"/") else route.abort())
    p = ctx.new_page()
    failures = []
    p.on("pageerror",lambda e:failures.append(str(e)))
    p.on("response",lambda r:failures.append(str(r.status)+" "+r.url) if r.status>=400 else None)
    p.set_default_timeout(20000)
    start = ORIGIN+"/references/?fields="+home["menu"]
    p.goto(start)
    loaded(p)
    def click(name):
        p.get_by_role("button",name=name,exact=True).click()
        loaded(p)
    if state(p).get("l")!="normal" or state(p).get("r")!="depth":
        raise ValueError("Missing complete entry comparison")
    p.locator("#openLibrary").click()
    dest = p.get_by_role("link",name="Orla · Front maps").get_attribute("href")
    if dest!="?fields="+home["menu"]:
        raise ValueError("Missing or stale library entry")
    p.keyboard.press("Escape")
    for i,signal in enumerate(("normal","depth")):
        with p.expect_download() as trigger:
            p.locator("#cards .line a").nth(i).click()
        file = trigger.value
        if sha(file.path())!=pins[signal+"16.png"]:
            raise ValueError("Viewer exported a preview or a different build")
        print("Verified",file.suggested_filename,flush=True)
    for width in (390,834,1380):
        p.set_viewport_size(dict(width=width,height=934))
        p.goto(start)
        loaded(p)
        if p.locator("#cards .line a:visible").count()!=2:
            raise ValueError("Missing native downloads at "+str(width))
        if p.evaluate("document.documentElement.scrollWidth>window.innerWidth"):
            raise ValueError("Controls overflow the window at "+str(width))
        p.screenshot(path=HOME/("body-"+str(width)+".png"),full_page=True)
        if p.locator("#cards .line select:visible").evaluate_all(
                "list=>list.some(e=>e.clientWidth<100)"):
            raise ValueError("Unreadable selectors at "+str(width))
        click("Other hand")
        click("Photo + normals")
        click("Inspect a pixel")
        screen = p.locator("canvas").nth(1)
        screen.click()
        p.wait_for_function("""[...document.querySelectorAll('#cards .windows')].every(
            t=>!t.hidden && t.textContent.includes(' mm'))""")
        mark = state(p)
        if p.locator("#cards i:visible").count()!=2:
            raise ValueError("Missing matched point")
        reading = p.locator("#cards .windows").first.inner_text()
        p.locator("#note").fill("Check this finger")
        p.locator("#cause").fill("Possible contact")
        click("Check slopes")
        click("Copy link")
        url = p.evaluate("window.pendingCopy")
        if url!=p.url or "fields=" in url:
            raise ValueError("Copy the expanded build and camera")
        p.goto(url)
        p.reload()
        loaded(p)
        p.wait_for_function("text=>document.querySelector('#cards .windows').textContent===text",arg=reading)
        if (p.locator("#note").input_value()!="Check this finger" or
                p.locator("#cause").input_value()!="Possible contact"):
            raise ValueError("Lost annotation")
        with p.expect_navigation():
            p.locator("select.pick").first.select_option(home["keys"]["body"])
        loaded(p)
        current = state(p)
        if (current.get("a")!=home["keys"]["body"] or current.get("b")!=home["keys"]["maps"]
                or any(current.get(k)!=mark.get(k) for k in ("region","mx","my","on")) or
                current.get("l")!="normal" or current.get("r")!="slope"):
            raise ValueError("Changing stage moved the point or layers")
        p.screenshot(path=HOME/("restored-"+str(width)+".png"),full_page=True)
        click("Clear mark")
        click("Differences")
        click("Method")
        if not p.locator("#prompts").is_visible() or state(p).get("r")!="agreement":
            raise ValueError("Missing processing information")
        print("Verified",width,"px",flush=True)
    if failures:
        raise ValueError(failures)
    print("Verified both downloads, library, three widths, pixel, note, link, reload, stages and method")
    ctx.close()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser",default=None)
    args = cli.parse_args()
    HOME.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser)
        check(browser)
        browser.close()
