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
        p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('° from prediction')")
        angle = p.locator("#cards .windows").nth(1).inner_text()
        click("Copy link")
        url = p.evaluate("window.pendingCopy")
        if url!=p.url or "fields=" in url:
            raise ValueError("Copy the expanded build and camera")
        p.goto(url)
        p.reload()
        loaded(p)
        p.wait_for_function("text=>document.querySelector('#cards .windows').textContent===text",arg=reading)
        p.wait_for_function("text=>document.querySelectorAll('#cards .windows')[1].textContent===text",arg=angle)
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
    # A stable diagnostic link, with the same marked crossing the user can inspect.
    p.goto(start+"&native=1&x=0.28624467&X=0.28624467&y=-0.09671385&Y=-0.09671385"
           "&z=2.1&Z=2.1&mx=5240&my=3460&on=b&l=normal&r=slope")
    loaded(p)
    p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('18.34°')")
    p.wait_for_function("document.querySelectorAll('#cards .windows')[0].textContent.includes('130.726 mm')")
    p.screenshot(path=HOME/"finger.png",full_page=True)
    click("Both maps")
    p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('130.726 mm')")
    click("Differences")
    p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('18.34°')")
    for stage in ("fixed","prior","joined","body"):
        with p.expect_navigation():
            p.locator("select.pick").nth(1).select_option(home["keys"][stage])
        loaded(p)
        p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('° from prediction')")
    # Foreground with only one derivative axis and a true gap are distinct.
    p.goto(start+"&region=Face&mx=2801&my=359&on=a&l=normal&r=agreement")
    loaded(p)
    p.wait_for_function("document.querySelectorAll('#cards .windows')[0].textContent.includes(' mm')")
    p.wait_for_function("document.querySelectorAll('#cards .windows')[1].textContent.includes('Missing neighbour')")
    p.goto(start+"&region=Hand&mx=491&my=3485&on=a&l=normal&r=slope")
    loaded(p)
    p.wait_for_function("""[...document.querySelectorAll('#cards .windows')].every(
        t=>!t.hidden && t.textContent==='Outside the silhouette')""")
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
