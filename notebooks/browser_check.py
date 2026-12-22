"""Offline smoke test against a real JupyterLab, isolated kernel, Chrome and local viewer."""
import json
import os
import re
from pathlib import Path
from startup import write
import subprocess as sp
import sys
import tempfile
import time

from playwright.sync_api import sync_playwright, expect

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / ".cache/body83/jupyter/proof"
VIEWER = "http://127.0.0.1:5204/references/"


def exercise(page, origin, external=False):
    target = "Elsewhere.ipynb" if external else "Demo.ipynb"
    page.goto(origin + "lab/tree/" + target)
    title = "Other job" if external else "Simulated rental"
    first = page.locator(".jp-Notebook:visible .jp-MarkdownCell:visible").filter(has_text=title).first
    first.wait_for(timeout=25000)
    first.click()
    page.locator(".lm-MenuBar-itemLabel:visible", has_text="Run").first.click()
    page.locator(".lm-Menu-itemLabel:visible", has_text="Run All Cells").first.click()
    desk = page.locator(".orla-desk:visible").first
    go = desk.locator(".orla-go")
    desk.wait_for(timeout=60000)

    def verify(text, filename):
        print("Checking", text, flush=True)
        expect(go).to_have_text(text, timeout=30000)
        stage = {"Choose GPU":"GPU", "Rent A40":"GPU", "Rent A100":"GPU",
                 "Preview changes":"Preview", "Check startup":"Setup", "Install H3":"Setup", "Check setup":"Setup",
                 "Render one":"Render", "Check render":"Render", "Collect photo":"Collect",
                 "Measure photo":"Confirm photo", "Check maps":"Measure", "Collect maps":"Collect maps"}.get(text)
        if stage:
            expect(desk.locator('.orla-journey [aria-current="step"]')).to_have_text(stage)
        expect(desk.get_by_text("Operation interrupted.", exact=False)).to_have_count(0)
        page.screenshot(path=OUT / (filename + ".png"))

    if external:
        verify("Refresh status", "external")
        expect(desk.get_by_text("Busy elsewhere · read only")).to_be_visible()
        assert not desk.locator("button:visible", has_text="End rental").count()
        return
    verify("Choose GPU", "online")
    expect(desk.get_by_text("GPU price depends on availability", exact=False).first).to_be_visible()
    desk.locator(".orla-editor", has_text="Edit prompt").click()
    expect(desk.locator("textarea:visible")).to_have_count(3)
    page.screenshot(path=OUT / "editing.png")
    desk.locator(".orla-editor", has_text="Edit prompt").click()
    active_sidebar = page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab.lm-mod-current:visible").first
    active_sidebar.click()
    page.set_viewport_size(dict(width=490, height=920))
    expect(desk).to_have_css("display", "flex")
    page.screenshot(path=OUT / "compact.png")
    page.set_viewport_size(dict(width=1420, height=1370))
    page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab:visible").first.click()
    go.click()
    verify("Rent A40", "quote")
    gpu = desk.locator("select:visible").filter(has=page.locator("option",has_text="A40")).first
    gpu.select_option(index=1)
    expect(go).to_have_text("Rent A100")
    gpu.select_option(index=0)
    expect(go).to_have_text("Rent A40")
    desk.locator("input[placeholder='Rent A40']").fill("Rent A40")
    desk.locator("button:visible", has_text="Dismiss quote").click()
    expect(go).to_have_text("Choose GPU")
    desk.get_by_text("Quote dismissed.", exact=False).first.wait_for()
    go.click()
    expect(go).to_have_text("Rent A40")
    expect(desk.locator("input[placeholder='Rent A40']")).to_have_value("")
    desk.locator("input[placeholder='Rent A40']").fill("Rent A40")
    go.click()
    verify("Check startup", "startup")
    assert desk.locator("button:visible", has_text="End rental").count()
    go.click()
    verify("Install H3", "install")
    go.click()
    verify("Check setup", "installing")
    go.click()
    desk.get_by_text("2 of 3 model files verified", exact=False).first.wait_for()
    verify("Check setup", "progress")
    go.click()
    verify("Render one", "ready")
    desk.locator('input[type="checkbox"]:visible').first.check()
    go.click()
    verify("Check render", "rendering")
    if desk.locator("button:visible", has_text="Saved takes").count():
        desk.locator("button:visible", has_text="Saved takes").click()
        desk.get_by_text("Archive example only.", exact=False).first.wait_for(timeout=30000)
        verify("Check render", "while-reviewing")
    go.click()
    verify("Collect photo", "collect")
    go.click()
    verify("Open photo", "collected")
    go.click()
    verify("Measure photo", "measure")
    options = desk.locator('input[type="checkbox"]:visible')
    expect(options).to_have_count(1)
    desk.locator("select:visible").first.select_option(label="Front · detail · 01234567 · photo")
    expect(go).to_have_text("Open photo")
    go.click()
    expect(go).to_have_text("Measure photo")
    expect(options).to_have_count(3)
    options.nth(2).check()
    options.nth(1).check()
    expect(options.nth(2)).not_to_be_checked()
    desk.get_by_text("193 MiB", exact=False).first.wait_for()
    page.screenshot(path=OUT / "measure-offsets.png")
    page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab.lm-mod-current:visible").first.click()
    page.set_viewport_size(dict(width=490, height=920))
    expect(desk.get_by_text("Check four depth offsets on this front", exact=False)).to_be_visible()
    expect(go).to_be_in_viewport()
    assert desk.evaluate("el => el.scrollWidth <= el.clientWidth + 2")
    page.screenshot(path=OUT / "narrow-measure.png")
    page.set_viewport_size(dict(width=1420, height=1370))
    page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab:visible").first.click()
    options.nth(2).check()
    go.click()
    verify("Check maps", "measuring")
    go.click()
    verify("Collect maps", "collect-maps")
    go.click()
    verify("Open photo", "maps-saved")
    go.click()
    verify("Keep this view", "mapped")
    desk.get_by_text("Four offsets 3.00", exact=False).first.wait_for()
    expect(desk.get_by_text("0 of 5 checked", exact=False)).to_be_visible()
    expect(options).to_have_count(5)
    for box in options.all():
        box.check()
    expect(desk.get_by_text("Write a short reason below.", exact=False)).to_be_visible()
    desk.locator("textarea:visible").fill("Simulation only")
    expect(desk.get_by_text("5 of 5 checked", exact=False)).to_be_visible()
    go.click()
    verify("Export set", "saved-front")
    expect(desk.get_by_text("Kept Front for this reference set.", exact=False)).to_be_visible()
    desk.locator("button:visible", has_text="Build first hollow").click()
    desk.get_by_text("Compare face",exact=False).first.wait_for()
    desk.locator("button:visible",has_text="Create image").first.click()
    edit = desk.locator(".orla-images")
    edit.get_by_text("Start blank",exact=True).click()
    expect(edit.locator("textarea")).to_have_value("")
    expect(edit.locator("img")).to_have_count(0)
    edit.locator("textarea").fill("A studio portrait of a fictional adult in a green sweater.")
    verify("Generate","playground")
    go.click()
    expect(go).to_have_text("Generating…")
    expect(edit.get_by_text("Simulation only · original portrait")).to_be_visible(timeout=30000)
    verify("Generate","generated")
    desk.locator("button:visible", has_text="End rental").click()
    verify("Delete pod", "end")
    desk.locator("input[placeholder='Exact pod name']").fill("orla-demo")
    go.click()
    desk.get_by_text("Deletion verified.", exact=False).first.wait_for()
    page.screenshot(path=OUT / "deleted.png")
    verify("Preview changes", "closed")
    go.click()
    verify("Choose GPU", "new-camera")
    go.click()
    verify("Rent A100", "fallback")
    desk.locator("input[placeholder='Rent A100']").fill("Rent A40")
    go.click()
    desk.get_by_text("Type Rent A100 to accept this price.", exact=True).first.wait_for()
    assert not desk.locator("button:visible", has_text="End rental").count()
    desk.locator("input[placeholder='Rent A100']").fill("Rent A100")
    go.click()
    expect(go).to_have_text("Check startup")
    go.click()
    expect(go).to_have_text("Install H3")
    go.click()
    expect(go).to_have_text("Check setup")
    go.click()
    verify("End rental", "setup-failed")
    expect(desk.get_by_text("H3 installation failed", exact=True)).to_be_visible()
    go.click()
    expect(go).to_have_text("Delete pod")
    desk.locator("input[placeholder='Exact pod name']").fill("orla-demo")
    go.click()
    desk.get_by_text("Deletion verified.", exact=False).first.wait_for()


def inspect(browser, redirect, origin):
    context = browser.new_context(viewport=dict(width=1420, height=1370))
    allowed = (origin, "http://127.0.0.1:5204/", "file://", "data:", "blob:")
    context.route("**/*", lambda r: r.continue_() if r.request.url.startswith(allowed) else r.abort())
    page = context.new_page()
    page.set_default_timeout(12000)
    step = "opening JupyterLab"
    try:
        # Use Jupyter's own private redirect. No authentication value in a command, test log or screenshot.
        page.goto(redirect.as_uri())
        page.locator("h1:visible", has_text="H3 Image studio").first.wait_for(timeout=20000)
        page.locator("body").get_by_text("Open the controls", exact=False).first.wait_for()
        page.screenshot(path=OUT / "start.png")
        step = "simulating the rental flow"
        exercise(page, origin)
        step = "showing a busy geometry pod"
        exercise(page, origin, external=True)
        page.goto(origin + "lab/tree/Orla%20Studio.ipynb")
        page.locator(".jp-Notebook:visible").get_by_text("Open the controls", exact=False).first.wait_for()
        page.locator(".jp-Notebook:visible .jp-MarkdownCell").first.click()
        step = "running the template"
        page.locator(".lm-MenuBar-itemLabel:visible", has_text="Run").first.click()
        page.locator(".lm-Menu-itemLabel:visible", has_text="Run All Cells").first.click()
        page.locator(".orla-action:visible").first.wait_for(timeout=45000)
        step = "checking ordered reference previews"
        studio = page.locator(".orla-desk:visible").first
        controls = studio.locator("select:visible")
        assert controls.nth(0).locator("option").count() == 12
        assert controls.nth(1).locator("option").count() == 4
        pictures = studio.locator("figure:visible img")
        expect(pictures).to_have_count(3)
        assert [p.get_attribute("alt") for p in pictures.all()] == [
            "1 · Approved sheet", "2 · Pose + camera", "3 · Native crop"]
        assert pictures.evaluate_all("a => a.every(i => i.complete && i.naturalWidth)")
        expect(studio.locator("button:visible:disabled")).to_have_count(0)
        page.screenshot(path=OUT / "compose.png")
        for i, size in enumerate(((3061, 1312), (1024, 1536), (256, 256))):
            step = f"opening the original for picture {i+1}"
            with page.expect_popup() as popup:
                pictures.nth(i).click()
            original = popup.value
            original.locator("img").wait_for()
            assert tuple(original.locator("img").evaluate("i => [i.naturalWidth, i.naturalHeight]")) == size
            original.close()
        step = "checking original recipes and image editor"
        studio.locator("button:visible",has_text="Original recipes").click()
        studio.get_by_text("Original prompt",exact=True).first.wait_for()
        expect(pictures).to_have_count(2)
        page.screenshot(path=OUT/"recipes.png")
        studio.locator(".orla-go",has_text="Edit in H3").click()
        prompt = studio.locator(".orla-images textarea:visible")
        expect(prompt).to_have_value(re.compile("Photorealistic character design sheet"))
        expect(pictures).to_have_count(1)
        studio.locator(".orla-go").click()
        studio.get_by_text("Preview saved ·",exact=False).first.wait_for()
        page.screenshot(path=OUT/"image.png")
        prompt.fill("A test of the same clothed adult character in the park.")
        studio.locator("button:visible",has_text="Body capture").first.click()
        expect(pictures).to_have_count(3)
        studio.locator("button:visible",has_text="Create image").first.click()
        expect(prompt).to_have_value("A test of the same clothed adult character in the park.")
        expect(pictures).to_have_count(1)
        step = "uploading a headshot to the custom image editor"
        edit = studio.locator(".orla-images")
        with page.expect_file_chooser() as picker:
            edit.get_by_text("Add pictures",exact=False).first.click()
        picker.value.set_files(HERE.parent/"sources/orla/concept.png")
        edit.locator("select").filter(has=page.locator("option",has_text="concept.png")).first.wait_for()
        studio.locator(".orla-go",has_text="Preview image request").click()
        edit.get_by_text("Preview saved ·",exact=False).first.wait_for()
        expect(pictures).to_have_count(2)
        studio.locator("button:visible",has_text="Body capture").first.click()
        step = "using a dedicated reference without leaving body capture"
        studio.locator("button:visible",has_text="Use dedicated head").click()
        expect(pictures.nth(2)).to_have_attribute("alt","3 · Dedicated head",timeout=30000)
        page.screenshot(path=OUT/"replacement.png")
        step = "checking resolution controls"
        for name, dims in (("Reference · 16.6 MP", "3,328 × 4,992"),
                           ("Detail · 47.6 MP", "5,632 × 8,448"),
                           ("Fast draft · 4.2 MP", "1,664 × 2,496")):
            studio.locator("button:visible", has_text=name).first.click()
            expect(pictures).to_have_count(3)
            studio.locator("button.orla-go", has_text="Preview changes").click()
            expect(pictures).to_have_count(3, timeout=30000)
            studio.get_by_text("H3 Image · " + dims, exact=False).first.wait_for()
            if name.startswith("Detail"):
                page.screenshot(path=OUT / "detail.png")
        step = "changing the appearance inputs"
        controls.nth(1).select_option(index=1)
        studio.locator("button.orla-go", has_text="Preview changes").click()
        expect(pictures).to_have_count(2, timeout=30000)
        studio.locator(".orla-section").get_by_text("Edit prompt", exact=True).first.click()
        studio.locator("textarea:visible").first.fill("Keep her exact warm smile and proportions.")
        expect(pictures).to_have_count(2)
        studio.locator(".orla-section").get_by_text("Edit prompt", exact=True).first.click()
        step = "adding an approved Orla detail locally"
        # Reuse the exact signed crop from this disposable run. No arbitrary files or provider calls.
        sandbox = HERE.parent / ".cache/body83" / os.environ["THRUM_NOTEBOOK_FIXTURE"]
        crop = next(sandbox.glob("takes/drive_front_*/inputs/detail.png"))
        photos = studio.locator(".orla-editor", has_text="Change pictures")
        photos.click()
        local = studio.locator(".orla-form:visible")
        with page.expect_file_chooser() as picker:
            local.get_by_text("Choose file", exact=False).first.click()
        picker.value.set_files(crop)
        attest = local.locator('input[type="checkbox"]:visible')
        expect(attest).to_be_visible()
        expect(local.locator("button:visible", has_text="Add locally")).to_have_count(0)
        attest.check()
        step = "confirming the signed crop locally"
        local.locator("button:visible", has_text="Add locally").click()
        studio.get_by_text("Saved only on this computer", exact=False).first.wait_for()
        step = "checking the consented picture and edited prompt"
        expect(pictures).to_have_count(3, timeout=30000)
        expect(pictures.nth(2)).to_have_attribute("alt", "3 · Local Orla face")
        studio.get_by_text("Keep her exact warm smile", exact=False).first.wait_for()
        page.screenshot(path=OUT / "local.png")
        photos.click()
        controls.nth(0).select_option(index=2)
        studio.locator("button.orla-go", has_text="Preview pose").click()
        expect(pictures).to_have_count(3, timeout=30000)
        studio.get_by_text("A strict profile facing image left", exact=False).wait_for()
        page.screenshot(path=OUT / "pose.png")
        step = "reviewing a saved example"
        if studio.locator("button:visible", has_text="Saved takes").count():
            studio.locator("button:visible", has_text="Saved takes").click()
            studio.get_by_text("Archive example only.", exact=False).first.wait_for()
            page.screenshot(path=OUT / "review.png")
            link = studio.get_by_role("link", name="Pose + prompt", exact=False)
            assert link.get_attribute("href").startswith(VIEWER)
            step = "opening the shared reference viewer"
            with page.expect_popup() as popup:
                link.click()
            compare = popup.value
            compare.wait_for_selector("body[data-ready=true]", timeout=30000)
            compare.wait_for_function("""() => {
                let pictures = [...document.querySelectorAll('.pictureInputs img')];
                return pictures.length && pictures.every(i => i.complete && i.naturalWidth);
            }""")
            compare.screenshot(path=OUT / "viewer.png")
            compare.close()
            for label, file, selector in (("One vs four offsets", "slopes", "body[data-ready=true]"),
                                          ("Photo rim", "photo-rim", "body[data-ready=true]"),
                                          ("Depth difference", "depth-change", "body[data-ready=true]"),
                                          ("Cover edges", "cover-edges", "#desk[aria-busy=false]"),
                                          ("Compare hollows", "hollows", "#desk[aria-busy=false]")):
                # Optional private studies appear only if their reviewed files are installed.
                study = studio.get_by_role("link", name=label, exact=False)
                if not study.count():
                    continue
                step = "opening " + label
                url = study.get_attribute("href")
                assert url.startswith("http://127.0.0.1:5204/")
                with page.expect_popup() as popup:
                    study.click()
                compare = popup.value
                compare.wait_for_selector(selector, timeout=30000)
                assert not compare.locator("#error").is_visible()
                if file == "hollows":
                    assert "run=confirm" in compare.url and "versus=joint" in compare.url
                elif file == "photo-rim":
                    assert "r=nearNormal" in compare.url and "z=12" in compare.url
                    expect(studio).to_contain_text("86 of 232 sampled points")
                elif file == "cover-edges":
                    assert "run=confirm" in compare.url and "region=torso" in compare.url
                    compare.locator("#area").click()
                    expect(compare.locator(".coverCheck")).to_contain_text("9.0° / 2.7°")
                elif file == "depth-change":
                    assert "l=matchedGap" in compare.url and "r=matchedGap" in compare.url
                    expect(compare.locator("#topic")).to_contain_text("13.0%")
                    compare.get_by_role("button", name="Resize effect", exact=True).click()
                    expect(compare.locator("#topic")).to_contain_text("Two resize paths")
                    compare.get_by_role("button", name="Matched grid", exact=True).click()
                    expect(compare.locator("#topic")).to_contain_text("13.0%")
                else:
                    assert "geometry=" in compare.url and "l=slope" in compare.url and "r=slope" in compare.url
                compare.screenshot(path=OUT / (file + ".png"))
                compare.close()
        print("Verified JupyterLab in Chrome. Private screenshots in", OUT)
    except Exception as error:
        if page.url.startswith(origin) and "token=" not in page.url:
            page.screenshot(path=OUT / "failed.png")
        raise SystemExit(f"Chrome check failed while {step} ({type(error).__name__}).") from None
    finally:
        context.close()


def run(command):
    if os.getenv("THRUM_OFFLINE") != "1":
        raise RuntimeError("Run ./notebook orla --browser-check")
    OUT.mkdir(exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        work = Path(tmp)
        write(work / "Orla Studio.ipynb")
        for filename, external in (("Demo.ipynb", False), ("Elsewhere.ipynb", True)):
            demo = json.loads((HERE / "Orla.ipynb").read_bytes())
            title = "Other job" if external else "Simulated rental"
            demo["cells"][0]["source"][0] = f"# Orla · {title}\n"
            source = demo["cells"][1]["source"]
            source.insert(-1, f"from widget_checks import SimulatedClient\nsimulation = SimulatedClient(orla, external={external})\n")
            (work / filename).write_text(json.dumps(demo))
        command = ["--ServerApp.root_dir=" + tmp if c.startswith("--ServerApp.root_dir=") else c for c in command]
        port = next(c.split("=")[1] for c in command if c.startswith("--ServerApp.port="))
        env = dict(os.environ, JUPYTERLAB_WORKSPACES_DIR=str(work / ".spaces"),
                   JUPYTER_RUNTIME_DIR=str(work / ".run"))
        # Inspect only the absence of startup diagnostics. Never echo the server login.
        log = tempfile.TemporaryFile()
        process = sp.Popen([*command, "--no-browser"], cwd=work, env=env, stdout=log, stderr=log)
        try:
            redirect = work / ".run" / f"jpserver-{process.pid}-open.html"
            for _ in range(240):
                if redirect.is_file():
                    break
                if process.poll() is not None:
                    raise SystemExit("Local JupyterLab exited during startup. Check the port and kernel install.")
                time.sleep(.125)
            if not redirect.is_file():
                raise SystemExit("Jupyter did not create its private local login.")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True,
                    args=["--disable-background-networking", "--disable-component-update", "--no-first-run"])
                try:
                    inspect(browser, redirect, "http://127.0.0.1:" + port + "/")
                finally:
                    browser.close()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=45)
            log.seek(0)
            if b"Fail to get yarn configuration" in log.read():
                raise SystemExit("Jupyter attempted to use an incompatible Node installation.")
            log.close()


if __name__ == "__main__":
    run(sys.argv[1:])
