"""Exercise the pinned frontend offline inside Playwright. No Comfy worker or queue."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse, unquote
from playwright.sync_api import sync_playwright
from cache100 import STORE, read
from wire import compile_flow, numeric
from layout100 import layout
from schema_check import cases

W = STORE / "interfaces"
BASE = "http://127.0.0.1:59201"


def frontend(browser, root):
    reg = read(W / "registry.json")
    page = browser.new_page(
        viewport={"width": 1700, "height": 1080}, device_scale_factor=1
    )
    page.set_default_timeout(12000)
    root = root.resolve()
    errors = []
    calls = []

    def handler(route):
        req = route.request
        url = urlparse(req.url)
        path = unquote(url.path)
        if url.netloc != "127.0.0.1:59201":
            route.abort()
            return
        if path in ("/api/prompt", "/prompt") and req.method == "POST":
            calls.append(path)
            route.abort()
            return
        part = path.removeprefix("/api/")
        if path.startswith("/api/"):
            values = {
                "object_info": reg,
                "users": {"storage": "server", "migrated": True},
                "settings": {
                    "Comfy.TutorialCompleted": True,
                    "Comfy.NewMenu": "Top",
                    "Comfy.UseNewMenu": "Top",
                    "Comfy.Workflow.ShowMissingModelsWarning": False,
                    "Comfy.Workflow.ShowMissingNodesWarning": False,
                },
                "extensions": [],
                "system_stats": {
                    "system": {
                        "os": "posix",
                        "comfyui_version": "0.22.1",
                        "argv": ["main.py", "--cpu"],
                    },
                    "devices": [],
                },
                "features": {},
                "queue": {"queue_running": [], "queue_pending": []},
                "prompt": {"exec_info": {"queue_remaining": 0}},
                "history": {},
                "jobs": {
                    "jobs": [],
                    "pagination": {
                        "offset": 0,
                        "limit": 100,
                        "total": 0,
                        "has_more": False,
                    },
                },
                "global_subgraphs": {},
                "workflow_templates": {},
                "models": [],
                "embeddings": [],
            }
            if part.startswith("userdata/"):
                route.fulfill(status=404, body="")
                return
            route.fulfill(json=values.get(part, []))
            return
        p = (root / (path.lstrip("/") or "index.html")).resolve()
        if p.is_file() and p.is_relative_to(root):
            route.fulfill(path=p)
            return
        route.fulfill(body="", status=404)

    page.route("**/*", handler)
    page.route_web_socket(
        "**/*",
        lambda socket: socket.send(
            json.dumps(
                dict(
                    type="status",
                    data=dict(
                        sid="local", status=dict(exec_info=dict(queue_remaining=0))
                    ),
                )
            )
        ),
    )
    page.on("pageerror", lambda e: errors.append(str(e)[:280]))
    page.on(
        "console",
        lambda msg: (
            print(msg.type, msg.text[:150])
            if msg.type in ("error",) and "404" not in msg.text
            else None
        ),
    )
    page.goto(BASE + "/", wait_until="domcontentloaded")
    try:
        page.wait_for_function(
            "() => !!window.app?.graph && !!window.LiteGraph?.registered_node_types?.['ThrumPlate']"
        )
    except Exception:
        print(
            "boot",
            errors,
            page.locator("body").inner_text()[:250],
            page.evaluate("()=>[!!window.app,!!window.comfyAPI,!!window.LiteGraph]"),
        )
        raise
    return page, errors, calls


def run(page, which, g):
    expected, ids = numeric(g)
    data = page.evaluate(
        """async raw=>{
      const app=window.app
      await app.loadApiJson(raw, 'thrum.json')
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
      const {workflow,output}=await app.graphToPrompt()
      return {workflow,output}
    }""",
        expected,
    )
    ui = layout(data["workflow"], which)
    actual = page.evaluate(
        """async raw=>{
      const app=window.app
      await app.loadGraphData(raw,true,true,'reopened.json')
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
      const {workflow,output}=await app.graphToPrompt()
      return {workflow,output}
    }""",
        ui,
    )
    if which in ("references", "references_turn"):
        page.evaluate("""() => {
            const c=window.app.canvas
            c.ds.scale=0.21
            c.ds.offset[0]=555
            c.ds.offset[1]=616
            c.setDirty(true,true)
        }""")
        page.wait_for_timeout(340)
        page.screenshot(path=str(W / (which + "-canvas.png")))
    for n in actual["workflow"]["nodes"]:
        if (
            n["type"] in ("KSampler", "RandomNoise")
            and n["widgets_values"][1] != "fixed"
        ):
            raise ValueError("Seed not locked after reload")
    dest = W / "browser"
    (W / "workflows").mkdir(exist_ok=True)
    (W / "workflows" / (which + ".json")).write_text(
        json.dumps(ui, indent=2, ensure_ascii=False) + "\n"
    )
    data = actual
    dest.mkdir(exist_ok=True)
    (dest / (which + ".json")).write_text(json.dumps(data, indent=2))
    got = data["output"]
    print(which, len(got), "of", len(expected), "nodes")
    unequal = []
    for k, i in ids.items():
        current = got.get(i, {})
        if (
            current.get("class_type") == "SaveGLB"
            and current["inputs"].get("image") == ""
        ):
            current["inputs"].pop("image")
        if (
            current.get("class_type") != expected[i]["class_type"]
            or current.get("inputs") != expected[i]["inputs"]
        ):
            unequal.append(k)
            print(k, "unexpected", str(current.get("inputs"))[:115])
    return unequal


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--all", action="store_true")
    cli.add_argument(
        "--assets", type=Path, default=W / "ext/comfyui_frontend_package/static"
    )
    a = cli.parse_args()
    with sync_playwright() as pw:
        bins = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(executable_path=str(bins[-1]) if bins else None)
        page, errors, calls = frontend(browser, a.assets)
        diff = []
        for label, g in cases() if a.all else [("references", compile_flow())]:
            diff += run(page, label, g)
        print("page errors", errors[:2], "queued", len(calls))
        browser.close()
        if calls or diff or errors:
            raise SystemExit(1)
