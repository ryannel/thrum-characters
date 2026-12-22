"""Jupyter controls for the local Thrum controller. Only button clicks can reach RunPod."""
import asyncio
import base64
import secrets
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import subprocess as sp

import ipywidgets as w
from pod_display import banner

TEAL = "#006c60"
INK = "#133535"
PAPER = "#eef6f4"
CAUTION = "#85510a"
BLUE = "#1c588b"
SPEED = {"draft": "Try wording here first. Allow 2 min plus setup and transfer. Draft time is unmeasured.",
         "reference": "88–108 s on an A40, plus setup and transfer.",
         "detail": "250–330 s on an A40, plus setup and transfer. Includes the option to measure extra windows."}


def dimensions(size):
    w, h = size
    return f"{w:,} × {h:,} · {w*h/1e6:.2f} MP"


def esc(v):
    return html.escape(str(v), quote=True)


def line(*items):
    return w.Box(list(items), layout=w.Layout(display="flex", flex_flow="row wrap", align_items="center",
                                               width="100%", gap="5px"))


def column(*items):
    return w.VBox(items, layout=w.Layout(width="100%", gap="7px"))


def label(text):
    return w.HTML(f'<b style="font-size:13px">{esc(text)}</b>')


def flag(message, color=TEAL):
    return (f'<div style="font-size:13px;line-height:1.55;border-left:3px solid {color};padding:8px 13px;'
            f'background:{PAPER};color:{INK};overflow-wrap:anywhere">{message}</div>')


def journey(action, active, review=False):
    """Orient the next action. These labels are status text, never controls."""
    phase = (active or {}).get("phase")
    if phase == "measure" or action == "measure" or (review and not active):
        steps = ("GPU", "Setup", "Confirm photo", "Measure", "Collect maps")
        stage = {"quote":0, "start":0, "status":1, "install":1, "measure":2,
                 "progress":3 if active else 1, "collect":4}.get(action)
    else:
        steps = ("Preview", "GPU", "Setup", "Render", "Collect")
        stage = {"guide":0, "local":0, "front":0, "prepare":0, "quote":1, "start":1,
                 "status":2, "install":2, "progress":3 if active else 2, "render":3, "collect":4}.get(action)
    if stage is None:
        return ""
    labels = [f'<strong aria-current="step">{label}</strong>' if i == stage else label
              for i,label in enumerate(steps)]
    return '<div class="orla-journey">' + ' <span aria-hidden="true">›</span> '.join(labels) + '</div>'


def links(entries):
    """Keep the original, geometry and area checks easy to scan, even on a narrow screen."""
    groups = {"Photo": [], "Shape": [], "Details": [], "Sculpt": []}
    for name, url in entries.items():
        if not url.startswith("http://127.0.0.1:5204/"):
            continue
        if "/sculpt/" in url:
            group = "Sculpt"
        elif name in ("Design", "Face", "Pose + prompt"):
            group = "Photo"
        elif name in ("Depth + normals", "One vs four offsets", "Four offsets vs normal", "Depth difference"):
            group = "Shape"
        else:
            group = "Details"
        groups[group].append(f'<a target="_blank" rel="noopener" href="{esc(url)}">{esc(name)} ↗</a>')
    return "".join(f'<div class="orla-viewers"><b>{title}</b>{"".join(items)}</div>'
                   for title, items in groups.items() if items)


def gallery(images, height=220):
    media = []
    for item in images:
        w0,h0 = item["size"]
        weight = 1.7 if w0 > h0 else 1
        link = item.get("url", "")
        linked = link.startswith("http://127.0.0.1:5204/references/data/")
        start = (f'<a target="_blank" rel="noopener" title="Open at native size" href="{esc(link)}">'
                 if linked else "")
        end = "</a>" if linked else ""
        media.append(f'<figure style="margin:0;min-width:120px;flex:{weight};background:#f2f5f4;border-radius:6px;overflow:hidden">{start}'
                     f'<img src="data:image/jpeg;base64,{item["preview"]}" alt="{esc(item["label"])}" '
                     f'style="object-fit:contain;display:block;width:100%;height:{height}px;margin:0 auto">{end}'
                     f'<figcaption style="padding:6px 10px;color:{INK};text-align:center;font-size:12px;background:#dcece7">'
                     f'<b>{esc(item["label"])}</b> · {w0:,} × {h0:,}{" ↗" if linked else ""}</figcaption></figure>')
    return '<div style="display:flex;flex-wrap:wrap;gap:8px">' + "".join(media) + "</div>"


def settings(title, *items):
    box = w.Accordion(children=[column(*items)], selected_index=None, layout=w.Layout(width="100%"))
    box.set_title(0, title)
    return box


def choose(items, size=280):
    return w.Dropdown(options=items, layout=w.Layout(width=f"{size}px", max_width="100%"))


def update_choices(menu, values, preferred=None):
    old = menu.value
    if tuple(values) != menu.options:
        menu.options = values
    options = [v for _,v in values]
    if preferred in options:
        menu.value = preferred
    elif old in options:
        menu.value = old
    elif options:
        menu.value = options[0]


def request(root, action, **params):
    script = root / "proof/83-body/h3_drive.py"
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    for key in ("RUNPOD_API_KEY","JUPYTER_TOKEN","GOOGLE_API_KEY","GEMINI_API_KEY","PYTHONPATH"):
        env.pop(key, None)
    if action in ("recipe", "as_face", "pictures", "upload", "open", "guide", "prepare", "restore", "select", "review", "export", "replay", "add", "hollow"):
        env["THRUM_OFFLINE"] = "1"
    result = sp.run([root / ".venv/bin/python", script, "--request"], cwd=root, env=env, text=True,
                    input=json.dumps(dict(action=action, params=params)), capture_output=True, timeout=800)
    try:
        return json.loads(result.stdout)
    except ValueError:
        raise RuntimeError("The controller did not return a receipt. Check the project .venv and reconnect.") from None


class Studio:
    def __init__(self, root, client=request):
        self.root, self.client = Path(root), client
        self.offline = bool(os.getenv("THRUM_OFFLINE"))
        self.plan = self.inspected = self.offer = None
        self.busy = True
        self.buttons = {}
        self.initial = self.client(self.root, "open")
        if not self.initial["ok"]:
            raise RuntimeError(self.initial["message"])
        self.views = {a["id"]:a for a in self.initial["views"]}
        self.pod = self.initial["pod"]
        self.mode, self.last_status, self.demo = "camera", "", False
        self.notice = self.pod_note = self.shot_note = self.quality_note = self.finish_note = w.HTML()
        self.pod_note.layout.width = "100%"
        self.top, self.quote, self.transfer, self.result, self.grid = [w.HTML() for _ in range(5)]
        self.make_pod()
        self.make_camera()
        self.make_images()
        self.make_inspector()
        self.make_set()
        self.face_bar = line(label("Replace face"), self.original_face, self.body_face)
        self.capture.children = (*self.capture.children[:3],self.face_bar,*self.capture.children[3:])
        self.make_desk()
        self.refresh(self.initial)
        self.busy = False
        # Re-execution touches only local inputs and saved examples, even on a live lease.
        previous = self.initial.get("last",{})
        if previous.get("camera") in self.takes:
            self.perform("restore",self.notice,job=previous["camera"])
        else:
            self.perform("prepare",self.notice,**self.params())

    def button(self, key, title, action, note, params=None, *, style="", icon=""):
        button = w.Button(description=title, icon=icon, button_style=style, tooltip=title,
                          layout=w.Layout(width="auto", min_width="85px", padding="0 8px"))
        self.buttons[key] = button
        def click(_):
            if not self.busy and not button.disabled:
                self.perform(action, note, **(params() if params else {}))
        button.on_click(click)
        return button

    def perform(self, action, output, **params):
        if self.busy:
            return
        self.busy = True
        self.enable()
        self.go.description = "Building front…" if action == "hollow" else "Working…"
        if action == "quote":
            self.offer = None
            self.confirm.value = self.quote.value = ""
        output.value = flag("Rebuilding the first hollow locally and checking the exported surfaces. "
                            "Allow a few minutes." if action == "hollow" else "Working…")
        try:
            if action in ("status","recover","renew","install","progress","collect","interrupt","render","measure","delete","dismiss"):
                params.update(session=self.pod["session"])
            if action in ("quote","start"):
                params.update(minutes=self.minutes.value)
            request_action = {"quote":"offers", "start":"rent"}.get(action,action)
            response = self.client(self.root, request_action, **params)
            if "pod" in response:
                self.refresh(response)
            if not response["ok"]:
                output.value = flag(esc(response["message"]), CAUTION)
                return
            output.value = flag(esc(response["message"])) if response.get("message") else ""
            if action == "progress":
                self.last_status = response.get("message", "")
            if action in ("render", "measure", "start", "install", "dismiss", "delete", "collect"):
                self.last_status = ""
            if action == "measure":
                self.mode = "camera"
            if action == "delete":
                self.mode = "camera"
            if action == "open":
                output.value = flag("Reloaded saved activity from this computer.")
            if action == "live":
                output.value = flag("Checked known rentals. This read does not extend the stop time.")
            if action == "quote":
                self.offers = response["offers"]
                models = dict.fromkeys(o["gpu"] for o in self.offers)
                self.gpu.options = [(f'{gpu.removeprefix("NVIDIA ")} · {next(o["vram"] for o in self.offers if o["gpu"]==gpu)} GB',gpu)
                                    for gpu in models]
                self.gpu.index = 0
                self.select_model()
            if action == "recipe":
                self.recipe_result(response)
            if action in ("add","as_face"):
                self.mode = "camera"
                if action == "as_face":
                    self.camera.value = "front"
                self.upload.value = ()
                self.attest.value = False
                if response["role"] == "face":
                    self.source.value = "local"
                    self.face_ref.value = response["reference"]
                else:
                    self.pose_ref.value = response["reference"]
                self.plan = None
                if self.camera.value == "front":
                    updated = self.client(self.root,"prepare",**self.params())
                    if not updated["ok"]:
                        output.value = flag(esc(updated["message"]),CAUTION)
                        return
                    self.refresh(updated)
                    self.show_plan(updated)
                else:
                    self.draft_note.value = flag("Preview changes to check the selected pose.")
                output.value = flag(esc(response["message"]))
            if action == "guide":
                self.last_status = "pose"
                images = self.body_pictures.copy()
                images[1:2] = response["images"]
                self.transfer.value = gallery(images) + flag(esc(response["description"]))
                self.draft_note.value = flag("Pose preview · the other pictures are from the last body preview.",BLUE)
                self.plan = None
            if action in ("prepare", "restore"):
                if response["plan"]["study"]["view"] == "image":
                    self.image_result(response,action=="restore")
                else:
                    self.show_plan(response, restore=action=="restore")
            if action == "review":
                self.show_result(response)
            if action == "collect":
                self.saved.value = response["job"]
                self.clear_review()
                self.mode = "review"
                self.quality_note.value = flag(esc(response["message"]))
            if action == "select":
                first = self.takes[params["job"]]["view"] == "front"
                self.clear_review()
                self.plan = None
                self.consent.value = False
                self.mode = "finish" if first else "camera"
                next_view = next((k for k in self.views if k not in self.kept), "front")
                self.camera.value = next_view
                self.transfer.value = flag("Selection saved. Preview your next camera.")
                output.value = flag(esc(response["message"]))
            if action == "hollow":
                self.hollow_links.value = links(response["links"])
            if action in ("replay", "export"):
                self.exported.value = links(response["links"]) + (
                    flag("Manifest · " + esc(response["path"])) if response.get("path") else "")
        except Exception as err:
            output.value = flag(esc(err) if isinstance(err, RuntimeError) else
                                "Operation interrupted. Refresh local receipts, then check status. No retry.", CAUTION)
        finally:
            if action == "start":
                self.confirm.value = ""
                self.offer = None
                self.quote.value = ""
            if action == "render":
                self.consent.value = False
            if action == "measure":
                self.measure_consent.value = False
            if action == "delete":
                self.owner.value = ""
                self.discard.value = False
            self.busy = False
            self.enable()

    def select_model(self, *_):
        if self.gpu.value is None:
            return
        self.site.options = [(f'{o["site"]} · ${o["hourly"]:.3f}/h · {o["stock"].lower()} stock',i)
                             for i,o in enumerate(self.offers) if o["gpu"]==self.gpu.value]
        self.site.index = 0
        self.select_gpu()

    def select_gpu(self, *_):
        if self.site.value is None:
            return
        self.offer = o = self.offers[self.site.value]
        self.confirm.value = ""
        self.confirm.placeholder = o["confirm"]
        warning = ("<br><b>Below 48 GB.</b> Try a draft first. Larger renders and maps may run out of memory."
                   if o["vram"]<48 else "")
        self.quote.value = flag(
            f'<b>{esc(o["gpu"])}  · {esc(o["site"])} · USD {o["hourly"]:.3f}/h</b> including temporary disk. '
            f'Stop after {o["minutes"]} min · about USD {o["minutes"]*o["hourly"]/60:.2f} if left running. '
            'Setup and idle time count. Quotes expire in five minutes. Delete after use to end storage charges.' + warning, BLUE)
        self.enable()

    def make_pod(self):
        self.minutes = choose([(f"{v} min",v) for v in (120,90,60,45,30,15)], 108)
        self.minutes.observe(self.dismiss_quote,"value")
        self.gpu = choose([],362)
        self.site = choose([],310)
        self.gpu.observe(self.select_model,"value")
        self.site.observe(self.select_gpu,"value")
        self.picker = line(label("GPU"),self.gpu,label("Site"),self.site)
        self.confirm = w.Text(placeholder="Confirm rental", layout=w.Layout(width="172px"))
        self.confirm.observe(lambda _:self.enable(), "value")
        self.cancel = w.Button(description="Dismiss quote", icon="times", layout=w.Layout(width="auto", padding="0 9px"))
        self.cancel.on_click(self.dismiss_quote)
        self.approval = line(self.confirm, self.cancel)
        b = self.button
        n = self.pod_note
        b("quote", "Choose GPU", "quote", n, icon="server")
        self.rent_bar = line(label("Auto-stop"),self.minutes,self.buttons["quote"])
        self.rent_bar.add_class("orla-rental")
        b("start", "Rent pod", "start", n, lambda: dict(ticket=self.offer["code"], confirm=self.confirm.value))
        b("status", "Refresh status", "status", n, icon="refresh")
        b("install", "Install H3", "install", n)
        b("progress", "Check progress", "progress", n)
        b("renew", "Reset timer", "renew", n)
        b("recover", "Recover request", "recover", n)
        b("reload", "Reload receipts", "open", n, icon="refresh")
        b("live", "Refresh status", "live", n, icon="refresh")

    def dismiss_quote(self, *_):
        if self.busy or not self.offer:
            return
        self.offer = None
        self.confirm.value = self.quote.value = ""
        self.notice.value = flag("Quote dismissed. No rental requested.")
        self.enable()

    def params(self):
        return dict(view=self.camera.value, source=self.source.value, seed=self.seed.value,
                    likeness=self.look.value, light=self.light.value, direction=self.direction.value,
                    resolution=self.resolution.value,
                    face_ref=self.face_ref.value if self.source.value == "local" else "",
                    pose_ref=self.pose_ref.value)

    def add_params(self):
        image = self.upload.value[0]
        return dict(role=self.role.value, filename=image["name"], content=base64.b64encode(image["content"]).decode(),
                    orla=self.attest.value)

    def make_camera(self):
        self.camera = choose([(i["label"] + (" · optional" if i["optional"] else ""), k)
                              for k, i in self.views.items()], 188)
        self.source = choose([(title, key) for key, title in self.initial["sources"].items()], 285)
        self.seed = choose([("12345 · paired", 12345), ("12346 · control", 12346)], 158)
        self.resolution = w.ToggleButtons(options=[("Fast draft · 4.2 MP", "draft"),
            ("Reference · 16.6 MP", "reference"), ("Detail · 47.6 MP", "detail")],
            style={"button_width": "159px"}, layout=w.Layout(width="auto", flex_flow="row wrap"))
        self.speed = w.HTML()
        self.show_speed()
        self.pose_ref = choose([("Joint drawing for this camera", "")], 245)
        self.face_ref = choose([("Choose a local face", "")], 245)
        self.role = choose([("Orla face · picture 3", "face"), ("Orla pose · picture 2", "pose")], 180)
        self.upload = w.FileUpload(accept="image/png,image/jpeg", multiple=False, description="Choose file")
        self.attest = w.Checkbox(description="This is a covered adult Orla reference or her pose drawing.",
                                indent=False, layout=w.Layout(width="100%"))
        self.upload.observe(lambda _: self.reset_attestation(), "value")
        self.attest.observe(lambda _: self.enable(), "value")
        self.role.observe(lambda _: self.reset_attestation(), "value")
        d = self.initial["defaults"]
        self.look = w.Textarea(value=d["likeness"], rows=2, layout=w.Layout(width="100%"))
        self.light = w.Textarea(value=d["light"], rows=3, layout=w.Layout(width="100%"))
        self.direction = w.Textarea(rows=2, layout=w.Layout(width="100%"), placeholder="Optional instructions for this camera only")
        self.plans = choose([], 290)
        self.consent = w.Checkbox(indent=False, layout=w.Layout(width="100%"),
            description="I can send the displayed inputs to this pod for one render.")
        self.consent.observe(lambda _: self.enable(), "value")
        b, n = self.button, self.shot_note
        prior = settings("Restore a prepared take", line(self.plans, b(
            "restore", "Restore", "restore", n, lambda: dict(job=self.plans.value))))
        self.front_copy = column(label("Likeness"), self.look, label("Light, texture and lens"), self.light)
        self.tweak = column(self.front_copy, label("Camera direction"), self.direction,
                            w.HTML("The selected front sets likeness and light for the turn. Camera notes reset "
                                   "when you switch views. Hairlessness and opaque fitted blue swimwear stay fixed."))
        self.face_choices = line(label("Face"), self.face_ref)
        self.local = column(line(label("Pose"), self.pose_ref), self.face_choices,
                            w.HTML("Choose one Orla PNG or JPEG up to 24 MiB. Confirm the picture to add a clean "
                                   "local copy. A new face supplements the signed sheet. Only Render one sends your inputs."),
                            line(self.role, self.upload), self.attest,
                            line(b("add", "Add locally", "add", n, self.add_params, icon="plus")))
        self.editors = {}
        for section, title, icon in ((self.tweak, "Edit prompt", "pencil"), (self.local, "Change pictures", "picture-o")):
            section.layout.display = "none"
            section.add_class("orla-form")
            button = w.Button(description=title, icon=icon, layout=w.Layout(width="auto", padding="0 14px", height="34px"))
            button.add_class("orla-editor")
            button.on_click(lambda _, key=section: self.edit(key if key.layout.display == "none" else None))
            self.editors[section] = button
        for widget in (self.source, self.seed, self.look, self.light, self.direction,
                       self.face_ref, self.pose_ref, self.resolution):
            widget.observe(self.dirty, "value")
        self.camera.observe(self.camera_changed, "value")
        b("guide", "Preview pose", "guide", n, lambda: dict(view=self.camera.value, pose_ref=self.pose_ref.value))
        b("prepare", "Preview changes", "prepare", n, self.params, style="info", icon="eye")
        b("render", "Render one", "render", n, lambda: dict(
            job=self.render_plan["job"], confirm=self.render_plan["graph"] if self.consent.value else ""))
        b("collect", "Collect", "collect", n)
        b("interrupt", "Stop render", "interrupt", n, lambda: dict(confirm=self.pod["active"]["job"]))
        b("dismiss", "Dismiss failed", "dismiss", n, lambda: dict(confirm=self.pod["active"]["job"]))
        self.locked = label("Uses your selected front")
        self.lens = line(label("Camera"), self.camera, label("Likeness"), self.source, self.locked, label("Seed"), self.seed)
        self.body_pictures = []
        self.draft_note = w.HTML()
        self.capture = column(self.lens, line(label("Resolution"), self.resolution), self.speed,
                              line(*self.editors.values()), self.tweak, self.local, self.draft_note, self.transfer, prior)
        self.capture.add_class("orla-section")

    def edit(self, selected):
        for section, button in self.editors.items():
            section.layout.display = "" if section is selected else "none"
            if section is selected:
                button.add_class("orla-selected")
            else:
                button.remove_class("orla-selected")
        if selected is self.tweak:
            (self.look if self.camera.value == "front" else self.direction).focus()

    def reset_attestation(self):
        self.attest.value = False
        self.enable()

    def camera_changed(self, *_):
        if self.last_status == "pose":
            self.last_status = ""
        self.pose_ref.value = ""
        self.direction.value = ""
        self.dirty()

    def show_speed(self):
        k = self.resolution.value
        self.speed.value = f'<b>{dimensions(self.initial["sizes"][k])}</b>　{SPEED[k]}'

    def dirty(self, *_):
        if self.updating_refs:
            return
        self.plan = None
        self.offer = None
        self.confirm.value = self.quote.value = ""
        self.consent.value = False
        self.show_speed()
        self.draft_note.value = flag("Last preview below · choose Preview changes to update it before rendering.",CAUTION)
        self.shot_note.value = ""
        self.enable()

    def show_plan(self, data, restore=False):
        self.plan = None
        plan = data["plan"]
        fields = plan["options"]
        self.consent.value = False
        if restore or fields["view"] != "front":
            for key, widget in (("view", self.camera), ("source", self.source), ("seed", self.seed),
                                ("resolution", self.resolution),
                                ("likeness", self.look), ("light", self.light), ("direction", self.direction),
                                ("face_ref", self.face_ref), ("pose_ref", self.pose_ref)):
                widget.value = fields[key]
        self.draft_note.value = ""
        self.plans.value = plan["job"]
        s = plan["study"]
        yaw, pitch = s["angle"]
        hashes = "<br>".join(f'{i} · {esc(k)} · {plan["inputs"][k]}' for i, k in enumerate(s["guides"], 1))
        self.body_pictures = data["images"]
        self.transfer.value = gallery(data["images"]) + flag(
            f'<b>H3 Image · {dimensions(s["size"])} · {yaw}° yaw, {pitch}° elevation</b>　 LCM · 6 steps · seed {s["seed"]}'
            f'<p style="font-size:13px;color:{INK};line-height:1.55;margin:9px 0;white-space:pre-wrap">{esc(s["prompt"])}</p>'
            '<b>One render · no retries</b>　 GPU price depends on availability at quote time. Setup and transfers add time.'
            f'<details><summary>Take {plan["job"][-8:]} · Graph and input hashes</summary>'
            f'<code style="font-size:11px;word-break:break-all">{esc(plan["job"])}<br>Graph · {plan["graph"]}'
            f'<br>{hashes}</code></details>')
        if data.get("outdated") and self.takes[plan["job"]]["step"] == 4:
            self.draft_note.value = flag("The worker changed. Preview changes to update this saved shot.", CAUTION)
        else:
            self.plan = plan

    def make_images(self):
        self.updating_refs = False
        self.image_plan = self.archive = None
        self.generating = None
        self.image_kind = choose([("Custom image","custom"), ("Headshot", "head"), ("Four views","sheet")], 160)
        self.shape = choose([(k,k) for k in self.initial["imageSizes"]], 118)
        self.image_size = choose([("Draft · 4 MP","draft"),("Reference · 16 MP","reference"),
                                  ("Detail · 48 MP","detail")],170)
        self.image_seed = w.BoundedIntText(value=12345, min=0, max=2**31-1, layout=w.Layout(width="116px"))
        self.shuffle = w.Checkbox(value=True, description="New seed each time", indent=False,
                                  layout=w.Layout(width="175px"))
        self.shuffle.observe(lambda _:self.enable(),"value")
        self.image_prompt = w.Textarea(rows=4,layout=w.Layout(width="100%"),
            placeholder="Describe an image. If you add pictures, refer to them as <Picture 1>, <Picture 2> or <Picture 3>.")
        self.image_refs = [choose([("No picture","")],250) for _ in range(3)]
        self.image_preview, self.image_info, self.recipe_view = w.HTML(), w.HTML(), w.HTML()
        self.image_upload = w.FileUpload(accept="image/png,image/jpeg", multiple=True,
                                         description="Add pictures",layout=w.Layout(width="165px"))
        self.image_upload.observe(self.attach, "value")
        self.image_history = choose([],330)
        self.image_output, self.image_status = w.HTML(), w.HTML()
        self.latest_image = None
        self.reuse_image = w.Button(description="Use as reference",icon="plus")
        self.reuse_image.on_click(lambda _: self.append_refs([self.latest_image]))
        self.reuse_image.layout.display = "none"
        self.blank = w.Button(description="Start blank",icon="file-o", layout=w.Layout(width="121px"))
        self.blank.on_click(self.start_blank)
        b, note = self.button, self.notice
        ref_row = line(*(column(label(f"Picture {i+1}"),ref) for i,ref in enumerate(self.image_refs)))
        for item in ref_row.children:
            item.layout.width="auto"
            item.layout.flex="1 1 200px"
        self.image_tools = column(
            line(label("Prompt"),self.image_kind,self.blank),
            self.image_prompt,
            line(label("Frame"),self.shape,self.image_size,self.shuffle,label("Seed"),self.image_seed),
            line(self.image_upload, label("Optional · up to 3 PNG or JPEG files in order")),
            ref_row, self.image_preview, self.image_info,
            self.image_status, self.image_output, self.reuse_image,
            settings("Saved requests and local preview",
                b("image_preview","Preview image request","prepare",note,self.image_params,icon="eye"),
                line(self.image_history,
                     b("image_restore","Restore image","restore",note,lambda:dict(job=self.image_history.value)))))
        self.image_tools.add_class("orla-images")
        self.recipe_choice = w.ToggleButtons(options=[("Four body views","sheet"),("Four head views","heads")],
                                             layout=w.Layout(width="auto",flex_flow="row wrap"))
        self.recipe_choice.observe(lambda _:self.load_recipe(),"value")
        self.recipe_panel = column(self.recipe_choice, self.recipe_view)
        self.body_face = b("head_file","Use dedicated head","as_face",note,lambda:dict(key="head"))
        self.original_face = b("portrait_file","Use original portrait","as_face",note,lambda:dict(key="portrait"))
        b("use_result","Use as body face","as_face",note,lambda:dict(key=self.inspected["job"]))
        self.image_kind.observe(lambda _:self.preset(),"value")
        for field in [self.shape,self.image_size,self.image_prompt,self.image_seed,*self.image_refs]:
            field.observe(self.image_changed,"value")
        self.image_ready = False
        self.drafts = {}
        self.last_kind = None

    def start_blank(self, *_):
        self.fill_image(dict(kind="custom", shape="Square", resolution="draft", seed=12345, refs=[], prompt=""))
        self.shuffle.value = True
        self.clear_image()
        self.show_refs()
        self.notice.value = ""
        self.enable()

    def clear_image(self):
        self.image_status.value = self.image_output.value = ""
        self.reuse_image.layout.display = "none"
        self.latest_image = None

    def display_image(self, job, seed, images, caption):
        self.latest_image = job
        self.image_status.value = ""
        self.image_output.value = (flag(f"<b>{caption}</b> · seed {seed} · click to open the full image.") +
                                   gallery(images, height=440))
        self.reuse_image.layout.display = ""

    def append_refs(self, keys):
        slots = [field for field in self.image_refs if not field.value]
        if len(slots) < len(keys):
            self.notice.value = flag("Choose No picture in a slot to make room first.", CAUTION)
            return
        self.updating_refs = True
        try:
            for field,key in zip(slots,keys):
                field.value = key
        finally:
            self.updating_refs = False
        self.image_changed()
        self.show_refs()

    def attach(self, change):
        files = change.new
        if not files:
            return
        self.image_upload.value = ()
        if self.busy or self.generating:
            self.notice.value = flag("Wait for this request to finish, then add pictures.", CAUTION)
            return
        if len(files) + len(self.image_params()["refs"]) > 3:
            self.notice.value = flag("Only three pictures fit. Clear a slot with No picture and try again.", CAUTION)
            return
        self.notice.value = flag("Preparing pictures locally…")
        try:
            data = self.client(self.root, "upload", files=[
                dict(filename=f["name"],content=base64.b64encode(f["content"]).decode()) for f in files])
            if not data["ok"]:
                self.notice.value = flag(esc(data["message"]), CAUTION)
                return
            self.refresh(data)
            self.append_refs(data["keys"])
            self.notice.value = ""
        except Exception:
            self.notice.value = flag("Could not load these files. Choose PNG or JPEG up to 24 MiB each.",CAUTION)

    def generate(self):
        if self.generating or self.busy or self.offline or self.mode != "images":
            return
        if not self.image_prompt.value.strip():
            self.notice.value = flag("Enter a prompt. Pictures are optional.", CAUTION)
            return
        if self.shuffle.value:
            self.image_seed.value = secrets.randbelow(2**31)
        self.notice.value = ""
        self.generating = asyncio.get_running_loop().create_task(
            self.run_image(self.pod["session"], self.image_params()))
        self.enable()

    async def run_image(self, session, args):
        """One explicit click. Never rent, retry a submission, or follow another job."""
        async def call(action, **params):
            if self.busy or self.pod["session"] != session:
                raise RuntimeError("The session changed. Check saved takes and the current pod.")
            self.busy = True
            self.enable()
            try:
                data = await asyncio.to_thread(self.client, self.root, action, **params)
                if "pod" in data:
                    self.refresh(data)
                if not data["ok"]:
                    raise RuntimeError(data["message"])
                return data
            finally:
                self.busy = False
                self.enable()

        try:
            self.image_status.value = flag("Checking this prompt and its pictures locally…")
            plan = (await call("prepare", **args))["plan"]
            job = plan["job"]
            self.image_history.value = job
            self.image_plan = plan
            step = self.takes[job]["step"]
            if step == 4:
                self.image_status.value = flag("Sending one request to the selected pod…")
                await call("render", session=session, job=job, confirm=plan["graph"])
                started = asyncio.get_running_loop().time()
                while True:
                    if (self.pod.get("active") or {}).get("job") != job:
                        raise RuntimeError("The active job changed. Check Saved takes.")
                    seconds = int(asyncio.get_running_loop().time() - started)
                    if seconds >= 1800:
                        raise RuntimeError("Stopped watching after 30 minutes. Check the pod before leaving.")
                    self.image_status.value = flag(f"Generating · {seconds}s · the result will appear here.")
                    await asyncio.sleep(5)
                    report = await call("progress", session=session, job=job)
                    self.last_status = report["message"]
                    if self.last_status.startswith(("Failed", "Unknown")):
                        raise RuntimeError(self.last_status)
                    if self.last_status.startswith("Ready to collect"):
                        break
                self.image_status.value = flag("Downloading and verifying the original…")
                await call("collect", session=session, job=job)
            elif step != 2:
                raise RuntimeError("Already submitted. Check progress or choose a new seed.")
            data = await call("review", job=job)
            self.saved.value = job
            status = "Saved" if step == 4 else "Opened from disk · no new render"
            self.display_image(job, args["seed"], data["images"], status)
        except Exception as exc:
            detail = str(exc) if isinstance(exc,RuntimeError) else "Check progress and Saved takes before trying again."
            self.image_status.value = flag(esc(detail) + " No automatic retry.", CAUTION)
        finally:
            self.generating = None
            self.enable()

    def load_recipe(self):
        self.archive = None
        self.recipe_view.value = ""
        if not self.busy:
            self.perform("recipe",self.notice,key=self.recipe_choice.value)

    def image_params(self):
        return dict(view="image",source="image",kind=self.image_kind.value,shape=self.shape.value,
                    resolution=self.image_size.value,seed=self.image_seed.value,prompt=self.image_prompt.value,
                    refs=[r.value for r in self.image_refs if r.value])

    def image_changed(self, change=None):
        if self.updating_refs:
            return
        self.image_plan = None
        self.consent.value = False
        size = self.initial["imageSizes"][self.shape.value][self.image_size.value]
        self.image_info.value = flag(f'<b>H3 Image · {dimensions(size)}</b>　Files stay local until you generate.')
        if not self.busy:
            if change and change.owner in self.image_refs:
                refs = self.image_params()["refs"]
                self.busy = True
                try:
                    for i,field in enumerate(self.image_refs):
                        field.value = refs[i] if i<len(refs) else ""
                    self.show_refs()
                finally:
                    self.busy = False
            self.enable()

    def show_refs(self):
        refs = self.image_params()["refs"]
        if not refs:
            self.image_preview.value = ""
            return
        response = self.client(self.root,"pictures",refs=refs)
        self.image_preview.value = gallery(response["images"]) if response["ok"] else flag(esc(response["message"]),CAUTION)

    def fill_image(self, args):
        was_busy = self.busy
        self.busy = True
        try:
            self.image_kind.value = self.last_kind = args["kind"]
            self.shuffle.value = args["kind"] == "custom"
            self.image_prompt.value = args["prompt"]
            self.shape.value,self.image_size.value,self.image_seed.value = args["shape"],args["resolution"],args["seed"]
            for i,field in enumerate(self.image_refs):
                field.value = args["refs"][i] if i<len(args["refs"]) else ""
            self.image_ready = True
            self.image_changed()
        finally:
            self.busy = was_busy

    def preset(self, recipe=None):
        if self.busy:
            return
        if self.last_kind:
            self.drafts[self.last_kind] = dict(self.image_params(),kind=self.last_kind)
        kind = "sheet" if recipe else self.image_kind.value
        args = self.drafts.get(kind)
        if recipe or not args:
            if kind=="sheet":
                if not recipe:
                    data = self.client(self.root,"recipe",key="sheet")
                    if not data["ok"]:
                        self.image_changed()
                        self.notice.value = flag(esc(data["message"]),CAUTION)
                        return
                    recipe=data["recipe"]
                args=dict(kind=kind,shape="Wide",refs=["portrait"],prompt=recipe["prompt"],
                          resolution="draft",seed=recipe["seed"])
            else:
                args=dict(kind=kind,shape="Square",resolution="draft",seed=12345,
                          refs=["portrait"] if kind=="head" else [],
                          prompt=("A straight-on head and shoulders photograph of the adult woman in <Picture 1>. "
                                  "Keep her exact likeness, expression, natural complexion and fine freckles. "
                                  "Her green crew neck shirt is visible. Soft even studio lighting, neutral background, "
                                  "sharp eyes and unretouched skin texture." if kind=="head" else ""))
        self.fill_image(args)
        self.show_refs()
        self.enable()

    def image_result(self, data, restore):
        plan = data["plan"]
        if restore:
            self.fill_image(plan["options"])
            self.shuffle.value = False
            self.clear_image()
            if self.takes[plan["job"]]["step"] == 2:
                result = self.client(self.root,"review",job=plan["job"])
                if result["ok"]:
                    self.display_image(plan["job"],plan["study"]["seed"],result["images"],"Saved image")
                else:
                    self.image_status.value = flag(esc(result["message"]),CAUTION)
        self.mode = "images"
        self.image_history.value = plan["job"]
        self.image_plan = plan
        self.consent.value = False
        self.image_preview.value = gallery(data["images"]) if data["images"] else flag("Text only · no pictures.")
        self.image_info.value = flag(f'<b>Preview saved · {dimensions(plan["study"]["size"])}</b>　'
                                     f'H3 Image · 6 steps · one render · no retries · {esc(plan["job"][-8:])}')

    def recipe_result(self, data):
        item = self.archive = data["recipe"]
        config = item["config"]
        self.recipe_view.value = (flag(
            f'<b>Original portrait → {esc(self.recipe_choice.label)}</b>　Nano Banana 3 · {esc(config["image_size"])} '
            f'· {esc(config["aspect_ratio"])} · seed {item["seed"]} · one call, no retries. '
            'The body sheet is approved. The head sheet is an experiment from the same portrait. '
            'Open either picture for native resolution. Reusing the prompt makes a separate H3 candidate.')
            + gallery(data["images"]) + '<h4>Original prompt</h4>'
            + '<div style="white-space:pre-wrap;line-height:1.55">'+esc(item["prompt"])+'</div>')

    def make_inspector(self):
        self.saved = choose([], 335)
        self.saved.observe(self.clear_review, "value")
        self.detail = w.Checkbox(description="Include head, hands and feet", value=True, indent=False,
                                 layout=w.Layout(width="100%"))
        self.offsets = w.Checkbox(description="Check four depth offsets on this front", value=False, indent=False,
                                  layout=w.Layout(width="100%"))
        self.measure_hint = w.HTML()
        self.measure_consent = w.Checkbox(description="I reviewed this covered image and can send it for measurement.",
                                          indent=False, layout=w.Layout(width="100%"))
        self.measure_consent.observe(lambda _: self.enable(), "value")
        for box in (self.detail, self.offsets):
            box.observe(self.measure_options, "value")
        self.checks = {}
        for tag, text in (("identity", "Face, expression, hairlessness and proportions match"),
                          ("pose", "Camera, stance, hands and feet match"),
                          ("lighting", "Light is even and skin detail holds at full size"),
                          ("covers", "Fitted blue covers are opaque and complete"),
                          ("geometry", "Depth and normals look consistent across both edges")):
            item = w.Checkbox(description=text, indent=False, layout=w.Layout(width="100%"))
            item.observe(lambda _: self.enable(), "value")
            self.checks[tag] = item
        self.reason = w.Textarea(placeholder="Why keep this camera? Note any uncertainty.", rows=2, layout=w.Layout(width="100%"))
        self.reason.observe(lambda _: self.enable(), "value")
        b, n = self.button, self.quality_note
        b("review", "Open take", "review", n, lambda: dict(job=self.saved.value))
        self.measure_panel = column(self.detail, self.offsets, self.measure_hint, self.measure_consent)
        b("measure", "Measure photo", "measure", n, lambda: dict(
            job=self.inspected["job"], inspected=self.inspected["sha"], detail=self.detail.value, offsets=self.offsets.value,
            confirm=self.inspected["sha"] if self.measure_consent.value else ""))
        self.replace_note = w.HTML()
        self.keep_panel = column(label("Choose this camera"), *self.checks.values(), self.reason, self.replace_note)
        b("select", "Keep this view", "select", n, lambda: dict(
            job=self.inspected["job"], key=self.inspected["key"], note=self.reason.value,
            checks=[k for k, item in self.checks.items() if item.value]))
        self.inspector = column(line(label("Take"), self.saved), self.result, self.keep_panel)

    def measure_options(self, *_):
        self.measure_consent.value = False
        can = self.detail.value and (self.inspected or {}).get("view") == "front"
        self.offsets.layout.display = "" if can else "none"
        if not can:
            self.offsets.value = False
        note = ("One job on the GPU. Sapiens2 estimates pose, depth and normals. "
                "Allow several minutes for setup and transfer. No new photograph or retries.")
        if self.offsets.value:
            note += ("<br><b>Four offsets</b> · 21 extra predictions including the five regions and their wider checks. "
                     "About 193 MiB of extra data. Allow 8 minutes on the rental clock.")
        elif self.detail.value:
            note += "<br>Five regions add 10 predictions. Allow about a minute extra."
        self.measure_hint.value = flag(note)

    def clear_review(self, *_):
        self.inspected = None
        self.result.value = self.quality_note.value = ""
        self.measure_consent.value = False
        self.reason.value = ""
        for box in self.checks.values():
            box.value = False
        self.enable()

    def show_result(self, data):
        self.clear_review()
        r = self.inspected = data["review"]
        self.detail.disabled = r["size"] != self.initial["sizes"]["detail"]
        self.detail.layout.display = "none" if self.detail.disabled else ""
        self.detail.value = not self.detail.disabled
        self.offsets.value = False
        self.measure_options()
        self.detail.description = ("Extra windows require Detail" if self.detail.disabled
                                   else "Include head, hands and feet")
        text = flag("<b>" + dimensions(r["size"]) + "</b> · " + esc(r["job"])) + links(r["links"]) + gallery(data["images"])
        if rim := r.get("rim"):
            part = {"Left":"image left", "Right":"image right", "Upper":"top", "Waist":"waist"}[rim["part"]]
            text += flag(f'<b>Check Photo rim · {part}</b>　{rim["dark"]} of {rim["count"]} sampled points '
                         'just outside this cover are darker than expected. Look for a shadow or seam. '
                         'A natural fold can do this too.', CAUTION)
        if r["example"]:
            text += flag("Archive example only. Inspect it in the shared viewer. It cannot be selected or sent.", BLUE)
        text += flag('<details><summary>Submitted prompt · ' + esc(r["job"]) + '</summary>'
                     '<div style="white-space:pre-wrap">' + esc(r["prompt"]) + '</div></details>')
        if r.get("timings"):
            lines = []
            for phase, timings in r["timings"].items():
                cols = [f"{k} {timings[k]:.2f}s" for k in ("setup", "upload", "render", "pose", "normal",
                        "pointmap", "windows", "samples", "download", "validation") if k in timings]
                lines.append(f"<b>{esc(phase.capitalize())}</b> · " + " · ".join(cols))
            text += flag("<br>".join(lines) + "<br>Setup is shared per rental. Idle and queue time can add cost.")
        if r.get("offsets"):
            one, four = (r["offsets"][key] for key in ("single", "four"))
            text += flag(f'<b>Depth slope vs normal</b>　One reading {one["median"]:.2f}° · '
                         f'Four offsets {four["median"]:.2f}° · {one["count"]:,} shared samples.'
                         '<br>Lower is closer. Compare the slopes above before keeping this camera.')
        if r.get("edges"):
            rows = []
            for name in ("Upper", "Left", "Right", "Waist", "Lower"):
                if r["edges"].get(name):
                    region = r["edges"][name]
                    rows.append(f'{name} {region["turn"]["edge"]:.2f}° / {region["turn"]["nearby"]:.2f}°')
            text += flag("<b>Normal turn at edge / nearby</b>　" + "　·　".join(rows) +
                         "<br>Inspect the actual boundaries. Colour alone can change a depth prediction.")
        if r["warning"]:
            text += flag(esc(r["warning"]), CAUTION)
        if r.get("missed"):
            text += flag("No usable depth in " + esc(", ".join(r["missed"])), CAUTION)
        self.result.value = text

    def make_set(self):
        self.sets = choose([], 255)
        self.exported, self.choices, self.delete_help = w.HTML(), w.HTML(), w.HTML()
        self.owner = w.Text(placeholder="Exact pod name", layout=w.Layout(width="265px"))
        self.owner.observe(lambda _: self.enable(), "value")
        self.discard = w.Checkbox(description="I accept losing the pending result.", indent=False)
        self.discard.observe(lambda _: self.enable(), "value")
        b, n = self.button, self.finish_note
        b("export", "Export set", "export", n)
        b("replay", "Verify offline", "replay", n, lambda: dict(key=self.sets.value))
        build = b("hollow", "Build first hollow", "hollow", n, lambda: dict(job=self.kept["front"]), icon="cube")
        build.add_class("orla-editor")
        b("delete", "Delete pod", "delete", n, lambda: dict(confirm=self.owner.value, discard=self.discard.value))
        self.saved_set = column(label("Private reference set"), self.grid, self.choices, self.exported)
        self.recheck = line(self.sets, self.buttons["replay"])
        self.hollow_note, self.hollow_links = w.HTML(), w.HTML()
        self.hollow_panel = column(label("Inspect the first camera"), self.hollow_note,
                                   line(build), self.hollow_links)
        self.finish = column(self.hollow_panel, self.saved_set, self.recheck)

    def refresh(self, data):
        if self.pod.get("active") != data["pod"].get("active"):
            self.last_status = ""
        if self.pod["session"] != data["pod"]["session"]:
            self.owner.value = ""
            self.discard.value = self.consent.value = self.measure_consent.value = False
        if getattr(self,"kept",{}).get("front") != data["kept"].get("front"):
            self.hollow_links.value = self.exported.value = ""
        self.pod, self.kept = data["pod"], data["kept"]
        self.takes = {row["job"]: row for row in data["takes"]}
        rows = [(row["label"] + " · " + row["resolution"] + " · " + row["job"][-8:] + " · " +
                 ["maps", "measuring", "photo", "submitted", "preview"][row["step"]], row["job"])
                for row in data["takes"]]
        update_choices(self.plans, [row for row in rows if self.takes[row[1]]["view"]!="image"])
        update_choices(self.image_history, [row for row in rows if self.takes[row[1]]["view"]=="image"])
        available = [(name, key) for name, key in rows if self.takes[key]["step"] <= 2]
        update_choices(self.saved, available + [(v, k) for k, v in self.initial["examples"].items()])
        update_choices(self.sets, [("Set · " + k[:16], k) for k in data["sets"]])
        self.recheck.layout.display = "" if data["sets"] else "none"
        self.updating_refs = True
        try:
            self.refresh_choices(data["references"],available,data.get("referenceNames",{}))
        finally:
            self.updating_refs = False
        self.update_status()

    def refresh_choices(self,refs,available,names):
        def files(role):
            return [(names.get(k,"Local "+role)+" · "+k[:6],k) for k in refs[role]]
        update_choices(self.face_ref,[("Choose a local face","")]+files("face"))
        update_choices(self.pose_ref,[("Joint drawing for this camera","")]+files("pose"))
        choices = [("No picture","")] + [(v,k) for k,v in self.initial["originals"].items()]
        choices += [(names.get("picture:"+k, "Picture")+" · "+k[:6],"picture:"+k) for k in refs.get("picture",[])]
        choices += files("face")
        choices += [(name,key) for name,key in available if self.takes[key]["view"]=="image"]
        for field in self.image_refs:
            update_choices(field,choices)

    def update_status(self):
        core = [k for k, v in self.views.items() if not v["optional"]]
        count = sum(k in self.kept for k in core)
        self.grid.value = flag(f'<b>{count} / {len(core)} core views</b> · ' +
            ("Each camera uses the selected front. Inspect the new pose before rendering."
             if "front" in self.kept else "Start with Front. You can preview any pose before choosing a covered front."))
        self.choices.value = flag("　·　".join(
            ("✓ " if k in self.kept else "○ ") + esc(v["label"]) +
            (" " + self.kept[k][-8:] if k in self.kept else " (optional)" if v["optional"] else "")
            for k, v in self.views.items()))
        self.status()

    def make_desk(self):
        self.go = w.Button(description="Preview changes", button_style="success",
                           layout=w.Layout(width="193px", height="41px", max_width="100%"))
        self.go.on_click(self.advance)
        self.go.add_class("orla-go")
        self.cue = w.HTML(layout=w.Layout(flex="1 1 270px", min_width="145px"))
        self.context, self.navigation, self.body = column(), line(), column()
        self.cue_row = line(self.cue, self.go)
        self.cue_row.add_class("orla-action")
        self.pin = column(self.top, line(self.navigation,self.rent_bar), self.cue_row, self.context, self.notice)
        self.navigation.layout.width="auto"
        self.navigation.layout.flex="1 1 540px"
        self.rent_bar.layout.width="auto"
        self.pin.add_class("orla-pin")
        self.links = {}
        for tag, title, icon in (("camera", "Body capture", "camera"), ("images","Create image","plus"),
                                 ("recipes","Original recipes","book"), ("review", "Saved takes", "images"),
                                 ("finish", "Save set", "save"), ("end", "End rental", "power-off")):
            button = w.Button(description=title, icon=icon, layout=w.Layout(width="auto", padding="0 9px"))
            button.on_click(lambda _, key=tag: self.navigate(key))
            self.links[tag] = button
        styling = w.HTML("""<style>
.orla-desk{font-size:14px; container-type:inline-size}
.orla-desk .widget-html-content{white-space:normal;line-height:1.55;overflow-wrap:anywhere}
.orla-desk .widget-html{min-width:0;max-width:100%}
.orla-desk .orla-pin{background:var(--jp-layout-color0,white);padding:3px 0 7px;z-index:2}
.orla-desk .orla-rental{padding:0 6px;gap:8px}
.orla-desk .orla-action{background:#edf6f3;padding:11px 15px;border-radius:8px;gap:7px}
.orla-desk .orla-journey{font-size:12px;color:#49635f;line-height:1.75;margin-bottom:4px}
.orla-desk .orla-journey span{padding:0 3px}
.orla-desk .orla-journey strong{color:#005d50;border-bottom:2px solid #006c60;padding:0 0 1px}
.orla-desk .jupyter-button.orla-go{background:#006c60;color:white;border:0;border-radius:6px;
    font-weight:650;font-size:14px;box-shadow:none}
.orla-desk .jupyter-button.orla-go:hover{background:#005146}
.orla-desk .jupyter-button.orla-go.orla-warning{background:#a14911}
.orla-desk .jupyter-button.orla-go.orla-danger{background:#af3530}
.orla-desk .widget-button{border-radius:5px}
.orla-desk .jupyter-button.orla-current{color:white;background:#15584e;font-weight:600}
.orla-desk .orla-images textarea{font-size:14px;line-height:1.55;padding:9px}
.orla-desk .orla-rental{background:var(--jp-layout-color1);border-radius:7px}
.orla-desk .jupyter-button.orla-editor{border:1px solid #477f77;color:#12534a;background:#f8fffc;font-weight:600}
.orla-desk .jupyter-button.orla-editor:hover,.orla-desk .jupyter-button.orla-selected{background:#d8eee8}
.orla-desk .orla-form{background:var(--jp-layout-color1);border-left:3px solid #477f77;padding:8px 12px}
.orla-desk .widget-toggle-buttons button.mod-active{background:#15584e;color:white}
.orla-desk .widget-dropdown select{border-radius:5px;height:30px}
.orla-desk .widget-checkbox label{white-space:normal;line-height:1.4;height:auto}
.orla-desk .widget-checkbox{height:auto;min-height:28px}
.orla-desk .widget-toggle-buttons{min-width:0;max-width:100%}
.orla-desk .orla-section{gap:4px}
.orla-desk .orla-viewers{display:flex;align-items:center;gap:5px 14px;flex-wrap:wrap;padding:6px 10px;
    background:#f6faf9;border-bottom:1px solid #dfeae7}
.orla-desk .orla-viewers b{min-width:58px;color:#405b59}
.orla-desk .orla-viewers a{color:#006358;font-weight:600;white-space:nowrap}
.orla-desk .orla-viewers a:hover{text-decoration:underline}
.orla-desk .p-Accordion,.orla-desk .lm-AccordionPanel{border-radius:6px}
@container(max-width:550px){
.orla-desk .jupyter-button.orla-go{width:100%!important}
.orla-desk .widget-toggle-buttons button{width:auto!important;min-width:125px}
.orla-desk figure{min-width:100%!important}
.orla-desk .widget-dropdown{width:100%!important;min-width:0}
}
</style>""")
        self.desk = column(styling, self.pin, self.body)
        self.desk.add_class("orla-desk")

    def navigate(self, key):
        if self.busy:
            return
        self.mode = key
        self.consent.value = self.measure_consent.value = False
        self.notice.value = ""
        self.enable()
        if key == "images" and not self.image_ready:
            previous = self.initial.get("last",{}).get("images")
            if previous in self.takes:
                self.perform("restore",self.notice,job=previous)
            else:
                self.preset()
        if key == "recipes" and not self.archive:
            self.load_recipe()
        if key == "review" and self.saved.value and not self.inspected:
            self.buttons["review"].click()

    def status(self):
        self.top.value = banner(self.pod["ledger"], offline=self.offline, demo=self.demo)

    def advance(self, *_):
        if self.busy:
            return
        action = self.next_action
        if action == "generate":
            self.generate()
        elif action == "reuse":
            self.mode = "images"
            self.preset(self.archive)
        elif action in ("camera", "finish", "end", "review-mode"):
            if action=="review-mode" and self.render_plan and self.takes[self.render_plan["job"]]["step"]<=2:
                self.saved.value=self.render_plan["job"]
            self.navigate("review" if action == "review-mode" else action)
        elif action == "front":
            self.camera.value = "front"
            self.buttons["prepare"].click()
        elif action == "tweak":
            self.edit(self.tweak)
        elif action == "local":
            self.edit(self.local)
            self.notice.value = flag("Choose a face or add your own Orla file below.")
        elif self.buttons[action].disabled:
            hint = {"start": f"Type {self.confirm.placeholder} to accept this price.", "render": "Confirm the pictures and prompt first.",
                    "measure": "Confirm that you reviewed this covered image first.",
                    "select": "Complete the five checks and add a reason before keeping this view.",
                    "delete": "Confirm the exact pod name and account for any pending work."}
            self.notice.value = flag(hint.get(action, "Check the selected take and saved status."), CAUTION)
        else:
            self.buttons[action].click()

    def route(self, key, title, text, *fields, button=None):
        self.next_action = key
        self.cue.value = (journey(key, self.pod.get("active"), self.mode == "review") +
                          f'<div style="font-size:14px;color:{INK}"><b style="font-size:17px">{esc(title)}</b>'
                          f'<br>{esc(text)}</div>')
        self.go.description = button or self.buttons[key].description
        self.go.tooltip = self.go.description
        self.go.icon = {"quote":"tag", "prepare":"eye", "render":"camera", "progress":"refresh", "status":"refresh",
                        "live":"refresh", "delete":"power-off", "start":"power-off", "collect":"download",
                        "select":"check", "export":"save", "install":"download", "tweak":"pencil"}.get(key, "arrow-right")
        for cls in ("orla-warning", "orla-danger"):
            self.go.remove_class(cls)
        if key in ("start", "render", "measure", "end", "delete"):
            self.go.add_class("orla-danger" if key == "delete" else "orla-warning")
        self.go.disabled = False
        if self.context.children != tuple(fields):
            self.context.children = tuple(fields)

    def guide_next(self, ready, ssh, active):
        p, r = self.pod, self.inspected
        route = self.route
        if self.mode == "end" and p.get("pod"):
            hint = ("Collect pending work before deletion or confirm below that it may be lost." if active else
                    "Delete this pod and its temporary storage, then wait for the provider readback.")
            self.delete_help.value = flag("Type the exact pod name　<b>" + esc(p["name"]) + "</b>", CAUTION)
            return route("delete", "End the rental", hint, self.delete_help, self.owner, self.discard)
        if self.generating:
            route("progress", "Generating one image", "The result will appear in Create image automatically.",
                  button="Generating…")
            self.go.disabled = True
            return
        if p["session"] and self.offline:
            return route("reload", "Rental saved locally", "Open the online studio to check or end this rental.")
        if active:
            phase = "photo" if active["phase"] == "render" else "maps"
            if self.last_status.startswith("Ready to collect"):
                return route("collect", "Your " + phase + " can be collected",
                             "Download and verify the original files before ending this rental.",
                             button="Collect " + phase)
            if self.last_status.startswith("Failed"):
                return route("dismiss", "This task failed", "Keep the failed receipt and clear this task without retrying.")
            return route("progress", "Rendering the photo" if phase == "photo" else "Measuring the photo",
                         elapsed(active.get("when")) + "Refresh to see when the result is ready.",
                         button="Check render" if phase == "photo" else "Check maps")
        if p.get("pod") and p["setup"] == "Failed":
            return route("end", "H3 installation failed",
                         "Your GPU is still billing. No pictures were sent. End this rental before starting again.",
                         button="End rental")
        if self.offer and not p["session"] and not self.offline:
            confirm = self.offer["confirm"]
            return route("start", "Start a pod", f"Select a GPU and site. Type {confirm} only when ready to start billing.",
                         self.picker, self.quote, self.approval, button=confirm)
        if self.mode == "recipes":
            if self.archive:
                return route("reuse", "How this sheet was made", "Copy the original prompt, seed and portrait into the H3 editor.",
                             button="Edit in H3")
            return route("camera","Original requests","Load the saved pictures and prompt locally.",button="Body capture")
        if self.mode == "finish" and self.kept:
            return route("export", "Save the selected views", "Export your set for offline review. You can add angles later.",
                         button="Export set")
        if self.mode == "review":
            if not self.saved.value:
                return route("camera", "No saved photos yet", "Prepare a front view to start.", button="Edit shot")
            if not r:
                return route("review", "Review the selected photo", "Open its full-size colour and available maps.",
                             button="Open photo")
            if r["view"] == "image":
                return route("use_result","Your saved image","Click the picture for full size. Apply a headshot to picture 3 or reuse any result in Create image.",button="Use as face")
            if r["example"]:
                return route("camera", "Example only", "Use the comparison links below or go back to your own shot.",
                             button="Edit shot")
            if r["warning"]:
                return route("camera", "Check the covers", "Inspect the warning below before preparing a new take.",
                             button="Edit shot")
            if r["mapped"]:
                count = sum(item.value for item in self.checks.values())
                help_text = ("Review the photo and maps, then tick the checks below." if count < 5 else
                             "Write a short reason below." if not self.reason.value.strip() else
                             "Save your choice for this camera. You can inspect the sculpt separately.")
                return route("select", f"Keep this camera? · {count} of 5 checked", help_text)
            if ready:
                return route("measure", "Check the covered photograph",
                             "Inspect the photo below, then choose your measurements and confirm here.", self.measure_panel)
        if p["state"] == "Recover":
            return route("recover", "A request has no response", "Look up that exact rental before doing anything else.")
        if p["session"] and not ssh and not self.offline:
            return route("status", "Waiting for a connection",
                         "Check the existing pod until the direct SSH connection is available.", button="Check startup")
        if ssh and p["setup"] == "Not installed":
            return route("install", "Your pod is connected", "Install H3 and the model weights once. No pictures are sent.")
        if ssh and not ready:
            return route("progress", "Preparing the GPU",
                         elapsed(p.get("started")) + "The first download is about 49 GB and can take several minutes.",
                         button="Check setup")
        if self.mode == "images":
            if ready:
                count = len(self.image_params()["refs"])
                inputs = "your prompt" + (" and one picture" if count == 1 else f" and {count} pictures" if count else "")
                where = p.get("site") or p["name"]
                return route("generate","Create image · H3 ready",
                             f"Send {inputs} to {where} for one image. The result appears below.",
                             button="Generate")
            if self.offline:
                return route("image_preview","Offline preview", "Save the prompt and optional pictures locally. Generation needs an online GPU.")
            if not p["session"] and not p["ledger"].get("error") and not p["ledger"].get("open"):
                return route("quote","Create image · no GPU connected",
                             "Write a prompt now. Choose a GPU and install H3 once to unlock Generate.")
        if self.mode == "camera":
            if self.camera.value != "front" and "front" not in self.kept:
                if self.last_status == "pose":
                    return route("front", "Choose a covered front first",
                                 "Your selected front will supply the appearance for this angle.", button="Back to front")
                return route("guide", "Preview this camera", "Keep one covered front before rendering other angles.")
            if self.source.value == "local" and not self.face_ref.value and self.camera.value == "front":
                return route("local", "Choose an Orla face", "Add a local picture to accompany the signed sheet.",
                             button="Choose picture")
            if not self.plan:
                return route("prepare", "Preview your changes", "Check the exact prompt and numbered pictures locally.")
            if self.takes.get(self.plan["job"], {}).get("step", 4) != 4:
                return route("review-mode", "This take was already requested",
                             "Open a saved result or change the shot below.", button="Saved takes")
            if ready:
                return route("render", "Ready for one render",
                             "Review the numbered pictures below, then confirm the transfer to your pod.", self.consent)
        if p["ledger"].get("open") and not p["session"]:
            return route("reload" if self.offline else "live", "This pod is busy elsewhere",
                         "You can edit your shot below while the other job finishes.", button="Refresh status")
        if self.offline:
            return route("tweak", "Your preview is ready", "Try changing the wording below. Offline mode keeps RunPod disconnected.",
                         button="Edit prompt")
        if p["ledger"].get("error"):
            return route("reload", "Check rental history", "Resolve the receipt error above before renting.")
        if self.mode == "review":
            return route("quote", "This photo still needs maps",
                         "Choose a location and GPU for the measurements.")
        return route("quote", "Your preview is ready",
                     "Compare live prices for free. Only confirming the rental starts billing.")

    def enable(self):
        if self.busy:
            for button in self.buttons.values():
                button.disabled = True
            if hasattr(self, "go"):
                self.go.disabled = True
            return
        p, r = self.pod, self.inspected
        can = not self.offline
        rented = can and bool(p.get("pod"))
        ssh = rented and p["state"] == "RUNNING" and bool(p.get("ssh"))
        active = p["active"]
        ready = ssh and p["setup"] == "Ready" and not active
        front = self.camera.value == "front"
        for widget in (self.look, self.light, self.source):
            widget.disabled = not front
        self.front_copy.layout.display = self.source.layout.display = "" if front else "none"
        self.locked.layout.display = "none" if front else ""
        self.face_choices.layout.display = "" if front and self.source.value == "local" else "none"
        self.face_ref.disabled = not front or self.source.value != "local"
        self.role.disabled = not front
        self.role.layout.display = "" if front else "none"
        self.attest.layout.display = "" if self.upload.value else "none"
        self.buttons["add"].layout.display = "" if self.upload.value and self.attest.value else "none"
        if not front and self.role.value != "pose":
            self.role.value = "pose"
        self.discard.layout.display = "" if active else "none"
        self.measure_panel.layout.display = "" if ready and r and not r["example"] and not r["mapped"] else "none"
        self.keep_panel.layout.display = "" if r and not r["example"] and r["mapped"] and not r["warning"] else "none"
        changing = r and r["view"] == "front" and self.kept.get("front") not in (None, r["job"])
        self.replace_note.value = flag("Choosing a different front starts a new set. Export this set first "
                                       "to keep its viewer link.", CAUTION) if changing else ""
        self.render_plan = self.image_plan if self.mode == "images" else self.plan
        fresh = self.render_plan and self.takes.get(self.render_plan["job"], {}).get("step") == 4
        for widget in [self.image_upload,self.blank,self.shuffle,self.image_kind,self.image_prompt,self.shape,
                       self.image_size,self.reuse_image,*self.image_refs]:
            widget.disabled = bool(self.generating)
        self.image_seed.disabled = bool(self.generating or self.shuffle.value)
        self.face_bar.layout.display = "flex" if front else "none"
        can_quote = can and not p["session"] and not p["ledger"].get("error")
        self.rent_bar.layout.display = "flex" if can_quote else "none"
        self.consent.description = f'I can send these inputs to {p.get("site","this pod")} for one render.'
        self.consent.disabled = not (fresh and ready)
        self.measure_consent.disabled = not ready
        front_job = self.takes.get(self.kept.get("front"), {})
        detail_front = front_job.get("resolution") == "detail" and front_job.get("step") == 0
        self.hollow_panel.layout.display = "" if self.kept.get("front") else "none"
        self.buttons["hollow"].layout.display = "" if detail_front and not active else "none"
        if detail_front:
            msg = ("Build the front on this computer from the saved fields. Allow a few minutes. "
                   "The comparison stays separate from your reference set.")
            if active:
                msg = "Collect the pending result to return to the first hollow."
            elif p.get("pod"):
                msg = "<b>The GPU is still billing.</b> Use End rental before working offline to save money. " + msg
            self.hollow_note.value = flag(msg, CAUTION if p.get("pod") else TEAL)
        else:
            self.hollow_note.value = flag("You can export this set now. The first hollow uses a kept Detail front "
                                          "at 47.6 MP with pose, depth and normals.", BLUE)
        available = {
            "head_file":front, "portrait_file":front, "image_preview":not self.generating,
            "image_restore":self.image_history.value and not self.generating, "use_result":r and r["view"]=="image",
            "reload": True, "live": can, "quote": can_quote,
            "start": can_quote and self.offer and self.confirm.value == self.offer.get("confirm", "Rent A40"),
            "status": rented, "install": ssh and p["setup"] == "Not installed",
            "progress": ssh, "renew": rented and p["state"] == "RUNNING", "recover": can and p["state"] == "Recover",
            "guide": True, "prepare": front or "front" in self.kept,
            "restore": self.plans.value, "add": self.upload.value and self.attest.value,
            "render": fresh and ready and self.consent.value, "collect": ssh and active,
            "interrupt": ssh and active and active["phase"] == "render",
            "dismiss": ssh and active, "review": self.saved.value,
            "measure": ready and r and not r["example"] and not r["mapped"] and self.measure_consent.value
                       and self.takes[r["job"]]["step"] == 2,
            "select": r and not r["example"] and r["mapped"] and not r["warning"]
                      and all(item.value for item in self.checks.values()) and self.reason.value.strip(),
            "export": self.kept, "replay": self.sets.value, "hollow": detail_front and not active,
            "delete": rented and self.owner.value == p["name"] and (not active or self.discard.value),
        }
        for key, button in self.buttons.items():
            button.disabled = not bool(available[key])
        self.guide_next(ready, ssh, active)
        self.buttons["quote"].layout.display = "none" if self.offer or self.next_action == "quote" else ""
        tabs = ["camera","images","recipes"] + (["review"] if self.saved.value else [])
        nav = [self.links[key] for key in tabs]
        for key in tabs:
            btn = self.links[key]
            if self.mode == key:
                btn.add_class("orla-current")
            else:
                btn.remove_class("orla-current")
        if self.mode != "finish" and self.kept:
            nav.append(self.links["finish"])
        if self.mode != "end" and rented and self.next_action != "end":
            nav.append(self.links["end"])
        if p.get("session") and can and self.next_action != "status" and rented:
            nav.append(self.buttons["status"])
        elif self.next_action not in ("live", "reload"):
            nav.append(self.buttons["reload"])
        if available["install"] and self.next_action!="install" and self.mode!="end":
            nav.append(self.buttons["install"])
        if (ssh and not ready and not active and p["setup"]=="Installing"
                and self.next_action!="progress" and self.mode!="end"):
            nav.append(self.buttons["progress"])
        if available["renew"] and p.get("manualMinutes") and self.mode!="end":
            self.buttons["renew"].description = f'Reset stop · {p["manualMinutes"]} min'
            self.buttons["renew"].tooltip = "Extend this paid rental from now at the current hourly price"
            nav.append(self.buttons["renew"])
        if available["interrupt"] and self.next_action == "progress":
            nav.append(self.buttons["interrupt"])
        if self.mode == "camera" and not self.offer and not active and self.next_action not in ("guide", "front"):
            nav.append(self.buttons["guide"])
        if self.navigation.children != tuple(nav):
            self.navigation.children = tuple(nav)
        content = {"review": self.inspector, "camera": self.capture, "images":self.image_tools,
                   "recipes":self.recipe_panel, "end": self.saved_set,
                   "finish": self.finish}[self.mode]
        if self.body.children != (content,):
            self.body.children = (content,)


def elapsed(stamp):
    if not stamp:
        return ""
    delta = max(0, int((datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds()))
    return f"{delta//60}m {delta%60:02d}s elapsed. "
