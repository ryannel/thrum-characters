"""Jupyter controls for the local Thrum controller. Only button clicks can reach RunPod."""
import base64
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


def gallery(images):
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
                     f'style="object-fit:contain;display:block;width:100%;height:220px;margin:0 auto">{end}'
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
    if action in ("open", "guide", "prepare", "restore", "select", "review", "export", "replay", "add", "hollow"):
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
        self.make_inspector()
        self.make_set()
        self.make_desk()
        self.refresh(self.initial)
        self.busy = False
        # Re-execution touches only local inputs and saved examples, even on a live lease.
        self.perform("prepare", self.shot_note, **self.params())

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
            response = self.client(self.root, action, **params)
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
            if action in ("render", "measure"):
                self.mode = "camera"
            if action == "delete":
                self.mode = "camera"
            if action == "open":
                output.value = flag("Reloaded saved activity from this computer.")
            if action == "live":
                output.value = flag("Checked known rentals. This read does not extend the stop time.")
            if action == "quote":
                self.offer = response["quote"]
                rate = self.offer["hourly"]
                minutes = self.offer.get("minutes", 120)
                self.confirm.placeholder = self.offer.get("confirm", "Rent A40")
                self.quote.value = flag(
                    f'<b>Secure {esc(self.offer.get("label", "A40"))} · {esc(self.offer.get("site", "CA-MTL-1"))} '
                    f'· USD {rate:.3f}/h</b> including disk. Server stop in {minutes} min '
                    f'≈ USD {minutes*rate/60:.2f}. Session limit USD {self.offer["cap"]:.2f}. '
                    'Setup and idle time count. Quote expires in five minutes.', BLUE)
            if action == "add":
                self.upload.value = ()
                self.attest.value = False
                if response["role"] == "face":
                    self.source.value = "local"
                    self.face_ref.value = response["reference"]
                else:
                    self.pose_ref.value = response["reference"]
                self.transfer.value = gallery(response["images"])
                self.plan = None
                output.value = flag(esc(response["message"]))
            if action == "guide":
                self.last_status = "pose"
                self.transfer.value = gallery(response["images"]) + flag(esc(response["description"]))
                self.plan = None
            if action in ("prepare", "restore"):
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

    def make_pod(self):
        self.confirm = w.Text(placeholder="Confirm rental", layout=w.Layout(width="172px"))
        self.confirm.observe(lambda _:self.enable(), "value")
        self.cancel = w.Button(description="Dismiss quote", icon="times", layout=w.Layout(width="auto", padding="0 9px"))
        self.cancel.on_click(self.dismiss_quote)
        self.approval = line(self.confirm, self.cancel)
        b = self.button
        n = self.pod_note
        b("quote", "Get live quote", "quote", n, icon="tag")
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
        return dict(role=self.role.value, content=base64.b64encode(image["content"]).decode(),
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
            description="I can send this prompt and these Orla pictures to Montréal for one render.")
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
            job=self.plan["job"], confirm=self.plan["graph"] if self.consent.value else ""))
        b("collect", "Collect", "collect", n)
        b("interrupt", "Stop render", "interrupt", n, lambda: dict(confirm=self.pod["active"]["job"]))
        b("dismiss", "Dismiss failed", "dismiss", n, lambda: dict(confirm=self.pod["active"]["job"]))
        self.locked = label("Uses your selected front")
        self.lens = line(label("Camera"), self.camera, label("Likeness"), self.source, self.locked, label("Seed"), self.seed)
        self.capture = column(self.lens, line(label("Resolution"), self.resolution), self.speed,
                              line(*self.editors.values()), self.tweak, self.local, self.transfer, prior)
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
        self.plan = None
        self.offer = None
        self.confirm.value = self.quote.value = ""
        self.consent.value = False
        self.show_speed()
        self.transfer.value = flag("Choose Preview changes above to see the exact pictures and prompt.")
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
        self.plans.value = plan["job"]
        s = plan["study"]
        yaw, pitch = s["angle"]
        hashes = "<br>".join(f'{i} · {esc(k)} · {plan["inputs"][k]}' for i, k in enumerate(s["guides"], 1))
        self.transfer.value = gallery(data["images"]) + flag(
            f'<b>H3 Image · {dimensions(s["size"])} · {yaw}° yaw, {pitch}° elevation</b>　 LCM · 6 steps · seed {s["seed"]}'
            f'<p style="font-size:13px;color:{INK};line-height:1.55;margin:9px 0;white-space:pre-wrap">{esc(s["prompt"])}</p>'
            '<b>One render · no retries</b>　 GPU price depends on availability at quote time. Setup and transfers add time.'
            f'<details><summary>Take {plan["job"][-8:]} · Graph and input hashes</summary>'
            f'<code style="font-size:11px;word-break:break-all">{esc(plan["job"])}<br>Graph · {plan["graph"]}'
            f'<br>{hashes}</code></details>')
        self.plan = plan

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
        if r["missed"]:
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
        update_choices(self.plans, rows)
        available = [(name, key) for name, key in rows if self.takes[key]["step"] <= 2]
        update_choices(self.saved, available + [(v, k) for k, v in self.initial["examples"].items()])
        update_choices(self.sets, [("Set · " + k[:16], k) for k in data["sets"]])
        self.recheck.layout.display = "" if data["sets"] else "none"
        refs = data["references"]
        update_choices(self.face_ref, [("Choose a local face", "")] + [("Orla · " + k[:16], k) for k in refs["face"]])
        update_choices(self.pose_ref, [("Joint drawing for this camera", "")] +
                       [("Local pose · " + k[:16], k) for k in refs["pose"]])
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
        self.pin = column(self.top, self.cue_row, self.context, self.notice, self.navigation)
        self.pin.add_class("orla-pin")
        self.links = {}
        for tag, title, icon in (("camera", "Edit shot", "camera"), ("review", "Saved takes", "images"),
                                 ("finish", "Save set", "save"), ("end", "End rental", "power-off")):
            button = w.Button(description=title, icon=icon, layout=w.Layout(width="auto", padding="0 9px"))
            button.on_click(lambda _, key=tag: self.navigate(key))
            self.links[tag] = button
        styling = w.HTML("""<style>
.orla-desk{font-size:14px; container-type:inline-size}
.orla-desk .widget-html-content{white-space:normal;line-height:1.55;overflow-wrap:anywhere}
.orla-desk .widget-html{min-width:0;max-width:100%}
.orla-desk .orla-pin{background:var(--jp-layout-color0,white);padding:3px 0 7px;z-index:2}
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
        self.notice.value = ""
        self.enable()
        if key == "review" and self.saved.value and not self.inspected:
            self.buttons["review"].click()

    def status(self):
        self.top.value = banner(self.pod["ledger"], offline=self.offline, demo=self.demo)

    def advance(self, *_):
        if self.busy:
            return
        action = self.next_action
        if action in ("camera", "finish", "end", "review-mode"):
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
        if self.mode == "finish" and self.kept:
            return route("export", "Save the selected views", "Export your set for offline review. You can add angles later.",
                         button="Export set")
        if self.mode == "review":
            if not self.saved.value:
                return route("camera", "No saved photos yet", "Prepare a front view to start.", button="Edit shot")
            if not r:
                return route("review", "Review the selected photo", "Open its full-size colour and available maps.",
                             button="Open photo")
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
        if not p["eligible"]:
            return route("tweak", "Preview locally", f'Check the rental receipts and available ${p["cap"]:.2f} session budget.',
                         button="Edit prompt")
        if self.offer:
            confirm = self.offer.get("confirm", "Rent A40")
            return route("start", "Approve the " + self.offer.get("label", "A40") + " rental",
                         f"Type {confirm} below and click the button to start billing.", self.quote, self.approval, button=confirm)
        if self.mode == "review":
            return route("quote", "This photo still needs maps",
                         "To measure the saved photo, check the available Canadian GPU price and prepare the pod.")
        return route("quote", "Your preview is ready",
                     "Edit your shot below or get a free GPU quote. Billing starts only when you confirm a rental.")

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
        fresh = self.plan and self.takes.get(self.plan["job"], {}).get("step") == 4
        can_quote = can and p["eligible"] and not p["session"]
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
        nav = []
        if self.mode != "camera" and self.next_action != "camera":
            nav.append(self.links["camera"])
        if self.mode != "review" and self.saved.value and self.next_action != "review-mode":
            nav.append(self.links["review"])
        if self.mode != "finish" and self.kept:
            nav.append(self.links["finish"])
        if self.mode != "end" and rented and self.next_action != "end":
            nav.append(self.links["end"])
        if p.get("session") and can and self.next_action != "status" and rented:
            nav.append(self.buttons["status"])
        elif self.next_action not in ("live", "reload"):
            nav.append(self.buttons["reload"])
        if available["interrupt"] and self.next_action == "progress":
            nav.append(self.buttons["interrupt"])
        if self.mode == "camera" and not self.offer and not active and self.next_action not in ("guide", "front"):
            nav.append(self.buttons["guide"])
        if self.navigation.children != tuple(nav):
            self.navigation.children = tuple(nav)
        content = {"review": self.inspector, "camera": self.capture, "end": self.saved_set,
                   "finish": self.finish}[self.mode]
        if self.body.children != (content,):
            self.body.children = (content,)


def elapsed(stamp):
    if not stamp:
        return ""
    delta = max(0, int((datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds()))
    return f"{delta//60}m {delta%60:02d}s elapsed. "
