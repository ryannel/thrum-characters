"""Execute the clean template in its isolated IPython kernel. Save no outputs."""
import os
from pathlib import Path
import sys

from nbclient import NotebookClient
import nbformat
from traitlets.config import Config


def check(template):
    if os.environ.get("THRUM_OFFLINE") != "1":
        raise RuntimeError("Run ./notebook orla --check")
    before = template.read_bytes()
    book = nbformat.reads(before.decode(), as_version=4)
    nbformat.validate(book)
    if "widgets" in book.metadata or any(c.get("outputs") or c.get("execution_count") for c in book.cells):
        raise ValueError("Keep the template free of private outputs, state and execution history")
    book.cells.append(nbformat.v4.new_code_cell("""
assert Path(sys.prefix).resolve() == (root / ".cache/body83/jupyter/venv").resolve()
assert orla.offline and orla.plan, orla.shot_note.value
assert orla.plan["study"]["guides"] == ["signed.png", "pose.png", "detail.png"]
assert orla.plan["study"]["size"] == [1664, 2496]
assert orla.plan["study"]["sampler"] == "lcm"
assert orla.plan["study"]["prompt"].count("fully opaque") >= 2
assert orla.next_action in ("tweak", "reload")
from orla_studio import journey
assert 'Render' in journey('quote', None)
assert 'Render' not in journey('quote', None, review=True)
assert 'Collect maps' in journey('quote', None, review=True)
assert 'Render' in journey('progress', {'phase':'render'}, review=True)
assert 'Render' not in journey('progress', {'phase':'measure'})
assert not journey('delete', None)
assert len(orla.views) == 12
assert not any(k in os.environ for k in ("RUNPOD_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"))
assert all(orla.buttons[k].disabled for k in (
    "quote", "start", "status", "renew", "install", "render", "measure", "delete", "select"))
expected = orla.plan["job"]
old = orla.plan
for preset, dims in (("reference", [3328, 4992]), ("detail", [5632, 8448]), ("draft", [1664, 2496])):
    orla.offer = {"code": "offline-test"}
    orla.confirm.value = "Rent A40"
    orla.consent.value = True
    orla.resolution.value = preset
    assert orla.plan is None and orla.offer is None and not orla.confirm.value and not orla.consent.value
    orla.buttons["prepare"].click()
    assert orla.plan["study"]["size"] == dims
    assert orla.plan["inputs"] == old["inputs"]
    for k in ("seed", "guides", "prompt"):
        assert orla.plan["study"][k] == old["study"][k]
orla.look.value += " Keep the same smile."
assert orla.plan is None and orla.buttons["render"].disabled
orla.buttons["restore"].click()
assert orla.plan["job"] == expected
orla.camera.value = "right"
orla.buttons["guide"].click()
assert "image right" in orla.transfer.value and orla.plan is None
# A second notebook instance must reconstruct both previews from local files.
from orla_studio import Studio
copy = Studio(root)
assert copy.plan["job"] == expected
copy.navigate("images")
copy.image_kind.value = "custom"
copy.image_prompt.value = "A landscape of a small island."
copy.go.click()
assert copy.image_plan and not copy.image_plan["inputs"], copy.notice.value
copy.image_kind.value = "head"
copy.go.click()
assert copy.image_plan["study"]["guides"] == ["ref1.png"]
copy.navigate("camera")
copy.body_face.click()
assert copy.plan and "Dedicated head" in copy.transfer.value
again = Studio(root)
assert again.plan == copy.plan
again.navigate("images")
assert again.image_plan == copy.image_plan, again.notice.value
again.navigate("camera")
assert "Dedicated head" in again.transfer.value
from widget_checks import simulate, SimulatedClient
simulate(orla)
play = Studio(root)
fake = SimulatedClient(play)
fake.pod.update(pod="fixture",name="demo",state="RUNNING",ssh=True,session="simulated",setup="Ready")
fake.ready_steps = 1
play.refresh(fake.data)
play.navigate("images")
play.blank.click()
assert play.shuffle.value and not play.image_params()["refs"]
play.image_refs[0].value = "portrait"
play.image_prompt.value = "A photo of <Picture 1> in a garden."
assert play.next_action == "generate"
play.go.click()
play.go.click()
await play.generating
assert play.latest_image and "Simulation only" in play.image_output.value, play.image_status.value
assert fake.image["study"]["guides"] == ["ref1.png"]
play.blank.click()
assert not play.image_output.value
play.buttons["image_restore"].click()
assert "Saved image" in play.image_output.value and not play.shuffle.value, play.notice.value
play.go.click()
await play.generating
assert "Opened from disk" in play.image_output.value
assert sum(action == "render" for action,_ in fake.calls) == 1
fake.fallback = True
play.image_prompt.value = "Try another composition."
play.go.click()
await play.generating
assert "Failed" in play.image_status.value
assert sum(action == "render" for action,_ in fake.calls) == 2
assert sum(action == "collect" for action,_ in fake.calls) == 1
print("Verified isolated kernel, signed inputs, three resolutions, restore, offline controls and simulated clicks.")
"""))
    try:
        config = Config()
        config.KernelManager.transport_encryption = "auto"
        NotebookClient(book, kernel_name="python3", timeout=180, config=config).execute()
    except Exception as error:
        # A failing Jupyter execution can contain rich private outputs.
        raise SystemExit("Offline kernel check failed. " + str(error)[-650:]) from None
    if not any("application/vnd.jupyter.widget-view+json" in out.get("data", {})
               for cell in book.cells for out in cell.get("outputs", [])):
        raise ValueError("The kernel did not display the studio")
    if template.read_bytes() != before:
        raise ValueError("Execution modified the tracked template")
    print(book.cells[-1].outputs[-1].text.strip())


if __name__ == "__main__":
    check(Path(sys.argv[1]))
