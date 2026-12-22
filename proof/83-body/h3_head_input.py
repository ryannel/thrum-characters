"""Same approved body panel and joint drawing, replacing only the face input and prompt."""
import argparse
import hashlib
from pathlib import Path

from PIL import Image

from h3_framed import h3, HOME, Front, read, graph_hash
from h3_panel import PANEL, ORIGINAL, PNG_PANEL, Single, TAKES as BASE

HEAD = "34966a420e22b5c97c76579de52cab224b2a7462fd2070109a7623003c928424"
BOX = (0, 0, 1530, 2624)
PIXELS = "29037c3014123af90aa04cc66106f07b23acfdef7efc6cf7ae3069807a0c2c7a"
FILE = "bea7a9b88b037bb453b60b74965cf45cf1a730e14f1cdb049f8adbf5992de5b7"
DATA = "orla-flush.json"


class HeadInput(Single):
    GUIDES = ("panel.png", "pose.png", "head.png")

    @property
    def INPUTS(self):
        return dict(zip(self.GUIDES, (PNG_PANEL, self.POSE, FILE), strict=True))

    def specification(self):
        return dict(Front.specification(self), panelBox=list(PANEL), panelPixels=ORIGINAL,
                    faceSheet=HEAD, faceBox=list(BOX), facePixels=PIXELS)

    def inputs(self):
        body, pose, _ = BASE["panel"].inputs()
        reviews = HOME.parents[1] / "references82"
        source = reviews / "inputs/orla/face-sheet/portrait/image.png"
        front = reviews / "review" / (FILE + ".png")
        if source.is_symlink() or front.is_symlink() or h3.digest(source) != HEAD or h3.digest(front) != FILE:
            raise ValueError("Check the proposed head sheet and its unscaled first view")
        with Image.open(source) as sheet, Image.open(front) as face:
            pixels = sheet.crop(BOX).convert("RGB")
            if (pixels.size != face.size or face.mode != "RGB" or pixels.tobytes() != face.tobytes()
                    or hashlib.sha256(face.tobytes()).hexdigest() != PIXELS):
                raise ValueError("Changed head panel")
        path = HOME / ("inputs-" + self.NAME) / "head.png"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as out:
                out.write(front.read_bytes())
        if path.is_symlink() or h3.digest(path) != FILE:
            raise ValueError("Check head file")
        return [body, pose, path]

    def plan(self):
        spec = Front.plan(self)
        base = BASE["panel"]
        graph = read(HOME / base.NAME / "graph.json")
        if graph_hash(graph) != base.GRAPH:
            raise ValueError("Restore the three-picture control")
        graph["LoadImage.2"]["inputs"]["image"] = self.GUIDES[2]
        graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"] = self.PROMPT
        graph["SaveImage.0"]["inputs"]["filename_prefix"] = self.NAME
        if graph_hash(graph) != self.GRAPH:
            raise ValueError("Check head input graph")
        for file in ("h3_exposure.py", "h3_focus.py", "orla-panel.json", "h3_panel.py", DATA, "h3_head_input.py"):
            spec["files"][file] = h3.digest(h3.HERE / file)
        return spec


record = read(Path(__file__).with_name(DATA))
if hashlib.sha256(record["prompt"].encode()).hexdigest() != record["textHash"]:
    raise ValueError("Changed prompt")
JOB = HeadInput(record["name"], record["graph"], record["prompt"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--render", action="store_true")
    action.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.render:
        JOB.submit()
    elif args.plan:
        print(JOB.plan())
    else:
        print("Verified", JOB.NAME, JOB.check(HOME / JOB.NAME)["sha256"])
