"""An editable, repeatable Comfy canvas for the compiled graph."""

from collections import defaultdict
import uuid
from fields100 import VIEWS


def layout(doc, name):
    nodes = {n["title"]: n for n in doc["nodes"]}
    doc["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, "thrum/100/" + name))
    doc["groups"] = []
    panels = defaultdict(list)
    palette = {
        "ref": "#4d728c",
        "edit": "#71609b",
        "fields": "#32867c",
        "volume": "#987340",
        "shape": "#887053",
    }
    labels = {
        "ref": "01   /   Krea 2      ·      References",
        "edit": "02   /   MiniMax H3      ·      Studio cameras",
        "fields": "03   /   Sapiens2      ·      Full frames",
        "volume": "04   /   TRELLIS.2      ·      Framing and occupancy",
        "shape": "05   /   Shape      ·      Geometry only",
    }

    def place(panel, key, x, y, title, w=320, h=0):
        if key not in nodes:
            return
        n = nodes.pop(key)
        n["pos"] = [x, y]
        n["size"] = [max(w, n["size"][0]), max(h, n["size"][1])]
        n["title"] = title
        if n["type"] in ("KSampler", "RandomNoise"):
            if (
                n["widgets_values"][1] != "randomize"
                and n["widgets_values"][1] != "fixed"
            ):
                raise ValueError("Check seed control")
            n["widgets_values"][1] = "fixed"
            if "widgets_values_named" in n:
                n["widgets_values_named"]["control_after_generate"] = "fixed"
        if n["type"] in (
            "ThrumPlate",
            "ThrumFields",
            "Trellis2Conditioning",
            "SaveGLB",
        ):
            n["color"] = palette[panel]
        panels[panel].append(n)

    place("ref", "krea_clip", -2110, 180, "Krea · Qwen 3 VL", 365)
    place("ref", "krea_base", -2110, 360, "Krea 2 Turbo", 365)
    place("ref", "krea_vae", -2110, 540, "Krea · Wan 2.1 VAE", 365)
    for i, (tag, title) in enumerate(
        zip(("body", "portrait", "profile"), ("Build", "Face", "Profile"))
    ):
        prefix = "krea_" + tag
        y = i * 472
        place("ref", prefix + "_positive", -1650, y, title + " · Text", 440, 210)
        place("ref", prefix + "_negative", -1650, y + 298, "Unconditional", 212)
        place("ref", prefix + "_latent", -1135, y + 35, "Size", 278)
        place("ref", prefix + "_sampler", -795, y + 15, "Krea · " + title, 290)
        place("ref", prefix + "_decode", -795, y + 355, "Decode with Wan", 290)
        place("ref", tag, -422, y, "Picture " + str(i + 1) + " · " + title, 320, 376)
    place("edit", "h3_clip", 0, 0, "MiniMax · Qwen 3 VL", 425)
    place("edit", "h3_vae", 0, 210, "MiniMax · H3 Image VAE", 425)
    place("edit", "h3_base", 0, 375, "MiniMax · H3 Image", 425)
    place("edit", "h3_algorithm", 0, 554, "LCM", 425)
    place("edit", "h3_schedule", 0, 745, "Six steps", 425)
    place("edit", "h3_noise", 0, 945, "Fixed noise", 425)
    turn = "left" in nodes
    replay = "saved_front" in nodes
    for i, k in enumerate(VIEWS if turn else ("front",)):
        title = {
            "front": "Front",
            "rear": "Back",
            "left45": "Front left",
            "left": "Left",
            "left135": "Back left",
            "right135": "Back right",
            "right": "Right",
            "right45": "Front right",
            "high": "High",
            "low": "Low",
        }[k]
        y = 0 if i == 0 else 1160 + ((i - 1) % 5) * 536
        x = 510 if i <= 5 else 2410
        if replay:
            x = (i // 5) * 830
            y = (i % 5) * 490
        prefix = "h3_" + k
        place("edit", "saved_" + k, x, y, title + " · Archived", 350, 380)
        place(
            "edit",
            prefix + "_condition",
            x,
            y,
            title + " · References and camera",
            545,
            460 if i else 685,
        )
        place("edit", prefix + "_guide", x + 610, y, title + " · Guide", 248)
        place("edit", prefix + "_sampler", x + 934, y, title + " · Sample", 280)
        place("edit", prefix + "_decode", x + 610, y + 270, title + " · Decode H3", 248)
        place(
            "edit",
            k,
            x + (410 if replay else 1300),
            y,
            title + " · Cache RGB",
            350,
            399,
        )
    x = 4460 if turn and not replay else (1800 if replay else 2320)
    place("fields", "fields", x, 0, "Sapiens2 · Pose, normals and XYZ", 428, 256)
    place("volume", "matte_net", x, 450, "BiRefNet · Foreground", 372)
    place("volume", "foreground", x + 450, 445, "Full-frame mask")
    place("volume", "crop", x + 860, 346, "Square crop · 3D only")
    place("volume", "dino", x + 860, 626, "DINOv3")
    place("volume", "embedding", x + 1250, 362, "TRELLIS.2 · Image features")
    place("volume", "tr_model", x, 748, "TRELLIS.2 · Diffusion", 372)
    place("volume", "tr_vae", x, 940, "TRELLIS.2 · Shape VAE", 372)
    place("volume", "structure_cfg", x + 450, 770, "Structure · CFG")
    place("volume", "structure_gain", x + 860, 824, "Structure · Rescale")
    place("volume", "structure_schedule", x + 1250, 824, "Structure · Sigma shift")
    place("volume", "grid", x + 1250, 645, "Empty structure")
    place("volume", "structure", x + 1640, 390, "Sample structure")
    place("volume", "voxels", x + 1640, 823, "Decode occupancy")
    x += 2125
    place("shape", "shape_cfg", x, 845, "Shape · CFG")
    place("shape", "shape_gain", x + 422, 845, "Shape · Rescale")
    place("shape", "shape_inputs", x, 391, "Shape · Sparse coordinates")
    place("shape", "shape", x + 422, 391, "Sample shape")
    place("shape", "mesh", x + 826, 391, "Decode shape")
    place("shape", "save_mesh", x + 826, 636, "Export volume · GLB", 370, 361)
    if nodes:
        raise ValueError(list(nodes))
    for k, items in panels.items():
        start = [min(n["pos"][i] for n in items) for i in [0, 1]]
        end = [max(n["pos"][i] + n["size"][i] for n in items) for i in [0, 1]]
        doc["groups"].append(
            dict(
                id=len(doc["groups"]) + 1,
                title=labels[k],
                bounding=[
                    start[0] - 34,
                    start[1] - 94,
                    end[0] - start[0] + 68,
                    end[1] - start[1] + 126,
                ],
                color=palette[k],
                font_size=28,
                flags={},
            )
        )
    doc["extra"]["ds"] = dict(scale=0.36, offset=[495 if "ref" in panels else 100, 200])
    return doc
