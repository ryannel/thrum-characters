"""Study 100 adapter. No pose-dependent lens refits, no inference calls."""

from dataclasses import dataclass
import numpy as np
from face_angles import observed, recorded
from cache100 import verify, proof
from inspection.plane import Plane


@dataclass(frozen=True)
class Exposure:
    action: str
    bearing: str
    camera: object
    plane: Plane
    rgb: np.ndarray
    anchor: np.ndarray
    marks: object
    source: str
    split: str
    residual: float
    profile: int


def sources(actions, records="angles", *, reserve=False, angles=None):
    spec, data, cams = recorded(records)
    for k in actions:
        for n, row in observed(records, k, angles, check=reserve).items():
            cam = cams[n]
            origin = cam.project(data["limit"][[474, 493]].mean(0))[:2]
            pitch = row["pitch"]
            if verify(row["key"])["sha"] != row["sha"]:
                raise ValueError("Reference changed")
            marks = None
            profile = 0
            if n in ("left", "right"):
                profile = -1 if n == "left" else 1
                center = origin + [-profile * 19.0 / pitch, 7.5 / pitch]
            else:
                marks = np.array(row["marks"])
                center = marks[[61, 291, 13, 14]].mean(0)
            plane = Plane(center, pitch, (600, 400), 0.16)
            rgb = plane.photo(np.asarray(proof(row["key"])), np.array(row["warp"]))
            yield Exposure(
                k,
                n,
                cam,
                plane,
                rgb,
                plane.uv(origin),
                None if marks is None else plane.uv(marks),
                row["sha"],
                "reserved" if reserve else "fit",
                float(row["residual_px"][0]) * pitch,
                profile,
            )
