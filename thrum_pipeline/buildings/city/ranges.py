"""Find the exact index ranges for swapping shells inside an unchanged material batch.

Read both binaries, check each face in output order and keep a small address table.
The renderer can skip one interval per material without rebuilding the street.
"""

from collections import Counter
import json
import numpy as np
from ...receipts import sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .cell import read_lots, triangles


def group(source, material, name):
    mat = source["materials"][material]
    owner = name.partition(".")[0] if mat.get("alphaMode") == "BLEND" else "Block"
    return owner + "." + mat["name"]


def measure(row, source, source_data, block, block_data):
    if source["materials"] != block["materials"]:
        raise ValueError("Block material map changed")
    shelves = {
        name: (m, attributes, faces)
        for name, m, attributes, faces in triangles(block, block_data)
    }
    if len(shelves) != len(block["nodes"]):
        raise ValueError("Need one uniquely named mesh per material batch")
    offsets = Counter()
    slots = {o["id"]: {} for o in row["lots"]}
    for name, m, attrs, faces in triangles(source, source_data):
        key = group(source, m, name)
        lot = name.partition(".")[0]
        if key not in shelves or lot not in slots:
            raise ValueError("Unrecognised mesh or lot")
        pos = offsets[key]
        count = len(faces)
        mat, packed, ix = shelves[key]
        # Verify the retained attributes of every expanded triangle. A vertex
        # can move in the bin without being an error if its indices move too.
        part = ix[pos : pos + count]
        if (
            mat != m
            or len(part) != count
            or any(
                k not in attrs or not np.array_equal(attrs[k][faces], v[part])
                for k, v in packed.items()
            )
        ):
            raise ValueError(f"{name} and {key} disagree at triangle {pos}")
        offsets[key] += count
        start, n = slots[lot].get(key, [pos * 3, 0])
        if start + n != pos * 3:
            raise ValueError("A detachable lot must remain contiguous per material")
        slots[lot][key] = [start, n + count * 3]
    if any(offsets[key] != len(ix) for key, (_, _, ix) in shelves.items()):
        raise ValueError("Unassigned batch triangles")
    for record in row["lots"]:
        if sum(n for _, n in slots[record["id"]].values()) != 3 * record["triangles"]:
            raise ValueError("Wrong number of triangles assigned to an address")
    return slots


def scan(directory):
    row, source, data = read_lots(directory)
    path = directory / "block.glb"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (
        receipt["glb_sha256"] != sha256_file(path)
        or receipt["source"] != row["glb_sha256"]
    ):
        raise ValueError("Block and shells are out of sync")
    slots = measure(row, source, data, *parse_glb_chunks(path))
    return dict(block=receipt["glb_sha256"], source=row["glb_sha256"], slots=slots)
