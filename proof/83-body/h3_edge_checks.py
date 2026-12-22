"""Follow colour edges through the original scored fields and each exported hollow.

No fitting, resampling, smoothing or changes to the accepted camera. If an edge
cannot be measured, leave it unchecked. The procedure detects coincidences
between colour and shape. It cannot say which parts of a real surface are flat.
"""
import argparse
from urllib.parse import urlencode

import numpy as np

from h3_colour import pigment
from h3_cover_review import chords, regions
import h3_sample_audit as audit
from h3_capture_review import DEST, HERE, atomic, bundle, read, read_front, restore
from depth.rays import face_geometry

PIN = HERE / "feather-edges.json"


def target(part):
    """Frame the measured area in both panes, in the original photograph's units."""
    y, x = np.nonzero(part)
    if not len(x):
        raise ValueError("Missing cover region")
    h, w = part.shape
    extent = max((np.ptp(x)+1)/w, (np.ptp(y)+1)/h)
    return dict(x=round(float((x.min()+x.max()+1)/(2*w)-.5), 7),
                y=round(float((y.min()+y.max()+1)/(2*h)-.5), 7),
                z=round(float(np.clip(.55/extent, 1., 10.)), 2))


def measure(photo, table, source, *, projections=None):
    v = photo.view
    blue = pigment(photo.rgb)
    if blue.shape != v.valid.shape or v.valid.dtype != bool:
        raise ValueError("Check cover sampling grid")
    parts = regions(blue, continuous=True)
    observed = chords(v.normal, v.z, blue, v.valid, parts=parts)
    views = {k:target(p) for k,p in parts.items()}
    models = {}
    for key in table["order"]:
        item = table["methods"][key]
        row, mesh, _ = restore(item)
        frame = row["frames"][0]
        if (row["inputs"] != {photo.meta["job"]:source} or frame["job"] != photo.meta["job"]
                or any(frame[k] != value for k,value in v.record().items())
                or item["valid"] != int(v.valid.sum())):
            raise ValueError("Different capture or fit grid")
        hit, _, z = v.render(mesh.xyz, mesh.faces)
        expected = (projections or {}).get(key,v.foreground)
        if not np.array_equal(hit >= 0, expected) or (expected&~v.foreground).any():
            raise ValueError("The projection changed")
        directions = face_geometry(mesh.xyz, mesh.faces)[0] @ v.camera.R.T
        readings = chords(directions[hit], z, blue, v.valid & expected, parts=parts)
        for label, obs in observed.items():
            if (readings[label] or {}).get("count") != (obs or {}).get("count"):
                raise ValueError("Different sampling along an edge")
        models[key] = dict(build=item["build"], mesh=row["glb"], readings=readings)
    return dict(grid=list(blue.shape[::-1]), source=source, views=views,
                observed=observed, models=models)


def attach(pin, photo, source):
    book = audit.read_build(audit.BANK, pin["report"])
    table = book["front"]
    original = audit.read_build(audit.BANK, pin["archive"])["frames"]["Front"]
    if (original["source"] != source or original["job"] != photo.meta["job"]
            or table["archive"] != pin["archive"] or table["choice"] != pin["run"]):
        raise ValueError("Check the original observation")
    edges = measure(photo, table, source)
    result = dict(book, front=dict(table, edges=edges))
    key = audit.sealed(audit.Cache(audit.BANK, False), result)
    return dict(parent=pin["report"], review=dict(pin, report=key), edges=edges)


def link(pin, edges):
    """Prioritise the largest paired excess. An inspection link never approves a view."""
    rows = edges["models"][pin["run"]]["readings"]
    choices = [k for k in sorted(rows) if rows[k]]
    if not choices:
        return {}
    part = max(choices, key=lambda k: rows[k]["turn"]["excess"])
    focus = edges["views"][part]
    return {"Cover edges":"http://127.0.0.1:5204/sculpt/?" + urlencode(dict(
        walk=pin["report"], run=pin["run"], region="torso", mode="clay",
        x=focus["x"], y=focus["y"], z=focus["z"]))}


def replay():
    record = read(HERE / "feather-relief.json")
    spec, pins, evidence = bundle("feather")
    if record["image"] != pins["image.png"] or evidence["view"] != record["review"]["archive"]:
        raise ValueError("Check the Revised exposure")
    return attach(record["review"], read_front(spec), record["image"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = replay()
    if args.check and read(PIN) != result:
        raise ValueError("Cover measurements changed")
    atomic(DEST / PIN.name, audit.encode(result))
    print(link(result["review"], result["edges"]))
