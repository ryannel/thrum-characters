"""Compile one placement of a shared street row into its own edition."""

from copy import deepcopy
import os
from time import perf_counter
from .addresses import read
from .edit import FIELDS, change
from .frontages import validate
from .compile import fingerprint, compile_row
from .cell import batch
from .proxy import proxy
from ...receipts import atomic_write_json, sha256_file


def recipes(directory):
    plan = read(directory / "plan.json")
    bank = read(directory / "templates.json")
    stamp = {k: v for k, v in plan.items() if k not in ("courts", "paths")}
    stamp["templates"] = fingerprint(bank)
    available = {}
    for key, t in bank.items():
        row = (directory / plan["paths"][t["street"]]).resolve().parent
        receipt = read(row / "street.json")
        if (
            receipt["glb_sha256"] != plan["digests"][t["street"]]
            or receipt["survey"] != sha256_file(row / "layout.json")
            or receipt["art_direction"] != sha256_file(row / "style.json")
        ):
            raise ValueError(
                f"{key} has a modified source. Prepare an edition before editing."
            )
        inputs = read(row / "layout.json"), read(row / "style.json")
        validate(*inputs)
        available[key] = inputs
    entries = {r["id"]: deepcopy(available[r["template"]]) for r in plan["rows"]}
    if len(entries) != len(plan["rows"]):
        raise ValueError("Check row identifiers")
    return stamp, entries


def inventory(directory):
    stamp, entries = recipes(directory)
    lots = {}
    for cell, (survey, art) in entries.items():
        for lot, trade in zip(survey["lots"], art["lots"], strict=True):
            addr = cell + "/" + lot["id"]
            lots[addr] = dict(
                width=lot["width"],
                storeys=len(lot["floors"]) + 1,
                **{k: v for k, v in trade.items() if k in FIELDS},
            )
    return dict(base=fingerprint([stamp, entries]), allowed=sorted(FIELDS), lots=lots)


def confirm(before, after, requested):
    if set(before) != set(after):
        raise ValueError("Address list changed")
    changed = []
    for name, item in before.items():
        new = after[name]
        keep = set(item) - {"source"}
        if item["asset"] != new["asset"]:
            changed.append(name)
            keep -= {"asset", "label", "approach_xz_m"}
        if set(item) != set(new) or any(item[k] != new[k] for k in keep):
            raise ValueError(f"Unexpected change to {name}")
    if sorted(changed) != sorted(requested):
        raise ValueError(f"Asset changes differ from the patch: {changed}")
    return sorted(changed)


def update_lots(cell, template, art, metadata):
    """Measure actual door positions, which can move on a change of trade."""
    from .walkways import evidence, world, coords, WIDTH
    import numpy as np

    w, h = coords(metadata["length"], WIDTH)
    road = np.zeros((h + 1, w + 1), np.uint8)
    positions = evidence(
        cell / "street.glb",
        road,
        np.zeros_like(road),
        dict(id="row", x=0, y=0, opposite=False),
    )
    lots = [v for v in metadata["lots"] if v["mode"] != "public"]
    for lot, trade, mesh in zip(template["lots"], art["lots"], lots, strict=True):
        if (
            mesh["id"] != lot["lot"]
            or mesh["offset"] != lot["offset"]
            or mesh["mode"] != "shell"
        ):
            raise ValueError("The exterior edition moved a building")
        entrances = {
            role: world(*coords(x, 0.37 if role == "home" else 0.668))
            for (addr, role), x in positions.items()
            if addr == "row/" + mesh["id"]
        }
        if "shop" not in entrances:
            raise ValueError("Missing street entrance")
        lot.update(label=trade["label"], asset=mesh["glb_sha256"], approaches=entrances)


def replace(row, inputs, out, bank, plan, files):
    name = row["id"]
    old = bank[row["template"]]
    folder = files[old["street"]].parent
    original = read(folder / "street.json")
    cache = (folder / original["lots"][0]["path"]).resolve().parents[1]
    cell = out / "changes" / name
    cell.mkdir(parents=True)
    layout, art = inputs
    atomic_write_json(cell / "layout.json", layout)
    atomic_write_json(cell / "style.json", art)
    meta = compile_row(cell / "layout.json", cell / "style.json", cell, cache=cache)
    batch(cell)
    proxy(cell)
    key = "V" + fingerprint([name, meta["glb_sha256"]])[:14]
    if key in bank:
        raise ValueError("Duplicate template identifier")
    amended = cell
    if "courts" in plan:
        from .courts import bundle

        amended = bundle(cell, out / "courts")
        plan["courts"][key] = os.path.relpath(amended / "proof.json", out)
    template = deepcopy(old)
    for layer in ("street", "far", "block"):
        template[layer] = key + "." + layer
        files[template[layer]] = (cell if layer == "street" else amended) / (
            layer + ".glb"
        )
    update_lots(cell, template, art, meta)
    bank[key] = template
    row.update(template=key, far=template["far"], block=template["block"])
    return sum(not item["cache_hit"] for item in meta["lots"])


def verify(plan, files):
    if set(plan["digests"]) != set(files):
        raise ValueError("Incomplete source edition")
    for key, path in files.items():
        if (
            sha256_file(path) != plan["digests"][key]
            or read(path.with_suffix(".json"))["glb_sha256"] != plan["digests"][key]
        ):
            raise ValueError(f"Modified source component {key}")


def edition(directory, request, out, *, check=False, viewer=False):
    from .quarter import finish, index

    begin = perf_counter()
    stamp, entries = recipes(directory)
    edited = change(stamp, entries, request)
    requested = sorted(x["address"] for x in request["edits"])
    plan = read(directory / "plan.json")
    bank = read(directory / "templates.json")
    targets = read(directory / "addresses.json")
    files = {k: (directory / v).resolve() for k, v in plan["paths"].items()}
    if (
        targets["lots"] != index(plan, bank)
        or request["base"] != read(directory / "inventory.json")["base"]
    ):
        raise ValueError("Recheck this quarter's inventory")
    verify(plan, files)
    inputs = [(directory / f).resolve() for f in targets["inputs"]]
    near = read(directory / "square.json")["active_rows"]
    if "courts" in plan:
        plan["courts"] = {
            k: os.path.relpath((directory / v).resolve(), out)
            for k, v in plan["courts"].items()
        }
    out.mkdir(exist_ok=False, parents=True)
    atomic_write_json(out / "edit.json", request)
    verified = perf_counter()
    rows = {r["id"]: r for r in plan["rows"]}
    built = sum(replace(rows[k], entries[k], out, bank, plan, files) for k in edited)
    changed = confirm(targets["lots"], index(plan, bank), requested)
    timings = finish(
        out,
        inputs,
        near,
        plan,
        bank,
        files,
        begin,
        dict(verify_s=verified - begin, replace_s=perf_counter() - verified),
        check,
        viewer,
    )
    if check and not plan.get("courts"):
        from .apertures import audit
        from .locks import compare

        for name in edited:
            component = bank[rows[name]["template"]]
            folder = out / "checks" / name
            amended = files[component["block"]]
            if not compare(files[component["street"]], amended, folder)["bit_exact"]:
                raise ValueError("Batch changed protected surfaces")
            if not audit(amended, folder / "windows.json")["passed"]:
                raise ValueError("Blocked windows after update")
    report = dict(
        base=request["base"],
        revision=read(out / "inventory.json")["base"],
        requested=requested,
        changed=changed,
        unchanged=len(targets["lots"]) - len(changed),
        rows=edited,
        compiled=built,
        build_s=timings["build_s"],
    )
    if viewer and (directory / "shared" / "world.json").exists():
        from .delta import create

        info = create(directory / "shared", out / "shared", out / "delta")
        report.update(
            new_files=len(info["added"]),
            reused_files=info["inherited"],
            transfer_gzip_bytes=info["transfer_gzip_bytes"],
        )
    report.update(command_s=perf_counter() - begin)
    atomic_write_json(out / "changes.json", report)
    print(report, flush=True)
    return report
