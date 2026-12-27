"""List district addresses or build a new edition from a revision-checked JSON shop edit."""

from pathlib import Path
import argparse
import json
from time import perf_counter
from .compile import fingerprint
from .district import check_grid, populate
from .frontages import validate
from ...receipts import atomic_write_json

FIELDS = {"label", "paint", "finish", "shop", "extras", "dormers"}


def editable(survey):
    family = survey.get("family", "terrace")
    if family == "harbour":
        return {"label", "trade", "frame", "wall"}
    return FIELDS - {"finish"} if family == "timber" else FIELDS


def read(path):
    return json.loads(path.read_text())


def recipes(directory):
    grid = read(directory / "layout.json")
    check_grid(grid)
    entries = {}
    for c in grid["cells"]:
        folder = directory / c["id"]
        survey = read(folder / "layout.json")
        palette = read(folder / "style.json")
        validate(survey, palette)
        entries[c["id"]] = (survey, palette)
    return grid, entries


def inventory(directory):
    grid, entries = recipes(directory)
    lots = {}
    allowed = set()
    for cell, (survey, art) in entries.items():
        keys = editable(survey)
        allowed.update(keys)
        for info, trade in zip(survey["lots"], art["lots"], strict=True):
            address = cell + "/" + info["id"]
            lots[address] = dict(
                width=info["width"],
                storeys=len(info["floors"]) + 1,
                editable=sorted(keys),
                **{k: v for k, v in trade.items() if k in keys},
            )
    return dict(base=fingerprint([grid, entries]), allowed=sorted(allowed), lots=lots)


def change(grid, entries, request):
    """Check all choices together before writing anything. Reject stale agent work."""
    if set(request) != {"base", "edits"} or request["base"] != fingerprint(
        [grid, entries]
    ):
        raise ValueError(
            "Check patch fields and base revision against the current inventory"
        )
    if not isinstance(request["edits"], list) or not request["edits"]:
        raise ValueError("Supply at least one edit")
    seen = set()
    changed = set()
    for item in request["edits"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"address", "set"}
            or not isinstance(item["address"], str)
        ):
            raise ValueError("Each edit needs an address and set object")
        address = item["address"]
        cell, _, lot = address.partition("/")
        if address in seen or cell not in entries:
            raise ValueError(f"Unknown or repeated address {address}")
        seen.add(address)
        survey, palette = entries[cell]
        fields = item["set"]
        allowed = editable(survey)
        if not isinstance(fields, dict) or not fields or set(fields) - allowed:
            raise ValueError(
                f"Use only {sorted(allowed)} for shop updates on {address}"
            )
        for key, v in fields.items():
            kind = {"extras": list, "dormers": int}.get(key, str)
            if type(v) is not kind:
                raise ValueError(f"Bad type for {key}")
        index = next((k for k, i in enumerate(survey["lots"]) if i["id"] == lot), None)
        if index is None:
            raise ValueError(f"Unknown address {address}")
        before = palette["lots"][index]
        after = {**before, **fields}
        if after == before:
            raise ValueError(f"No change for {address}")
        palette["lots"][index] = after
        changed.add(cell)
    for cell in changed:
        validate(*entries[cell])
    return sorted(changed)


def edition(directory, request, out, cache=None, viewer=False):
    """Base street inputs stay untouched. Unchanged rows reference verified source exports."""
    start = perf_counter()
    grid, entries = recipes(directory)
    changed = change(grid, entries, request)
    source = read(directory / "district.json")
    if len(source["cells"]) != len(grid["cells"]):
        raise ValueError("Partial source edition")
    previous = {}
    for cell, c in zip(grid["cells"], source["cells"], strict=True):
        location = (directory / c["path"]).resolve().parent
        if any(c[k] != v for k, v in cell.items()) or location.name != cell["id"]:
            raise ValueError("Source address differs from its manifest")
        previous[c["id"]] = location
    out.mkdir(exist_ok=False, parents=True)
    atomic_write_json(out / "layout.json", grid)
    atomic_write_json(out / "edit.json", request)
    for name, (survey, art) in entries.items():
        atomic_write_json(out / name / "layout.json", survey)
        atomic_write_json(out / name / "style.json", art)
    metrics = populate(
        out,
        grid["blocks"],
        grid["seed"],
        source["focus"],
        grid.get("market", False),
        previous=previous,
        cache=cache or directory / "lots",
    )
    actual = []
    result = read(out / "district.json")
    for record in result["cells"]:
        address = record["id"]
        before = read(previous[address] / "street.json")
        after = read((out / record["path"]).resolve().parent / "street.json")
        for a, b in zip(before["lots"], after["lots"], strict=True):
            if (
                a["id"] != b["id"]
                or a["offset"] != b["offset"]
                or a["mode"] != b["mode"]
            ):
                raise ValueError("An edit moved another address")
            if a["glb_sha256"] != b["glb_sha256"]:
                actual.append(address + "/" + a["id"])
    requested = sorted(x["address"] for x in request["edits"])
    unexpected = sorted(set(actual) - set(requested))
    report = dict(
        base=request["base"],
        revision=fingerprint([grid, entries]),
        requested=requested,
        changed=sorted(actual),
        unexpected=unexpected,
        cells=changed,
        compiled=metrics["compiled"],
        reused=metrics["reused"],
        seconds=round(perf_counter() - start, 4),
    )
    atomic_write_json(out / "changes.json", report)
    if unexpected:
        raise ValueError(
            f"Unrequested changes at {unexpected}. Check for an outdated compiler or edited base."
        )
    if viewer:
        from .stream import publish

        publish(out, out / "shared", viewer=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--patch", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--viewer", action="store_true")
    args = p.parse_args()
    if args.patch and args.out:
        print(
            json.dumps(
                edition(
                    args.directory, read(args.patch), args.out, args.cache, args.viewer
                ),
                indent=2,
            )
        )
    elif args.patch or args.out or args.cache or args.viewer:
        p.error(
            "Supply --patch and --out to build a new edition, or use the directory alone to list addresses."
        )
    else:
        print(json.dumps(inventory(args.directory), indent=2))
