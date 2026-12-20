"""Validate and install a whole replacement sequence in the private viewer.

The last complete comparison stays available while a revised early observation
is propagated through later cameras. Only metadata changes at the switch.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile

from record_pair import HERE, ROOT, BANK, read, digest, record
from study import key


def release(s, tags):
    from board import activate
    import checkpoint
    import third
    from front import CACHE, save
    from stages import sequence
    from method import freeze

    web = CACHE / "live"
    name = s.name + ("" if s.variant == "hybrid" else "~" + s.variant)
    snapshot = read(web / "steps.json")
    before = sequence(snapshot["steps"], snapshot["sheet"])
    if len(tags) + 1 < len(before):
        raise ValueError("Finish the replacement sequence before switching")
    for tag in tags:
        freeze(tag)
    pair = tags[0]
    stamp, two, _, _ = third.checked_pair(s, pair)
    cards = [stamp, two]
    for base, tag in zip(tags, tags[1:]):
        third.evidence(s, base, tag)
        cards.append(read(CACHE / (tag + "-card.json")))
    keys = [c["key"] for c in cards]
    if len(keys) != len(set(keys)):
        raise ValueError("A stage has not changed the surface")
    # Keep every data read in the real capture directory. Only the two
    # writers and their local selector use the isolated metadata directory.
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="install-") as tmp:
        stage = Path(tmp)
        for file in ("steps.json", "views.json"):
            (stage / file).write_bytes((web / file).read_bytes())
        for code in keys:
            binary = code + ".bin"
            if digest(web / binary)[:16] != code:
                raise ValueError("Surface changed after scoring")
            from mesh_store import actual
            stored = actual(web / binary)
            (stage / stored.name).symlink_to(stored)
            if (web / (code + ".ao")).exists():
                (stage / (code + ".ao")).symlink_to(web / (code + ".ao"))
        pointer = stage / (name + ".json")
        save(pointer, dict(path=str(stage.relative_to(BANK)), sheet=snapshot["sheet"]))
        previous = checkpoint.WEB, third.WEB
        try:
            checkpoint.WEB = third.WEB = stage
            checkpoint.publish(s, pair, active=False, progress="Two views merged")
            record(pointer, pair, digest(HERE / "transfer" / (pair + "-method.json")),
                   "Two views merged", True)
            for base, tag in zip(tags, tags[1:]):
                third.publish(s, base, tag)
        finally:
            checkpoint.WEB, third.WEB = previous
        doc = read(stage / "steps.json")
        current = sequence(doc["steps"], doc["sheet"])
        if [item["key"] for item in current] != keys:
            raise ValueError("New sequence is incomplete")
        selected = current[-1]["used"]
        for item in current:
            for sensor in selected:
                if item["cameras"][sensor] != current[-1]["cameras"][sensor]:
                    raise ValueError("Mismatched viewing frame")
                if item["inspections"][sensor]["view"] != sensor:
                    raise ValueError("Missing review")
        if read(web / "steps.json") != snapshot:
            raise ValueError("Viewer changed during staging")
        for file in ("views.json", "steps.json"):
            (stage / file).replace(web / file)
    activate(s)
    print("Installed", name, *keys, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", type=key)
    cli.add_argument("--tags", nargs="+", required=True, type=key)
    cli.add_argument("--variant", type=key, default="clean")
    cli.add_argument("--seed", type=int, required=True)
    opt = cli.parse_args()
    root = BANK / "sheets" / opt.name / (str(opt.seed) + "-" + opt.variant)
    os.environ.update(THRUM_MERGE_CACHE=str(root), THRUM_MERGE_REPORT=str(root / "verified"),
                      THRUM_OFFLINE="1")
    sys.path.append(str(BANK / "deps"))
    from run_pair import inputs

    release(inputs(opt.name), opt.tags)

