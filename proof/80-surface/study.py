"""Reproduce a progressive ten-view surface from one reviewed atlas offline."""

import argparse
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def key(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Use a source directory name")
    return value


def main():
    os.environ["THRUM_OFFLINE"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    sys.path.append(str(ROOT / ".cache/surface80/deps"))
    from atlas import location, VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=key)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", default="hybrid", choices=VARIANTS)
    parser.add_argument("--review", help="Approved review SHA-256 for initial registration")
    parser.add_argument("--tag", type=key, help="Name of this method comparison")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--check-source", action="store_true", help="Verify every source cell without fitting"
    )
    stages.add_argument("--stamp-only", action="store_true", help="Prepare the first image only")
    parser.add_argument(
        "--live", action="store_true", help="Publish the verified stage in the private viewer"
    )
    stages.add_argument(
        "--add-crown-to", type=key, metavar="PAIR", help="Extend a verified two-view run"
    )
    stages.add_argument(
        "--add-right-to", type=key, metavar="TRIPLE", help="Add right ¾ after the crown"
    )
    stages.add_argument(
        "--next", type=key, metavar="PARENT", help="Append the next sensor to a verified merge"
    )
    a = parser.parse_args()
    if not (a.check_source or a.stamp_only) and (not a.tag or not a.tag.replace("-", "").isalnum()):
        parser.error("Choose a run name with --tag, using letters, numbers and hyphens")
    if a.check_source and a.live:
        parser.error("--check-source only verifies inputs")
    folder = location(a.name, a.seed, a.variant)
    os.environ["THRUM_MERGE_CACHE"] = str(folder)
    os.environ["THRUM_MERGE_REPORT"] = str(folder / "verified")
    from single import Single, prepare
    import board, run_pair, trace_sheet
    from record_pair import BANK, record, digest
    from method import freeze

    if not (folder / "source.json").is_file():
        if not a.review or a.check_source:
            parser.error("Provide the approved review SHA-256 with --review for the first fit")
        prepare(a.name, a.seed, a.review, a.variant)
    s = Single(a.name)
    if a.review and run_pair.read(folder / "source.json")["review"] != a.review:
        raise ValueError("This capture was registered under a different review")
    initial = not (folder / "corrected-card.json").exists()
    if initial:
        if a.check_source:
            parser.error("Build the first stamp before verifying the displayed cells")
        board.first(s, register=a.live)
    else:
        trace_sheet.check(s)
    if a.check_source:
        return
    if a.stamp_only:
        if a.live and not initial:
            board.activate(s)
        return
    if (folder / (a.tag + "-verified.json")).exists():
        parser.error("Preserving the verified output. Use a new --tag for another comparison")
    if initial or not all(
        (folder / s.name / (v + "-decoded.npz")).exists() for v in ("front", "left45")
    ):
        run_pair.prepare(s)
    freeze(a.tag)
    if a.add_crown_to or a.add_right_to or a.next:
        import third

        base = a.add_crown_to or a.add_right_to or a.next
        if a.next:
            parent = run_pair.read(folder / (base + "-card.json"))
            stage = parent.get("stage", 2)
            if not 2 <= stage < len(third.ORDER):
                parser.error("Choose a parent with a remaining sensor")
            view = third.ORDER[stage]
        else:
            view = "above" if a.add_crown_to else "right45"
        third.run(s, base, a.tag, view)
        freeze(a.tag)
        if a.live:
            third.publish(s, base, a.tag)
        else:
            third.evidence(s, base, a.tag)
        return
    run_pair.run(s, a.tag)
    # Detect accidental changes during a run before showing its results.
    freeze(a.tag)
    if a.live:
        board.activate(s)
        run_pair.publish(s, a.tag, active=False, progress="Two views merged")
        slot = s.name + ("" if s.variant == "hybrid" else "~" + s.variant)
        record(
            BANK / "subjects" / (slot + ".json"),
            a.tag,
            digest(HERE / "transfer" / (a.tag + "-method.json")),
            "Two views merged",
            True,
        )


if __name__ == "__main__":
    main()
