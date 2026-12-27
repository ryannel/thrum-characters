"""CLI for concept-led asset builds."""

import json
from pathlib import Path
import os


def arguments(parser):
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in (
        (
            "plan",
            "List reference inputs and missing captures without spending or writing",
        ),
        ("capture", "Import local pictures or explicitly request missing references"),
        ("fit", "Measure the design and report unsupported features"),
        ("build", "Produce a master and runtime package from cached inputs"),
        ("verify", "Check a built package and re-import its runtime meshes"),
        ("game", "Create a fresh Thrum game using a checked package"),
    ):
        p = commands.add_parser(name, help=description)
        p.add_argument("brief", type=Path)
        p.add_argument("directory", type=Path)
        if name in ("plan", "capture"):
            p.add_argument(
                "--only", nargs="+", help="Include these views and their prerequisites"
            )
        if name == "capture":
            p.add_argument(
                "--local",
                type=Path,
                help="Directory of approved concept.png, front.png, etc.",
            )
            p.add_argument(
                "--online",
                action="store_true",
                help="Allow paid Nano Banana generation and upload of the parent images for missing views",
            )
            p.add_argument(
                "--limit",
                type=int,
                default=0,
                help="Maximum number of newly requested image outputs",
            )
        if name in ("fit", "build"):
            p.add_argument(
                "--corrections",
                type=Path,
                help="Saved design revisions bound to the front image",
            )
        if name == "build":
            p.add_argument(
                "--materials",
                type=Path,
                help="Prepared library of measured interior materials",
            )
            p.add_argument(
                "--bindings-depth",
                type=Path,
                help="Optional checked relative.npy for the upright shelf reference",
            )
            p.add_argument(
                "--viewer", action="store_true", help="Also prepare an offline preview"
            )
        if name == "game":
            p.add_argument(
                "--sdk",
                type=Path,
                required=True,
                help="Local Thrum command-line executable",
            )
            p.add_argument(
                "--output", type=Path, required=True, help="New game directory"
            )
        if name in ("build", "verify"):
            p.add_argument(
                "--cooker", type=Path, help="Also run this local thrum-cook executable"
            )


def execute(o):
    from .brief import load
    from .capture import collect, inventory

    if o.action != "capture" or not o.online:
        os.environ["THRUM_OFFLINE"] = "1"
    brief = load(o.brief)
    if o.action == "plan":
        report = inventory(brief, o.directory, o.only)
    elif o.action == "capture":
        report = collect(
            brief,
            o.directory,
            only=o.only,
            local=o.local,
            online=o.online,
            limit=o.limit,
        )
    else:
        from .workflow import run

        report = run(brief, o)
    print(json.dumps(report, indent=2))
