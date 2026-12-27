"""Compile a terrace from survey or recipe JSON without contacting a provider."""

from pathlib import Path
import subprocess


def arguments(parser):
    parser.add_argument(
        "measured", type=Path, help="Local lot widths and upper window boxes in metres"
    )
    parser.add_argument("style", type=Path, help="Per-lot shop and finish choices")
    parser.add_argument(
        "directory", type=Path, help="Output directory for street.glb and the manifest"
    )
    parser.add_argument(
        "--full",
        nargs="+",
        default=[],
        metavar="LOT",
        help="Build furnished shop houses by lot ID",
    )
    return outputs(parser)


def outputs(parser):
    parser.add_argument(
        "--cache", type=Path, help="Share verified lot builds between runs"
    )
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument("--no-road", dest="road", action="store_false")
    surface.add_argument(
        "--quay",
        action="store_true",
        help="Replace the road with a waterfront and public furniture",
    )
    parser.add_argument(
        "--tiers",
        action="store_true",
        help="Also make static exterior batches and distant proxies",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Reload exports, check doors, stairs, room access and any depth locks",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Bundle a self-contained inspect.html using local npm dependencies",
    )
    parser.add_argument("--walk",action="store_true",help="Build a first-person walk/walk.html with collision checks for a furnished row")
    parser.add_argument("--materials",type=Path,help="Use a prepared CC0 room material library on furnished terraces")
    parser.add_argument("--detail",nargs="+",default=[],metavar="LOT",help="Restrict the optional close-range fittings to these furnished lots")
    parser.add_argument("--close-stock",action="store_true",help="Use sculpted bands even on distant shelves for close inspection")
    return parser


def frontage_arguments(parser):
    parser.add_argument(
        "rules",
        type=Path,
        help="Rules file, or the source photograph for --mark and --marks",
    )
    parser.add_argument(
        "directory", type=Path, help="New study or a matching cached scan"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mark",
        action="store_true",
        help="Make a local page to mark a photo or edit existing controls",
    )
    mode.add_argument(
        "--marks", type=Path, help="Bind a saved mark file to the same photograph"
    )
    parser.add_argument(
        "--guide", type=Path, help="Replay a saved guide on the same scan"
    )
    parser.add_argument(
        "--desk", action="store_true", help="Include the offline editor"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Compile the row if all frontages are resolved",
    )
    parser.add_argument(
        "--shops",
        type=int,
        metavar="SEED",
        help="Adapt compatible measured upper floors to designed shop houses in a separate recipe",
    )
    parser.add_argument(
        "--full",
        nargs="+",
        default=[],
        metavar="LOT",
        help="Furnish chosen houses with --shops and --build",
    )
    return outputs(parser)


def frontage_execute(opt):
    from .harbour.ruler import run

    if opt.mark:
        from .harbour.marking import bundle

        if (
            opt.build
            or opt.desk
            or opt.cache
            or opt.guide
            or opt.shops is not None
            or opt.tiers or opt.walk or opt.materials or opt.detail or opt.close_stock
            or opt.viewer
            or opt.check
            or opt.quay
            or not opt.road
            or opt.full
        ):
            raise SystemExit("Use --mark alone, then --marks FILE with build options")
        return bundle(opt.rules, opt.directory.resolve())
    if not opt.build and (
        opt.cache or opt.tiers or opt.viewer or opt.walk or opt.materials or opt.detail or opt.close_stock or opt.check or opt.quay or not opt.road
    ):
        raise SystemExit("Use --build to generate street assets")
    if opt.full and (opt.shops is None or not opt.build):
        raise SystemExit("Furnished streets need --build and --shops SEED")
    rules, study = opt.rules.resolve(), opt.directory.resolve()
    if opt.marks:
        from .harbour.marking import prepare

        rules, study = prepare(rules, opt.marks, study)
    report = run(rules, study, opt.guide, opt.desk)
    source = Path(report["directory"])
    print(report)
    if not opt.build and opt.shops is None:
        return report
    if report["issues"]:
        blocked = ", ".join(entry["id"] for entry in report["issues"])
        raise SystemExit(
            f"Review {blocked} before building. See {source / 'report.json'}"
        )
    if opt.shops is not None:
        from .shop_row import prepare

        shops = source / f"shops-{opt.shops}"
        brief = prepare(source / "layout.json", opt.shops, shops)
        if set(opt.full) - set(brief["can_furnish"]):
            raise SystemExit(
                f"Select from {brief['can_furnish']} for a furnished house"
            )
        if not opt.build:
            return brief
        source = shops
    opt.measured = source / "layout.json"
    opt.style = source / "style.json"
    opt.cache = opt.cache or opt.directory / "lots"
    opt.directory = source / "street"
    return execute(opt)


def execute(opt):
    from .compile import compile_row

    out = opt.directory.resolve()
    cache = opt.cache or out / "lots"
    if opt.walk and (not opt.road or opt.quay or not opt.full):
        raise SystemExit("A first-person walk needs --full and the street pavement")
    row = compile_row(opt.measured, opt.style, out, opt.full, cache, opt.road, opt.quay,materials=opt.materials, detail=opt.detail,close_stock=opt.close_stock)
    exports = [out / "street.glb"]
    distant = []
    shells = out
    if opt.tiers:
        from .cell import batch
        from .proxy import proxy

        if opt.full:
            shells = out / "exteriors"
            exterior = compile_row(
                opt.measured, opt.style, shells, (), cache, opt.road, opt.quay
            )
            exports.append(shells / "street.glb")
        else:
            exterior = row
        batch(shells)
        proxy(shells)
        distant.append(shells / "far.glb")
        exports.extend([shells / "block.glb", *distant])

    if opt.check:
        from .engines import run
        from .apertures import audit as check_windows
        from .locks import compare

        checks = out / "checks"
        checks.mkdir(exist_ok=True, parents=True)
        passed = check_windows(out / "street.glb", checks / "windows.json")["passed"]
        if opt.tiers:
            passed &= check_windows(
                shells / "block.glb", checks / "batch-windows.json"
            )["passed"]
            lock = compare(
                shells / "street.glb", shells / "block.glb", checks / "batch"
            )
            passed &= lock["bit_exact"]
        for i, lot in enumerate(row["lots"]):
            if lot["mode"] != "full":
                continue
            from .audit import audit

            folder = (out / lot["path"]).resolve()
            where = checks / lot["id"]
            passed &= audit(folder, where)["passed"]
            exports.append(folder / "building.glb")
            if opt.tiers:
                shell = shells / exterior["lots"][i]["path"] / "building.glb"
                lock = compare(shell, folder / "building.glb", where / "promotion")
                passed &= lock["bit_exact"]
        passed &= run(exports, checks / "imports.json", godot=False)
        if not passed:
            raise SystemExit(f"Street checks failed. See {checks}")

    if opt.viewer:
        root = Path(__file__).resolve().parents[3]
        builder = Path(__file__).with_name("viewer-build.mjs").resolve()
        target = out / ("block.glb" if opt.tiers and not opt.full else "street.glb")
        subprocess.run(["node", builder, target, *distant], check=True, cwd=root)
    if opt.walk:
        from .walk.__main__ import package
        package(out,out/"walk")
    return row


def district_arguments(parser):
    parser.add_argument(
        "directory",
        type=Path,
        help="Local directory for editable rows and runtime packages",
    )
    parser.add_argument(
        "--blocks", type=int, help="Pairs of six-shop rows, 1–12 (default 5)"
    )
    parser.add_argument(
        "--market",
        action="store_true",
        help="Street trees, street furniture, shop displays and two corner returns",
    )
    parser.add_argument("--seed", type=int, help="Deterministic grid seed (default 0)")
    parser.add_argument(
        "--focus", type=int, help="Zero-based block pair in detail in district.glb"
    )
    parser.add_argument(
        "--frontages",
        type=Path,
        help="Pairs of imported and generated rows at their own metric widths",
    )
    parser.add_argument(
        "--edit-from", type=Path, help="Base district to edit in a new directory"
    )
    parser.add_argument(
        "--patch", type=Path, help="Local base revision and changes by address"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the exported cells and runtime assemblies",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Build offline and HTTP viewers using local npm dependencies",
    )
    parser.add_argument(
        "--enter",
        metavar="CELL/LOT",
        nargs="+",
        default=[],
        help="Package furnished houses by address for on-demand loading",
    )
    return parser


def district_execute(opt):
    from .district import populate
    from .edit import inventory, edition, read
    from ...receipts import atomic_write_json

    out = opt.directory.resolve()
    if opt.frontages:
        from .frontages import author

        if (
            opt.edit_from
            or opt.patch
            or opt.market
            or opt.blocks is not None
            or opt.seed is not None
        ):
            raise SystemExit("A frontages file specifies grid size, artwork and seeds")
        plan = author(opt.frontages.resolve(), out)
        result = populate(out, plan["blocks"], focus=opt.focus)
    elif opt.edit_from or opt.patch:
        if not (opt.edit_from and opt.patch):
            raise SystemExit("Supply both --edit-from and --patch")
        if opt.market or any(v is not None for v in (opt.blocks, opt.focus, opt.seed)):
            raise SystemExit("Editions inherit their original grid settings")
        result = edition(opt.edit_from.resolve(), read(opt.patch), out)
    else:
        result = populate(
            out,
            5 if opt.blocks is None else opt.blocks,
            opt.seed or 0,
            opt.focus,
            opt.market,
        )
    atomic_write_json(out / "inventory.json", inventory(out))
    roads = None
    if opt.check:
        from .walkways import audit as check_routes
        from .apertures import audit as check_windows
        from .engines import run
        from .locks import compare

        checks = out / "checks"
        roads = check_routes(out, out / "pavement.json")
        passed = roads["passed"]
        for record in read(out / "district.json")["cells"]:
            folder = (out / record["path"]).resolve().parent
            where = checks / record["id"]
            passed &= check_windows(folder / "block.glb", where / "windows.json")[
                "passed"
            ]
            passed &= compare(
                folder / "street.glb", folder / "block.glb", where / "batch"
            )["bit_exact"]
        passed &= run(
            [out / "district.glb", out / "skyline.glb"],
            checks / "imports.json",
            godot=False,
        )
        if not passed:
            raise SystemExit(f"District checks failed. See {checks}")
    if opt.viewer or opt.enter:
        from .stream import publish

        publish(out, out / "shared", viewer=opt.viewer, enter=opt.enter, roads=roads)
    else:
        from .addresses import index

        index(out, roads, verify=opt.check)
    return result


def quarter_arguments(p):
    p.add_argument("directory", type=Path)
    p.add_argument(
        "inputs",
        type=Path,
        nargs="*",
        help="Checked --market districts with 42 m sides",
    )
    p.add_argument("--size", type=int, help="Number of blocks per side")
    p.add_argument(
        "--cache",
        type=Path,
        help="Reuse verified rear walls and planted gardens from another quarter",
    )
    p.add_argument("--near", type=int, help="Number of detailed rows in square.glb")
    p.add_argument(
        "--seed",
        type=int,
        help="Index of the first row at the central junction",
    )
    p.add_argument("--edit-from", type=Path, help="Base quarter for a new edition")
    p.add_argument(
        "--patch", type=Path, help="Revision and address edits using inventory.json"
    )
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--courts",
        action="store_true",
        help="Replace blank backs with real openings and bake matching distant views",
    )
    p.add_argument("--viewer", action="store_true")
    return p
