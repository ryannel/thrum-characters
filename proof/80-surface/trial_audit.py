"""Audit an offline trial against the same exported view and source.

Rerender both meshes using the parent's projection, visibility convention
and the current evaluation code. Never mutate the archived measurements or
their validation state. Report changes one camera at a time.
"""

import csv
from pathlib import Path
import os
from shutil import copyfile
from assessment import flatten, read, sha, require, verify_mesh
from make_heads import HERE

FIELDS = (
    "view",
    "export",
    "domain",
    "coverage",
    "missing",
    "spill",
    "capInside",
    "capOutside",
    "fittedCoverage",
    "sharedDepthMedian",
    "sharedDepthP95",
    "sharedAngleMedian",
    "sharedAngleP95",
    "depth_within",
    "local_within",
    "fine_within",
    "angle_within",
    "detailCosine",
    "detailGain",
    "quietMax",
    "quietP95",
    "outlineMedian",
    "outlineP95",
    "unsupportedContourMm",
    "missingContourMm",
    "partialPixels",
    "creasePixels",
)


def in_comparison_frame(cache, base, card):
    """Use the original sensor label on a *copy* only if the numeric record is identical.

    The cache key includes a hash of the camera fitter's source code. A new
    fitter can produce the same result. Verify both complete records, including
    input digests, fit parameters and overrides, before reusing a comparison.
    Retain the producer's identity on the preview and leave both builds alone.
    """
    from make_heads import name

    if base["calibration"] == card["calibration"]:
        return card
    fixed = None
    for item in (base, card):
        path = cache / (name(item["calibration"]) + "-calibration.json")
        data = read(path)
        source = data["source"]
        require(
            source["sheet"] == item["sheet"]
            and item["cameras"] == data["cameras"]
            and item["range"] == data["range"]
            and bool(source.pop("code")),
            "Unverified comparison calibration",
        )
        if fixed is None:
            fixed = data
        else:
            require(data == fixed, "Different calibration records")
    return dict(
        card, calibration=base["calibration"], generationCalibration=card["calibration"]
    )


def require_same(base, card):
    for k in (
        "sheet",
        "calibration",
        "cameras",
        "range",
        "used",
        "joined",
        "trianglesOnly",
        "stage",
    ):
        require(card[k] == base[k], f"Different {k}")
    require(card["exteriorOnly"] is True, "Matched front-facing triangles required")
    glb = card["neutralGlb"]
    topo = glb["topology"]
    require(
        glb["viewerMesh"] == card["key"]
        and topo["closed"]
        and topo["components"] == 1
        and topo["euler"] == 2
        and not (topo["badEdges"] or topo["degenerate"] or glb["intersections"]),
        "Invalid trial geometry",
    )
    require(
        topo["faces"]
        == card["baseDisk"]["triangles"] + card["baseDisk"]["inferredFaces"],
        "Missing inferred boundary",
    )


def pair(s, seed, base_tag, tags, out, *, angles=None):
    from neutral_shape import CACHE, save
    from native_shape import inspect

    _, base = verify_mesh(CACHE, CACHE / base_tag / "sculpt", s.name, seed, 10)
    if base_tag in tags or len(set(tags)) != len(tags):
        raise ValueError("Specify each trial once")
    require(
        base["exteriorOnly"] is True,
        "An outside-only comparison requires an exterior base",
    )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    revision = set()
    fixed = {}
    views = angles or base["used"]
    require(
        set(views) <= set(base["used"]) and len(set(views)) == len(views),
        "Invalid requested view",
    )
    for tag in [base_tag, *tags]:
        src = CACHE / tag / "sculpt"
        card = read(src / "card.json")
        require(
            sha(src / "head.glb") == card["neutralGlb"]["sha256"], "Changed trial GLB"
        )
        key = card["key"]
        # Work on an independent evidence card. Old two-sided working
        # previews stay archived, and are not compared as single sided.
        audit = "audit-" + key
        dest = CACHE / audit / "sculpt"
        dest.mkdir(exist_ok=True, parents=True)
        if not (dest / "head.glb").exists():
            os.link(src / "head.glb", dest / "head.glb")
        require(
            sha(dest / "head.glb") == card["neutralGlb"]["sha256"], "Wrong audit GLB"
        )
        if not (dest / "card.json").exists():
            save(dest / "card.json", dict(card, exteriorOnly=True, inspections={}))
        data = read(dest / "card.json")
        require_same(base, in_comparison_frame(CACHE, base, data))
        require(
            data["key"] == key
            and data["neutralGlb"] == card["neutralGlb"]
            and all(
                card[k] == data[k]
                for k in (
                    "calibration",
                    "sheet",
                    "used",
                    "cameras",
                    "range",
                    "joined",
                    "stage",
                    "trianglesOnly",
                )
            ),
            "Wrong audit card",
        )
        # Reuse a completed render only via an independent copy. inspect()
        # below checks its revision and the full source / camera contract
        # and re-renders stale comparisons. It may never change the archive.
        if (src / "complete.json").exists() and card.get("exteriorOnly") is True:
            verify_mesh(CACHE, src, s.name, seed, 10)
            for k in views:
                saved = src / f"native-{k}.json"
                local = dest / saved.name
                if saved.is_file() and not local.exists():
                    incoming = local.with_suffix(f".{os.getpid()}.copy")
                    copyfile(saved, incoming)
                    incoming.replace(local)
        data = inspect(s, audit, views, live=False, resume=True)
        for k in views:
            r = read(dest / f"native-{k}.json")
            revision.add(r["comparison"])
            require(
                r["export"] == key
                and r["view"] == k
                and r["neutralGlb"] == card["neutralGlb"],
                "Wrong output",
            )
            require(
                r["camera"] == base["cameras"][k]
                and r["depthCalibration"] == base["range"][k]
                and r["exteriorOnly"] is True,
                "Changed frame",
            )
            identity = tuple(
                r[h]
                for h in ("source", "limits", "portrait", "depthDomain", "normalDomain")
            )
            require(
                fixed.setdefault(k, identity) == identity
                and r["limits"] == sha(HERE.parent / "78-depth" / "tolerances.json"),
                "Different source or threshold",
            )
            row = flatten(s.name, 10, key, k, r)
            records.append(
                dict(
                    person=s.name,
                    variant=tag,
                    source=r["source"],
                    comparison=r["comparison"],
                    limits=r["limits"],
                    glb=card["neutralGlb"]["sha256"],
                    calibration=base["calibration"],
                    generationCalibration=card["calibration"],
                    **{h: row[h] for h in FIELDS},
                )
            )
    require(len(revision) == 1, "Different evaluation code")
    with (out / (s.name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return records


def preview(s, seed, base_tag, tag, out, *, title, description, candidate=False):
    """Offer the before and after privately, without replacing the live series."""
    from datetime import datetime, timezone
    from neutral_shape import CACHE, save
    from record_pair import digest
    from finish import inspect_geometry
    from clay.neutral_export import read as read_glb

    records = pair(s, seed, base_tag, [tag], out)
    web = CACHE / "live"
    old = read(CACHE / base_tag / "sculpt" / "card.json")
    new = read(CACHE / tag / "sculpt" / "card.json")
    new = in_comparison_frame(CACHE, old, new)
    require_same(old, new)
    require(
        new["key"] != old["key"] and len(records) == 20, "Expected two complete fits"
    )
    doc = read(web / "steps.json")
    require(
        doc["sheet"] == old["sheet"] == s.raw["inputs"]["sheet"], "Unrelated capture"
    )
    for card in (old, new):
        key = card["key"]
        measured = read(CACHE / ("audit-" + key) / "sculpt" / "card.json")
        require(
            digest(web / (key + ".bin"))[:16] == key and measured["key"] == key,
            "Viewer payload changed",
        )
        card["inspections"] = measured["inspections"]
        card["review"] = measured["review"]
        require(set(card["inspections"]) == set(old["used"]), "Incomplete inspection")
    v, t, _ = read_glb(CACHE / tag / "sculpt" / "head.glb")
    check = inspect_geometry(v, t, new["baseDisk"], s.fixture.span)
    require(
        all(row["reversals"] == 0 for k, row in check.items() if k != "span"),
        "Reversed surface",
    )
    trial = dict(
        new, title="After", trial=tag, trialTitle=title, description=description
    )
    doc.update(
        steps=[dict(old, previous=True, title="Before"), trial],
        active=False,
        current=title,
        updated=datetime.now(timezone.utc).isoformat(),
        matchedTrial=dict(before=old["key"], after=new["key"], checked=new["used"]),
    )
    dest = web / ("candidate-steps.json" if candidate else "trial-steps.json")
    tmp = dest.with_suffix(".tmp")
    save(tmp, doc)
    tmp.replace(dest)
    print("Comparing", s.name, old["key"], new["key"], flush=True)


def main():
    from argparse import ArgumentParser
    from make_heads import name, CACHE_ROOT, ROOT
    import sys

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("person", type=name)
    parser.add_argument("base", type=name)
    parser.add_argument("candidate", type=name)
    parser.add_argument("--candidate", dest="separate", action="store_true",
                        help="Keep the previous comparison available separately")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Surface fit")
    parser.add_argument(
        "--measure-only",
        action="store_true",
        help="Save the ten-camera comparison without changing the viewer",
    )
    parser.add_argument(
        "--description",
        default="Both attempts use the same ten reference views and cameras.",
    )
    args = parser.parse_args()
    folder = CACHE_ROOT / "sheets" / args.person / f"{args.seed}-clean"
    os.environ.update(
        THRUM_MERGE_CACHE=str(folder),
        THRUM_OFFLINE="1",
        THRUM_MERGE_REPORT=str(folder / "verified"),
        MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
    )
    sys.path[:0] = [str(HERE), str(ROOT / "proof/78-depth"), str(CACHE_ROOT / "deps")]
    from run_pair import inputs
    import cv2

    cv2.setNumThreads(1)
    if args.measure_only:
        records = pair(
            inputs(args.person), args.seed, args.base, [args.candidate], args.out
        )
        print("Matched", len(records), "measurements")
        return
    preview(
        inputs(args.person),
        args.seed,
        args.base,
        args.candidate,
        args.out,
        title=args.title,
        description=args.description,
        candidate=args.separate,
    )


if __name__ == "__main__":
    main()
