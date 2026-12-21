"""Reopen the seven Phase 2 decisions and their diagnostics using only approved inputs."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from bank import BANK, HERE, REVIEW, ROOT, filehash, key, read
from reference_views import load
from sets import inputs, required, run, DEVELOPMENT, TEST
import angle_cost
import body_samples
import openings
import seam_review
import suite
import tolerance
import turns

CAST = DEVELOPMENT + TEST


def originals():
    files = {}
    issues = []
    for name in CAST:
        result = run(name, "plan")
        issues.extend(result["issues"])
        if not result["approved"]:
            issues.append("Missing approval for " + name)
        for path, digest in required(name, inputs(name)[1]):
            if files.setdefault(path, digest) != digest:
                issues.append("Inconsistent digest for " + str(path))
    if issues:
        raise ValueError("\n".join(issues))
    return files


def match(section, actual, expected):
    # JSON comparison keeps Python tuples and lists interchangeable.
    if key(actual) != key(expected):
        raise ValueError(
            f"{section} changed. Expected {key(expected)}, found {key(actual)}"
        )
    return key(actual)


def approved_reports():
    baseline = read(HERE / "cast.json")
    for record in baseline["subjects"].values():
        del record["replay"]  # The isolated failure tests have run-specific timings.
    ranking = read(HERE / "turns.json")
    windows = read(HERE / "openings.json")
    return {
        "cast": baseline,
        "skin_overlaps": read(HERE / "skin_overlaps.json"),
        "edges": read(HERE / "edges.json"),
        "turns": {k: ranking[k] for k in ("head", "contour", "guide")},
        "subsets": read(HERE / "subsets.json"),
        "openings": {name: windows[name] for name in CAST},
        "tolerance": read(HERE / "tolerance.json"),
    }


def restore():
    expected = approved_reports()
    checks = {}

    def compare(section, data):
        checks[section] = match(section, data, expected[section])
        print(section, "matched", checks[section], file=sys.stderr, flush=True)

    suite.refresh(CAST, "cast", False)
    compare("cast", suite.collect(CAST, "cast", False))
    for label, study in [
        ("skin_overlaps", body_samples.study),
        ("edges", seam_review.study),
    ]:
        compare(label, {n: study(n) for n in CAST})
    compare("turns", turns.measure())
    compare("subsets", angle_cost.summarize(CAST))
    compare("openings", openings.collect())
    compare("tolerance", {n: tolerance.study(n) for n in CAST})
    return checks


def present(index, name, wanted, checked):
    """A catalogue pointer alone cannot establish that the pixels are available."""
    for role, stamp in wanted.items():
        try:
            entry = index[name][role]
            row = load(stamp)
            if role.startswith("turn-"):
                anchor = entry["source"] == row["inputs"]["query"]
            elif role.startswith("skin-"):
                anchor = entry["source"] == row["patch"]["head"]
            else:
                approval = load(index[name]["contour"]["review"])
                anchor = entry["report"] == approval["report"]
            if (
                not anchor
                or not entry["title"]
                or entry["key"] != stamp
                or row["name"] != name
                or row["role"] != role
                or row["views"] != entry["views"]
                or row["kind"] != entry["kind"]
            ):
                return False
            for view in row["views"]:
                f = row["frames"][view]
                for image in [f["thumb"], *f["images"].values()]:
                    if image in checked:
                        continue
                    path = REVIEW / image
                    if path.is_symlink() or filehash(path) != path.stem:
                        return False
                    checked.add(image)
        except (OSError, KeyError, ValueError, TypeError):
            return False
    return True


def stages(name, expected):
    record = expected["cast"]["subjects"][name]
    stamp = record["report"]
    role = load(stamp)["roles"][2]
    yield (
        {"survey-approved": record["coverage"]["key"]},
        lambda: suite.footprint.evaluate(name, role, approved=stamp),
    )
    yield {"projection": record["camera"]["key"]}, lambda: suite.framing.evaluate(name)
    yield record["cheeks"]["keys"], lambda: suite.patches.evaluate(name)
    yield (
        {"confidence-" + k: v for k, v in record["exports"]["support"].items()},
        lambda: suite.validate_views.audit(name),
    )
    yield expected["skin_overlaps"][name]["keys"], lambda: body_samples.study(name)
    yield (
        {"mask-edges": expected["edges"][name]["key"]},
        lambda: seam_review.study(name),
    )
    yield (
        {"colour-subsets": expected["subsets"]["keys"][name]["key"]},
        lambda: angle_cost.study(name),
    )
    yield (
        {"colour-tolerance": expected["tolerance"][name]["key"]},
        lambda: tolerance.study(name),
    )


def resume():
    """Restore only the missing visual studies. --refresh remeasures the numerical controls."""
    expected = approved_reports()
    checked = set()
    repaired = {}
    rankings = {}
    for name in CAST:
        result = run(name)
        if (
            result["issues"]
            or result.get("flags")
            or result["providerRequests"]
            or result["reviewCalls"]
        ):
            raise ValueError(result)
        index = read(REVIEW / "catalog.json")
        for wanted, rebuild in stages(name, expected):
            if not present(index, name, wanted, checked):
                print(name, "restoring", *wanted, file=sys.stderr, flush=True)
                rebuild()
                index = read(REVIEW / "catalog.json")
                if not present(index, name, wanted, checked):
                    raise ValueError(f"{name} did not reproduce {wanted}")
                repaired.setdefault(name, []).extend(wanted)
        rankings[name] = {
            role: stamp
            for bank in expected["turns"].values()
            for role, stamp in bank[name]["keys"].items()
        }
    # Every ranking needs all seven guides. The bank is one shared dependency.
    if not all(present(index, n, m, checked) for n, m in rankings.items()):
        match("turns", turns.measure(), expected["turns"])
        index = read(REVIEW / "catalog.json")
        if not all(present(index, n, m, checked) for n, m in rankings.items()):
            raise ValueError("Missing identity comparison")
        repaired["shared"] = ["turns"]
    match("openings", openings.collect(), expected["openings"])
    return dict(rebuilt=repaired, diagnosticImages=len(checked))


def decisions():
    index = read(REVIEW / "catalog.json")
    approved = read(HERE / "cast.json")["subjects"]
    first = read(HERE / "first.json")["subjects"]
    result = {}
    for name, row in approved.items():
        pointer = index[name]["contour"]["review"]
        if pointer != row["set"] or load(pointer)["report"] != row["report"]:
            raise ValueError(f"Different approval for {name}")
        initial = dict(name=name, report=row["report"], review=None)
        before = key(initial)
        if load(before) != initial or (name in TEST and first[name]["set"] != before):
            raise ValueError(f"Original candidate changed for {name}")
        result[name] = dict(set=pointer, candidate=before)
    return result


# The child inherits neither provider credentials nor the checkout's home directory.
GUARD = """import runpy,sys
def reject(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.gethostbyname'):
        raise AssertionError('Network access: '+event)
sys.addaudithook(reject)
sys.path.insert(0,'proof/82-references')
sys.argv[0]='proof/82-references/review_pack.py'
runpy.run_path(sys.argv[0],run_name='__main__')
"""


def stage(files, dest):
    """Make a second private workspace without the historical observations."""
    for folder in (ROOT / "pipeline", HERE):
        shutil.copytree(
            folder,
            dest / folder.relative_to(ROOT),
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.so",
                ".env*",
                ".cache",
                "generate.py",
                "intake.py",
                "capture.py" if folder == HERE else "*.bak",
            ),
        )
    for lib in ("three", "gltf-validator"):
        folder = ROOT / "node_modules" / lib
        shutil.copytree(folder, dest / folder.relative_to(ROOT))
    viewer = HERE.parent / "81-sculpt"
    for path in [
        *files,
        ROOT / "package.json",
        HERE.parent / "80-surface/serve.py",
        viewer / "validate.mjs",
        viewer / "index.html",
        viewer / "review.css",
        *viewer.glob("*.js"),
    ]:
        target = dest / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def isolated(files, summary):
    """A full audit, cache replay and single-derivative repair in disposable storage."""
    with tempfile.TemporaryDirectory(prefix="replay-", dir=BANK) as temp:
        root = Path(temp).resolve()
        stage(files, root)
        env = dict(
            PATH=os.environ["PATH"],
            HOME=str(root),
            TMPDIR=str(root),
            THRUM_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

        def execute(*args):
            completed = subprocess.run(
                [sys.executable, "-c", GUARD, *args],
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            result = json.loads(completed.stdout)
            if any(result[k] != v for k, v in summary.items()):
                raise ValueError("Isolated inputs or cost changed")
            return result

        cold = execute("--refresh")
        warm = execute()
        if warm["decisions"] != cold["decisions"] or warm["rebuilt"]:
            raise ValueError("Unstable cached review")
        # Change only a diagnostic in the temporary tree. Never damage a source.
        subject = CAST[0]
        stamp = read(HERE / "edges.json")[subject]["key"]
        private = root / REVIEW.relative_to(ROOT)
        frame = read(private / (stamp + ".json"))["frames"]["Front"]
        png = private / frame["images"]["bend"]
        if png.resolve().parent != private or filehash(png) != png.stem:
            raise ValueError("Unexpected temporary diagnostic")
        png.write_bytes(b"damaged temporary comparison")
        repair = execute()
        if (
            repair["rebuilt"] != {subject: ["mask-edges"]}
            or filehash(png) != png.stem
            or repair["decisions"] != cold["decisions"]
        ):
            raise ValueError("Repair was incomplete or changed other evidence")
        return dict(
            cold=cold["elapsed"],
            cached=warm["elapsed"],
            repair=repair["elapsed"],
            repaired=repair["rebuilt"],
            restored=png.name,
            diagnosticImages=warm["diagnosticImages"],
            studies=cold["studies"],
            decisions=cold["decisions"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Check all required originals"
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Recompute all diagnostics and check every export",
    )
    mode.add_argument(
        "--isolated",
        action="store_true",
        help="Test cold, warm and repair paths in a disposable copy under the bank",
    )
    args = parser.parse_args()
    start = time.monotonic()
    files = originals()
    summary = dict(
        inputs=len(files),
        inputBytes=sum(f.stat().st_size for f in files),
        sources=key({str(p.relative_to(ROOT)): d for p, d in files.items()}),
        providerRequests=0,
        reviewCalls=0,
        retries=0,
    )
    if args.plan:
        summary["files"] = {str(p.relative_to(ROOT)): d for p, d in files.items()}
    elif args.isolated:
        summary.update(isolated=isolated(files, summary))
    else:
        with redirect_stdout(sys.stderr):
            if args.refresh:
                summary.update(studies=restore())
            else:
                summary.update(resume())
            summary["decisions"] = decisions()
    summary["elapsed"] = round(time.monotonic() - start, 3)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
