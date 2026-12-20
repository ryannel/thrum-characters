"""Measure the private body job in disposable caches. Keep provider code unreachable."""

from pathlib import Path
import copy
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT / ".cache/sculpt81"
LAUNCH = """
import sys,runpy
from pathlib import Path
def offline(event,args):
    if event=='socket.connect' or (event=='open' and str(args[0]).endswith('/.env')):
        raise RuntimeError('Network and local credentials forbidden in benchmark')
sys.addaudithook(offline)
script=Path(sys.argv.pop(1))
sys.path.insert(0,str(script.parent))
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
"""
ENV = dict(
    THRUM_OFFLINE="1",
    PATH=os.defpath,
    VECLIB_MAXIMUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONHASHSEED="0",
)


def invoke(home, *args, missing=False):
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-c", LAUNCH, HERE / "run.py", "--home", home, *args],
        env=ENV,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    elapsed = time.perf_counter() - start
    if result.returncode != int(missing):
        raise RuntimeError(result.stderr + result.stdout)
    rows = [
        json.loads(line.replace(str(home), "$CACHE"))
        for line in result.stdout.splitlines()
    ]
    assert all(
        not (r["providerRequests"] or r["reviewCalls"] or r["retries"]) for r in rows
    )
    return rows, round(elapsed, 4)


def sample():
    with tempfile.TemporaryDirectory(dir=BANK) as tmp:
        home = Path(tmp)
        # Match raster.py flags. Never replace or delete the working library.
        started = time.perf_counter()
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                ROOT / "pipeline/raster.cpp",
                "-o",
                home / "raster.so",
            ],
            env=ENV | {"TMPDIR": str(home)},
            check=True,
        )
        compile_seconds = round(time.perf_counter() - started, 4)
        local = home / "inputs/orla"
        local.mkdir(parents=True)
        for k in ["sheet", "normal", "depth"]:
            shutil.copyfile(BANK / "inputs/orla" / (k + ".png"), local / (k + ".png"))
        recipe = json.loads((HERE / "orla.json").read_text())
        edited = copy.deepcopy(recipe)
        edited["stages"][-1]["settings"]["iterations"] = 3
        (home / "edit.json").write_text(json.dumps(edited))
        measurements = {}

        def execute(label, *args, folder=home):
            rows, elapsed = invoke(folder, *args)
            r = rows[0]
            measurements[label] = dict(
                wallSeconds=elapsed,
                processPeakBytes=r["processPeakBytes"],
                verifiedBytes=r["verifiedBytes"],
                stages=[[s["stage"], s["state"], s["seconds"]] for s in r["stages"]],
            )
            return r

        first = execute("cold", "orla")
        again = execute("unchanged", "orla")
        assert first["builds"] == again["builds"]
        assert all(s["state"] == "reuse" for s in again["stages"])
        # Remove unrelated diagnostic branches. The strict hull still fixes
        # the depth offsets, even for the separate arm initialization.
        candidate = copy.deepcopy(recipe)
        candidate["stages"] = [
            s for s in candidate["stages"] if s["id"] in {"strict", "arms", "guided"}
        ]
        (home / "candidate.json").write_text(json.dumps(candidate))
        slim = execute(
            "candidate",
            home / "candidate.json",
            "--inputs",
            local,
            folder=home / "lean",
        )
        assert slim["builds"] == {
            k: first["builds"][k] for k in ("strict", "arms", "guided")
        }
        plan = execute("editPlan", home / "edit.json", "--plan")
        edit = execute("edit", home / "edit.json")
        for r in (plan, edit):
            assert [s["stage"] for s in r["stages"] if s["state"] != "reuse"] == [
                "guided",
                "guided · export and check",
            ]
        assert [
            k for k in edit["builds"] if edit["builds"][k] != first["builds"][k]
        ] == ["guided"]
        clean = execute(
            "cleanEdit", home / "edit.json", "--inputs", local, folder=home / "other"
        )
        assert clean["builds"] == edit["builds"]
        # Work only on the disposable copy. No approved input is changed.
        (local / "depth.png").rename(local / "absent")
        gap, _ = invoke(home, "orla", "reel", "--plan", missing=True)
        assert (
            gap[0]["issues"] == ["Missing $CACHE/inputs/orla/depth.png"]
            and gap[1]["stages"]
        )
        mixed, _ = invoke(home, "orla", "reel", missing=True)
        assert mixed[1]["builds"]["both"] and mixed[0]["issues"] == gap[0]["issues"]
        (local / "absent").rename(local / "depth.png")
        resumed = execute("restored", "orla")
        assert resumed["builds"] == first["builds"] and all(
            s["state"] == "reuse" for s in resumed["stages"]
        )
        return dict(
            sample=measurements,
            compileSeconds=compile_seconds,
            environment=first["environment"],
            original=first["builds"],
            edit=edit["builds"]["guided"],
            missing=gap[0]["issues"][0],
            independent=mixed[1]["builds"]["both"],
        )


if __name__ == "__main__":
    runs = [sample() for _ in range(3)]
    assert all(
        r["original"] == runs[0]["original"] and r["edit"] == runs[0]["edit"]
        for r in runs
    )
    summary = {
        k: round(statistics.median(r["sample"][k]["wallSeconds"] for r in runs), 4)
        for k in runs[0]["sample"]
    }
    print(
        json.dumps(
            dict(
                samples=[r["sample"] for r in runs],
                compileSeconds=[r["compileSeconds"] for r in runs],
                medians=summary,
                threads=1,
                requestCount=0,
                reviewCount=0,
                retries=0,
                **{
                    k: v
                    for k, v in runs[0].items()
                    if k not in ("sample", "compileSeconds")
                },
            ),
            indent=2,
        )
    )
