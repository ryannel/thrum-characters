"""Replay a signed-off set in an isolated tree with no provider modules or receipts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from sets import inputs, required, reviewed, ROOT, HERE
from recipe import BODY
from bank import sources, key, filehash, REVIEW

GUARD = """import os,runpy,sys
def reject(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.gethostbyname'):
        raise AssertionError('Network access: '+event)
sys.addaudithook(reject)
assert not any(k in os.environ for k in ('GEMINI_API_KEY','GOOGLE_API_KEY','OPENAI_API_KEY'))
sys.path.insert(0,'proof/82-references')
sys.argv[0]='proof/82-references/sets.py'
runpy.run_path(sys.argv[0],run_name='__main__')
"""


def prove(name):
    cap, selection = inputs(name)
    approved = reviewed()[name]
    with tempfile.TemporaryDirectory(prefix="proof82-") as temp:
        dest = Path(temp).resolve()
        for folder in [ROOT / "pipeline", HERE]:
            shutil.copytree(
                folder,
                dest / folder.relative_to(ROOT),
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    "generate.py" if folder == HERE else "*.backup",
                    "capture.py" if folder == HERE else "*.bak",
                    "intake.py",
                    "*.so",
                ),
            )
        checks = []
        for path, digest in required(name, selection):
            target = dest / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            checks.append(digest)
        env = dict(
            PATH=os.environ["PATH"],
            TMPDIR=temp,
            HOME=temp,
            THRUM_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        results = {}

        def execute(label, action, issue=None):
            start = time.monotonic()
            proc = subprocess.run(
                [sys.executable, "-c", GUARD, action, name],
                cwd=temp,
                env=env,
                text=True,
                capture_output=True,
            )
            if not proc.stdout:
                raise RuntimeError(proc.stderr[-1250:])
            try:
                response = json.loads(proc.stdout.splitlines()[-1])
            except ValueError as exc:
                raise RuntimeError(proc.stdout[-340:] + proc.stderr[-850:]) from exc
            if issue:
                if proc.returncode == 0 or not any(
                    issue in m and str(body) in m for m in response["issues"]
                ):
                    raise AssertionError(response)
            elif (
                proc.returncode
                or response["report"] != approved["report"]
                or response["sources"] != approved["sources"]
            ):
                raise RuntimeError(str(response)[-850:] + proc.stderr[-650:])
            if response["providerRequests"] or response["reviewCalls"]:
                raise AssertionError("Unexpected provider activity")
            results[label] = dict(
                elapsed=round(time.monotonic() - start, 3),
                peakMiB=response.get("peakMiB"),
                report=response.get("report"),
                review=response.get("review"),
                stages={
                    r["stage"]: r["state"]
                    for r in response.get("timing", {}).get("cache", [])
                },
                issues=[s.replace(str(dest) + "/", "") for s in response["issues"]],
            )

        body = dest / sources(name, BODY)["colour"].relative_to(ROOT)
        execute("cold", "replay")
        # A first-attempt link should still work after an approval and a clean replay.
        original = key(dict(name=name, report=approved["report"], review=None))
        if filehash(dest / REVIEW.relative_to(ROOT) / (original + ".json")) != original:
            raise AssertionError("Original evaluation missing after replay")
        for i in range(3):
            execute(f"cached{i + 1}", "replay")
        hidden = body.with_suffix(".missing")
        body.rename(hidden)
        execute("missing", "plan", "Missing")
        body.write_bytes(b"damaged temporary copy")
        execute("damaged", "replay", "Changed")
        hidden.replace(body)
        field = dest / sources(name, cap["roles"][2])["colour"].relative_to(ROOT)
        field.write_bytes(b"invalid derived grid")
        execute("restored", "replay")
        return dict(
            name=name,
            inputs=len(checks),
            source=approved["sources"],
            first=original,
            results=results,
            providerRequests=0,
            reviewCalls=0,
            retries=0,
            python=sys.version.split()[0],
            environment="Copied scripts and source bytes, empty home and no provider entry points or payment receipts. Python audit hook rejects network calls.",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    print(json.dumps(prove(cli.parse_args().name), indent=2))
