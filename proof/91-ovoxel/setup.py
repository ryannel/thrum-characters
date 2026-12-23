"""Prepare pinned sources strictly offline, keeping the original checkouts untouched."""

from provision import CACHE
import subprocess, sys, tarfile, io
import os, json

REPOS = {
    "apple": (CACHE / "apple", "d58628f4f5b9c3de8274cb110074154f4b31cef2"),
    "apple/TRELLIS.2": (
        CACHE.parent / "shape85/trellis",
        "75fbf0183001ed9876c8dbb35de6b68552ee08bd",
    ),
    "utils": (CACHE / "utils", "9a4eb15e4021b67b12c460c7057d642626897ec8"),
}


def setup():
    dst = CACHE / "native"
    for folder, (repo, revision) in REPOS.items():
        cmd = ["git", "-C", str(repo), "archive", revision]
        if folder.endswith("TRELLIS.2"):
            cmd += ["trellis2"]
        with tarfile.open(
            fileobj=io.BytesIO(
                subprocess.check_output(
                    cmd, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}
                )
            )
        ) as f:
            f.extractall(dst / folder, filter="data")
    root = dst / "apple"
    subprocess.run([sys.executable, "patches/mps_compat.py"], cwd=root, check=True)
    (dst / "setup.json").write_text(
        json.dumps({k: v[1] for k, v in REPOS.items()}, indent=2)
    )


if __name__ == "__main__":
    setup()
