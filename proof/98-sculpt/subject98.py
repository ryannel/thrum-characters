"""Source and artifact locations shared across sculpt stages, including subprocesses."""

from dataclasses import dataclass
import json
from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Subject:
    home: Path
    raw: Path
    stem: str
    years: int
    frame: str

    @property
    def title(self):
        return "ORLA     /     E" if self.stem == "Orla-E" else self.stem.upper()

    @property
    def blend(self):
        return self.stem + ".blend"

    @property
    def glb(self):
        return self.stem + ".glb"


def select(name="", root=ROOT):
    cache = root / ".cache"
    if not name or name == "E":
        return Subject(
            cache / "sculpt98" / "E", cache / "body83" / "turn", "Orla-E", 26, "female"
        )
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name):
        raise ValueError("Check study name")
    home = cache / "sculpt98" / name
    if (
        not home.resolve().is_relative_to((cache / "sculpt98").resolve())
        or home.is_symlink()
    ):
        raise ValueError("Study root must be private")
    src = json.loads((home / "subject.json").read_bytes())
    raw = (cache / src["folder"]).resolve()
    if not raw.is_relative_to(cache.resolve()) or raw == cache.resolve():
        raise ValueError("Use a study in the private cache")
    if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,60}", src["stem"]):
        raise ValueError("Choose a portable asset name")
    if (
        src["id"] != name
        or type(src["years"]) is not int
        or not 18 <= src["years"] <= 100
        or src["frame"] not in ("male", "female")
    ):
        raise ValueError("Check adult design")
    return Subject(home, raw, src["stem"], src["years"], src["frame"])


SUBJECT = select(os.environ.get("THRUM_SCULPT_SET", ""))
