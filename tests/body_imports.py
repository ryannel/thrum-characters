"""Scope the proof scripts' unqualified imports to the tests that own them."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch


ROOT=Path(__file__).resolve().parents[1]
BODY=ROOT/"proof/83-body"
STUDY=BODY.parent/"82-references"


@contextmanager
def study_imports():
    # Earlier studies also export capture, bank and review under bare names.
    # Restore the path initialisers as well so later studies can import afresh.
    names={f.stem for f in STUDY.glob("*.py")}
    names.update(("h3_publish","h3_front_maps","h3_front_nano"))
    previous={k:sys.modules.pop(k) for k in names if k in sys.modules}
    try:
        with patch.object(sys,"path",[str(BODY),str(STUDY),str(ROOT/"pipeline"),*sys.path]):
            yield
    finally:
        for name in names:
            sys.modules.pop(name,None)
        sys.modules.update(previous)
