"""Seed only a fresh private notebook with the latest local pod summary."""
import json
from pathlib import Path
import sys

from pod_display import banner

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "proof/83-body"))
import h3_active


def write(target):
    try:
        status = h3_active.snapshot(live=False)
    except ValueError as err:
        status = dict(error=str(err))
    book = json.loads((HERE / "Orla.ipynb").read_bytes())
    step = ('<div style="background:#edf6f3;padding:18px;border-radius:8px;color:#143d39;font-size:15px">'
            '<b>Open the controls</b>　Choose <b>Run → Run All Cells</b> in the menu above. '
            'The first camera and prompt will appear here.</div>')
    data = {"text/html": banner(status) + step,
            "text/plain": "Choose Run → Run All Cells in the menu above to preview your first shot."}
    book["cells"][1]["outputs"] = [dict(output_type="display_data", metadata={}, data=data)]
    with target.open("x") as out:
        json.dump(book, out, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
