"""Measure the effect of excluding the cut neck boundary on five saved head sheets."""

import json
from reference_views import check_heads
from recipe import DEVELOPMENT
from texture import sheet


def compare(name):
    row, code = sheet(name, "head")
    before, after = [check_heads(row, neck) for neck in (False, True)]
    result = {}
    for angle in row["views"]:
        a = before["metrics"][angle]["y"]
        b = after["metrics"][angle]["y"]
        if a["slope"] != b["slope"]:
            raise ValueError("Changed interior")
        result[angle] = dict(edge=a["edge"], trimmed=b["edge"], slope=b["slope"])
    return dict(key=code, before=before["axes"], after=after["axes"], vertical=result)


if __name__ == "__main__":
    print(json.dumps({name: compare(name) for name in DEVELOPMENT}, indent=2))
