"""Replay the extreme-angle failures and the projected frontal controls offline."""

from urllib.parse import urlencode

from krea_landmarks import CHECK, direct
from krea_validation import HOME, OUT, INPUT, bank, pilot_summary, read
from krea_refit import prepare, compare_anchor, TARGET
from krea_review import report, publish, URL
from krea_repeat import VIEWS10, CAMERAS

BASE = ["front", "quarter", "lowleft", "topright", "rear", "profile"]
EXTREME = ["lowleft", "topright"]
SCALE = CHECK + ["profile"]


def gallery(prefixes, views, result):
    ids = []
    for tag in prefixes:
        items = {VIEWS10[CAMERAS.index(v)]: tag + v for v in views}
        rows = {}
        for name in items.values():
            q = report(HOME / (name + ".png"), True)
            q["graph"] = result[name]["graph"]
            rows[name] = q
        ids.append(publish(tag, items, rows))
    return (
        URL
        + ids[0]
        + "&"
        + urlencode(
            dict(
                b=ids[1],
                region="Fit",
                u=VIEWS10[CAMERAS.index(views[0])],
                v=VIEWS10[CAMERAS.index(views[0])],
            )
        )
    )


def main():
    names = [p + v for p in ("fixed", "fixedb") for v in BASE]
    names.extend(p + v for p in ("guidefix", "guidefixb") for v in EXTREME)
    names.extend("spacing" + v for v in SCALE)
    result = pilot_summary(names)
    for k, data in result.items():
        if data["samplerCached"]:
            raise ValueError("Check pilot sample " + k)
    for v in SCALE:
        prepare(v, prefix="spacing", denoise=0.44, verify_only=True)
    for i in ("", "b"):
        for v in EXTREME:
            a, b = (read(k + i + v) for k in ("guidefix", "fixed"))
            for k in ("save", "start"):
                a.pop(k)
                b.pop(k)
            a["sampler"]["inputs"].pop("denoise")
            b["sampler"]["inputs"].pop("denoise")
            if a != b:
                raise ValueError("Other differences in ablation")
    urls = [
        gallery(("guidefixb", "fixedb"), EXTREME[::-1], result),
        gallery(("guidefix", "fixed"), EXTREME, result),
        gallery(
            ("fixed", "spacing"), ["front", "quarter", "lowleft", "profile"], result
        ),
    ]
    frontal = compare_anchor(
        dict(
            target=TARGET,
            control=INPUT / read("fixedfront")["source"]["inputs"]["image"],
            fixed=HOME / "fixedfront.png",
            spacing=HOME / "spacingfront.png",
            before=INPUT / read("fixedfront")["start"]["inputs"]["image"],
            after=INPUT / read("spacingfront")["start"]["inputs"]["image"],
        )
    )
    evidence = dict(
        tests=result, urls=urls, anchors=frontal, landmarks=direct("spacing")
    )
    (OUT / "pilots.json").write_bytes(bank.encode(evidence))
    print({k: v.get("distance") for k, v in frontal.items()}, flush=True)
    return evidence


if __name__ == "__main__":
    main()
