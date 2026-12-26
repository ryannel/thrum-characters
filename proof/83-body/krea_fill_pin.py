"""Bind private files and the seventh worker receipt to the earlier evidence."""

from argparse import ArgumentParser
from hashlib import sha256
from zipfile import ZipFile, ZipInfo

from krea_camera import HERE, CAMERAS
from krea_archive import package
from krea_fill import ROOT, PREV, PRIOR
from krea_fill_audit import inspect, photo
from krea_fill_pack import original, put
from krea_fill_plan import TURNS
from krea_fill_run import check, account, LIMIT
from krea_review import digest, bank
from krea_seed_export import difference
from krea_spend import ledger
from krea_switch import FIRST, ROOT as FIFTH

PIN = HERE / "krea-fill.json"
TEXT = "Orla-Krea-707-text"
POSE = "Orla-Krea-707-cameras"
SHORT = "Orla-707-small"


def pick(name):
    raw = bank.read(ROOT / "portraits.json")
    poses = bank.read(ROOT / "pose-proof.json")
    receipt = bank.read(PREV / "all-receipts.json")
    control = bank.read(PREV / "camera-proof.json")
    if control["angles"] != poses["angles"]:
        raise ValueError("Check prior camera labels")
    if name not in raw["records"]:
        raise ValueError("Check portrait")
    with ZipFile(FIRST / (SHORT + ".zip"), "w") as z:
        z.writestr(
            ZipInfo("README.txt"),
            (
                "Orla  |  private stock Krea 2 Turbo test, 768 px wide.\n\n"
                "Start with casting/"
                + name
                + ".png. Each portrait has a chronological prompt "
                "and the exact ComfyUI API graph. The casting portraits came entirely from text.\n\n"
                "head/ contains the ten original 768 x 960 bare 606 camera controls (lockone). "
                "This is the most coherent pose test. Check stray hair at the nape, the "
                "underside and the lighting before relying on any contours. "
                "The camera tests use a posed guide, spatial conditioning and community Anygles. "
                "Neither set is a direct rotation of the new freckled portrait.\n\n"
                "rejected/ contains the separate flatter experiment. It mixes the earlier 707 "
                "portrait (repeatportrait) with the bare 606 portrait generated from text. "
                "Reject the broken left quarter jaw, neck and crown. "
                "These images are for likeness and pose review. Light, inferred anatomy and "
                "individual freckles are unreliable for baking.\n\n"
                "body/ contains the earlier matched Open hands body exposures from the "
                "text-only O 606 study, subject A, run one, in an opaque blue swimsuit. "
                "These are 768 x 1152, acquired separately with the same pose and camera axes. "
                "Camera boxes in angles.csv give the approximate head crop in the original body "
                "image, in pixels from top left. The two exposures can differ in anatomy, "
                "shading and scale. Do not treat them as one measured photograph.\n\n"
                "For the bare 606 camera inputs and both repeats see Orla-Krea-camera-latents.zip. "
                "For the flatter experiment and its inputs see "
                + POSE
                + ".zip. For all text timing tests see "
                + TEXT
                + ".zip.\n"
            ).encode(),
        )
        for n in dict.fromkeys((name, "repeatportrait")):
            original(z, n, raw["records"][n], "casting/")
        labels = ["index,view,yaw_deg,elevation_deg,x0,y0,x1,y1"]
        for i, v in enumerate(CAMERAS, 1):
            n = TURNS[0] + v
            earlier = "lockone" + v
            expected = receipt[earlier]["photo"]
            if (
                expected != receipt["locktwo" + v]["photo"]
                or not control["guardedRepeat"][v]["identical"]
            ):
                raise ValueError("Check 606 repeat " + v)
            put(z, f"head/{i:02}-{v}.png", PREV / (earlier + ".png"), expected)
            put(z, f"rejected/{i:02}-{v}.png", photo(n), poses["records"][n]["photo"])
            put(
                z,
                f"body/{i:02}-{v}.png",
                FIFTH / ("oneabody" + v + ".png"),
                poses["body"][v]["photo"],
            )
            labels.append(
                ",".join(
                    map(str, [i, v, *poses["angles"][v], *poses["body"][v]["box"]])
                )
            )
        z.writestr(ZipInfo("angles.csv"), ("\n".join(labels) + "\n").encode())
    return package(SHORT)


def verify(name):
    total = account(closed=True)
    job = ledger(ROOT, require_closed=True)["leases"][0]
    older = HERE / "krea-latent.json"
    if (
        digest(older) != PRIOR
        or digest(PREV / "all-receipts.json") != bank.read(older)["receipts"]
    ):
        raise ValueError("Earlier evidence changed")
    known = check()
    if len(known) != LIMIT or any(
        {p.stem for p in ROOT.glob("*." + ext)} != set(known)
        for ext in ("sent", "history", "sha")
    ):
        raise ValueError("Incomplete planned test")
    data = inspect(list(known), quick=True)
    prior = {
        bank.read(p)["prompt"][1]
        for origin in (FIRST, FIFTH, PREV)
        for p in origin.glob("*.history")
        if p.with_suffix(".sent").exists()
    }
    for n, r in data.items():
        if r["request"] in prior:
            raise ValueError("Earlier request " + n)
    token = bank.encode(data)
    (ROOT / "all-receipts.json").write_bytes(token)
    raw = bank.read(ROOT / "portraits.json")
    pose = bank.read(ROOT / "pose-proof.json")
    records = {**raw["records"], **pose["records"], **pose["pilots"]["records"]}
    if set(records) != set(data):
        raise ValueError("Exposure partition")
    for n, r in data.items():
        if any(records[n].get(k) != v for k, v in r.items()):
            raise ValueError(n)
    matches = {v: difference(*(photo(k + v) for k in TURNS)) for v in CAMERAS}
    if matches != pose["repeats"]:
        raise ValueError("Wrong matches")
    packages = {SHORT: pick(name)}
    for dest, part in ((TEXT, "portraits"), (POSE, "pose-proof")):
        packages[dest] = package(dest)
        with ZipFile(FIRST / (dest + ".zip")) as z:
            if z.read("evidence.json") != (ROOT / (part + ".json")).read_bytes():
                raise ValueError("Wrong report")
            for n, r in records.items():
                if bool(r["inputs"]) != (dest == POSE):
                    continue
                folder = r["group"] + "/" if r["inputs"] else ""
                if (
                    sha256(z.read(folder + n + ".png")).hexdigest() != r["photo"]
                    or sha256(z.read(folder + n + ".json")).hexdigest() != r["graph"]
                ):
                    raise ValueError(n)
    return dict(
        previous=PRIOR,
        receipts=sha256(token).hexdigest(),
        pictures=len(data),
        finalSamplers=len(data),
        textOnly=len(raw["records"]),
        pose=len(pose["records"]),
        pilots=len(pose["pilots"]["records"]),
        earlier=raw["records"]["repeatportrait"]["earlier"],
        portrait=name,
        original=raw["records"][name]["photo"],
        gap=raw["records"][name]["gap"],
        choice=pose["chosen"],
        repeat=sum(v["identical"] for v in matches.values()),
        low={v: [d["medianPx"], d["maximumPx"]] for v, d in pose["low"].items()},
        packages=packages,
        begin=job["started"],
        end=job["through"],
        status=job["state"],
        seconds=job["seconds"],
        rate=job["rate"],
        estimatedUSD=total["estimatedUSD"],
        budgetUSD=total["budgetUSD"],
        viewer=raw["urls"][name],
        links=pose["urls"],
        signed=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pin", metavar="NAME")
    args = cli.parse_args()
    choice = args.pin or bank.read(PIN)["portrait"]
    token = bank.encode(verify(choice))
    if args.pin:
        with PIN.open("xb") as f:
            f.write(token)
    if PIN.read_bytes() != token:
        raise ValueError("Check the lighting calibration archive")
    print("Verified", digest(PIN))
