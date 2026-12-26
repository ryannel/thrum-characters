"""Audit the same 48 archived facial points from Ciara's hair comparison."""

from krea_provenance import d, root, locate, indices, sha, mp, json, np, normalise

PIN = "933954b0c4fe568862ade73222c9d3f350e463480d23018a50d7cd09c5c91ddb"
TRIALS = {
    "hairbob707": "h00_bob",
    "haircopper707": "h02_long_red",
    "hairredbob707": "h03_bob_red",
}


def residual(p, q):
    a, b = [normalise(x) for x in (p, q)]
    u, _, r = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ r))
    return round(float(np.sqrt(((a @ u @ r - b) ** 2).sum(axis=1).mean())), 5)


def audit():
    path = d / "likeness-707.json"
    if sha(path) != PIN:
        raise ValueError("Check geometry archive")
    rows = json.loads(path.read_text())
    recipe = json.loads((d / "hair-var-01.json").read_text())
    camera = recipe["framings"][0]
    target = "inputs/target"
    original = {}
    for name, key in TRIALS.items():
        (match,) = [
            i
            for i, f in enumerate(rows["ref"])
            if "/hair-var-01/body_" + key + "_front_s707-" in f
            and not f.endswith("|mirror")
        ]
        original[name] = np.array(rows["channels"]["geom"]["bank"][match])
        (v,) = [v for v in recipe["variants"] if v["id"] == key]
        g = json.loads((root / (name + ".json")).read_text())
        prompt = " ".join((camera["lead"], v["text"], camera["tail"]))
        if (
            prompt != g["positive"]["inputs"]["text"]
            or g["sampler"]["inputs"]["seed"] != 707
            or g["sampler"]["inputs"]["steps"] != 8
            or v["strength"] != 0
            or sha(root / (name + ".png")) != (root / (name + ".sha")).read_text()
        ):
            raise ValueError(name)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3,
    ) as fm:
        incoming = {f: locate(fm, f)[indices] for f in [target, *TRIALS]}
    results = {}
    for name, stored in original.items():
        if stored.shape != (48, 3):
            raise ValueError("Check point list")
        new = incoming[name]
        diff = np.linalg.norm((new - stored)[:, :2], axis=1)
        results[name] = dict(
            archivedToSupplied=residual(stored, incoming[target]),
            turboToSupplied=residual(new, incoming[target]),
            archivedToTurbo=residual(stored, new),
            sameGridErrorMedianPx=round(float(np.median(diff)), 2),
            archivedOuterEyeSpan=round(
                float(np.linalg.norm((stored[10] - stored[13])[:2])), 2
            ),
            turboOuterEyeSpan=round(float(np.linalg.norm((new[10] - new[13])[:2])), 2),
            archiveXY=stored[:, :2].round(2).tolist(),
            turboXY=new[:, :2].round(2).tolist(),
        )
        print(name, {k: v for k, v in results[name].items() if not k.endswith("XY")})
    data = dict(archive=PIN, mediapipe=mp.__version__, matched=results, points=indices)
    (d / "bob-geometry.json").write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n"
    )
    return data


if __name__ == "__main__":
    audit()
