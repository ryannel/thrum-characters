"""Compare the supplied portrait to the metrics recorded with Media Lab's A8.

Use the isolated legacy Face Mesh interpreter. Only geometry and source data are
read. No remote code, face recognition model, model download or GPU job here.
"""

import csv
import hashlib
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import json

root = Path(__file__).resolve().parents[2] / ".cache/krea83"
d = root / "history"
COMMIT = "d82a5db825b8a37c7b0fec1d92a510b990502dbb"
PINS = {
    "v6-manifest.json": "38e176749febb1fa8868c97068ae00d49f2f1df839e7d4276afe624c9222c154",
    "v6-bank.json": "4e26507e95ee4f9189820dca8459de722c53cb0b9ade62a1ccc2a3ce47adf8ca",
    "v6-archive.csv": "cdcfdd8f12594fc2ace6bbc98b99aa3fa30383b359bc17ca913fb7d429b4d7f0",
    "v6-raw.csv": "2c9d3900efc9059ff79903ec8d485e52625050878e230eb91f08f7fabfc8717f",
    "v6-cells-original.py": "41033df961c9f8c8375c28c9076231684fba1de19d98768d5fe6e39b0e973626",
    "v6-likeness.py": "bd416096c1e48e0057c020073a952eae1e86166a753c378efcb149ea0384e6ff",
    "v6-template.json": "2852cadddeabf6109de133054696402ce80302794894ff7099b6c0125b7abe21",
    "v6-original-assemble.py": "243ea767c7cbb1e687eb912810dd7e5c7a9af96f41acaaf03812515e1d398350",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(fm, file):
    img = cv2.imread(str(root / (file + ".png")))
    h, w = img.shape[:2]
    t = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    a = np.array(
        [(z.x * w, z.y * h, z.z * w) for z in t.multi_face_landmarks[0].landmark]
    )
    return a


def pose(pts):
    return (
        np.linalg.norm(pts[33, :2] - pts[263, :2]),
        (pts[454][2] - pts[234][2]) / np.linalg.norm(pts[454][:2] - pts[234][:2]),
    )


# Reimplement the 48-point camera comparison from the dated script. A later
# version uses fewer points and cannot be compared to these recorded values.
indices = [
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    33,
    133,
    362,
    263,
    159,
    145,
    386,
    374,
    168,
    6,
    197,
    195,
    4,
    1,
    98,
    327,
    115,
    344,
    234,
    454,
    116,
    345,
    111,
    340,
    50,
    280,
    127,
    356,
    162,
    389,
    21,
    251,
    172,
    397,
    136,
    365,
    58,
    288,
]


def normalise(x):
    q = x - x.mean(0)
    return q / np.sqrt(np.mean(np.sum(q * q, axis=1)))


def score(pts):
    eye, yaw = pose(pts)
    data = json.loads((d / "v6-bank.json").read_text())
    g = data["channels"]["geom"]
    diff = np.abs(np.array(data["yaws"]) - yaw)
    chosen = sorted(
        (
            i
            for i, name in enumerate(data["ref"])
            if not name.endswith("|mirror") and diff[i] <= 0.35
        ),
        key=lambda i: diff[i],
    )[:3]
    assert len(chosen) == 3
    a = normalise(pts[indices])
    values = []
    for i in chosen:
        b = normalise(np.array(g["bank"][i]))
        u, s, v = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.sign(np.linalg.det(u @ v))
        values.append(np.sqrt(np.mean(np.sum((a @ u @ v - b) ** 2, axis=1))))
    metric = float(np.median(values))
    bands = g["bands"]
    centre, spread = [
        np.interp(
            abs(yaw),
            [0.15, 0.6, 1.4],
            [bands[name][key] for name in ["front", "tq", "profile"]],
        )
        for key in ("median", "iqr")
    ]
    return dict(
        iod=round(eye),
        yaw=round(float(yaw), 2),
        geom=round(metric, 4),
        geom_z=round(float((metric - centre) / spread), 2),
    )


def check_graph():
    a = next(
        x
        for x in json.loads((d / "v6-manifest.json").read_text())
        if x["cell"] == "A8_H_front_soft"
    )
    g = json.loads((root / "labsoft.json").read_text())
    template = json.loads((d / "v6-template.json").read_text())
    if not (
        a["source"] == "A8_H_front_soft_s707.png"
        and a["size"] == "1024x1280"
        and a["seed"] == 707
        and a["healed"] == 1
        and not a["mirrored"]
        and a["prompt"] == g["positive"]["inputs"]["text"]
    ):
        raise ValueError("Wrong generation")
    # Preserve negative conditioning, latent type, sampling and decoder links.
    # Bypass the original strength-zero character node. Verify the stock override.
    key = {
        "4": "base",
        "5": "clip",
        "6": "vae",
        "8": "latent",
        "9": "positive",
        "10": "negative",
        "11": "sampler",
        "12": "decode",
        "13": "save",
    }
    template["6"]["inputs"]["vae_name"] = "wan_2.1_vae.safetensors"
    template["8"]["inputs"].update(width=1024, height=1280)
    template["9"]["inputs"]["text"] = a["prompt"]
    template["11"]["inputs"].update(model=["4", 0], seed=707, steps=12, cfg=1.0)
    template["13"]["inputs"]["filename_prefix"] = "labsoft"
    expected = {}
    for k, name in key.items():
        n = template[k]
        for slot, u in n["inputs"].items():
            if isinstance(u, list):
                u[0] = key[u[0]]
        expected[name] = n
    if (
        expected != g
        or sha(root / "labsoft.png")
        != "a3929a307c2ab4290ad673ba58ccfd2bb7bddc9a95e209ed81c0c7fe58c747f4"
    ):
        raise ValueError("Replay graph or output differs")
    return dict(
        cell=a["cell"],
        source=a["source"],
        promptDigest=hashlib.sha256(a["prompt"].encode()).hexdigest(),
        seed=a["seed"],
        size=a["size"],
        steps=12,
        cfg=1,
        graph=sha(root / "labsoft.json"),
        photo=sha(root / "labsoft.png"),
    )


def rows(name):
    with (d / name).open() as f:
        return [
            {
                **{k: float(row[k]) for k in ["iod", "yaw", "geom", "geom_z"]},
                "file": row["file"],
            }
            for row in csv.DictReader(f)
            if row["geom"] and row["yaw"]
        ]


def run():
    for name, h in PINS.items():
        if sha(d / name) != h:
            raise ValueError(name)
    target = sha(root / "inputs/target.png")
    if target != "13d97a39f9ed338e49fe3ea8f555ba88ddda2f435ab9401d95debd2afd1317ce":
        raise ValueError("Restore the original portrait")
    graph = check_graph()
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3,
    ) as fm:
        measures = {
            f: score(locate(fm, f))
            for f in ["inputs/target", "labsoft", "labshort", "labround"]
        }
    probe = measures["inputs/target"]
    archive = rows("v6-archive.csv")
    raw = rows("v6-raw.csv")
    hits = [
        r["file"] for r in archive + raw if all(r[k] == v for k, v in probe.items())
    ]
    if hits != ["characters/ciara/dataset/v6/ciara_A8_H_front_soft.png"]:
        raise ValueError((hits, probe))
    out = dict(
        commit=COMMIT,
        mediapipe=mp.__version__,
        target=target,
        a8=graph,
        hits=hits,
        geometry=measures,
        rowsCompared=[len(archive), len(raw)],
        a8Scores=[r for r in archive + raw if "A8_H_" in r["file"]],
        inputs=PINS,
    )
    (d / "provenance.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(hits, probe, out["rowsCompared"])


if __name__ == "__main__":
    run()
