"""Development-only threshold choice followed by read-only held-out scoring."""

from pathlib import Path
from time import perf_counter
import argparse
import json
import cv2
import numpy as np
import torch
from .cmp import samples, matches, metrics, DIGEST
from .window_net import detect, load, score
from ....receipts import atomic_write_json, sha256_file

SCALES = (288, 416, 608)


def pool(sets):
    """Cluster boxes across scales. At most one contribution per scale and flip."""
    raw = np.concatenate(sets)
    ids = np.repeat(np.arange(len(sets)), [len(rows) for rows in sets])
    order = np.argsort(-raw[:, 4])
    result = []
    while len(order):
        i = order[0]
        a = raw[i]
        b = raw[order]
        common = (
            (np.minimum(a[2:4], b[:, 2:4]) - np.maximum(a[:2], b[:, :2]))
            .clip(min=0)
            .prod(1)
        )
        u = (a[2:4] - a[:2]).prod() + (b[:, 2:4] - b[:, :2]).prod(1) - common
        support = common / u > 0.38
        cluster = order[support]
        order = order[~support]
        _, keep = np.unique(ids[cluster], return_index=True)
        votes = raw[cluster[keep]]
        center = np.average(votes[:, :4], axis=0, weights=votes[:, 4] ** 2)
        confidence = votes[:, 4].sum() / len(sets)
        result.append([*center, float(confidence)])
    return np.array(result, np.float32).reshape(-1, 5)


def proposals(model, image):
    w = image.shape[1]
    predict = []
    for size in SCALES:
        pred = detect(model, image, size, 0.12)
        mirror = detect(model, cv2.flip(image, 1), size, 0.12)
        mirror[:, [0, 2]] = w - mirror[:, [2, 0]]
        predict.extend([pred, mirror])
    return predict[2], pool(predict)


def subset(pred, threshold):
    return pred[pred[:, 4] >= threshold]


def overlay(image, pred, truth):
    display = image.copy()
    good = matches(pred, truth)
    true = {j for j, _, _ in good}
    found = {k for _, k, _ in good}
    for i, box in enumerate(truth):
        if i not in found:
            cv2.rectangle(
                display,
                tuple(np.rint(box[:2]).astype(int)),
                tuple(np.rint(box[2:]).astype(int)),
                (51, 63, 246),
                3,
            )
    for i, box in enumerate(pred):
        cv2.rectangle(
            display,
            tuple(np.rint(box[:2]).astype(int)),
            tuple(np.rint(box[2:4]).astype(int)),
            (68, 230, 102) if i in true else (32, 167, 245),
            2,
        )
    return display


def settings(folder):
    report = json.loads((folder / "operating-point.json").read_text())
    if report["model"] != sha256_file(folder / "best.npz") or report[
        "source"
    ] != sha256_file(Path(__file__)):
        raise ValueError(
            "Detector changed. Select settings on development data before testing."
        )
    return report


def evaluate(archive, folder, partition):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = load(folder / "best.npz")
    test = partition == "test"
    if test:
        selected = settings(folder)
    else:
        selected = dict(
            model=sha256_file(folder / "best.npz"),
            source=sha256_file(Path(__file__)),
            dataset=DIGEST,
            multiscale=SCALES,
            thresholds=[],
        )
    predictions = []
    elapsed = []
    for uid, im, truth, shop in samples(archive, partition):
        t = perf_counter()
        pred = proposals(model, im)
        elapsed.append(perf_counter() - t)
        predictions.append((uid, im, truth, shop, pred))
    for k, name in enumerate(("single", "ensemble")):

        def score_at(threshold):
            return [
                score(uid, truth, shop, subset(pred[k], threshold))
                for uid, _, truth, shop, pred in predictions
            ]

        if test:
            decision = selected["thresholds"][k]
        else:
            options = [
                (metrics(score_at(t))["f1"], float(t))
                for t in np.arange(0.15, 0.80, 0.025)
            ]
            decision = round(max(options)[1], 3)
            selected["thresholds"].append(decision)
        results = score_at(decision)
        total = metrics(results)
        shops = metrics([r for r in results if r["shop"]])
        print(name, partition, decision, total, "shops", shops, flush=True)
        atomic_write_json(
            folder / f"{partition}-{name}.json",
            dict(
                all=total,
                shops=shops,
                per_image=results,
                threshold=decision,
                dataset=DIGEST,
                model=selected["model"],
                median_ensemble_seconds=round(float(np.median(elapsed)), 4),
            ),
        )
    if not test:
        atomic_write_json(folder / "operating-point.json", selected)
    # Private diagnostics only. Attribution and CC BY-SA live in the run receipt.
    directory = folder / partition
    directory.mkdir(exist_ok=True, parents=True)
    for uid, im, truth, shop, pred in predictions:
        p = subset(pred[1], decision)
        cv2.imwrite(str(directory / f"{uid:04}.jpg"), overlay(im, p, truth))
    atomic_write_json(
        directory / "provenance.json",
        dict(
            source="https://cmp.felk.cvut.cz/~tylecr1/facade/",
            label="CMP Facade Database, R. Tyleček and R. Šára, GCPR 2013",
            licence="CC BY-SA",
            changes="Window detector overlay for private evaluation. Green matched, red missed, gold false detection.",
            dataset=DIGEST,
            weights=selected["model"],
        ),
    )
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("partition", choices=("development", "test"))
    evaluate(**vars(p.parse_args()))
