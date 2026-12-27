"""Offline R&D benchmark on the unmodified CMP Facade Database base archive.

Radim Tyleček and Radim Šára, Spatial Pattern Templates for Recognition of Objects
with Regular Structure, GCPR 2013. https://cmp.felk.cvut.cz/~tylecr1/facade/
The authors list CC BY-SA. Keep the archive and derived studies separate from exports.
"""

from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree
import cv2
import numpy as np
from ....receipts import sha256_file

DIGEST = "5cff59b2156dad44e00777ee43960357b44c1522bd2f8701e52bc6026305a29a"


def split(uid):
    if uid % 5 == 0:
        return "test"
    if uid % 15 == 1:
        return "development"
    return "train"


def samples(archive, partition):
    if sha256_file(archive) != DIGEST:
        raise ValueError("Expected the 378-photo CMP base archive. No network use.")
    with ZipFile(archive) as z:
        for f in sorted(z.namelist()):
            if not f.endswith(".jpg"):
                continue
            uid = int(Path(f).stem[-4:])
            if split(uid) != partition:
                continue
            image = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            # The annotation format uses MATLAB row then column. Verify against
            # actual pixels. The PNG index masks omit windows behind other labels.
            root = ElementTree.fromstring(
                b"<data>" + z.read(f[:-3] + "xml") + b"</data>"
            )
            boxes = []
            shop = False
            for obj in root.iter("object"):
                label = obj.findtext("labelname").strip()
                if label == "shop":
                    shop = True
                if label != "window":
                    continue
                ys = [float(pt.text) * h for pt in obj.findall("points/x")]
                xs = [float(pt.text) * w for pt in obj.findall("points/y")]
                if (
                    len(xs) == 2
                    and len(ys) == 2
                    and max(xs) > min(xs)
                    and max(ys) > min(ys)
                ):
                    boxes.append([min(xs), min(ys), max(xs), max(ys)])
            yield uid, image, np.asarray(boxes, np.float32).reshape(-1, 4), shop


def matches(predictions, truth, threshold=0.5):
    """Match confidence-ordered predictions to unclaimed annotations by box IoU."""
    if len(predictions) == 0 or len(truth) == 0:
        return []
    pred = predictions[:, None, :4]
    gt = truth[None, :, :]

    def area(b):
        return np.maximum(0, b[..., 2:4] - b[..., :2]).prod(-1)

    sides = np.minimum(pred[..., 2:4], gt[..., 2:4]) - np.maximum(
        pred[..., :2], gt[..., :2]
    )
    intersection = np.maximum(0, sides).prod(-1)
    iou = intersection / np.maximum(1e-8, area(pred) + area(gt) - intersection)
    result = []
    for j in np.argsort(-predictions[:, 4]):
        k = iou[j].argmax()
        if iou[j, k] >= threshold:
            result.append((int(j), int(k), float(iou[j, k])))
            iou[:, k] = 0
    return result


def metrics(rows):
    a = sum(row["predictions"] for row in rows)
    b = sum(row["windows"] for row in rows)
    n = sum(row["matched"] for row in rows)
    return dict(
        images=len(rows),
        shop_images=sum(row["shop"] for row in rows),
        windows=b,
        predictions=a,
        matched=n,
        precision=round(n / max(1, a), 4),
        recall=round(n / max(1, b), 4),
        f1=round(2 * n / max(1, a + b), 4),
        complete_images=sum(
            row["matched"] == row["windows"] == row["predictions"] for row in rows
        ),
    )
