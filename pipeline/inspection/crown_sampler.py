"""Source-only point proposals and cached single-crown segmentations.

Seed the decoder from enamel evidence in the photo. The rig, camera mesh
and per-character coordinates are deliberately unavailable to this code.
"""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from .records import checksum, signature
from .sam import stamp


def points(rgb, step, enamel=None):
    stamp(rgb)
    if not 0.04 <= step <= 0.32:
        raise ValueError("Check crop pitch")
    if enamel is None:
        # Legacy close mouth sheet only. This is a grid support test,
        # independent of the archived label map used for evaluation.
        r, a, b = rgb.astype(float).transpose(2, 0, 1)
        m = (a > 0.72 * r) & (a > 75) & (r > b) & (a > b - 5)
        H, W = m.shape
        y, x = np.ogrid[:H, :W]
        m &= (abs(y / H - 0.40) < 0.225) & (abs(x / W - 0.5) < 0.31)
    else:
        if enamel.dtype != bool or enamel.shape != rgb.shape[:2]:
            raise ValueError("Check enamel extent")
        m = enamel
    y, x = np.where(m)
    if not len(x):
        return np.empty((0, 2))
    tile = np.floor(np.c_[x, y] * step / 2.5).astype(int)
    idx, group = np.unique(tile, axis=0, return_inverse=True)
    group = group.ravel()
    result = []
    for i in range(len(idx)):
        sel = group == i
        if sel.sum() * step**2 < 1.6:
            continue
        result.append((x[sel].mean(), y[sel].mean()))
    return np.array(result).reshape(-1, 2)


def cache_predictions(net, path, rgb, pos):
    """Retain binary masks, model scores and the threshold stability fraction.
    Mirrored views are separate measurements and use independent grids.
    """
    import torch

    if (
        pos.ndim != 2
        or pos.shape[1] != 2
        or not np.isfinite(pos).all()
        or np.any(pos < 0.0)
        or np.any(pos >= rgb.shape[1::-1])
    ):
        raise ValueError("Check seed positions")
    uid = signature([stamp(rgb), net.version, pos.tolist(), checksum(Path(__file__))])
    if not path.exists():
        scores = []
        masks = []
        quality = []
        with torch.inference_mode():
            ip = net.processor(images=Image.fromarray(rgb), return_tensors="pt")
            feat = net.model.get_image_embeddings(ip.pixel_values)
            for i in range(0, len(pos), 12):
                p = pos[i : i + 12]
                pts = torch.tensor(p * 1024.0 / rgb.shape[1::-1], dtype=torch.float32)[
                    None, :, None, :
                ]
                output = net.model(
                    image_embeddings=list(feat),
                    input_points=pts,
                    input_labels=torch.ones(pts.shape[:3], dtype=torch.long),
                    multimask_output=True,
                )
                m = output.pred_masks[0].numpy()
                if m.shape != (len(p), 3, 256, 256) or not np.isfinite(m).all():
                    raise ValueError("Unknown decoder output")
                scores.append(output.iou_scores[0].numpy())
                masks.append(np.packbits(m > 0, axis=-1))
                quality.append(
                    (m > 1).sum((2, 3)) / np.maximum((m > -0.8).sum((2, 3)), 1)
                )
        if not len(pos):
            scores = [np.empty((0, 3))]
            quality = [np.empty((0, 3))]
            masks = [np.empty((0, 3, 256, 32), dtype=np.uint8)]
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                uid=uid,
                scores=np.concatenate(scores),
                stability=np.concatenate(quality),
                masks=np.concatenate(masks),
                points=pos,
            )
    with np.load(path, allow_pickle=False) as d:
        if str(d["uid"]) != uid:
            raise ValueError("Image, prompt grid or model changed")
    return checksum(path)
