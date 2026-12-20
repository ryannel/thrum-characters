"""Read-only screen of a single-row, four-view turnaround on an even background.

Requires a human to confirm the order front, profile, back, opposite profile.
Bounding boxes use exclusive right and bottom coordinates. No shape warping.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def silhouettes(rgb, tolerance):
    height, width = rgb.shape[:2]
    band = max(1, min(height, width) // 100)
    border = np.vstack([rgb[:band], rgb[-band:]]).reshape(-1, 3)
    background = np.median(border, axis=0)
    foreground = np.max(abs(rgb.astype(np.float32) - background), axis=2) > tolerance
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype('uint8'))
    figures = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if h < height * .60 or area < height * width * .01:
            continue
        if x == 0 or y == 0 or x+w == width or y+h == height:
            raise ValueError('Possible cropped figure at image border')
        figures.append(([x, y, x+w, y+h], labels[y:y+h, x:x+w] == index))
    if len(figures) != 4:
        raise ValueError(f'Expected four separate full figures, found {len(figures)}')
    return sorted(figures, key=lambda pair: pair[0][0])


def overlap(a, b):
    # Reflect the opposite camera, centre horizontally, align soles vertically.
    # This measures outline agreement, including clothing and hair.
    h, w = np.maximum(a.shape, b.shape)
    def place(mask):
        dy, dx = h - mask.shape[0], w - mask.shape[1]
        return np.pad(mask, ((dy, 0), (dx//2, dx-dx//2)))
    x, y = place(a), place(b[:, ::-1])
    return round(float((x & y).sum() / (x | y).sum()), 4)


def measure(rgb, tolerance):
    boxes, masks = zip(*silhouettes(rgb, tolerance))
    heights = [m.shape[0] for m in masks]
    return dict(tolerance=tolerance, boxes=boxes, heights=heights,
                heightSpreadPct=round(100*float(np.ptp(heights))/float(np.mean(heights)), 2),
                crownSpreadPx=int(np.ptp([r[1] for r in boxes])),
                floorSpreadPx=int(np.ptp([r[3] for r in boxes])),
                frontBackIoU=overlap(masks[0], masks[2]),
                profileIoU=overlap(masks[1], masks[3]))


def face_scale(rgb, box):
    """Estimate native sampling from the front panel, with no super-resolution."""
    import os
    import sys
    os.environ['THRUM_OFFLINE'] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
    from capture_light import landmarks
    x, y, right, bottom = box
    points = np.asarray(landmarks(rgb[:y+round((bottom-y)*.23), x:right]))
    if len(points) != 478:
        return dict(unscored='No reliable frontal landmarks')
    def span(a, b):
        return round(float(np.linalg.norm(points[a]-points[b])), 2)
    return dict(crownToChinPx=round(float(points[152, 1]-y), 2),
                irisCentreSpanPx=span(468, 473), lipWidthPx=span(61, 291))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sheet', type=Path)
    parser.add_argument('--face', action='store_true', help='Use the cached face detector offline')
    args = parser.parse_args()
    data = args.sheet.read_bytes()
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        parser.error('Unreadable image')
    report = dict(sha256=hashlib.sha256(data).hexdigest(),
                  size=list(pixels.shape[1::-1]),
                  trials=[measure(pixels, t) for t in (18, 28, 38)])
    if args.face:
        report['face'] = face_scale(pixels[:, :, ::-1], report['trials'][1]['boxes'][0])
    print(json.dumps(report, indent=2))
