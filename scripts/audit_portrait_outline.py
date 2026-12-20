"""Replay the outline fit on saved observations, without writing a character."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
import character_fit
import multifit
from portrait_contour import refine
from skincam import silhouette
from raster import read


def measure(name):
    fit = character_fit.conform(name, prior=True)
    spec = fit.d/'compact-fit.json'
    if not spec.is_file():
        spec = fit.d/'identity.json'
    face, labels = (read(fit.d/k) for k in ('front.png','mask.png'))
    tagged = labels.max(axis=2) > 100
    def agreement(seg):
        return dict(iou=float((tagged & seg).sum() / (tagged | seg).sum()),
                    maskSha256=hashlib.sha256(seg.tobytes()).hexdigest())
    # Freeze all fitted dimensions. Only check the neutral registration
    # through the portrait adjustment, before vault, pinna and chin pad.
    character_fit.solve(fit)
    fit.studies = character_fit.load(fit)
    fit.identity = json.loads(spec.read_text())
    character_fit.neutral(fit)
    held = [multifit.Observation(fit,key) for key in multifit.HELD
            if (fit.d/'scan'/(key+'.png')).is_file()]
    def probe():
        surface = multifit.Surface(fit)
        return dict(verticesSha256=hashlib.sha256(fit.v.tobytes()).hexdigest(),
                    obliques={c.key: c.equations(surface,False) for c in held})
    before = probe()
    result = refine(fit)
    return character_fit.clean(dict(front=agreement(silhouette(face)),
                                    combined=agreement(silhouette(face,labels)),
                                    dimensions=hashlib.sha256(spec.read_bytes()).hexdigest(),
                                    saved=fit.identity['registration']['portrait'],
                                    before=before, replay=result, after=probe()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for subject in args.ids:
        item = report[subject] = measure(subject)
        print(subject, item['front']['iou'], item['replay'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
