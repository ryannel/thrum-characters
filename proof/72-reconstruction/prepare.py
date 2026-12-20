"""Verify the guide, receipts and light checks before splitting geometry evidence."""
import argparse
import json
import os
from pathlib import Path

os.environ['THRUM_OFFLINE'] = '1'
from record import HERE, generic_sheet, roster, sha
from maps import run, verify
from trial import ROOT
from clay.observations import pack, all_views, HELD

CACHE = ROOT / '.cache/reconstruction72'


def prepare(name):
    dest = HERE / name
    info = json.loads((dest / 'angles.json').read_text())
    digest = info['sheet']
    if info['blocked']:
        raise ValueError(f"Unresolved capture failures {info['blocked']}")
    verify(name, digest)
    run(name, digest)
    src = ROOT / 'sources' / name
    folder = CACHE / name / 'input'
    pack(src, folder, dest, dest, guide=generic_sheet())
    pack(src, CACHE / name / 'reference')
    views, _, meta = all_views(folder)
    registration = {}
    for k, o in views.items():
        registration[k] = dict(held=k in HELD, depthIoU=o.ious[0], normalIoU=o.ious[1],
            useDepth=o.depth is not None, useNormals=o.normal is not None, landmarks=o.points is not None)
    report = dict(inputs=meta['inputs'], split={k:meta[k] for k in ('fit','test')},
                  review=sha(dest/'review.json'), cameraAudit=sha(dest/'angles.json'),
                  jawConfidence=meta['jawConfidence'], views=registration)
    (dest / 'registration.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(name, 'jaw', meta['jawConfidence'], flush=True)
    for k,o in views.items():
        print(k, 'held' if k in HELD else 'fit', *[round(a,4) for a in o.ious],
              'depth' if o.depth is not None else '-', 'normal' if o.normal is not None else '-')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+')
    for name in roster(parser.parse_args().names):
        prepare(name)
