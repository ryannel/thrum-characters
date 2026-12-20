"""Subpixel silhouette motion at interior first-hit switches only."""
from common import np,HERE,ROOT
from contextlib import contextmanager
from unittest.mock import patch
from collections import Counter
from depth import occlusion,scanline
from experiment import verify
from isolated import run,evaluate
import sys


@contextmanager
def corrections(s,record):
    previous=None
    neighbors=None
    def rows(v,t,view,maps,width,mass,buffer=None,occluder=None):
        nonlocal previous,neighbors
        if previous is not t:
            previous=t
            neighbors=scanline.adjacency(t)
        def witness(obs,axis,p,q,delta,result):
            i=result.index
            record['steps'].append(dict(view=obs.name,axis=axis,triangles=len(t),
                counts=dict(Counter(result.status.tolist())),hits=len(i),
                oldPx=float(abs(delta[i]).sum()),newPx=float(abs(result.distance(delta)).sum())))
        yield from scanline.constraints(v,t,view,maps,width,mass,buffer,occluder,
                                          diagnostics=witness,neighbors=neighbors)
    with patch.object(occlusion,'constraints',rows):
        yield


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        if arg.startswith('--'):
            continue
        n,kind=arg.split('/')
        if '--evaluate' not in sys.argv:
            run(n,kind,'fractional','crossings-protocol.md',corrections,
                (ROOT/'pipeline/depth/scanline.py',HERE/'fractional.py',HERE/'leverage.py'))
        if '--fit' not in sys.argv:
            evaluate(n,kind,'fractional')
