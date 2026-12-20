"""Apply a single local membrane constraint at both shape resolutions."""
from common import np,HERE,read
from contextlib import contextmanager
from unittest.mock import patch
from experiment import verify
from clay import depth_fit,registration
from isolated import run,evaluate
from rim_strain import prepare
import sys


@contextmanager
def corrections(s,record):
    previous=None
    reference=None
    constraints={}
    limits=read(HERE/'tolerances.json')['limits']
    original=depth_fit.rim_rows
    def rows(v,t,panels,maps,span,recipe,blur,packed,log,occluder):
        nonlocal previous,reference
        yield from original(v,t,panels,maps,span,recipe,blur,packed,log,occluder)
        if not panels:
            return
        if previous is not t:
            previous=t
            reference=v.copy()
            constraints.clear()
            band=limits['depth']['toleranceSpan']*span
            length=limits['local']['sigmaSpan']*band/limits['local']['toleranceSpan']
            for key,o in panels.items():
                if key not in (*registration.MAIN,'atlasFront'):
                    continue
                vote=getattr(o,'outlineWeight',1.)
                constraints[key]=prepare(v,t,maps,o.cam,o.sdf,o.gradient,band,length,vote)
            record['steps'].append(dict(triangles=len(t),band=band,length=length,iterations=[]))
        energy={}
        for key,c in constraints.items():
            J,target,w=c.constraint(v-reference)
            energy[key]=dict(n=len(w),weight=w.sum(),energy=w@(target**2))
            yield J,target,w
        record['steps'][-1]['iterations'].append(energy)
    with patch.object(depth_fit,'rim_rows',rows):
        yield


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        if arg.startswith('--'):
            continue
        n,kind=arg.split('/')
        if '--evaluate' not in sys.argv:
            run(n,kind,'membrane','rim-protocol.md',corrections,
                (HERE/'rim_strain.py',HERE/'rim_fit.py',HERE/'leverage.py'))
        if '--fit' not in sys.argv:
            evaluate(n,kind,'membrane')
