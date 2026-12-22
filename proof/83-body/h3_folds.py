"""Count sharp folds on the arms and calves, outside hands and feet.

This is a fault locator. Sharp folds can be real. Inspect the same patch
from a photograph that was never used in the fit before judging the result.
"""
import numpy as np
from h3_leg_cameras import creases
from h3_closure import HOME,read_build,read_mesh


def report(mesh):
    # The locked first camera places both wrists below this band.
    v=mesh.xyz
    results={}
    for name,y0,y1 in [('arms',.055,.33),('shins',-.795,-.55)]:
        e=creases(mesh,lo=y0,hi=y1)
        p=v[e].mean(axis=1)
        if name=='arms':
            # Avoid any high curvature on the torso itself. The rearward
            # half of the two arms is where the held profile shows a fin.
            e=e[(np.abs(p[:,0])>.158)&(p[:,2]<0)]
        p=v[e].mean(axis=1)
        distances=np.linalg.norm(v[e[:,1]]-v[e[:,0]],axis=1)*1e3
        results[name]=[round(float(distances[sign*p[:,0]>0].sum()),3)
                       for sign in (-1,1)]
    return results


def compare(candidates):
    return {k:report(read_mesh(HOME,read_build(HOME,t))) for k,t in candidates.items()}
